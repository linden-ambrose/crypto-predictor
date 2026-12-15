"""Set-aware rate groups over the approved native-gradient CPU AdamW backend."""
import copy
import math
import torch
from .highres_memory import GPUAccumulatedCPUAdamW, ADAMW_PRESET


def set_parameter_groups(model):
    groups = {k:[] for k in ADAMW_PRESET['learning_rates']}
    names = {k:[] for k in groups}
    seen = set()
    for name,p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        if id(p) in seen:
            raise ValueError('duplicate trainable parameter: '+name)
        seen.add(id(p))
        if name.startswith(('encoder.','asset_embedding.','token_norm.','attention.adapters.')):
            family = 'encoder'
        elif name.startswith('head.mean_head.'):
            family = 'mean'
        elif name.startswith('head.variance_head.'):
            family = 'variance'
        else:
            raise ValueError('unknown trainable parameter: '+name)
        if p.dtype != torch.float32:
            raise ValueError('trainables must remain FP32')
        groups[family].append(p)
        names[family].append(name)
    if any(not v for v in groups.values()):
        raise ValueError('all three rate groups required')
    return groups,names


class SetGPUAccumulatedCPUAdamW(GPUAccumulatedCPUAdamW):
    def __init__(self,model,preset=None,*,mean_clip=1.,variance_clip=1.):
        if preset is not None and preset != ADAMW_PRESET:
            raise ValueError('approved AdamW preset required')
        if any(not math.isfinite(v) or v <= 0 for v in (mean_clip,variance_clip)):
            raise ValueError('positive finite separate clipping limits required')
        groups,self.group_names = set_parameter_groups(model)
        self.mean_clip,self.variance_clip = mean_clip,variance_clip
        self.progress_callback = None
        self.model,self.pairs = model,[]
        native=[]
        for family,parameters in groups.items():
            shadows=[]
            for name,p in zip(self.group_names[family],parameters):
                shadow=torch.nn.Parameter(p.detach().to('cpu',copy=True),requires_grad=True)
                self.pairs.append((name,p,shadow))
                shadows.append(shadow)
            native.append(dict(params=shadows,group_name=family,lr=ADAMW_PRESET['learning_rates'][family]))
        self.optimizer=torch.optim.AdamW(native,weight_decay=.0001,foreach=False,betas=(.9,.999),eps=1e-8)
        self.timings=dict(gradient_transfer_seconds=0.,cpu_accumulation_seconds=0.,cpu_optimizer_seconds=0.,weight_transfer_seconds=0.,microsteps=0)
        self.pending_microsteps=0
        self.transferred=False
        self.valid_cells=0
        self._counted_microsteps=0
        self._normalized=False

    def metadata(self):
        result=super().metadata()
        result.update(backend='asset_set_gpu_accumulated_cpu_adamw_v1',
                      normalization='valid_cell_weighted',
                      clipping=dict(mean_shared=self.mean_clip,variance=self.variance_clip))
        return result

    def zero_grad(self,set_to_none=True):
        super().zero_grad(set_to_none)
        self.valid_cells=0
        self._counted_microsteps=0
        self._normalized=False

    def accumulate_loss(self,loss,valid_cells=None):
        """Backpropagate a mean loss weighted by its actual number of valid cells."""
        if loss is None:
            return False
        if isinstance(loss,dict):
            if valid_cells is None:
                valid_cells=loss.get('valid_cells')
            loss=loss['total']
        if type(valid_cells) is not int or valid_cells <= 0:
            raise ValueError('positive actual valid-cell count required')
        if self.transferred or self._normalized:
            raise RuntimeError('cannot append after finalizing accumulation')
        (loss*valid_cells).backward()
        self.accumulate_gradients(valid_cells=valid_cells)
        return True

    def accumulate_gradients(self,valid_cells=None):
        """For manual backward, loss must already be multiplied by valid_cells."""
        if type(valid_cells) is not int or valid_cells <= 0:
            raise ValueError('positive actual valid-cell count required')
        super().accumulate_gradients()
        self.valid_cells+=valid_cells
        self._counted_microsteps+=1

    def finalize_gradients(self):
        if self.transferred:
            return
        if self.valid_cells <= 0 or self._counted_microsteps != self.pending_microsteps:
            raise RuntimeError('no complete valid-cell accumulation')
        if not self._normalized:
            for _,p,_ in self.pairs:
                if p.grad is None:
                    raise RuntimeError('missing trainable gradient')
                p.grad.div_(self.valid_cells)
            mean=[p for name,p,_ in self.pairs if not name.startswith('head.variance_head.')]
            variance=[p for name,p,_ in self.pairs if name.startswith('head.variance_head.')]
            self.last_clip_norms=dict(
                mean_shared=float(torch.nn.utils.clip_grad_norm_(mean,self.mean_clip,error_if_nonfinite=True)),
                variance=float(torch.nn.utils.clip_grad_norm_(variance,self.variance_clip,error_if_nonfinite=True)))
            self._normalized=True
        super().finalize_gradients()
