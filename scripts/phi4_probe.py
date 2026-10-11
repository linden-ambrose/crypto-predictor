#!/usr/bin/env python3
"""Actual pinned Microsoft Phi-4 NF4 frozen encoder/head gradient feasibility."""
import argparse, hashlib, json, os, resource, subprocess, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def memory():
    from scripts.gpu_probe import gpu_memory
    result=gpu_memory()
    result['host_max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['host_meminfo']={line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
    return result


def fingerprint(backbone):
    digest=hashlib.sha256()
    for name,p in backbone.named_parameters():
        digest.update(name.encode());array=p.detach().cpu().contiguous()
        digest.update(array.view(__import__('torch').uint8).numpy().tobytes())
    return digest.hexdigest()


def run(weights,output):
    from scripts.gpu_probe import require_launcher_lock
    lock=require_launcher_lock()
    import torch,bitsandbytes,transformers,accelerate
    from transformers import Phi3Model,BitsAndBytesConfig
    from crypto_predictor.phi4_model import Phi4ForecastModel
    from crypto_predictor.learned_model import quantile_loss
    torch.set_num_threads(1);torch.manual_seed(7)
    download=json.loads((Path(weights)/'download-manifest.json').read_text())
    assert download['revision']=='2db69c1c3e91a05d2c64a3185acfbaf36f744e25' and len(download['files'])==8
    expected_names={'config.json','model.safetensors.index.json'}|{f'model-{i:05d}-of-00006.safetensors' for i in range(1,7)}
    assert {entry['name'] for entry in download['files']}==expected_names
    for entry in download['files']:
        assert (Path(weights)/entry['name']).stat().st_size==entry['bytes']
        with (Path(weights)/entry['name']).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['sha256']
        if entry.get('official_lfs_sha256'):assert entry['sha256']==entry['official_lfs_sha256']
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    report={'created_at':datetime.now(timezone.utc).isoformat(),'lock':lock,'repo':'microsoft/phi-4',
            'revision':'2db69c1c3e91a05d2c64a3185acfbaf36f744e25','weights':str(weights),'download_manifest':download,
            'torch':torch.__version__,'transformers':transformers.__version__,'bitsandbytes':bitsandbytes.__version__,
            'accelerate':accelerate.__version__,'cuda':torch.version.cuda,'python':sys.version,
            'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'git_dirty':bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
            'quantization':{'load_in_4bit':True,'quant_type':'nf4','double_quant':True,'compute_dtype':'bfloat16'},
            'assets':['BTC-USD','ETH-USD'],'horizons':[3,24,168],'quantiles':[.1,.5,.9],
            'horizon_scales':[1.,1.,1.],'fixture_policy':'synthetic numerical feasibility only, no real-data fitting or holdout',
            'context_tokens_initial':16,'query_tokens':2,'batch':1,'no_lora':True,'use_cache':False,
            'hypothesis':'Actual frozen NF4 Phi4 passes gradients to trainable numerical encoder and forecasting head within single GPU memory',
            'success_criteria':['actual frozen Phi4','nonzero finite encoder/head gradients','trainable weight updates',
                                'unchanged frozen fingerprint','four complete optimizer steps','checkpoint parity atol1e-4'],
            'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path('crypto_predictor/phi4_model.py'),Path('crypto_predictor/learned_model.py')]},
            'memory_initial':memory(),'configurations':[]}
    try:
        if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        backbone=Phi3Model.from_pretrained(weights,local_files_only=True,quantization_config=quant,
                   device_map={'':0},torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa')
        report['load_seconds']=time.monotonic()-start
        report['load_peak_allocated_bytes']=torch.cuda.max_memory_allocated();report['load_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        report['memory_loaded']=memory();report['backbone_class']=type(backbone).__name__
        report['config']=backbone.config.to_dict();report['quantized_modules']=sum(isinstance(m,bitsandbytes.nn.Linear4bit) for m in backbone.modules())
        observed={}
        for name,module in backbone.named_modules():
            if isinstance(module,bitsandbytes.nn.Linear4bit):
                qstate=module.weight.quant_state
                record={'quant_type':qstate.quant_type,'nested':qstate.nested,
                        'compute_dtype':str(module.compute_dtype),'weight_dtype':str(module.weight.dtype),
                        'device':str(module.weight.device)}
                assert record['quant_type']=='nf4' and record['nested'] and module.compute_dtype==torch.bfloat16
                assert module.weight.dtype==torch.uint8 and module.weight.device.type=='cuda'
                observed[name]=record
        report['observed_quantization_modules']=observed
        report['backbone_parameter_count']=sum(p.numel()*(2 if p.dtype==torch.uint8 else 1) for p in backbone.parameters())
        model=Phi4ForecastModel(backbone,n_features=10,n_assets=2)
        # Move ONLY new trainable modules, never call .to on the quantized backbone.
        for name,module in model.named_children():
            if name!='backbone':module.to('cuda')
        model.eval();trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
        report['trainable_parameters']={n:list(p.shape) for n,p in trainable.items()}
        assert report['quantized_modules']>0 and not any(p.requires_grad for p in backbone.parameters())
        before=fingerprint(backbone);report['frozen_fingerprint_before']=before
        features=torch.randn(1,2,3,10,device='cuda');missing=torch.zeros_like(features,dtype=torch.bool)
        target=torch.tensor([[[.01,.02,.03],[-.02,.01,.04]]],device='cuda');valid=torch.ones_like(target,dtype=torch.bool)
        optimizer=torch.optim.Adam(trainable.values(),lr=1e-4)
        for context in (16,32,64):
            free,total=torch.cuda.mem_get_info()
            if context>16:
                if free<1.5*1024**3:
                    report['headroom_stop']={'next_context':context,'free_bytes':free};break
            torch.cuda.reset_peak_memory_stats();record={'context_tokens':context,'headroom_before_bytes':free,'total_device_bytes':total,'steps':[]}
            for step in range(4):
                start=time.monotonic();old={n:p.detach().clone() for n,p in trainable.items()}
                optimizer.zero_grad();out=model(features,missing,context_tokens=context)
                loss=quantile_loss(*out,target,valid,torch.ones(3,device='cuda'));loss.backward()
                gradients={n:float(p.grad.float().norm()) if p.grad is not None else None for n,p in trainable.items()}
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable.values())
                assert gradients['encoder.weight']>0 and gradients['head.projection.weight']>0
                optimizer.step();torch.cuda.synchronize()
                assert not torch.equal(old['encoder.weight'],trainable['encoder.weight'])
                assert not torch.equal(old['head.projection.weight'],trainable['head.projection.weight'])
                updates={n:float((p.detach()-old[n]).float().norm()) for n,p in trainable.items()}
                assert updates['encoder.weight']>0 and updates['head.projection.weight']>0
                assert all(torch.isfinite(p).all() for p in trainable.values())
                assert torch.isfinite(loss) and all(torch.isfinite(o).all() for o in out)
                assert (out[1]<=out[0]).all() and (out[0]<=out[2]).all()
                record['steps'].append({'step':step+1,'seconds':time.monotonic()-start,'loss':float(loss.detach()),'gradients':gradients,'weight_update_norms':updates,'memory':memory()})
            record.update({'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'memory_after':memory()})
            report['configurations'].append(record)
            (root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
        after=fingerprint(backbone);report['frozen_fingerprint_after']=after
        assert before==after
        custom={n:t.cpu() for n,t in model.state_dict().items() if not n.startswith('backbone.')}
        checkpoint={'custom':custom,'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                    'config':report['quantization'],'revision':report['revision'],
                    'completed_steps':sum(len(c['steps']) for c in report['configurations']),
                    'context_tokens':report['configurations'][-1]['context_tokens'],
                    'assets':['BTC-USD','ETH-USD'],'horizons':[3,24,168],'quantiles':[.1,.5,.9],
                    'horizon_scales':[1.,1.,1.],'fixture_policy':'synthetic feasibility only',
                    'seed':7,'n_features':10,'n_assets':2,'n_scales':3,'hidden_size':5120,
                    'fixture_features':features.cpu(),'fixture_missingness':missing.cpu(),'fixture_target':target.cpu(),
                    'context_policy':'cyclic asset-scale cells then appended asset queries'}
        torch.save(checkpoint,root/'custom-checkpoint.pt')
        reference=tuple(t.detach().clone() for t in model(features,missing,context_tokens=16))
        with torch.no_grad():
            for p in trainable.values():p.add_(.1)
        model.load_state_dict(torch.load(root/'custom-checkpoint.pt',weights_only=False)['custom'],strict=False)
        restored=model(features,missing,context_tokens=16)
        error=max(float((a-b).abs().max()) for a,b in zip(reference,restored));assert error<=1e-4
        report.update({'checkpoint_max_abs_error':error,'checkpoint_atol':1e-4,'checkpoint_parity_context_tokens':16,'status':'passed','outcome':'A measured numerical encoder/head feasibility; no forecasting performance'})
    except Exception as error:
        report.update({'failure_configuration':{'context':locals().get('context'),'step':locals().get('step'),
                       'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()},
                       'status':'failed','error':str(error),'traceback':traceback.format_exc(),'outcome':'C attempted configuration unsupported/OOM; no feasibility pass'})
        (root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True);raise
    (root/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.weights,a.output)
