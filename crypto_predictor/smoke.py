"""Bounded CPU integration check; synthetic scores are not predictive evidence."""
import argparse
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import torch
from .contracts import HORIZONS, SCALES, ForecastRecord
from .data import synthetic_data, build_sample, chronological_split
from .model import SmallForecaster, interval_loss, fit_horizon_scales
from .systems import write_run


def run(output='runs/smoke', steps=12):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    start = time.monotonic()
    data = synthetic_data(n_hours=1200, n_assets=3, seed=7)
    samples = [build_sample(data, i) for i in range(168, 1200, 12)]
    train_cutoff, validation_cutoff = int(data.timestamps[650]), int(data.timestamps[950])
    splits = chronological_split(samples, train_cutoff, validation_cutoff)
    assert all(splits.values()), 'Empty split'
    train = splits['train']
    x = torch.tensor(np.stack([s.features for s in train]), dtype=torch.float32)
    y = torch.tensor(np.stack([s.target_log_returns for s in train]), dtype=torch.float32)
    valid = torch.tensor(np.stack([s.label_validity for s in train]), dtype=torch.bool)
    scales = fit_horizon_scales(y, valid)
    model = SmallForecaster(x.shape[2], x.shape[3], len(HORIZONS))
    frozen = {k: p.detach().clone() for k, p in model.named_parameters() if not p.requires_grad}
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.003)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        c, lo, hi = model(x)
        loss = interval_loss(c, lo, hi, y, valid, scales=scales)
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.encoder.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
        opt.step()
        losses.append(float(loss.detach()))
    assert all(torch.equal(frozen[k], dict(model.named_parameters())[k]) for k in frozen)
    model.eval()
    evaluation = splits['validation']  # final holdout reserved
    ex = torch.tensor(np.stack([s.features for s in evaluation]), dtype=torch.float32)
    with torch.no_grad():
        c, lo, hi = model(ex)
    assert torch.isfinite(c).all() and torch.isfinite(lo).all() and torch.isfinite(hi).all()
    assert (lo <= c).all() and (c <= hi).all()
    config = {'seed': 7, 'steps': steps, 'horizons': HORIZONS, 'feature_scales': SCALES,
        'backbone_id': 'small-local', 'hidden': 16, 'frozen_backbone': True,
        'alpha': 0.2, 'horizon_scales': scales.tolist(), 'optimizer': 'Adam',
        'learning_rate': 0.003, 'n_hours': 1200, 'n_assets': 3, 'origin_stride': 12,
        'input_shape': list(x.shape), 'device': 'cpu', 'dtype': 'float32',
        'train_cutoff': train_cutoff, 'validation_cutoff': validation_cutoff}
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'step': steps,
                'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                'scales': scales, 'config': config}, path / 'checkpoint.pt')
    reloaded = SmallForecaster(x.shape[2], x.shape[3], len(HORIZONS))
    reloaded.load_state_dict(torch.load(path / 'checkpoint.pt', weights_only=False)['model'])
    reloaded.eval()
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(model(ex), reloaded(ex)))
    latest_endpoint = max(int(s.label_end_timestamps[s.label_validity].max()) for s in train)
    predictions = []
    metrics = {}
    for h, horizon in enumerate(HORIZONS):
        target = np.stack([s.target_log_returns for s in evaluation])[..., h]
        mask = np.stack([s.label_validity for s in evaluation])[..., h]
        center, lower, upper = c[..., h].numpy(), lo[..., h].numpy(), hi[..., h].numpy()
        metrics[str(horizon)] = {'mae': float(np.abs(center-target)[mask].mean()),
            'zero_baseline_mae': float(np.abs(target)[mask].mean()),
            'coverage': float(((target >= lower) & (target <= upper))[mask].mean()),
            'width': float((upper-lower)[mask].mean()), 'n': int(mask.sum())}
        for i, sample in enumerate(evaluation):
            for a, asset in enumerate(sample.asset_ids):
                record = asdict(ForecastRecord(asset, sample.venue, sample.as_of_timestamp, horizon,
                    float(center[i,a]), float(lower[i,a]), float(upper[i,a]), 'small-local',
                    data.version, 'validation', train_cutoff, latest_endpoint))
                record.update(target=float(target[i,a]), valid=bool(mask[i,a]))
                predictions.append(record)
    metadata = {'hypothesis': 'Synthetic pipeline correctness only', 'success_criteria':
        'finite outputs, nonzero encoder gradients, frozen weights, ordered intervals, checkpoint parity',
        'data_version': data.version, 'data_hash': __import__('hashlib').sha256(data.prices.tobytes()).hexdigest(),
        'splits': {'train_cutoff': train_cutoff, 'validation_cutoff': validation_cutoff,
                   'counts': {k: len(v) for k,v in splits.items()}},
        'runtime_seconds': time.monotonic()-start, 'device': 'cpu', 'peak_vram': None,
        'failures': [], 'promotion': 'correctness smoke only', 'final_holdout_evaluated': False}
    write_run(path / 'record', config,
              {'losses': losses, 'by_horizon': metrics}, predictions, metadata)
    print(f'PASS: CPU smoke, {steps} optimizer steps, checkpoint parity; artifacts: {path}')
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runs/smoke')
    parser.add_argument('--steps', type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100:
        parser.error('steps must be between 1 and 100')
    run(args.output, args.steps)
