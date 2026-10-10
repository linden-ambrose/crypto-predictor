"""Bounded Coinbase engineering pilot. CPU execution; final holdout stays unscored."""
import argparse
import json
import os
from pathlib import Path
import time

# Set thread budgets before importing numerical libraries.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


def evaluate(cache, output, latency_seconds=60):
    from .real_features import build_pilot_arrays
    from .real_baselines import evaluate_baselines
    from .systems import write_run
    start = time.monotonic()
    arrays = build_pilot_arrays(cache, latency_seconds=latency_seconds)
    result = evaluate_baselines(arrays, ridge_alpha=10.0, interval_alpha=.2)
    assert result['metadata'].get('final_holdout_evaluated') is False
    config = dict(result['config'], latency_seconds=latency_seconds,
                  cache=str(Path(cache).resolve()), cpu_threads=1)
    metadata = dict(result['metadata'], data_version=arrays.data_version,
                    data_provenance=arrays.metadata, runtime_seconds=time.monotonic()-start,
                    hypothesis='Validate real-data ingestion and matched CPU baselines',
                    success_criteria='Independent causality/split audits and reproducible validation metrics',
                    device='cpu', peak_vram=None, promotion='Engineering pilot only; no model promotion',
                    costs='No execution simulator or net-of-cost results')
    write_run(output, config, result['metrics'], result['predictions'], metadata)
    (Path(output) / 'state.json').write_text(json.dumps(result['state'], allow_nan=False, indent=2)+'\n')
    print(json.dumps(result['metrics'], indent=2))
    print(f'PASS: validation-only CPU pilot persisted to {output}; holdout unscored')
    return result


def main():
    from .pilot_contracts import START, END
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='data/coinbase-pilot')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('sample', help='Validate a small historical sample before full fetch')
    fetch = sub.add_parser('fetch', help='Fetch bounded immutable BTC/ETH hourly responses')
    fetch.add_argument('--start', default=START)
    fetch.add_argument('--end', default=END)
    scoring = sub.add_parser('evaluate', help='Fit training-only baselines; score validation only')
    scoring.add_argument('--output', required=True, help='Fresh run directory')
    scoring.add_argument('--latency-seconds', type=int, default=60,
                         help='Assumed historical post-close publication lag, not observed latency')
    args = parser.parse_args()
    if args.command == 'sample':
        from .coinbase import fetch_sample
        print(json.dumps(fetch_sample(args.cache), indent=2))
    elif args.command == 'fetch':
        from .coinbase import fetch_history
        print(fetch_history(args.cache, start=args.start, end=args.end))
    else:
        if args.latency_seconds < 0:
            parser.error('latency must be nonnegative')
        evaluate(args.cache, args.output, args.latency_seconds)


if __name__ == '__main__':
    main()
