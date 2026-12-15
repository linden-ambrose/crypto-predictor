#!/usr/bin/env python3
"""Launch one explicit fresh or bounded resume LTC run from a normal terminal."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

RECEIPT_SHA256 = '64defd0e6a8b75a5fc3ad0ecd31fa0bf32169a5d102d17ffbfd0134b643730b1'
ORIGINAL_SCHEDULE_SHA256 = '0e27b354efcb96c22a30d2e37b75547418f3a515a32210ec26fe0f2bc7639626'
SCHEDULE_SHA256 = 'f149f3430ff6221a3c9db6d16a6f69eb4dcf1f394aa77e44c9cc06d68d6358cf'
MANUAL_RESUME_SHA256 = '8440bf35f9688b659dd4aceae0b96887f24891c83d79b9b971da05ea53a73693'
GPU_ACCUM_ADAMW_BACKEND = 'gpu_accumulated_cpu_adamw_fp32_v1'
# These immutable review receipts authorize only the named replacement modules.
# Later receipts must not silently replace expectations for unrelated sources.
SOURCE_REVIEWS = (
    ('runs/ltc-highres/gpu-accumulation/code-qa-receipt.json',
     '405e718c439bf018faba36d6ea8e79dac9183739ea62e97dd2d7057749e5ffa6',
     'docs/QA_LTC_GPU_ACCUMULATION.md',
     'd80079c5572aa49b5c2d821cd2dddff96180b804403c302100b5e4af2ed07f50',
     ('crypto_predictor/highres_full.py',)),
    ('runs/ltc-highres/telemetry-process/code-qa-receipt.json',
     '918b5df89a068084bc76a4fdee46cf2ff37f96e8c8466b8235dc28c728da3863',
     'docs/QA_LTC_GPU_TELEMETRY_CODE.md',
     '85cb47f68bba997c950ec49758b0c4133c8d602d18c7b83454683adf93728397',
     ('crypto_predictor/highres_memory.py', 'crypto_predictor/highres_telemetry.py')),
)
BASELINES = ('runs/ltc-resume/baselines/baseline-predictions.jsonl',
             'runs/ltc-first-real/small/predictions.jsonl',
             'runs/phi4-bounded/training/predictions.jsonl')


def project_root():
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=Path(__file__).resolve().parents[1], text=True).strip()
    return Path(common).resolve().parent


def check_caps(train_dev, overall):
    if not math.isfinite(train_dev) or train_dev <= 0:
        raise ValueError('--train-dev-seconds must be finite and positive')
    if not math.isfinite(overall) or overall <= 10:
        raise ValueError('--overall-seconds must be finite and >10 (cleanup reserve)')


def check_idle(root):
    # Read-only early admission check; canonical child admission closes the race.
    path = root / '.gpu.lock'
    if path.exists():
        with path.open('r') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def require_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Reviewed file changed: ' + str(path))


def validate_sources(root):
    receipt_path = root / 'runs/ltc-highres/constant-adamw/code-receipt.json'
    require_hash(receipt_path, RECEIPT_SHA256)
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'final_independent_constant_adamw_review_pass':
        raise ValueError('Base code review did not pass')
    base_report = 'docs/QA_LTC_CONSTANT_ADAMW_CODE.md'
    require_hash(root / base_report, receipt['evidence_sha256'][base_report])
    sources = dict(receipt['source_sha256'])
    provenance = {'base': dict(path=str(receipt_path.relative_to(root)), sha256=RECEIPT_SHA256)}
    for receipt_name, receipt_hash, report_name, report_hash, modules in SOURCE_REVIEWS:
        path = root / receipt_name
        require_hash(path, receipt_hash)
        review = json.loads(path.read_text())
        if review['status'] != 'PASS' or review['report_sha256'] != report_hash:
            raise ValueError('Source review did not pass or report binding changed: ' + receipt_name)
        # Use the pinned project-local report, never an arbitrary receipt-provided path.
        require_hash(root / report_name, report_hash)
        for name in modules:
            sources[name] = review['source_hashes'][name]
            provenance[name] = dict(path=receipt_name, sha256=receipt_hash,
                                    report=report_name, report_sha256=report_hash)
    for name, digest in sources.items():
        require_hash(root / name, digest)
    require_hash(root / 'configs/ltc_fast_adamw.json', SCHEDULE_SHA256)
    require_hash(root / 'runs/ltc-highres/constant-adamw/schedule.json', ORIGINAL_SCHEDULE_SHA256)
    alignment = 'runs/ltc-highres/full-data-plan/targets/alignment.json'
    require_hash(root / alignment, receipt['evidence_sha256'][alignment])
    return dict(source_sha256=sources, source_provenance=provenance)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resume_options(args, root):
    bounds = (args.additional_updates, args.additional_epochs)
    if args.resume is None:
        if any(value is not None for value in bounds) or args.best_checkpoint is not None or args.finalize:
            raise ValueError('resume bounds, best checkpoint and finalization require --resume')
        return None
    if sum(value is not None for value in bounds) != 1:
        raise ValueError('--resume requires exactly one of --additional-updates or --additional-epochs')
    if any(value is not None and (type(value) is not int or value <= 0) for value in bounds):
        raise ValueError('additional updates and epochs must be positive integers')
    checkpoint = args.resume.resolve()
    if not checkpoint.is_file():
        raise ValueError('Resume checkpoint missing: ' + str(checkpoint))
    best = args.best_checkpoint.resolve() if args.best_checkpoint else checkpoint.with_name('best.pt')
    if args.best_checkpoint and not best.is_file():
        raise ValueError('Selected companion missing: ' + str(best))
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint),
                best_checkpoint=str(best), best_checkpoint_sha256=file_sha256(best) if best.is_file() else None,
                additional_updates=args.additional_updates, additional_epochs=args.additional_epochs,
                finalize=args.finalize, module_sha256=MANUAL_RESUME_SHA256,
                epoch_policy='default_rng(seed+epoch); epoch0=legacy; no cross-epoch batch')


def command(root, output, train_dev, overall, receipt, timeout, continuation=None):
    python = str(root / '.venv-backbone/bin/python')
    result = [timeout, '--foreground', '--signal=TERM', '--kill-after=8s',
              f'{overall - 10:.6f}s', python, str(root / 'scripts/gpu_job.py'),
              '--nonblocking', '--', python, '-m',
              'crypto_predictor.highres_manual_resume',
              '--store', str(root / 'data/ltc-history-60d-v1'),
              '--weights', str(root / 'weights/phi4'),
              '--schedule', str(root / 'configs/ltc_fast_adamw.json'),
              '--alignment-report', str(root / 'runs/ltc-highres/full-data-plan/targets/alignment.json'),
              '--output', str(output / 'training'),
              '--train-dev-cap-seconds', str(train_dev), '--overall-cap-seconds', str(overall),
              '--qa-replay-script', str(root / 'tests/qa_ltc_full_predictions.py'),
              '--qa-replay-sha256', receipt['source_sha256']['tests/qa_ltc_full_predictions.py']]
    for name in BASELINES:
        result += ['--baseline-predictions', str(root / name)]
    if continuation:
        result += ['--resume', continuation['checkpoint'], '--resume-sha256', continuation['checkpoint_sha256'],
                   '--best-checkpoint', continuation['best_checkpoint']]
        if continuation['best_checkpoint_sha256']:
            result += ['--best-checkpoint-sha256', continuation['best_checkpoint_sha256']]
        for name in ('additional_updates', 'additional_epochs'):
            if continuation[name] is not None:
                result += ['--' + name.replace('_', '-'), str(continuation[name])]
        if continuation['finalize']:
            result += ['--finalize']
    return result


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dev-seconds', type=float, required=True)
    parser.add_argument('--overall-seconds', type=float, required=True)
    parser.add_argument('--output', type=Path, help='new run directory; must not exist')
    parser.add_argument('--dry-run', action='store_true', help='print plan; create nothing, launch nothing')
    parser.add_argument('--resume', type=Path, help='explicit checkpoint; requires an additional bound')
    parser.add_argument('--best-checkpoint', type=Path, help='selected companion; defaults to sibling best.pt')
    bounds = parser.add_mutually_exclusive_group()
    bounds.add_argument('--additional-updates', type=int, help='positive number of additional complete updates')
    bounds.add_argument('--additional-epochs', type=int, help='positive number of epoch completions, including current partial epoch')
    parser.add_argument('--finalize', action='store_true', help='explicitly run Q4 calibration and H1 validation after resume')
    args = parser.parse_args(argv)
    try:
        check_caps(args.train_dev_seconds, args.overall_seconds)
        root = project_root()
        check_idle(root)
        receipt = validate_sources(root)
        require_hash(root / 'crypto_predictor/highres_manual_resume.py', MANUAL_RESUME_SHA256)
        continuation = resume_options(args, root)
        timeout = shutil.which('timeout')
        if not timeout:
            raise ValueError('GNU timeout must already be installed')
        for path in (root / '.venv-backbone/bin/python', root / 'data/ltc-history-60d-v1',
                     root / 'weights/phi4', *(root / name for name in BASELINES)):
            if not path.exists():
                raise ValueError('Required local input missing: ' + str(path))
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        requested_output = args.output if args.output else root / 'runs/ltc-fast-manual' / (stamp + '-' + uuid.uuid4().hex[:12])
        if requested_output.is_symlink():
            raise ValueError('Refusing existing output symlink: ' + str(requested_output))
        output = requested_output.resolve()
        if output.exists() or output.is_symlink():
            raise ValueError('Refusing existing output: ' + str(output))
        remaining = args.overall_seconds - (time.monotonic() - started)
        check_caps(args.train_dev_seconds, remaining)
        launch = command(root, output, args.train_dev_seconds, remaining, receipt, timeout, continuation)
        plan = dict(output=str(output), log=str(output / 'training-job.log'),
                    progress=str(output / 'training/progress.json'), command=launch,
                    dry_run=args.dry_run, requested_overall_seconds=args.overall_seconds,
                    schedule_sha256=SCHEDULE_SHA256, code_receipt_sha256=RECEIPT_SHA256,
                    original_schedule_sha256=ORIGINAL_SCHEDULE_SHA256,
                    memory_backend=GPU_ACCUM_ADAMW_BACKEND, offline_module_sha256=MANUAL_RESUME_SHA256,
                    source_provenance=receipt['source_provenance'],
                    mode='resume' if continuation else 'fresh', continuation=continuation)
        print(json.dumps(plan, indent=2), flush=True)
        if args.dry_run:
            return 0
        output.mkdir(parents=True, exist_ok=False)
        # Include wrapper preflight and persistence in the same manual overall cap.
        remaining = args.overall_seconds - (time.monotonic() - started)
        check_caps(args.train_dev_seconds, remaining)
        launch = command(root, output, args.train_dev_seconds, remaining, receipt, timeout, continuation)
        plan['command'] = launch
        (output / 'launch.json').write_text(json.dumps(plan, indent=2) + '\n')
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        os.chdir(root)
        with (output / 'training-job.log').open('x') as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
        # No supervising Python parent: canonical launcher owns Ctrl-C and descendants.
        os.execvpe(timeout, launch, environment)
    except BlockingIOError:
        parser.exit(3, 'GPU busy: shared project lock held; no run created.\n')
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(2, str(error) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
