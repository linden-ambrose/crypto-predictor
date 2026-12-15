"""CPU-only launcher checks; never execute the canonical launcher or load inputs."""
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/train_ltc_fast.py'
spec = importlib.util.spec_from_file_location('train_ltc_fast', SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
CAPS = ['--train-dev-seconds', '5960', '--overall-seconds', '8060']


@pytest.fixture
def local(monkeypatch, tmp_path):
    for name in ('.venv-backbone/bin/python', 'data/ltc-history-60d-v1', 'weights/phi4', *launcher.BASELINES):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    module=tmp_path/'crypto_predictor/highres_manual_resume.py'
    module.parent.mkdir(parents=True,exist_ok=True)
    module.write_text('reviewed offline bootstrap')
    monkeypatch.setattr(launcher,'MANUAL_RESUME_SHA256',hashlib.sha256(module.read_bytes()).hexdigest())
    monkeypatch.setattr(launcher, 'project_root', lambda: tmp_path)
    monkeypatch.setattr(launcher, 'validate_sources', lambda root: {'source_sha256': {'tests/qa_ltc_full_predictions.py': 'oracle'}, 'source_provenance': {'base': 'mocked'}})
    monkeypatch.setattr(launcher.shutil, 'which', lambda name: '/usr/bin/timeout')
    return tmp_path


def test_help_standalone():
    result = launcher.subprocess.run([sys.executable, str(SCRIPT), '--help'], capture_output=True, text=True)
    assert result.returncode == 0
    assert '--train-dev-seconds' in result.stdout


@pytest.mark.parametrize('train,overall', [(float('nan'), 8060), (float('inf'), 8060), (0, 8060),
                                          (-1, 8060), (5960, float('nan')), (1, 10), (1, float('inf')), (1, 0)])
def test_invalid_caps(train, overall):
    with pytest.raises(ValueError):
        launcher.check_caps(train, overall)


def test_missing_required_caps():
    with pytest.raises(SystemExit) as caught:
        launcher.main([])
    assert caught.value.code == 2


def test_dry_run_fresh_paths_and_no_directories(local, capsys):
    before = set(local.rglob('*'))
    assert launcher.main(CAPS + ['--dry-run']) == 0
    first = json.loads(capsys.readouterr().out)
    assert launcher.main(CAPS + ['--dry-run']) == 0
    second = json.loads(capsys.readouterr().out)
    assert first['output'] != second['output']
    assert str(local / 'runs/ltc-fast-manual') in first['output']
    assert before == set(local.rglob('*'))
    assert first['memory_backend'] == launcher.GPU_ACCUM_ADAMW_BACKEND
    assert first['source_provenance'] == {'base': 'mocked'}
    assert 'torch' not in launcher.__dict__


def test_busy_refuses_before_source_or_output(local, monkeypatch):
    def forbidden(root):
        pytest.fail('busy check must precede source validation')
    monkeypatch.setattr(launcher, 'validate_sources', forbidden)
    with (local / '.gpu.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit) as caught:
            launcher.main(CAPS)
        assert caught.value.code == 3
    assert not (local / 'runs/ltc-fast-manual').exists()


def test_refuse_existing_output(local):
    with pytest.raises(SystemExit) as caught:
        launcher.main(CAPS + ['--output', str(local), '--dry-run'])
    assert caught.value.code == 2


def test_refuse_dangling_output_symlink(local):
    output = local / 'symlink-run'
    output.symlink_to(local / 'missing-target')
    with pytest.raises(SystemExit) as caught:
        launcher.main(CAPS + ['--output', str(output), '--dry-run'])
    assert caught.value.code == 2
    assert not (local / 'missing-target').exists()


def test_preset_is_exact_reviewed_bytes():
    path = SCRIPT.parents[1] / 'configs/ltc_fast_adamw.json'
    launcher.require_hash(path, launcher.SCHEDULE_SHA256)
    config = json.loads(path.read_text())
    assert config['optimizer']['learning_rates'] == dict(encoder=3e-4, mean=3e-4, variance=1e-4)
    assert (config['seed'], config['fit_origins'], config['microbatch'], config['effective_batch'], config['updates']) == (7, 13116, 1, 256, 52)
    assert config['development_updates'] == [0, 13, 26, 39, 52]
    assert config['initial_checkpoint_eligible'] is True
    assert config['maximum_total_device_mib'] == 11100
    assert config['scheduler'] is None
    assert config['memory_backend'] == launcher.GPU_ACCUM_ADAMW_BACKEND
    # The ONLY preset edit is selecting the already reviewed candidate backend.
    original = path.read_text().replace(launcher.GPU_ACCUM_ADAMW_BACKEND,
                                        'cpu_accumulated_native_adamw_fp32_v2')
    assert hashlib.sha256(original.encode()).hexdigest() == launcher.ORIGINAL_SCHEDULE_SHA256
    assert config['optimizer'] == dict(type='AdamW', learning_rates=dict(encoder=3e-4, mean=3e-4, variance=1e-4),
                                      weight_decay=1e-4, foreach=False, betas=[0.9, 0.999], eps=1e-8)
    assert config['selection_tie_break'] == 'earliest'
    assert config['final_update_origins'] == 60



@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    """Synthetic pinned review chain; reads/hashes only, no project imports/GPU."""
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
        return digest(path)

    full = 'crypto_predictor/highres_full.py'
    memory = 'crypto_predictor/highres_memory.py'
    telemetry = 'crypto_predictor/highres_telemetry.py'
    unchanged = 'crypto_predictor/highres_model.py'
    oracle = 'tests/qa_ltc_full_predictions.py'
    alignment = 'runs/ltc-highres/full-data-plan/targets/alignment.json'
    base_report = 'docs/QA_LTC_CONSTANT_ADAMW_CODE.md'
    base_name = 'runs/ltc-highres/constant-adamw/code-receipt.json'
    original = SCRIPT.parents[1] / 'configs/ltc_fast_adamw.json'
    write('configs/ltc_fast_adamw.json', original.read_text())
    write('runs/ltc-highres/constant-adamw/schedule.json', original.read_text().replace(
        launcher.GPU_ACCUM_ADAMW_BACKEND, 'cpu_accumulated_native_adamw_fp32_v2'))
    base = dict(status='final_independent_constant_adamw_review_pass',
                source_sha256={full: 'old-full', memory: 'old-memory',
                               unchanged: write(unchanged, 'unchanged'), oracle: write(oracle, 'oracle')},
                evidence_sha256={alignment: write(alignment, '{}'),
                                 base_report: write(base_report, 'PASS')})
    monkeypatch.setattr(launcher, 'RECEIPT_SHA256', write(base_name, json.dumps(base)))
    reviews = []
    for receipt_name, _, report_name, _, modules in launcher.SOURCE_REVIEWS:
        hashes = {name: write(name, 'reviewed ' + name) for name in modules}
        # Unrelated receipt entries must not override base expectations.
        hashes[unchanged] = 'not-the-approved-base'
        report_hash = write(report_name, 'PASS ' + report_name)
        receipt = dict(status='PASS', source_hashes=hashes, report_path='/untrusted/report/path',
                       report_sha256=report_hash)
        reviews.append((receipt_name, write(receipt_name, json.dumps(receipt)), report_name, report_hash, modules))
    monkeypatch.setattr(launcher, 'SOURCE_REVIEWS', tuple(reviews))
    return tmp_path


def test_source_receipt_validation(source_tree):
    receipt = launcher.validate_sources(source_tree)
    assert 'crypto_predictor/highres_telemetry.py' in receipt['source_sha256']
    assert receipt['source_sha256']['tests/qa_ltc_full_predictions.py'] == hashlib.sha256(b'oracle').hexdigest()
    assert receipt['source_provenance']['crypto_predictor/highres_full.py']['path'] == launcher.SOURCE_REVIEWS[0][0]


@pytest.mark.parametrize('name', [
    'crypto_predictor/highres_full.py', 'crypto_predictor/highres_memory.py',
    'crypto_predictor/highres_telemetry.py', 'crypto_predictor/highres_model.py',
    'tests/qa_ltc_full_predictions.py', 'configs/ltc_fast_adamw.json',
    'runs/ltc-highres/constant-adamw/schedule.json',
    'runs/ltc-highres/constant-adamw/code-receipt.json',
    'runs/ltc-highres/gpu-accumulation/code-qa-receipt.json',
    'runs/ltc-highres/telemetry-process/code-qa-receipt.json',
    'docs/QA_LTC_CONSTANT_ADAMW_CODE.md', 'docs/QA_LTC_GPU_ACCUMULATION.md',
    'docs/QA_LTC_GPU_TELEMETRY_CODE.md',
    'runs/ltc-highres/full-data-plan/targets/alignment.json'])
def test_tamper_rejected(source_tree, name):
    path = source_tree / name
    path.write_text(path.read_text() + 'tampered')
    with pytest.raises(ValueError, match='Reviewed file changed'):
        launcher.validate_sources(source_tree)


@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('field,value', [('status', 'FAIL'), ('report_sha256', 'changed')])
def test_review_status_and_report_binding(source_tree, monkeypatch, index, field, value):
    reviews = list(launcher.SOURCE_REVIEWS)
    name, _, report, report_hash, modules = reviews[index]
    path = source_tree / name
    receipt = json.loads(path.read_text())
    receipt[field] = value
    path.write_text(json.dumps(receipt))
    # Even if a separately pinned receipt were updated incorrectly, status/report
    # binding must still fail closed before verifying sources or executing.
    reviews[index] = (name, hashlib.sha256(path.read_bytes()).hexdigest(), report, report_hash, modules)
    monkeypatch.setattr(launcher, 'SOURCE_REVIEWS', tuple(reviews))
    with pytest.raises(ValueError, match='review did not pass or report binding changed'):
        launcher.validate_sources(source_tree)


def test_base_review_status(source_tree, monkeypatch):
    path = source_tree / 'runs/ltc-highres/constant-adamw/code-receipt.json'
    receipt = json.loads(path.read_text())
    receipt['status'] = 'FAIL'
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(launcher, 'RECEIPT_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='Base code review did not pass'):
        launcher.validate_sources(source_tree)


def test_invalid_source_refuses_before_output_or_exec(local, monkeypatch):
    def invalid(root):
        raise ValueError('Reviewed file changed: synthetic module')

    def forbidden(*args):
        pytest.fail('invalid sources must not execute')

    monkeypatch.setattr(launcher, 'validate_sources', invalid)
    monkeypatch.setattr(launcher.os, 'execvpe', forbidden)
    with pytest.raises(SystemExit) as caught:
        launcher.main(CAPS)
    assert caught.value.code == 2
    assert not (local / 'runs/ltc-fast-manual').exists()


def test_no_arbitrary_schedule_flag(local):
    with pytest.raises(SystemExit) as caught:
        launcher.main(CAPS + ['--schedule', 'different.json', '--dry-run'])
    assert caught.value.code == 2
    assert not (local / 'runs/ltc-fast-manual').exists()


def test_command_deadline_and_canonical_exec(local, monkeypatch, capsys):
    times = iter([100., 105., 106.])
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: next(times))
    monkeypatch.setattr(launcher.os, 'chdir', lambda root: None)
    monkeypatch.setattr(launcher.os, 'dup2', lambda *args: None)
    observed = {}

    class Executed(Exception):
        pass

    def fake_exec(program, args, environment):
        observed.update(program=program, args=args, environment=environment)
        raise Executed()

    monkeypatch.setattr(launcher.os, 'execvpe', fake_exec)
    output = local / 'new-run'
    with pytest.raises(Executed):
        launcher.main(CAPS + ['--output', str(output)])
    args = observed['args']
    assert args[:5] == ['/usr/bin/timeout', '--foreground', '--signal=TERM', '--kill-after=8s', '8044.000000s']
    assert args[6:9] == [str(local / 'scripts/gpu_job.py'), '--nonblocking', '--']
    assert args[10:12] == ['-m', 'crypto_predictor.highres_manual_resume']
    assert args[args.index('--overall-cap-seconds') + 1] == '8054.0'
    assert args[args.index('--train-dev-cap-seconds') + 1] == '5960.0'
    assert args[args.index('--qa-replay-sha256') + 1] == 'oracle'
    assert args.count('--baseline-predictions') == 3
    assert '--resume' not in args
    assert observed['environment']['OMP_NUM_THREADS'] == '1'
    assert (output / 'launch.json').exists()
    assert json.loads((output / 'launch.json').read_text())['command'] == args
    assert (output / 'training-job.log').exists()
    assert not (output / 'training').exists()  # core owns its fresh directory
    assert str(output / 'training/progress.json') in capsys.readouterr().out


def test_preflight_consumes_overall_cap(local, monkeypatch):
    times = iter([100., 8150.])
    monkeypatch.setattr(launcher.time, 'monotonic', lambda: next(times))
    with pytest.raises(SystemExit) as caught:
        launcher.main(CAPS)
    assert caught.value.code == 2
    assert not (local / 'runs/ltc-fast-manual').exists()


def test_no_credential_or_provider_dependency():
    source = SCRIPT.read_text()
    for forbidden in ('import torch', 'task_router', 'routing_provider', 'sudo', 'API_KEY', 'nvidia-smi'):
        assert forbidden not in source


@pytest.fixture
def resume_local(local, monkeypatch):
    module=local/'crypto_predictor/highres_manual_resume.py'
    module.parent.mkdir(parents=True,exist_ok=True)
    module.write_text('reviewed manual resume module')
    monkeypatch.setattr(launcher,'MANUAL_RESUME_SHA256',hashlib.sha256(module.read_bytes()).hexdigest())
    (local/'latest.pt').write_bytes(b'synthetic checkpoint, never deserialized by wrapper')
    (local/'best.pt').write_bytes(b'synthetic selected companion')
    return local


def test_resume_plan_backend_provenance_and_no_outputs(resume_local,capsys):
    before=set(resume_local.rglob('*'))
    assert launcher.main(CAPS+['--resume',str(resume_local/'latest.pt'),'--additional-epochs','1','--dry-run'])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['mode']=='resume' and plan['continuation']['additional_epochs']==1
    assert plan['continuation']['checkpoint_sha256']==hashlib.sha256((resume_local/'latest.pt').read_bytes()).hexdigest()
    assert plan['continuation']['best_checkpoint_sha256']==hashlib.sha256((resume_local/'best.pt').read_bytes()).hexdigest()
    command=plan['command']
    assert command[command.index('-m')+1]=='crypto_predictor.highres_manual_resume'
    assert '--resume-sha256' in command and '--best-checkpoint-sha256' in command
    assert '--additional-epochs' in command and '--finalize' not in command
    assert before==set(resume_local.rglob('*'))


def test_resume_finalize_is_explicit(resume_local,capsys):
    assert launcher.main(CAPS+['--resume',str(resume_local/'latest.pt'),'--additional-updates','52','--finalize','--dry-run'])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['continuation']['finalize'] is True and '--finalize' in plan['command']


@pytest.mark.parametrize('extra',[['--additional-updates','1'],['--finalize'],['--best-checkpoint','best.pt'],
    ['--resume','latest.pt'],['--resume','latest.pt','--additional-updates','0'],
    ['--resume','latest.pt','--additional-epochs','-1'],
    ['--resume','latest.pt','--additional-epochs','1','--additional-updates','1']])
def test_resume_requires_explicit_valid_bounds(resume_local,extra,monkeypatch):
    monkeypatch.chdir(resume_local)
    with pytest.raises(SystemExit) as caught: launcher.main(CAPS+extra+['--dry-run'])
    assert caught.value.code==2
    assert not (resume_local/'runs/ltc-fast-manual').exists()


def test_resume_module_tamper_refuses_before_output(resume_local):
    (resume_local/'crypto_predictor/highres_manual_resume.py').write_text('changed')
    with pytest.raises(SystemExit) as caught:
        launcher.main(CAPS+['--resume',str(resume_local/'latest.pt'),'--additional-updates','1'])
    assert caught.value.code==2
    assert not (resume_local/'runs/ltc-fast-manual').exists()



def test_resume_executable_pin_matches_owned_source():
    module=SCRIPT.parents[1]/'crypto_predictor/highres_manual_resume.py'
    launcher.require_hash(module,launcher.MANUAL_RESUME_SHA256)


@pytest.mark.parametrize('train,overall',[(6301,8401),(43200,86400),(86400,172800)])
def test_long_explicit_caps_forwarded_in_fresh_plan(local,capsys,train,overall):
    assert launcher.main(['--train-dev-seconds',str(train),'--overall-seconds',str(overall),'--dry-run'])==0
    plan=json.loads(capsys.readouterr().out);command=plan['command']
    assert plan['mode']=='fresh' and plan['offline_module_sha256']==launcher.MANUAL_RESUME_SHA256
    assert command[command.index('-m')+1]=='crypto_predictor.highres_manual_resume'
    assert float(command[command.index('--train-dev-cap-seconds')+1])==train
    assert overall-2<float(command[command.index('--overall-cap-seconds')+1])<=overall
    assert not (local/'runs/ltc-fast-manual').exists()


@pytest.mark.parametrize('flag,value',[('--additional-updates','5201'),('--additional-epochs','101'),
                                      ('--additional-updates','100000000000000000000')])
def test_positive_work_bounds_above_old_ceilings(resume_local,capsys,flag,value):
    assert launcher.main(CAPS+['--resume',str(resume_local/'latest.pt'),flag,value,'--dry-run'])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['command'][plan['command'].index(flag)+1]==value
