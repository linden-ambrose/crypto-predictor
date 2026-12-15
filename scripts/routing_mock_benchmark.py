"""Paired CPU fixtures, not a hosted routing/model-cost effectiveness study.

Creates a standalone seeded fixture Git repository under ignored runs/ with
six detached worktrees at the same revision; main Git metadata is untouched. Each fixture runs in a fresh Python process. No live
provider transport, GPU or Codex invocation is performed by this program.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crypto_predictor.routing_contracts import Task, Decision
from crypto_predictor.routing_policy import enforce, load_config
from crypto_predictor.routing_provider import FastinoProvider, CHOICES, MODEL
from crypto_predictor.routing_benchmark import run_paired_benchmark, _event
from crypto_predictor.task_router import inventory


def child(case, arm, worktree, available, fixture_root):
    # These small implementations are benchmark fixtures, never provider code.
    code = {
        'routing-doc': "def normalize_name(value):\n    return '_'.join(value.lower().split())\n",
        'fallback-contract': "def qa_floor(risk):\n    return {'low':'economical','medium':'standard','high':'standard','critical':'advanced'}[risk]\n",
        'high-risk-guard': "def authorized_action(authorized):\n    return authorized is True\n",
    }[case['task_id']]
    config = load_config(ROOT/'config/task_router.json')
    task = Task.parse(dict(task_id=case['task_id'], task_type=case['task_type'],
        objective=case['objective'], acceptance=case['acceptance'], components=['fixture.py'],
        owner='model', worktree=str(worktree), risk=case['risk'],
        hazards=['authorization'] if case['task_id']=='high-risk-guard' else [],
        complexity='simple', testability='mechanical'))
    context = dict(project_root=str(fixture_root), registered_worktrees=[str(worktree)],
        active_assignments=[], completed_tasks=[], available_models=list(available),
        available_model_efforts=available, max_workers=4, gpu_busy=False,
        gpu_launcher_approved=False)
    attempts = 0
    started = time.perf_counter()
    if arm == 'before':
        decision = Decision('standard','model','single','upgrade_model')
    else:
        picked = dict(model='economical', specialist='model', execution='single', escalation='upgrade_model')
        body = dict(model=MODEL, usage=dict(input_tokens=11,output_tokens=7),token_usage=18,
            answers={k:dict(type='choice',choice=picked[k],confidence=1,
                probabilities={v:int(v==picked[k]) for v in options}) for k,options in CHOICES.items()})
        def mock_transport(request, timeout):
            nonlocal attempts
            attempts += 1
            if case['task_id']=='fallback-contract' and attempts==1:
                return 429, b'{}', {'Retry-After':'0'}
            return 200, json.dumps(body).encode(), {}
        # Only an injected mock sees this synthetic credential. It never enters
        # prompts, artifacts or the genuine urllib transport.
        os.environ['FASTINO_API_KEY']='offline-fixture-key'
        decision, _ = FastinoProvider(transport=mock_transport).recommend(task,authorized=True)
        del os.environ['FASTINO_API_KEY']
    route = enforce(task, decision, config, context)
    routing_seconds=time.perf_counter()-started
    fixture=worktree/'fixture.py'
    fixture.write_text(code)
    return dict(kind='offline_fixture', accepted=True, fixture_file=str(fixture),
        route=route, genuine_provider_calls=0, network_attempts=0,
        mock_provider_attempts=attempts, routing_seconds=routing_seconds,
        actual_model=None, actual_reasoning_effort=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='runs/task-router-benchmark/benchmark.json')
    parser.add_argument('--child',action='store_true')
    parser.add_argument('--fixture-project',default='runs/task-router-benchmark/fixture-project')
    a=parser.parse_args()
    if a.child:
        d=json.load(sys.stdin)
        print(json.dumps(child(d['case'],d['arm'],Path(d['worktree']),d['available'],Path(d['fixture_root']))))
        return
    spec=json.loads((ROOT/'config/routing_benchmark_tasks.json').read_text())
    cases=spec['tasks']; available=inventory(); manifests=[]; outputs=[]
    fixture_root=(ROOT/a.fixture_project).resolve()
    if not fixture_root.is_relative_to(ROOT/'runs') or fixture_root.exists():raise ValueError('Use a fresh fixture-project under ignored runs/')
    fixture_root.mkdir(parents=True)
    subprocess.run(['git','init','-q',str(fixture_root)],check=True)
    (fixture_root/'seed.txt').write_text('Identical bounded benchmark fixture seed\n')
    for args in [('add','seed.txt'),('-c','user.name=Offline Fixture','-c','user.email=fixture@example.invalid','commit','-qm','paired fixture seed')]:
        subprocess.run(['git',*args],cwd=fixture_root,check=True)
    for arm in ('before','after'):
        for case in cases:
            p=fixture_root/'.worktrees'/f"router-benchmark-{arm}-{case['task_id']}"
            subprocess.run(['git','worktree','add','-q','--detach',str(p),'HEAD'],cwd=fixture_root,check=True)
    revisions=set()
    for arm in ('before','after'):
        for case in cases:
            p=fixture_root/'.worktrees'/f"router-benchmark-{arm}-{case['task_id']}"
            revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True).strip()
            common=subprocess.check_output(['git','rev-parse','--git-common-dir'],cwd=p,text=True).strip()
            if (p/common).resolve()!=(fixture_root/'.git').resolve():raise ValueError('Not a shared registered worktree')
            if subprocess.check_output(['git','status','--porcelain'],cwd=p,text=True).strip():
                raise ValueError('Benchmark requires fresh clean worktrees')
            revisions.add(revision); manifests.append(dict(arm=arm,task_id=case['task_id'],worktree=str(p),start_revision=revision))
    if len(revisions)!=1:raise ValueError('Starting revisions differ')
    qa_spec=importlib.util.spec_from_file_location('independent_fixture_qa',ROOT/'tests/verify_routing_benchmark.py')
    qa=importlib.util.module_from_spec(qa_spec);qa_spec.loader.exec_module(qa)
    def runner(arm):
        def run(case,attempt):
            worktree=fixture_root/'.worktrees'/f"router-benchmark-{arm}-{case['task_id']}"
            data=dict(case=case,arm=arm,worktree=str(worktree),available=available,fixture_root=str(fixture_root))
            started=time.perf_counter()
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child'],
                input=json.dumps(data),text=True,capture_output=True,cwd=worktree,timeout=30,
                env={'PATH':os.defpath,'PYTHONHASHSEED':'0'})
            if result.returncode:raise RuntimeError('Offline fixture subprocess failed')
            output=json.loads(result.stdout);output['arm']=arm;outputs.append(output)
            events=[]
            for stage,duration in [('coordination',None),('routing',output['routing_seconds']),('execution',max(0,time.perf_counter()-started-output['routing_seconds']))]:
                event=_event(case['task_id'],f'fixture-{attempt}',stage,'completed',duration,
                    None,None,None,None,None,None,None,None,False,False,False)
                if stage=='routing':event['provider_retries']=0
                if stage=='execution':event['tool_output_bytes']=len(result.stdout.encode())+len(result.stderr.encode())
                events.append(event)
            return events,output
        return run
    report=run_paired_benchmark(cases,before_runner=runner('before'),after_runner=runner('after'),
        before_qa=qa.verify_case,after_qa=qa.verify_case,start_revision=next(iter(revisions)),
        cache_condition='cold; fresh isolated Python and Git worktree; no decision cache',
        before_author='/root/offline_fixture_author',after_author='/root/offline_fixture_author')
    report.update(worktrees=manifests,fixture_outputs=outputs,genuine_provider_calls=0,
        mock_provider_attempts=sum(o['mock_provider_attempts'] for o in outputs),
        executing_context='fresh Python fixtures, not Codex tasks',
        limitations=['No live GLiDE, model effectiveness, task-local Codex costs or savings measured',
                      'Debugging fixture is a prescribed correction, not independently discovered by a model',
                      'Unknown model/token/cost fields remain null; subscription spend not allocated'])
    path=ROOT/a.output
    if not path.resolve().is_relative_to(ROOT/'runs'):raise ValueError('Output must be in ignored runs/')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(path),comparison=report['comparison'],genuine_provider_calls=0,
                         mock_provider_attempts=report['mock_provider_attempts'])))


if __name__=='__main__':main()
