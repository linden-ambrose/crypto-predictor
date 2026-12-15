"""Independent accounting checks with explicit unknown costs and identities."""
import copy
import pytest
from crypto_predictor.routing_benchmark import TelemetryError,validate_event,summarize,run_arm,compare_arms


def event(**changes):
    row=dict(task_id='case',attempt_id='1',stage='execution',status='completed',duration_seconds=1,
        cost_amount=None,cost_currency=None,cost_source=None,cost_source_date=None,
        model_identity=None,model_identity_evidence=None,reasoning_effort=None,
        reasoning_effort_evidence=None,provider_call=False,verified_success=False,quality_failure=False)
    row.update(changes);return row


def passed(**changes):
    return event(**dict(dict(stage='qa',status='passed',verified_success=True),**changes))


def arm(name='before'):
    return [dict(task_id='case',arm=name,start_revision='a'*40,cache_condition='cold',
        acceptance=['correct'],author_id='author',qa_reviewer_id='reviewer',qa_evidence='Scoped review',
        events=[event(),passed()])]


@pytest.mark.parametrize('changes',[dict(duration_seconds=-1),dict(cost_amount=float('nan')),
    dict(cost_amount=1),dict(model_identity='gpt-6-astra'),dict(reasoning_effort='high'),
    dict(provider_call=True),dict(verified_success=1),dict(cost_currency='USD')])
def test_bad_telemetry_rejected(changes):
    with pytest.raises(TelemetryError):validate_event(event(**changes))


def test_unknowns_not_reported_as_zero_total_cost():
    result=summarize([event(),passed()])
    assert result['unknown_cost_event_count']==2
    assert result['known_cost_sum'] is None
    assert result['cost_per_verified_task_known_component'] is None
    assert not result['full_cost_known']
    assert not result['cost_per_verified_task_is_full']


def test_all_stages_and_failed_attempts_in_cost_denominator():
    rows=[]
    for i,stage in enumerate(['coordination','routing','execution','retry','qa']):
        rows.append(event(attempt_id=str(i),stage=stage,status='passed' if stage=='qa' else 'completed',
            cost_amount=i+1,cost_currency='USD',cost_source='measured invoice',cost_source_date='2026-10-11',
            verified_success=stage=='qa',provider_call=stage=='routing'))
    result=summarize(rows)
    assert result['known_cost_sum']==15
    assert result['cost_per_verified_task_known_component']==15
    assert result['full_cost_known'] and result['provider_call_count']==1


def test_latest_qa_failure_removes_earlier_success():
    result=summarize([passed(),event(stage='qa',attempt_id='2',status='failed',quality_failure=True)])
    assert result['verified_successes']==0
    assert result['quality_failures']==1


def test_execution_self_report_not_independent_qa():
    with pytest.raises(TelemetryError):summarize([event(verified_success=True)])


def test_mixed_currency_and_duplicate_events_rejected():
    usd=event(cost_amount=1,cost_currency='USD',cost_source='invoice',cost_source_date='2026-10-11')
    eur=dict(usd,attempt_id='2',cost_currency='EUR')
    with pytest.raises(TelemetryError):summarize([usd,eur])
    with pytest.raises(TelemetryError):summarize([usd,usd])


@pytest.mark.parametrize('field,value', [('start_revision','b'*40),('acceptance',['different']),
    ('cache_condition','warm'),('qa_reviewer_id','author'),('qa_evidence','')])
def test_unpaired_or_unreviewed_comparison_rejected(field,value):
    before,after=arm(),arm('after');after[0][field]=value
    with pytest.raises(TelemetryError):compare_arms(before,after)


def test_foreign_event_task_rejected():
    before,after=arm(),arm('after');after[0]['events'][0]['task_id']='foreign'
    with pytest.raises(TelemetryError):compare_arms(before,after)


def test_unknown_identity_is_not_proven_equivalent():
    result=compare_arms(arm(),arm('after'))
    assert result['recorded_model_identity_sets_match'] is None


def test_harness_requires_independent_reviewer():
    case=dict(task_id='case',acceptance=['correct'])
    with pytest.raises(TelemetryError):
        run_arm([case],lambda c,a:([],{'accepted':True}),lambda c,o:(True,'review','author'),
            arm='before',revision='a'*40,cache_condition='cold',author_id='author')


def test_harness_actual_attempt_count_and_unknown_cost_preserved():
    calls=[]
    def run(case,attempt):
        calls.append(attempt);return [],{'accepted':attempt==2}
    rows=run_arm([dict(task_id='case',acceptance=['correct'],max_attempts=2)],run,
        lambda c,o:(True,'review','reviewer'),arm='before',revision='a'*40,cache_condition='cold',author_id='author')
    assert calls==[1,2]
    result=summarize(rows[0]['events'])
    assert result['verified_successes']==1
    assert not result['full_cost_known']


def test_paired_inputs_are_isolated_from_nested_runner_mutation():
    from crypto_predictor.routing_benchmark import run_paired_benchmark
    source=dict(task_id='case',acceptance=['original'])
    seen=[]
    def before(case,attempt):
        case['acceptance'].append('mutated')
        return [],{'accepted':True}
    def after(case,attempt):
        seen.append(list(case['acceptance']))
        return [],{'accepted':True}
    try:
        run_paired_benchmark([source],before_runner=before,after_runner=after,
            before_qa=lambda c,o:(True,'evidence','qa-before'),
            after_qa=lambda c,o:(True,'evidence','qa-after'),
            start_revision='a'*40,cache_condition='cold',before_author='a',after_author='b')
    except TelemetryError:
        pass  # An adapter changing its own criteria may invalidate the pair.
    assert source['acceptance']==['original']
    assert seen in ([],[['original']])  # Strict immutability may stop before arm two.


def test_harness_duration_separates_elapsed_from_stage_sum():
    rows=run_arm([dict(task_id='case',acceptance=['correct'])],
        lambda c,a:([event(duration_seconds=7)],{'accepted':True}),
        lambda c,o:(True,'review','reviewer'),arm='before',revision='a'*40,cache_condition='cold',author_id='author')
    result=summarize(rows[0]['events'])
    assert result['known_duration_seconds_sum']==7
    assert rows[0]['runner_wall_seconds_sum']>=0


@pytest.mark.parametrize('name',['overseer_turns','subagent_turns','input_tokens','output_tokens',
    'cached_input_tokens','tool_output_bytes','provider_retries','failure_count','qa_corrections'])
@pytest.mark.parametrize('bad_value',[-1,True,1.5])
def test_optional_telemetry_counter_rejects_invalid_values(name,bad_value):
    with pytest.raises(TelemetryError):validate_event(event(**{name:bad_value}))


def test_cached_tokens_cannot_exceed_input_total():
    with pytest.raises(TelemetryError):validate_event(event(input_tokens=5,cached_input_tokens=6))
    checked=validate_event(event(input_tokens=5,cached_input_tokens=5))
    assert checked['input_tokens']==5 and checked['cached_input_tokens']==5
    assert checked['output_tokens'] is None


def test_unknown_optional_telemetry_remains_null():
    checked=validate_event(event())
    for name in ['overseer_turns','subagent_turns','input_tokens','output_tokens',
        'cached_input_tokens','tool_output_bytes','provider_retries','failure_count','qa_corrections']:
        assert checked[name] is None


def test_different_task_descriptions_cannot_be_compared():
    before,after=arm(),arm('after')
    before[0]['task_description']=dict(objective='original',task_type='docs',risk='low')
    after[0]['task_description']=dict(objective='changed',task_type='docs',risk='low')
    with pytest.raises(TelemetryError):compare_arms(before,after)


@pytest.mark.parametrize('source,expected',[
    ('def normalize_name(value):\n return value.lower().replace(" ", "_")\n',True),
    ('def normalize_name(value):\n return value\n',False),
    ('import socket\nsocket.create_connection(("example.invalid",443))\n',False)])
def test_independent_fixture_callback_checks_behavior_without_network(tmp_path,source,expected):
    from verify_routing_benchmark import verify_case
    path=tmp_path/'fixture.py';path.write_text(source)
    output=dict(kind='offline_fixture',genuine_provider_calls=0,network_attempts=0,
        fixture_file=str(path),route=dict(permissions='unchanged',minimum_qa_tier='economical'))
    passed,evidence,reviewer=verify_case(dict(task_id='routing-doc'),output)
    assert passed is expected
    assert reviewer=='/root/router_qa'
    assert 'fixture_sha256=' in evidence
