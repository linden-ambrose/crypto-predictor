"""Independent mocked transport/cache checks. Never make a network request."""
import json
from pathlib import Path
import pytest
from crypto_predictor.routing_contracts import Task,Decision,fingerprint,normalized_task
from crypto_predictor.routing_provider import FastinoProvider,ProviderError,DecisionCache
from test_routing_contracts import task_record,decision_record


def task():return Task.parse(task_record())


@pytest.fixture
def provider_key(monkeypatch):
    monkeypatch.setenv('FASTINO_API_KEY','test-credential-do-not-log')


@pytest.mark.parametrize('authorized,key',[(False,True),(True,False),(False,False)])
def test_no_permission_or_key_never_calls_transport(monkeypatch,authorized,key):
    if key:monkeypatch.setenv('FASTINO_API_KEY','test-credential')
    else:monkeypatch.delenv('FASTINO_API_KEY',raising=False)
    calls=[]
    def transport(request,timeout):calls.append(request);raise AssertionError('Must not call')
    with pytest.raises(ProviderError) as exc:FastinoProvider(transport=transport).recommend(task(),authorized=authorized)
    assert exc.value.attempts==0 and calls==[]


@pytest.mark.parametrize('status,expected',[(401,1),(402,1),(403,1),(404,1),(422,1),
    (429,2),(502,1),(503,2),(425,2)])
def test_http_failure_actual_attempts_bounded(provider_key,status,expected):
    calls=[]
    def transport(request,timeout):
        calls.append(request)
        return status,b'test-credential-do-not-log unsafe error body',{}
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=transport,max_attempts=2).recommend(task(),authorized=True)
    assert exc.value.attempts==expected==len(calls)
    assert exc.value.status==status
    assert exc.value.reason==('authentication' if status in (401,403) else
        'transient_http' if status in (425,429,503) else 'http_error')
    assert 'test-credential-do-not-log' not in str(exc.value)
    assert 'unsafe error body' not in str(exc.value)


def test_timeout_actual_attempts_and_no_exception_secret(provider_key):
    calls=[]
    def transport(request,timeout):
        calls.append(timeout);raise TimeoutError('test-credential-do-not-log')
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(timeout=.1,transport=transport,max_attempts=2).recommend(task(),authorized=True)
    assert exc.value.attempts==2 and calls==[.1,.1]
    assert 'test-credential-do-not-log' not in str(exc.value)


@pytest.mark.parametrize('body',[b'{}',b'invalid-json',b'{"answers":{"command":"touch /tmp/pwn"}}'])
def test_schema_error_never_retried(provider_key,body):
    calls=[]
    def transport(request,timeout):calls.append(1);return 200,body,{}
    with pytest.raises(ProviderError) as exc:FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert exc.value.attempts==1 and len(calls)==1


def test_provider_attempts_reject_unbounded_budget():
    with pytest.raises(ValueError):FastinoProvider(max_attempts=3)


def test_provider_response_commands_not_executed(provider_key,tmp_path):
    marker=tmp_path/'executed'
    def transport(request,timeout):return 200,json.dumps({'command':f'touch {marker}'}).encode(),{}
    with pytest.raises(ProviderError):FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert not marker.exists()


def response_body(**changes):
    options=dict(model=('economical','standard','advanced'),
        specialist=('data','baselines','model','systems','qa','decision'),
        execution=('single','parallel','sequential'),
        escalation=('none','retry_new_evidence','upgrade_model','clarify','stop'))
    picked=dict(model='economical',specialist='model',execution='single',escalation='none')
    body=dict(model='glide',usage=dict(input_tokens=11,output_tokens=7),token_usage=18,
        answers={k:dict(type='choice',choice=picked[k],confidence=1,
            probabilities={v:int(v==picked[k]) for v in opts}) for k,opts in options.items()})
    body.update(changes);return body


def test_valid_response_and_request_allowlists(provider_key):
    calls=[]
    def transport(request,timeout):
        calls.append(request)
        return 200,json.dumps(response_body()).encode(),{}
    decision,metadata=FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert decision.model=='economical'
    assert metadata['attempts']==len(calls)==1 and metadata['token_usage']==18
    assert metadata['source']=='glide' and metadata['provider']=='fastino'
    assert metadata['model']=='glide' and metadata['usage']=={'input_tokens':11,'output_tokens':7}
    import hashlib
    from crypto_predictor.routing_provider import MODEL,REQUEST_MODEL,PROVIDER_SCHEMA
    assert metadata['response_sha256']==hashlib.sha256(json.dumps(response_body()).encode()).hexdigest()
    assert metadata['schema_version']==PROVIDER_SCHEMA
    sent=json.loads(calls[0].data)
    assert sent['model']==MODEL==REQUEST_MODEL=='fastino/GLiDE'
    assert set(sent['questions'])=={'model','specialist','execution','escalation'}
    assert 'worktree' not in sent['state']
    assert calls[0].full_url=='https://api.fastino.ai/v1/systemone'
    assert calls[0].get_header('Authorization')=='Bearer test-credential-do-not-log'
    assert 'test-credential-do-not-log' not in json.dumps(metadata)


def test_transient_then_valid_records_actual_attempts(provider_key):
    calls=[]
    def transport(request,timeout):
        calls.append(1)
        return (429,b'',{'Retry-After':'0'}) if len(calls)==1 else (200,json.dumps(response_body()).encode(),{})
    _,metadata=FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert metadata['attempts']==len(calls)==2
    assert metadata['source']=='glide' and metadata['model']=='glide'


def test_server_retry_delay_exceeds_budget_stops(provider_key):
    calls=[]
    def transport(request,timeout):calls.append(1);return 429,b'',{'Retry-After':'9999'}
    with pytest.raises(ProviderError) as exc:FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert exc.value.attempts==len(calls)==1


@pytest.mark.parametrize('mutation',['wrong-model','extra-question','nonnormalized','wrong-winner'])
def test_valid_json_invalid_semantics_rejected_once(provider_key,mutation):
    body=response_body()
    if mutation=='wrong-model':body['model']='arbitrary'
    if mutation=='extra-question':body['answers']['command']={'choice':'execute'}
    if mutation=='nonnormalized':body['answers']['model']['probabilities']['advanced']=.5
    if mutation=='wrong-winner':body['answers']['model']['choice']='advanced'
    calls=[]
    def transport(request,timeout):calls.append(1);return 200,json.dumps(body).encode(),{}
    with pytest.raises(ProviderError) as exc:FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert exc.value.attempts==len(calls)==1


@pytest.mark.parametrize('model',['fastino/GLiDE','GLiDE','Glide','fastino/glide','arbitrary',None,{},1])
def test_response_model_requires_exact_documented_engine(provider_key,model):
    body=json.dumps(response_body(model=model)).encode()
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,body,{})).recommend(task(),authorized=True)
    assert exc.value.reason=='invalid_schema' and exc.value.attempts==1
    assert exc.value.rejection is True and exc.value.status==200
    assert exc.value.diagnostic['path']=='$.model'
    assert exc.value.diagnostic['actual']==(model if type(model) is int else '[REDACTED]')


@pytest.mark.parametrize('field',['model','answers'])
def test_missing_required_response_field_rejected(provider_key,field):
    body=response_body();body.pop(field)
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.reason=='invalid_schema' and exc.value.attempts==1


@pytest.mark.parametrize('mutation',['extra-engine','malformed-answers'])
def test_response_and_usage_schema_remain_exact(provider_key,mutation):
    body=response_body()
    if mutation=='extra-engine':body['engine']='glide'
    elif mutation=='malformed-answers':body['answers']=[]
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.reason=='invalid_schema' and exc.value.attempts==1


@pytest.mark.parametrize('question',['model','specialist','execution','escalation'])
@pytest.mark.parametrize('mutation',['missing-answer','missing-type','missing-choice','missing-confidence',
    'missing-probabilities','wrong-type','unknown-choice','malformed-answer','malformed-probabilities',
    'missing-option','extra-option','negative-probability','boolean-probability','string-probability',
    'nonfinite-probability','wrong-margin','boolean-confidence'])
def test_each_choice_answer_strictly_validated(provider_key,question,mutation):
    body=response_body();answer=body['answers'][question]
    probabilities=answer['probabilities'];winner=answer['choice']
    if mutation=='missing-answer':body['answers'].pop(question)
    elif mutation.startswith('missing-') and mutation!='missing-option':answer.pop(mutation[8:])
    elif mutation=='wrong-type':answer['type']='score'
    elif mutation=='unknown-choice':answer['choice']='execute'
    elif mutation=='malformed-answer':body['answers'][question]=[]
    elif mutation=='malformed-probabilities':answer['probabilities']=[]
    elif mutation=='missing-option':probabilities.pop(winner)
    elif mutation=='extra-option':probabilities['execute']=0
    elif mutation=='negative-probability':probabilities[winner]=-1
    elif mutation=='boolean-probability':probabilities[winner]=True
    elif mutation=='string-probability':probabilities[winner]='1'
    elif mutation=='nonfinite-probability':probabilities[winner]=float('inf')
    elif mutation=='wrong-margin':answer['confidence']=0
    elif mutation=='boolean-confidence':answer['confidence']=True
    calls=[]
    def transport(request,timeout):calls.append(1);return 200,json.dumps(body).encode(),{}
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert exc.value.reason=='invalid_schema' and exc.value.attempts==len(calls)==1


@pytest.mark.parametrize('field',['input_tokens','output_tokens','token_usage'])
@pytest.mark.parametrize('value',[-1,True,1.0,'1',None])
def test_invalid_usage_warns_without_rejecting_decision(provider_key,field,value):
    body=response_body()
    if field=='token_usage':body[field]=value
    else:body['usage'][field]=value
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert decision.model=='economical' and metadata['attempts']==1
    assert metadata['decision_valid'] is True and metadata['usage_valid'] is False
    assert metadata['usage_warning']==('invalid_token_usage' if field=='token_usage' else 'invalid_usage_counts')
    observed=metadata['token_usage'] if field=='token_usage' else metadata['usage'][field]
    assert observed==(dict(actual_type='string',actual='[REDACTED]') if type(value) is str else value)


def test_zero_usage_and_nontrivial_confidence_margin_accepted(provider_key):
    body=response_body(usage={'input_tokens':0,'output_tokens':0},token_usage=0)
    body['answers']['model'].update(choice='standard',confidence=.3,
        probabilities={'economical':.3,'standard':.6,'advanced':.1})
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert decision.model=='standard' and decision.confidence['model']==.3
    assert metadata['model']=='glide' and metadata['token_usage']==0


def cache_key(task_value=None):
    return fingerprint(normalized_task(task_value or task(),'1','1'))


def test_cache_roundtrip_expiry_and_changed_failure(tmp_path):
    cache=DecisionCache(tmp_path/'cache',ttl_seconds=10)
    decision=Decision.parse(decision_record())
    key=cache_key();cache.put(key,decision,{'source':'manual'},now=100)
    assert cache.get(key,now=109)==(decision,{'source':'manual'})
    assert cache.get(key,now=110) is None
    assert cache.get(key,now=99) is None
    changed=Task.parse(task_record(failure=dict(attempts=1,evidence=['Failure'],new_evidence=False,ambiguous=False)))
    assert cache.get(cache_key(changed),now=105) is None


def test_cache_tampered_record_invalidates_hmac(tmp_path):
    cache=DecisionCache(tmp_path/'cache')
    key=cache_key();cache.put(key,Decision.parse(decision_record()),{'source':'manual'},now=100)
    record=tmp_path/'cache'/(key+'.json')
    data=json.loads(record.read_text());data['record']['decision']['model']='advanced'
    record.write_text(json.dumps(data))
    assert cache.get(key,now=101) is None


def test_cache_private_key_change_invalidates_prior_records(tmp_path):
    cache=DecisionCache(tmp_path/'cache')
    key=cache_key();cache.put(key,Decision.parse(decision_record()),{'source':'manual'},now=100)
    (tmp_path/'cache'/'.hmac-key').write_bytes(b'x'*32)
    assert DecisionCache(tmp_path/'cache').get(key,now=101) is None


def test_cache_entry_cannot_be_replayed_under_different_key(tmp_path):
    cache=DecisionCache(tmp_path/'cache');key=cache_key()
    cache.put(key,Decision.parse(decision_record()),{'source':'manual'},now=100)
    other='1'*64
    (tmp_path/'cache'/(other+'.json')).write_bytes((tmp_path/'cache'/(key+'.json')).read_bytes())
    (tmp_path/'cache'/(other+'.json')).chmod(0o600)
    assert cache.get(other,now=101) is None


def test_cache_permissions_and_secret_provenance(tmp_path,provider_key):
    from crypto_predictor.routing_contracts import ContractError
    cache=DecisionCache(tmp_path/'cache');key=cache_key()
    with pytest.raises(ContractError):cache.put(key,Decision.parse(decision_record()),{'source':'test-credential-do-not-log'})
    cache.put(key,Decision.parse(decision_record()),{'source':'manual'})
    assert (tmp_path/'cache').stat().st_mode & 0o777==0o700
    for p in (tmp_path/'cache').iterdir():assert p.stat().st_mode & 0o777==0o600
    record=tmp_path/'cache'/(key+'.json');record.chmod(0o644)
    assert cache.get(key) is None


def test_cache_symlink_rejected(tmp_path):
    from crypto_predictor.routing_contracts import ContractError
    target=tmp_path/'target';target.mkdir(mode=0o700)
    alias=tmp_path/'alias';alias.symlink_to(target,target_is_directory=True)
    with pytest.raises(ContractError):DecisionCache(alias)


@pytest.mark.parametrize('field,value',[('cache_version','old'),('contract_version','old'),
    ('cache_version','1'),('contract_version','1'),
    ('provider_schema','old'),('provider_schema','fastino-systemone-2026-10-11'),
    ('provider_schema','fastino-systemone-2026-10-13-glide-response'),
    ('provider_schema','fastino-systemone-2026-10-13-glide-v2-diagnostics'),
    ('provider_schema','fastino-systemone-2026-10-13-decision-accounting-separated'),
    ('context_key','0'*64)])
def test_signed_but_stale_or_wrong_context_cache_is_rejected(tmp_path,field,value):
    import hashlib,hmac
    cache=DecisionCache(tmp_path/'cache');key=cache_key()
    cache.put(key,Decision.parse(decision_record()),{'source':'manual'},now=100)
    path=tmp_path/'cache'/(key+'.json');envelope=json.loads(path.read_text())
    envelope['record'][field]=value
    payload=json.dumps(envelope['record'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    envelope['signature']=hmac.new((tmp_path/'cache'/'.hmac-key').read_bytes(),payload,hashlib.sha256).hexdigest()
    path.write_text(json.dumps(envelope))
    assert cache.get(key,now=101) is None


def test_duplicate_json_provider_fields_rejected(provider_key):
    body=json.dumps(response_body()).encode()
    body=b'{"model":"glide",'+body[1:]
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,body,{})).recommend(task(),authorized=True)
    assert exc.value.attempts==1


def test_provider_redirect_does_not_forward_authorization():
    from crypto_predictor.routing_provider import _NoRedirect
    assert _NoRedirect().redirect_request(None,None,302,'redirect',{},'https://attacker.invalid') is None


@pytest.mark.parametrize('engine',['glide','glide_v2'])
def test_allowlisted_engine_reports_actual_response_model(provider_key,engine):
    """Synthetic valid accounting isolates exact engine admission/provenance."""
    from crypto_predictor.routing_provider import PROVIDER_SCHEMA,REQUEST_MODEL
    calls=[]
    def transport(request,timeout):
        calls.append(request)
        return 200,json.dumps(response_body(model=engine)).encode(),{}
    decision,metadata=FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert decision.model=='economical' and metadata['model']==engine
    assert metadata['schema_version']==PROVIDER_SCHEMA
    assert json.loads(calls[0].data)['model']==REQUEST_MODEL=='fastino/GLiDE'


def test_historical_four_option_real_capture_is_not_current_schema(provider_key):
    """Preserve the historical response; never invent a missing none probability."""
    raw=(Path(__file__).parent/'fixtures'/'glide_v2_live_redacted.json').read_bytes()
    body=json.loads(raw)
    assert body['model']=='glide_v2'
    assert body['usage']=={'input_tokens':1089,'output_tokens':0}
    assert body['token_usage']==1439
    request_id='43da0b1abc9b4addbf054faeefca90ca'
    calls=[]
    def transport(request,timeout):
        calls.append(request)
        return 200,raw,{'requestID':request_id}
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert body['answers']['escalation']['choice']=='stop'
    assert 'none' not in body['answers']['escalation']['probabilities']
    assert exc.value.attempts==len(calls)==1 and exc.value.request_id==request_id
    assert exc.value.diagnostic['path']=='$.answers.escalation.probabilities.none'


def test_corrected_accounting_cannot_make_historical_decision_current(provider_key):
    """Synthetic total correction cannot supply a missing decision probability."""
    synthetic=json.loads((Path(__file__).parent/'fixtures'/'glide_v2_live_redacted.json').read_bytes())
    synthetic['token_usage']=sum(synthetic['usage'].values())
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:
            (200,json.dumps(synthetic).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.diagnostic['path']=='$.answers.escalation.probabilities.none'


@pytest.mark.parametrize('path,value,actual_type',[
    (('model',),'unknown-secret-engine','string'),
    (('answers','model','choice'),{},'object'),
    (('answers','model','type'),'score','string'),
    (('answers','model','confidence'),True,'boolean'),
    (('answers','model','probabilities','economical'),-1,'integer'),
    (('answers','model','probabilities','economical'),'test-credential-do-not-log','string'),
    (('answers','model','probabilities'),[],'array'),
])
def test_field_diagnostics_use_fixed_paths_and_safe_values(provider_key,path,value,actual_type):
    from crypto_predictor.routing_provider import PROVIDER_SCHEMA
    body=response_body();parent=body
    for field in path[:-1]:parent=parent[field]
    parent[path[-1]]=value
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    diagnostic=exc.value.diagnostic
    assert diagnostic['path']=='$.'+'.'.join(path)
    assert diagnostic['actual_type']==actual_type
    assert diagnostic['expected'] and diagnostic['schema_version']==PROVIDER_SCHEMA
    assert exc.value.__context__ is None
    serialized=json.dumps(vars(exc.value))+str(exc.value)
    assert 'test-credential-do-not-log' not in serialized
    assert 'unknown-secret-engine' not in serialized
    if type(value) not in (int,float):assert diagnostic['actual']=='[REDACTED]'


def test_missing_field_diagnostic_and_untrusted_extra_keys_redacted(provider_key):
    body=response_body();body['answers']['model'].pop('choice')
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.diagnostic['path']=='$.answers.model.choice'
    assert exc.value.diagnostic['actual_type']=='missing'
    body=response_body();body['answers']['test-credential-do-not-log']='secret'
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.diagnostic['path']=='$.answers'
    assert 'test-credential-do-not-log' not in json.dumps(vars(exc.value))


@pytest.mark.parametrize('request_id',[
    'Bearer test-credential-do-not-log','test-credential-do-not-log',
    '43da0b1abc9b4addbf054faeefca90ca\n','a'*100,'arbitrary-provider-message',
])
def test_unsafe_request_id_never_retained(provider_key,request_id):
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,b'{}',{'X-Request-ID':request_id})).recommend(task(),authorized=True)
    assert exc.value.request_id is None
    assert request_id not in json.dumps(vars(exc.value))


@pytest.mark.parametrize('status',[200,401,429])
def test_request_id_secret_or_credential_substring_is_redacted(monkeypatch,status):
    request_id='43da0b1abc9b4addbf054faeefca90ca'
    monkeypatch.setenv('FASTINO_API_KEY','prefix'+request_id+'suffix')
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(max_attempts=1,transport=lambda req,t:
            (status,b'{}',{'X-Request-ID':request_id})).recommend(task(),authorized=True)
    assert exc.value.request_id is None
    monkeypatch.setenv('FASTINO_API_KEY',request_id)
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(max_attempts=1,transport=lambda req,t:
            (status,b'{}',{'X-Request-ID':request_id})).recommend(task(),authorized=True)
    assert exc.value.request_id is None


def test_decoder_diagnostic_does_not_retain_raw_error_or_secret(provider_key):
    raw=b'{"test-credential-do-not-log":invalid secret body}'
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,raw,{})).recommend(task(),authorized=True)
    assert exc.value.diagnostic['path']=='$' and exc.value.__context__ is None
    assert 'test-credential-do-not-log' not in json.dumps(vars(exc.value))
    assert 'secret body' not in str(exc.value)


def test_transport_exception_context_does_not_retain_secret(provider_key):
    def transport(request,timeout):raise RuntimeError('test-credential-do-not-log')
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=transport).recommend(task(),authorized=True)
    assert exc.value.reason=='transport_error' and exc.value.attempts==1
    assert exc.value.__context__ is None


@pytest.mark.parametrize('mutation,path',[
    ('normalization','$.answers.model.probabilities'),
    ('winner','$.answers.model.choice'),
    ('margin','$.answers.model.confidence'),
])
def test_semantic_probability_diagnostics_keep_original_constraints(provider_key,mutation,path):
    body=response_body()
    if mutation=='normalization':body['answers']['model']['probabilities']['advanced']=.5
    elif mutation=='winner':body['answers']['model']['choice']='advanced'
    else:body['answers']['model']['confidence']=0
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.diagnostic['path']==path and exc.value.attempts==1


def test_huge_probability_rejected_with_safe_diagnostic(provider_key):
    body=response_body();body['answers']['model']['probabilities']['economical']=10**400
    with pytest.raises(ProviderError) as exc:
        FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert exc.value.diagnostic['path']=='$.answers.model.probabilities.economical'
    assert exc.value.diagnostic['actual']=='[REDACTED]'


@pytest.mark.parametrize('mutation,warning',[
    ('missing-usage','missing_usage'),('missing-total','missing_token_usage'),
    ('missing-input','missing_usage_fields'),('missing-output','missing_usage_fields'),
    ('malformed-usage','malformed_usage'),('extra-usage','unknown_usage_fields'),
    ('inconsistent','inconsistent_token_usage'),
])
def test_accounting_presence_and_shape_warn_without_invented_values(provider_key,mutation,warning):
    body=response_body()
    if mutation=='missing-usage':body.pop('usage')
    elif mutation=='missing-total':body.pop('token_usage')
    elif mutation=='missing-input':body['usage'].pop('input_tokens')
    elif mutation=='missing-output':body['usage'].pop('output_tokens')
    elif mutation=='malformed-usage':body['usage']='test-credential-do-not-log'
    elif mutation=='extra-usage':body['usage']['test-credential-do-not-log']='secret'
    else:body['token_usage']=999
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert decision.model=='economical' and metadata['decision_valid'] is True
    assert metadata['usage_valid'] is False and metadata['usage_warning']==warning
    assert metadata['cost_verified'] is False and metadata['cost_usd'] is None
    assert 'test-credential-do-not-log' not in json.dumps(metadata)
    if mutation in ('missing-usage','malformed-usage'):
        assert metadata['usage']=={'input_tokens':None,'output_tokens':None}
        assert metadata['derived_token_usage'] is None
        assert metadata['usage_presence']['input_tokens'] is False
    elif mutation=='missing-total':
        assert metadata['token_usage'] is None and metadata['usage_presence']['token_usage'] is False
        assert metadata['derived_token_usage']==18
    elif mutation in ('missing-input','missing-output'):
        field=mutation[8:]+'_tokens'
        assert metadata['usage'][field] is None and metadata['usage_presence'][field] is False
        assert metadata['derived_token_usage'] is None
    else:
        assert metadata['derived_token_usage']==18


@pytest.mark.parametrize('value',['test-credential-do-not-log',{'secret':'test-credential-do-not-log'},['test-credential-do-not-log']])
def test_invalid_accounting_strings_and_containers_never_enter_cache(provider_key,tmp_path,value):
    body=response_body();body['usage']['input_tokens']=value;body['token_usage']=value
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,json.dumps(body).encode(),{})).recommend(task(),authorized=True)
    assert metadata['usage_valid'] is False and metadata['decision_valid'] is True
    assert metadata['usage']['input_tokens']['actual']=='[REDACTED]'
    assert metadata['token_usage']['actual']=='[REDACTED]'
    cache=DecisionCache(tmp_path/'cache');key=cache_key()
    cache.put(key,decision,metadata,now=100)
    assert cache.get(key,now=101)==(decision,metadata)
    stored=(tmp_path/'cache'/(key+'.json')).read_text()
    assert 'test-credential-do-not-log' not in stored


def test_synthetic_inconsistent_accounting_cache_preserves_reported_and_derived_values(provider_key,tmp_path):
    raw=json.dumps(response_body(model='glide_v2',usage={'input_tokens':1089,'output_tokens':0},token_usage=1439)).encode()
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,raw,{})).recommend(task(),authorized=True)
    cache=DecisionCache(tmp_path/'cache');key=cache_key()
    cache.put(key,decision,metadata,now=100)
    observed_decision,observed=cache.get(key,now=101)
    assert observed_decision==decision and observed==metadata
    assert observed['token_usage']==1439 and observed['derived_token_usage']==1089
    assert observed['usage_valid'] is False and observed['cost_verified'] is False


@pytest.mark.parametrize('field,value',[
    ('usage_valid',True),('usage_warning',None),('derived_token_usage',1439),
    ('decision_valid',False),('cost_verified',True),('cost_usd',.001),
    ('usage_valid',1),('usage_presence',{'usage':True,'input_tokens':True,'output_tokens':True,'token_usage':False}),
])
def test_accounting_cache_rejects_inconsistent_caller_flags(provider_key,tmp_path,field,value):
    from crypto_predictor.routing_contracts import ContractError
    raw=json.dumps(response_body(model='glide_v2',usage={'input_tokens':1089,'output_tokens':0},token_usage=1439)).encode()
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,raw,{})).recommend(task(),authorized=True)
    metadata[field]=value
    with pytest.raises(ContractError):DecisionCache(tmp_path/'cache').put(cache_key(),decision,metadata,now=100)


def test_signed_cache_recomputes_usage_flags_on_read(provider_key,tmp_path):
    import hashlib,hmac
    raw=json.dumps(response_body(model='glide_v2',usage={'input_tokens':1089,'output_tokens':0},token_usage=1439)).encode()
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,raw,{})).recommend(task(),authorized=True)
    cache=DecisionCache(tmp_path/'cache');key=cache_key();cache.put(key,decision,metadata,now=100)
    path=tmp_path/'cache'/(key+'.json');envelope=json.loads(path.read_text())
    envelope['record']['provenance']['usage_valid']=True
    payload=json.dumps(envelope['record'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    envelope['signature']=hmac.new((tmp_path/'cache'/'.hmac-key').read_bytes(),payload,hashlib.sha256).hexdigest()
    path.write_text(json.dumps(envelope))
    assert cache.get(key,now=101) is None


def test_float_overflow_accounting_is_redacted_warning(provider_key):
    raw=json.dumps(response_body()).replace('"input_tokens": 11','"input_tokens": 1e400').encode()
    decision,metadata=FastinoProvider(transport=lambda req,t:(200,raw,{})).recommend(task(),authorized=True)
    assert decision.model=='economical' and metadata['usage_valid'] is False
    assert metadata['usage']['input_tokens']=={'actual_type':'number','actual':'[REDACTED]'}
