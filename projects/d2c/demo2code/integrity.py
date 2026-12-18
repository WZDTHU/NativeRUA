"""Finalize a completed run once, then verify identity, chronology and bytes.

This is corruption/mix-up detection, not a signature against a malicious writer.
The seal is created by the replay runner after native cleanup, never by export.
"""
import hashlib
import json
from pathlib import Path

FILES=('requests.jsonl','cells.jsonl','transcript.json','result.json',
       'private-outcome.json','run-identity.json','run-outcome.json')


def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def create(path,data):
    with Path(path).open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def check_sequence(run):
    run=Path(run);grade=read(run/'private-outcome.json');result=read(run/'result.json')
    requests=rows(run/'requests.jsonl');cells=rows(run/'cells.jsonl');transcript=read(run/'transcript.json')
    responses=[m for m in transcript if m.get('role')=='assistant' and m.get('tool_calls')]
    if grade.get('success') is not True or grade.get('finished') is not True:
        raise ValueError('Native run is not a finished success')
    if result.get('success') is not True or result.get('errors') or result.get('cleanup_errors'):
        raise ValueError('Harness result is not a clean success')
    if result.get('task')!=grade.get('task') or result.get('seed')!=grade.get('seed'):
        raise ValueError('Native/Harness identity mismatch')
    if not requests or len(requests)!=len(responses) or len(requests)!=result.get('turns'):
        raise ValueError('Incomplete request/response/turn counts')
    if not cells or len(cells)!=result.get('cells'):
        raise ValueError('Incomplete executed cell count')
    if [r['turn'] for r in requests]!=list(range(1,len(requests)+1)):
        raise ValueError('Request turns are not contiguous')
    if [c['cell'] for c in cells]!=list(range(1,len(cells)+1)):
        raise ValueError('Cell numbers are not contiguous')
    python_turns=[];past={};last_step=0
    for request,response in zip(requests,responses):
        calls=response['tool_calls']
        if len(calls)!=1 or calls[0]['function']['name'] not in {'python','finish'}:
            raise ValueError('Expected one Python/finish call per demonstration turn')
        for message in request['messages']:
            for historical in message.get('tool_calls',[]):
                if historical['id'] not in past or historical!=past[historical['id']]:
                    raise ValueError('Future, unknown or changed assistant call in request')
            if message.get('role')=='tool' and message.get('tool_call_id') not in past:
                raise ValueError('Future or unknown receipt in request')
        call=calls[0]
        if call['id'] in past:raise ValueError('Duplicate tool call identity')
        past[call['id']]=call
        if call['function']['name']=='python':python_turns.append(request['turn'])
        elif request['turn']!=len(requests):raise ValueError('Finish appears before final request')
    if [c['turn'] for c in cells]!=python_turns:raise ValueError('Executed cells do not match Python turns')
    for cell in cells:
        if type(cell['step_before']) is not int or type(cell['step_after']) is not int:
            raise ValueError('Missing execution step boundary')
        if cell['step_before']!=last_step or cell['step_after']<last_step:
            raise ValueError('Discontinuous execution steps')
        last_step=cell['step_after']
    if last_step!=grade.get('step') or last_step!=result.get('step'):
        raise ValueError('Final execution step disagrees with native verdict')
    if result.get('end')=='episode_over':
        if not (cells[-1].get('error') or '').startswith('EpisodeOver:'):
            raise ValueError('Missing terminal native receipt')
    elif result.get('end')=='finish':
        if responses[-1]['tool_calls'][0]['function']['name']!='finish':raise ValueError('Missing finish call')
    else:raise ValueError('Unexpected termination reason')
    return {'turns':len(requests),'cells':len(cells),'final_step':last_step}


def seal_run(output,source,initialization=None):
    output=Path(output).resolve();outcome=read(output/'result.json');meta=read(output/'run.json')
    if outcome.get('valid') is not True or outcome.get('cleanup_errors') or outcome.get('state')!='finished':
        raise ValueError('Cannot seal invalid/incomplete run')
    spec=meta['episode_spec'];episode_id=spec['episode_id']
    if outcome.get('episode_id')!=episode_id:raise ValueError('Episode identities differ')
    if spec['task']['name']!=source['task']:raise ValueError('Source task differs from executed task')
    run=Path(outcome['upstream_result_ref']).resolve().parent
    if not run.is_relative_to(output) or Path(outcome['private_outcome_ref']).resolve()!=run/'private-outcome.json':
        raise ValueError('Result/grade came from another run')
    counts=check_sequence(run)
    if outcome['actor']['model_turns']!=counts['turns'] or outcome['actor']['python_cells']!=counts['cells']:
        raise ValueError('Outer run counters disagree')
    if initialization is not None:
        if (initialization.get('initial_state_sha256')!=initialization.get('restored_state_sha256')
                or initialization.get('initial_max_abs_error')!=0):
            raise ValueError('Demonstration initialization was not restored exactly')
    identity={'episode_id':episode_id,'source':source,'task':spec['task'],'init':spec['init'],
              'initialization':initialization,'run_manifest_sha256':digest(output/'run.json')}
    create(run/'run-identity.json',identity);create(run/'run-outcome.json',outcome)
    seal={'schema':'nativerua.demo2code-completion/v1','episode_id':episode_id,'source':source,
          'counts':counts,'files':{name:digest(run/name) for name in FILES}}
    create(run/'completion.json',seal)
    return run


def verify_completion(run,source):
    run=Path(run);seal=read(run/'completion.json')
    if seal.get('schema')!='nativerua.demo2code-completion/v1' or set(seal.get('files',{}))!=set(FILES):
        raise ValueError('Missing/unknown completion seal')
    for name,expected in seal['files'].items():
        if digest(run/name)!=expected:raise ValueError('Run changed after finalization: '+name)
    identity=read(run/'run-identity.json');outcome=read(run/'run-outcome.json')
    if seal['source']!=source or identity['source']!=source:raise ValueError('Source identity changed')
    if not seal['episode_id']==identity['episode_id']==outcome['episode_id']:
        raise ValueError('Mixed episode identities')
    if outcome.get('valid') is not True or outcome.get('cleanup_errors'):raise ValueError('Run was invalid')
    counts=check_sequence(run)
    if counts!=seal['counts']:raise ValueError('Finalized run counts changed')
    return seal
