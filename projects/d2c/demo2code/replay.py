"""Bounded batch replay through the existing Harness; no automatic retries."""
import ast
import copy
from pathlib import Path
from .dataset import read,write
from .integrity import seal_run


def replay(manifest_path,output):
    from nativerua.harness.run import run
    manifest_path=Path(manifest_path).resolve();manifest=read(manifest_path)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    model=output/'script-model.json'
    write(model,{'api_base':'http://127.0.0.1:9/v1','model':'scripted-no-model-calls','record_actor_requests':True})
    collected=[];results=[];ids=set()
    for item in manifest['episodes']:
        if not item['id'] or item['id'] in {'.','..'} or item['id'] in ids or Path(item['id']).name!=item['id']:
            raise ValueError('Unique simple episode ids required')
        ids.add(item['id'])
        config=(manifest_path.parent/item['config']).resolve()
        script=(manifest_path.parent/item['script']).resolve()
        ast.parse(script.read_text())
        result=run(config,output/item['id'],model,script)
        results.append({'id':item['id'],'result':result})
        write(output/'replay-report.json',results)
        # Never retry an ambiguous/partial execution. Preserve its evidence.
        if result.get('valid') and result.get('upstream_result_ref'):
            grade=read(result['private_outcome_ref'])
            if grade.get('success') is not True:continue
            run_dir=seal_run(output/item['id'],item['source'])
            entry=copy.deepcopy(item)
            entry['run_dir']=str(run_dir)
            if item.get('annotations'):entry['annotations']=str((manifest_path.parent/item['annotations']).resolve())
            collected.append(entry)
    exported={'episodes':collected,'split_percentages':manifest.get('split_percentages',[80,10,10])}
    write(output/'import-manifest.json',exported)
    return {'attempted':len(results),'valid_runs':len(collected),'manifest':str(output/'import-manifest.json')}
