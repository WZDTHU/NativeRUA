"""Frozen independent closed-loop evaluations with scene & state fingerprint dedup.

No demonstration script or training annotations are supplied to the actor.
Verifies non-overlap against training source groups, split groups, kitchen
`(task, layout_id, style_id)` tuples, and initial-state SHA256 fingerprints.
"""
import copy
from pathlib import Path
from nativerua.adapters.robocasa import protocol as P
from .dataset import read, write, source_group, extract_scene_fingerprint


def _eval_spec_scene(spec: dict) -> tuple[str | None, int | None, int | None]:
    task_field = spec.get('task')
    task_name = task_field.get('name') if isinstance(task_field, dict) else str(task_field or '')
    split = task_field.get('split', 'pretrain50') if isinstance(task_field, dict) else spec.get('split', 'pretrain50')
    init = spec.get('init') or {}
    if init.get('layout_id') is not None and init.get('style_id') is not None:
        return task_name, int(init['layout_id']), int(init['style_id'])
    if split == 'pretrain50' and isinstance(init.get('seed'), int) and task_name in P.HORIZON:
        layout, style = P.kitchen(int(init['seed']), unbuildable=P.skipped(task_name, int(init['seed'])))
        return task_name, int(layout), int(style)
    return task_name, None, None


def _collect_training_fingerprints(training_manifest: Path):
    training_manifest = Path(training_manifest).resolve()
    doc = read(training_manifest)
    groups = set()
    sources = set()
    state_hashes = set()
    scenes = set()
    for item in doc.get('episodes', []):
        if 'source' in item:
            s_grp = source_group(item['source'])
            sources.add(s_grp)
            groups.add(item.get('split_group', s_grp))
        elif item.get('split_group'):
            groups.add(item['split_group'])
        fp = item.get('scene_fingerprint') or {}
        if not fp and item.get('run_dir') and 'source' in item:
            run_path = (training_manifest.parent / item['run_dir']).resolve()
            if run_path.exists():
                fp = extract_scene_fingerprint(run_path, item['source'])
        if fp.get('initial_state_sha256'):
            state_hashes.add(fp['initial_state_sha256'])
        if fp.get('task') and fp.get('layout_id') is not None and fp.get('style_id') is not None:
            scenes.add((str(fp['task']), int(fp['layout_id']), int(fp['style_id'])))
    return groups, sources, state_hashes, scenes


def evaluate(manifest_path, output, model_config, training_manifest=None, execute=False,
             *, holdout_layouts=False):
    manifest_path = Path(manifest_path).resolve()
    manifest = read(manifest_path)
    model = read(model_config)
    if model.get('script'):
        raise ValueError('Closed-loop evaluation cannot use a replay script')

    has_training_ref = training_manifest is not None
    training_groups, training_sources, training_hashes, training_scenes = (
        _collect_training_fingerprints(Path(training_manifest)) if has_training_ref else (set(), set(), set(), set())
    )

    jobs = []
    seen = set()
    for item in manifest['episodes']:
        if not item['id'] or Path(item['id']).name != item['id'] or item['id'] in {'.', '..'}:
            raise ValueError('Simple episode ids required')
        group = item['split_group']
        if group in training_groups or group in training_sources:
            raise ValueError(f'Evaluation group {group!r} overlaps training data')
        if item.get('source') and source_group(item['source']) in training_sources:
            raise ValueError('Evaluation source episode overlaps training data')
        init_hash = item.get('initial_state_sha256')
        if init_hash and init_hash in training_hashes:
            raise ValueError(f'Evaluation initial_state_sha256 {init_hash} overlaps training data')

        spec = read(manifest_path.parent / item['config'])
        init_cfg = spec.get('init') or {}
        if init_cfg.get('initial_state_sha256') and init_cfg['initial_state_sha256'] in training_hashes:
            raise ValueError('Evaluation spec initial_state_sha256 overlaps training data')

        task_name, layout_id, style_id = _eval_spec_scene(spec)
        if layout_id is not None and style_id is not None:
            auto_scene_group = f"{task_name}/layout-{layout_id}-style-{style_id}"
            if auto_scene_group in training_groups:
                raise ValueError(f'Evaluation kitchen {auto_scene_group} overlaps training split_group')
            if (holdout_layouts or manifest.get('holdout_layouts')) and (task_name, layout_id, style_id) in training_scenes:
                raise ValueError(f'Evaluation kitchen {(task_name, layout_id, style_id)} overlaps training scene')

        key = (str(spec['task']), str(spec['init']))
        if key in seen:
            raise ValueError('Duplicate evaluation initialization')
        seen.add(key)
        if spec.get('script') or spec.get('harness', {}).get('script'):
            raise ValueError('Replay is not closed-loop evaluation')
        jobs.append((item, spec))

    if len({item['id'] for item, _ in jobs}) != len(jobs):
        raise ValueError('Duplicate episode id')
    if not jobs:
        raise ValueError('Empty evaluation manifest')

    result = {
        'mode': 'closed_loop' if execute else 'preflight',
        'episodes': [],
        'training_overlap': False if has_training_ref else 'unchecked',
        'checked_training_groups': len(training_groups),
        'checked_training_state_hashes': len(training_hashes),
        'checked_training_scenes': len(training_scenes),
        'model_config_ref': str(model_config),
        'success_rate': None,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if execute:
        from nativerua.harness.run import run
        for item, spec in jobs:
            spec = copy.deepcopy(spec)
            spec['episode_id'] = item['id']
            config = output / (item['id'] + '.json')
            write(config, spec)
            outcome = run(config, output / 'runs' / item['id'], Path(model_config))
            private = outcome.get('private_outcome_ref')
            grade = read(private) if private else {}
            result['episodes'].append({
                'id': item['id'],
                'valid': outcome.get('valid', False),
                'success': grade.get('success'),
                'result': outcome,
            })
        valid = [r for r in result['episodes'] if r['valid'] and r['success'] is not None]
        result['success_rate'] = sum(r['success'] for r in valid) / len(valid) if valid else None
        result['valid_count'] = len(valid)
        result['infrastructure_errors'] = len(jobs) - len(valid)
    else:
        result['planned_episodes'] = len(jobs)
    write(output / 'evaluation.json', result)
    return result
