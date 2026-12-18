"""Episode-first export from actual requests, preserving native python(code) tool protocol."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from .integrity import verify_completion

REVIEW_POLICY = 'actor-visible-evidence/v2'
TARGET_FORMAT = 'python_tool_call/v1'
PLAIN_CODE_FORMAT = 'plain_python/v1'

# Documented RoboCasa public SDK contract (prompts/robocasa/03_api.md + proxy.py).
ROBOCASA_PROPERTIES = frozenset({'task', 'things'})
ROBOCASA_METHOD_KWARGS = {
    'goto': frozenset({'by', 'pitch', 'yaw', 'roll', 'grip', 'speed', 'dry_run'}),
    'arc': frozenset({'axis', 'grip', 'speed', 'dry_run'}),
    'push_arc': frozenset({'axis', 'push', 'press', 'tilt', 'dry_run'}),
    'rim_pick': frozenset({'pitch', 'inset', 'under', 'lift', 'outer', 'dry_run'}),
    'gripper': frozenset(),
    'home': frozenset(),
    'hold': frozenset(),
    'wait': frozenset(),
    'drive': frozenset({'forward', 'left', 'turn', 'to', 'heading', 'about', 'dry_run'}),
    'find': frozenset({'text', 'at', 'points', 'labels', 'box'}),
    # Note: `cams` is intentionally flagged because 03_api.md documents `robot.measure(target)` without `cams`.
    'measure': frozenset(),
    'to_world': frozenset({'z', 'pair'}),
    'to_pixel': frozenset({'frame_id'}),
    'measure_plane': frozenset({'frame_id', 'snapshot_id', 'radius'}),
    'measure_pinch': frozenset({'frame_id', 'snapshot_id', 'support_pixels'}),
    'state': frozenset(),
    'image': frozenset(),
    'depth': frozenset(),
    'look': frozenset({'grid', 'marks', 'masks', 'crop', 'zoom', 'tile', 'note'}),
    'camera': frozenset(),
    # Enhanced prompt helpers when enabled:
    'goto_points': None,
    'rotate_around_pivot': None,
    'park': None,
}
OFFLINE_SCAFFOLDING_NAMES = frozenset({
    'move_segment', 'move_checked', 'ObservationRequired', 'demo_start', 'demo_anchor',
})


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(p.get('text', '') for p in content if p.get('type') == 'text')
    return ''


def source_group(source):
    required = ('dataset', 'version', 'task', 'episode')
    if any(not str(source.get(k, '')) for k in required):
        raise ValueError('Source dataset/version/task/episode are required')
    return '/'.join(str(source[k]) for k in required)


def split_for(group, ratios=(80, 10, 10)):
    if len(ratios) != 3 or sum(ratios) != 100 or min(ratios) < 0:
        raise ValueError('split ratios must be nonnegative percentages totaling 100')
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return 'train' if bucket < ratios[0] else ('validation' if bucket < sum(ratios[:2]) else 'test')


def python_code(response):
    """Return the executed Python from either a runtime tool call or plain text."""
    for call in response.get('tool_calls', []):
        fn = call.get('function', {})
        if fn.get('name') != 'python':
            continue
        args = fn.get('arguments', {})
        if isinstance(args, str):
            args = json.loads(args)
        code = args.get('code')
        if isinstance(code, str):
            return code
    content = response.get('content', '')
    if isinstance(content, str) and content.strip():
        text = content.strip()
        if text.startswith('```'):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith('```'):
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            text = '\n'.join(lines).strip()
        return text
    raise ValueError('Assistant response has no Python code')


def as_tool_call_response(code, call_id='call_python', reasoning_content=''):
    """Build an NativeRUA native single-tool `python(code)` assistant message."""
    msg = {
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': call_id,
            'type': 'function',
            'function': {'name': 'python', 'arguments': {'code': code}},
        }],
    }
    if reasoning_content:
        msg['reasoning_content'] = reasoning_content
    return msg


def check_sdk_calls(code, *, forbid_scaffolding=True):
    """Static AST audit against RoboCasa's public SDK signatures and offline scaffolding."""
    tree = ast.parse(code)
    issues = set()
    for node in ast.walk(tree):
        if forbid_scaffolding:
            if isinstance(node, ast.Name) and node.id in OFFLINE_SCAFFOLDING_NAMES:
                issues.add(f'offline_scaffolding:{node.id}')
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in OFFLINE_SCAFFOLDING_NAMES:
                issues.add(f'offline_scaffolding:{node.name}')
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'robot':
            attr = node.attr
            if attr not in ROBOCASA_PROPERTIES and attr not in ROBOCASA_METHOD_KWARGS:
                issues.add(f'unknown_robot_member:robot.{attr}')
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == 'robot':
                name = node.func.attr
                if name in ROBOCASA_PROPERTIES:
                    issues.add(f'property_called_as_function:robot.{name}')
                    continue
                if name not in ROBOCASA_METHOD_KWARGS:
                    issues.add(f'unknown_robot_member:robot.{name}')
                    continue
                allowed_kw = ROBOCASA_METHOD_KWARGS[name]
                if allowed_kw is not None:
                    for kw in node.keywords:
                        if kw.arg is not None and kw.arg not in allowed_kw:
                            issues.add(f'invalid_or_undocumented_kwarg:robot.{name}.{kw.arg}')
    return sorted(issues)


def normalize_messages(messages, run_dir, asset_dir, plain_code=False):
    """Copy an actor-visible request, preserving native `python(code)` tool exchange by default."""
    out = copy.deepcopy(messages)
    if plain_code:
        flattened = []
        for message in out:
            if message.get('role') == 'assistant' and message.get('tool_calls'):
                code = python_code(message)
                replacement = {'role': 'assistant', 'content': code}
                if message.get('reasoning_content') or message.get('reasoning'):
                    replacement['reasoning_content'] = message.get('reasoning_content') or message.get('reasoning')
                flattened.append(replacement)
                continue
            if message.get('role') == 'tool':
                flattened.append({'role': 'user', 'content': 'Execution feedback:\n' + content_text(message.get('content'))})
                continue
            flattened.append(message)
        out = flattened
    for message in out:
        if message.get('role') == 'assistant':
            if 'reasoning' in message:
                message['reasoning_content'] = message.pop('reasoning')
            for call in message.get('tool_calls', []):
                fn = call['function']
                if isinstance(fn['arguments'], str):
                    fn['arguments'] = json.loads(fn['arguments'])
        if isinstance(message.get('content'), list):
            for part in message['content']:
                if part.get('type') == 'image':
                    src = (run_dir / part['path']).resolve()
                    if not src.is_relative_to(run_dir.resolve()):
                        raise ValueError('Image outside run directory')
                    digest = sha(src)
                    if digest != part['sha256']:
                        raise ValueError('Image hash mismatch')
                    dst = asset_dir / (digest + '.jpg')
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        dst.write_bytes(src.read_bytes())
                    part['path'] = str(Path('images') / dst.name)
    return out


def check_annotation(annotation, request, code):
    """Causal references and a separate review are mandatory for reasoning loss."""
    reasons = []
    text = annotation.get('rationale', '').strip()
    if not text or len(text) > 900:
        reasons.append('missing_or_unbounded_rationale')
    if annotation.get('code_sha256') != hashlib.sha256(code.encode()).hexdigest():
        reasons.append('annotation_code_mismatch')
    evidence = annotation.get('evidence', [])
    if not evidence:
        reasons.append('no_evidence')
    for ref in evidence:
        if not ref.get('quote') and not ref.get('image_sha256'):
            reasons.append('evidence_has_no_content')
        index = ref.get('message_index')
        if type(index) is not int or not 0 <= index < len(request):
            reasons.append('future_or_missing_evidence')
            continue
        content = request[index].get('content')
        if ref.get('image_sha256'):
            if not isinstance(content, list) or not any(p.get('sha256') == ref['image_sha256'] for p in content):
                reasons.append('image_not_visible_in_request')
        if ref.get('quote'):
            if ref['quote'] not in content_text(content):
                reasons.append('quote_not_in_request')
    review = annotation.get('review', {})
    if review.get('policy') != REVIEW_POLICY:
        reasons.append('outdated_review_policy')
    if review.get('verdict') != 'accept' or not review.get('reviewer'):
        reasons.append('semantic_review_pending')
    if review.get('annotation_sha256') != hashlib.sha256(text.encode()).hexdigest():
        reasons.append('review_does_not_match_rationale')
    if review.get('input_sha256') != review_digest(annotation, request, code):
        reasons.append('review_input_changed')
    if review.get('evidence_supported') is not True or review.get('action_consistent') is not True:
        reasons.append('semantic_review_rejected')
    return sorted(set(reasons))


def review_digest(annotation, request, code):
    payload = {
        'rationale': annotation.get('rationale', ''),
        'evidence': annotation.get('evidence', []),
        'messages': request,
        'code': code,
        'policy': REVIEW_POLICY,
        'parameter_provenance': annotation.get('parameter_provenance'),
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def evaluate_turn_code_gate(code, execution=None, annotation=None, *, manual_context_only=False,
                            forbid_scaffolding=False):
    """Determine if a turn's code is clean for positive supervision or must be `context_only`."""
    reasons = []
    if manual_context_only:
        reasons.append('manual_context_only')
    execution = execution or {}
    error = execution.get('error') or ''
    output = execution.get('output') or ''
    if error and not error.startswith('EpisodeOver:'):
        reasons.append('execution_error:' + error.splitlines()[0][:120])
    if any(tok in output for tok in ('short of target', 'BLOCKED', 'NOT executed', 'Traceback (most recent call last)')):
        reasons.append('execution_warning_or_abort')
    reasons.extend(check_sdk_calls(code, forbid_scaffolding=forbid_scaffolding))
    review = (annotation or {}).get('review') or {}
    if review.get('action_consistent') is False:
        reasons.append('reviewer_action_inconsistent')
    return sorted(set(reasons))


def extract_scene_fingerprint(run_dir, source, result_doc=None):
    """Extract deterministic scene & initialization fingerprint for train/eval dedup."""
    run_dir = Path(run_dir)
    identity_path = run_dir / 'run-identity.json'
    identity = read(identity_path) if identity_path.exists() else {}
    result_doc = result_doc if result_doc is not None else (read(run_dir / 'result.json') if (run_dir / 'result.json').exists() else {})
    init_receipt = identity.get('initialization') or {}
    verdict = result_doc.get('verdict') or {}
    layout_id = result_doc.get('layout_id', verdict.get('layout_id'))
    style_id = result_doc.get('style_id', verdict.get('style_id'))
    kitchen = result_doc.get('kitchen', verdict.get('kitchen'))
    if isinstance(kitchen, list) and len(kitchen) == 2:
        if layout_id is None:
            layout_id = kitchen[0]
        if style_id is None:
            style_id = kitchen[1]
    return {
        'task': str(source.get('task') or result_doc.get('task') or ''),
        'dataset': str(source.get('dataset', '')),
        'version': str(source.get('version', '')),
        'episode': str(source.get('episode', '')),
        'layout_id': int(layout_id) if layout_id is not None else None,
        'style_id': int(style_id) if style_id is not None else None,
        'seed': result_doc.get('seed', (identity.get('init') or {}).get('seed')),
        'initial_state_sha256': init_receipt.get('initial_state_sha256') or init_receipt.get('restored_state_sha256'),
    }


def verified_grade(run, source):
    completion = verify_completion(run, source)
    grade = read(run / 'private-outcome.json')
    if not grade.get('success'):
        raise ValueError('Only native-successful complete runs are positive episodes')
    if source.get('dataset') == 'original-LIBERO':
        ident = grade.get('init_identity') or {}
        if not (source['task'] == ident.get('task_name') and source['suite'] == ident.get('suite')
                and grade.get('task') == f"{source['suite']}_t{ident.get('task_id')}"
                and source['initial_state_sha256'] == ident.get('actual_loaded_state_sha256')
                and source['model_sha256'] == ident.get('demonstration_model_sha256')):
            raise ValueError('Source/native LIBERO task or initialization mismatch')
    elif source['task'] != grade.get('task'):
        raise ValueError('Source/native task mismatch')
    return completion, grade


def import_episode(item, manifest_dir, output_dir, *, forbid_scaffolding=False):
    run = (manifest_dir / item['run_dir']).resolve()
    source = item['source']
    completion, grade = verified_grade(run, source)
    requests = rows(run / 'requests.jsonl')
    cells = rows(run / 'cells.jsonl')
    if source.get('dataset') == 'original-LIBERO':
        from .libero.feedback import attach_feedback
        attach_feedback(cells, run)
    transcript = read(run / 'transcript.json')
    responses = [m for m in transcript if m['role'] == 'assistant' and m.get('tool_calls')]
    if len(responses) != len(requests):
        raise ValueError('Request/response pairing is incomplete')
    cells_by_turn = {c['turn']: c for c in cells}
    result = read(run / 'result.json')
    if not result['settings'].get('script'):
        raise ValueError('Model-backed import requires final provider request/response pairing; use evaluation output, not scripted-export mode')
    annotations = read(manifest_dir / item['annotations']) if item.get('annotations') else []
    annotations = [a for a in annotations if a.get('episode_id', item['id']) == item['id']]
    by_turn = {a['turn']: a for a in annotations}
    if len(by_turn) != len(annotations):
        raise ValueError('Duplicate annotation turn in this episode')
    excluded = set(item.get('context_only_turns', []))
    turns = []
    group = source_group(item['source'])
    fingerprint = extract_scene_fingerprint(run, item['source'], result)
    default_split_group = group
    if fingerprint['layout_id'] is not None and fingerprint['style_id'] is not None:
        default_split_group = f"{fingerprint['task']}/layout-{fingerprint['layout_id']}-style-{fingerprint['style_id']}"
    for request, response in zip(requests, responses):
        n = request['turn']
        calls = response['tool_calls']
        if len(calls) == 1 and calls[0]['function']['name'] == 'finish':
            continue
        if len(calls) != 1 or calls[0]['function']['name'] != 'python':
            raise ValueError('Expected one Python call per demonstration stage')
        cell = cells_by_turn[n]
        check_action_boundary(
            cell,
            requests[n] if n < len(requests) else None,
            calls[0]['id'],
            cells_by_turn.get(n + 1),
            requests[n + 1] if n + 1 < len(requests) else None,
            responses[n]['tool_calls'][0]['id'] if n < len(responses) else None,
        )
        if request['scope'] != 'agent_loop_post_trim':
            raise ValueError('Request scope mismatch')
        args = response['tool_calls'][0]['function']['arguments']
        code = (json.loads(args) if isinstance(args, str) else args)['code']
        if code != cell['code']:
            raise ValueError('Executed code differs from label')
        ast.parse(code)
        prompt = normalize_messages(request['messages'], run, output_dir / 'images', plain_code=False)
        current_id = response['tool_calls'][0]['id']
        if any(m.get('tool_call_id') == current_id for m in prompt):
            raise ValueError('Current result leaked into input')
        target = normalize_messages([response], run, output_dir / 'images', plain_code=False)[0]
        target['content'] = ''
        annotation = by_turn.get(n, {})
        ann_issues = check_annotation(annotation, prompt, code)
        execution_summary = {k: cell.get(k) for k in ['output', 'error', 'stopped', 'calls', 'seconds']}
        code_issues = evaluate_turn_code_gate(
            code,
            execution=execution_summary,
            annotation=annotation,
            manual_context_only=(n in excluded),
            forbid_scaffolding=bool(item.get('forbid_scaffolding', forbid_scaffolding)),
        )
        scaffolding_notes = check_sdk_calls(code, forbid_scaffolding=True)
        supervise_code = len(code_issues) == 0
        supervise_reasoning = supervise_code and len(ann_issues) == 0
        target['reasoning_content'] = annotation.get('rationale', '')
        turns.append({
            'turn': n,
            'prompt': prompt,
            'response': target,
            'supervise_code': supervise_code,
            'supervise_reasoning': supervise_reasoning,
            'code_issues': code_issues,
            'scaffolding_warnings': [w for w in scaffolding_notes if w.startswith('offline_scaffolding:')],
            'annotation_issues': ann_issues,
            'annotation': annotation,
            'execution': execution_summary,
            'steps': [cell['step_before'], cell['step_after']],
        })
    if not any(t['supervise_code'] for t in turns):
        raise ValueError('No positive supervised code turns remain after code/execution audit')
    return {
        'schema': 'nativerua.demo2code/v5',
        'id': item['id'],
        'source_group': group,
        'split_group': item.get('split_group', default_split_group),
        'scene_fingerprint': fingerprint,
        'source': item['source'],
        'variant': item.get('variant', 'nominal'),
        'tools': requests[0]['tools'],
        'turns': turns,
        'training_format': TARGET_FORMAT,
        'reasoning_origin': 'teacher_annotation',
        'validation': {
            'native_success': True,
            'step': grade['step'],
            'completion': completion,
            'source_requests_sha256': sha(run / 'requests.jsonl'),
            'source_cells_sha256': sha(run / 'cells.jsonl'),
            'runtime_settings': {
                k: result['settings'].get(k)
                for k in ['images_max', 'images_low', 'history_reasoning', 'compact_progress_history']
            },
        },
        'provenance': item.get('provenance', {}),
    }


def images_after(request, call_id):
    after = False
    for message in request['messages']:
        if any(c.get('id') == call_id for c in message.get('tool_calls', [])):
            after = True
        if after and message.get('role') == 'user' and isinstance(message.get('content'), list):
            if any(p.get('type') == 'image' for p in message['content']):
                return True
    return False


def check_action_boundary(cell, next_request, call_id, next_cell=None, after_observation_request=None,
                          observation_call_id=None):
    """An alert must end physical actions in this cell and expose a new image."""
    read_only = {'state', 'look', 'image', 'camera', 'measure', 'to_world', 'to_pixel', 'find', 'things', 'task',
                 'measure_plane', 'measure_pinch'}
    warned = False
    previous_state = None
    for call in cell.get('calls', []):
        if warned and call['name'] not in read_only:
            raise ValueError('Physical action continued after ambiguous/failed feedback')
        feedback = call.get('feedback', {})
        if call['name'] not in read_only and not call.get('error') and not call.get('stop') and 'feedback' not in call:
            raise ValueError('Missing structured action feedback')
        required = feedback.get('observation_required')
        required = bool(feedback.get('notes')) if required is None else bool(required)
        warned = warned or required or feedback.get('ok') is False or feedback.get('blocked') is True or bool(call.get('error'))
        if call['name'] == 'state':
            if previous_state and previous_state.get('holding') is True:
                warned |= (feedback.get('holding') is not True
                           or abs(feedback.get('width_m', 0) - previous_state.get('width_m', 0)) >= .003)
            previous_state = feedback
    warned |= 'OBSERVATION_REQUIRED' in (cell.get('output') or '')
    if not warned:
        return
    if next_request is None:
        raise ValueError('Alert was not followed by an observation decision')
    if not images_after(next_request, call_id):
        if not cell.get('error') or not next_cell or not any(c['name'] == 'look' for c in next_cell['calls']):
            raise ValueError('Ambiguous feedback did not reach the next decision with fresh images')
        if any(c['name'] not in read_only for c in next_cell['calls']):
            raise ValueError('Recovery acted before obtaining a fresh observation')
        if next_cell.get('error') or after_observation_request is None:
            raise ValueError('Recovery observation did not complete')
        if observation_call_id is None or not images_after(after_observation_request, observation_call_id):
            raise ValueError('Recovery observation images did not reach the next decision')


def stage_views(episode, with_reasoning):
    tools = copy.deepcopy(episode.get('tools') or episode.get('runtime_tools') or [])
    fmt = episode.get('training_format', TARGET_FORMAT)
    for turn in episode['turns']:
        if not turn['supervise_code'] or (with_reasoning and not turn['supervise_reasoning']):
            continue
        code = python_code(turn['response'])
        if fmt == PLAIN_CODE_FORMAT:
            response = {'role': 'assistant', 'content': code}
            if with_reasoning:
                response['reasoning_content'] = turn['response'].get('reasoning_content', '')
            row_tools = []
        else:
            existing_calls = turn['response'].get('tool_calls') or []
            call_id = existing_calls[0].get('id', f"call_{turn['turn']}_0") if existing_calls else f"call_{turn['turn']}_0"
            response = as_tool_call_response(
                code,
                call_id=call_id,
                reasoning_content=turn['response'].get('reasoning_content', '') if with_reasoning else '',
            )
            row_tools = copy.deepcopy(tools)
        yield {
            'id': f"{episode['id']}/turn-{turn['turn']}",
            'episode_id': episode['id'],
            'source_group': episode['source_group'],
            'split_group': episode['split_group'],
            'scene_fingerprint': copy.deepcopy(episode.get('scene_fingerprint', {})),
            'prompt': copy.deepcopy(turn['prompt']),
            'completion': [response],
            'tools': row_tools,
            'with_reasoning': with_reasoning,
            'target_format': fmt,
            'reasoning_origin': episode.get('reasoning_origin', 'teacher_annotation'),
            'code_sha256': hashlib.sha256(code.encode()).hexdigest(),
        }


def build_turn_audit_rows(episodes, rejected_episodes=()):
    audit = []
    for episode in episodes:
        for turn in episode['turns']:
            response = turn['response']
            code = python_code(response)
            prompt_bytes = json.dumps(turn['prompt'], ensure_ascii=False, sort_keys=True).encode()
            response_bytes = json.dumps(response, ensure_ascii=False, sort_keys=True).encode()
            images = []
            for message in turn['prompt']:
                for part in message.get('content', []) if isinstance(message.get('content'), list) else []:
                    if part.get('type') == 'image':
                        images.append(part.get('sha256'))
            if not turn['supervise_code']:
                status = 'context_only'
            elif turn['supervise_reasoning']:
                status = 'accepted'
            else:
                status = 'code_only'
            audit.append({
                'episode_id': episode['id'],
                'turn': turn['turn'],
                'sample_key': f"{episode['id']}:{turn['turn']}",
                'status': status,
                'native_success': episode['validation']['native_success'],
                'supervise_code': turn['supervise_code'],
                'supervise_reasoning': turn['supervise_reasoning'],
                'code_issues': turn.get('code_issues', []),
                'scaffolding_warnings': turn.get('scaffolding_warnings', []),
                'annotation_issues': turn.get('annotation_issues', []),
                'reasoning_origin': episode.get('reasoning_origin', 'teacher_annotation'),
                'scene_fingerprint': episode.get('scene_fingerprint', {}),
                'code_sha256': hashlib.sha256(code.encode()).hexdigest(),
                'prompt_sha256': hashlib.sha256(prompt_bytes).hexdigest(),
                'response_sha256': hashlib.sha256(response_bytes).hexdigest(),
                'image_sha256': sorted(set(x for x in images if x)),
                'execution': turn.get('execution', {}),
                'steps': turn.get('steps'),
            })
    for rej in rejected_episodes:
        audit.append({
            'episode_id': rej['id'],
            'turn': None,
            'sample_key': f"{rej['id']}:rejected",
            'status': 'rejected_episode',
            'native_success': rej.get('native_success', False),
            'supervise_code': False,
            'supervise_reasoning': False,
            'code_issues': [rej['reason']],
            'scaffolding_warnings': [],
            'annotation_issues': [],
            'reasoning_origin': None,
            'scene_fingerprint': rej.get('scene_fingerprint', {}),
            'code_sha256': None,
            'prompt_sha256': None,
            'response_sha256': None,
            'image_sha256': [],
            'execution': {},
            'steps': None,
        })
    return audit


def build(manifest_path, output_dir):
    path = Path(manifest_path).resolve()
    manifest = read(path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    forbid_scaffolding = bool(manifest.get('forbid_scaffolding', False))
    episodes = []
    rejected = []
    assignments = {}
    source_assignments = {}
    ids = set()
    for item in manifest['episodes']:
        if item['id'] in ids:
            raise ValueError('Duplicate episode id')
        ids.add(item['id'])
        s_group = source_group(item['source'])
        preliminary_group = item.get('split_group', s_group)
        split = item.get('split', split_for(preliminary_group, tuple(manifest.get('split_percentages', [80, 10, 10]))))
        if split not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown split')
        if source_assignments.setdefault(s_group, split) != split:
            raise ValueError('Split leakage: same source demo spans splits')
        if 'split_group' in item and assignments.setdefault(item['split_group'], split) != split:
            raise ValueError('Split leakage: same group spans splits')
        try:
            episode = import_episode(item, path.parent, output, forbid_scaffolding=forbid_scaffolding)
            group = episode['split_group']
            if assignments.setdefault(group, split) != split:
                raise ValueError('Split leakage: same group spans splits')
            episode['split'] = split
            episodes.append(episode)
        except (ValueError, KeyError, FileNotFoundError) as error:
            if 'Split leakage' in str(error):
                raise
            rejected_item = {'id': item['id'], 'source': item.get('source', {}), 'reason': str(error)}
            if rejected_item['source'].get('dataset') == 'original-LIBERO':
                try:
                    _, grade = verified_grade((path.parent / item['run_dir']).resolve(), item['source'])
                    rejected_item['native_success'] = grade['success']
                except (ValueError, KeyError, OSError):
                    rejected_item['native_success'] = None
            rejected.append(rejected_item)
    for rej in manifest.get('rejected_sources', []):
        rejected.append({'id': rej.get('id', rej.get('task', 'unknown')),
                         'source': rej.get('source', {}), 'reason': rej.get('reason', 'source_or_conversion_failed')})

    (output / 'episodes.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in episodes))
    write(output / 'episodes.json', {'schema': 'nativerua.demo2code-dataset/v5', 'episodes': episodes, 'rejected': rejected})

    audit = build_turn_audit_rows(episodes, rejected)
    (output / 'turn-audit.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in audit))
    write(output / 'turn-audit.json', {
        'schema': 'nativerua.demo2code-turn-audit/v2',
        'target_format': TARGET_FORMAT,
        'rows': audit,
        'rejected_episodes': rejected,
    })

    counts = {}
    for mode, reasoning in [('code_only', False), ('with_reasoning', True)]:
        folder = output / mode
        folder.mkdir(exist_ok=True)
        for split in ['train', 'validation', 'test']:
            data = [v for e in episodes if e['split'] == split for v in stage_views(e, reasoning)]
            for v in data:
                for m in v['prompt']:
                    if isinstance(m.get('content'), list):
                        for p in m['content']:
                            if p.get('type') == 'image' and not p['path'].startswith('../'):
                                p['path'] = '../' + p['path']
            (folder / (split + '.jsonl')).write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in data))
            counts[mode + '/' + split] = len(data)

    downgraded = [
        {'episode_id': e['id'], 'turn': t['turn'], 'code_issues': t['code_issues']}
        for e in episodes for t in e['turns'] if not t['supervise_code']
    ]
    report = {
        'episodes': len(episodes),
        'independent_demonstrations': len({e['source_group'] for e in episodes}),
        'tasks': sorted({str(e['source'].get('task', '')) for e in episodes}),
        'task_count': len({str(e['source'].get('task', '')) for e in episodes}),
        'image_count': len(list((output / 'images').glob('*.jpg'))) if (output / 'images').exists() else 0,
        'image_loading': 'Content-addressed files; qwen-check separately verifies actual processor pixels.',
        'training_views': counts,
        'downgraded_context_only_turns': downgraded,
        'rejected': rejected,
        'splits': assignments,
        'context_policy': 'Exact post-trim recorded requests with native NativeRUA python(code) tool protocol; broken or inconsistent turns downgraded to context_only.',
        'target_format': TARGET_FORMAT,
        'audit_rows': len(audit),
        'model': 'Qwen/Qwen3.5-9B',
        'sft_performance_measured': False,
    }
    write(output / 'report.json', report)
    return report
