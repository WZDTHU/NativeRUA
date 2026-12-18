"""A bounded, evidence-linked projection of the existing episode archive.

Agent interpretations remain interpretations. Only the executor supplies arms
and execution receipts; neither a plan nor an ACK establishes task completion.
"""
import copy
import json
import math
import re


MOTIONS = frozenset({'goto', 'gripper', 'home', 'wait', 'move'})
KINDS = frozenset({'goal', 'identity', 'assignment', 'relation', 'effect', 'question'})
MAX_FACT_KEYS = 64


def clock(state):
    if not state or state.get('state_version') is None:
        return None
    return [state.get('episode_id'), state['state_version'], state.get('sim_time_s'),
            state.get('physics_frame', state.get('counters', {}).get('physics_substeps'))]


class DecisionState:
    def __init__(self, memory, public_state):
        self.memory, self.public_state = memory, public_state
        self.intent = None
        self.camera_cache = {}
        self.cell_requirements = []
        self.cell_decision = None
        self.recovery = None
        self._staged_latest = None
        self._execution_rows = None
        self._before_action_seq = 0
        previous = memory._rows(['decision_execution'])
        self.last_execution = previous[-1]['payload'] if previous else None
        self.execution_event = previous[-1]['event_id'] if previous else None

    def begin_cell(self, update):
        """The ordinary python tool carries state; no extra model/API round trip."""
        if not isinstance(update, dict) or not isinstance(update.get('phase'), str) or not update['phase'].strip():
            raise ValueError('python.decision needs a short phase and question; facts is a required list')
        if len(update['phase']) > 240 or not isinstance(update.get('question'), str) or len(update['question']) > 512:
            raise ValueError('phase <=240 characters; question <=512 characters (empty for an action)')
        recovery = update.get('recovery')
        if self.recovery is not None:
            if not isinstance(recovery, dict) or not all(isinstance(recovery.get(k), str) and
                    0 < len(recovery[k].strip()) <= 400 for k in ('blocked_by', 'test')):
                raise ValueError('Pending recovery: add decision.recovery={blocked_by,test,outcomes:[result -> next action, alternative -> next action]}')
            outcomes = recovery.get('outcomes')
            if not isinstance(outcomes, list) or not 2 <= len(outcomes) <= 3 or not all(
                    isinstance(x, str) and 0 < len(x.strip()) <= 400 for x in outcomes) or len(set(outcomes)) != len(outcomes):
                raise ValueError('Recovery outcomes must describe two or three distinct results and next actions')
        facts = update.get('facts')
        requires = update.get('requires', [])
        if not isinstance(facts, list) or len(facts) > 8 or not isinstance(requires, list) or len(requires) > 8:
            raise ValueError('At most eight fact updates and prerequisite keys per cell')
        if not all(isinstance(k, str) and len(k) <= 96 for k in requires):
            raise ValueError('requires contains existing fact keys')
        # Transactional validation: a malformed tool call must not leave half an update.
        before = self.memory.db.execute('SELECT max(seq) FROM events').fetchone()[0]
        prepared = []
        self._staged_latest = self._latest()
        try:
            for fact in facts:
                if not isinstance(fact, dict):
                    raise ValueError('Each fact is an object with key, value, kind, status and evidence_refs')
                proposed = dict(fact)
                if proposed.get('kind') == 'effect' and proposed.get('status') == 'planned':
                    proposed['kind'] = 'goal'  # an intended effect is not a verified outcome
                try:
                    payload, refs = self.remember(**proposed, _validate_only=True)
                except ValueError as error:
                    if str(error) not in {
                        'Supported interpretations need public observation evidence and a value',
                        'Spatial interpretation requires current matched observations for affected objects'}:
                        raise  # malformed/forged/cross-episode evidence remains an error
                    proposed['status'] = 'unresolved'
                    payload, refs = self.remember(**proposed, _validate_only=True)
                prepared.append((payload, refs))
                # record() allocates monotonic IDs; this synchronous host call is
                # the sole writer. Bind downstream updates to this batch's new version.
                seq = before + len(prepared)
                self._staged_latest[payload['key']] = {'event_id': f'e{seq:08d}', 'seq': seq,
                    'payload': payload, 'evidence_refs': refs}
        finally:
            self._staged_latest = None
        for payload, refs in prepared:
            self.memory.record('decision_fact', payload, refs)
        self.remember('_phase', update['phase'], kind='goal', status='planned')
        self.remember('_question', update['question'], kind='question', status='unresolved')
        self.cell_requirements = requires
        self.cell_decision = {'phase': update['phase'], 'question': update['question']}
        self.memory.record('decision_cell', {'phase': update['phase'], 'question': update['question'],
            'updated_keys': [p['key'] for p, _ in prepared], 'requires': requires, 'before_seq': before})
        if self.recovery is not None:
            self.memory.record('decision_recovery', {'ticket': self.recovery,
                'diagnostic': {k: recovery[k] for k in ('blocked_by','test','outcomes')}})
            self.recovery = None

    def request_recovery(self, reason, turn):
        if self.recovery is not None:
            return False
        self.recovery = {'reason': reason, 'turn': turn,
            'required': 'Next python.decision.recovery: blocked_by, test, outcomes (two distinct results -> next actions).'}
        self.memory.record('decision_recovery_requested', self.recovery)
        return True


    @staticmethod
    def spatial_value(value):
        # Geometry is determined by structure, not by the agent's spatial flag.
        # Category maps and lists of identities contain no geometry and survive motion.
        if isinstance(value, dict):
            geometry_keys = {'center','center_m','position','position_m','pose','xyz','xy','top','top_m',
                             'yaw','pitch','roll','grip_yaw','grasp_yaw_deg','alignment','held_by','offset'}
            return bool(geometry_keys.intersection(value)) or any(DecisionState.spatial_value(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return (2 <= len(value) <= 4 and all(type(v) in (int, float) for v in value)) or any(
                DecisionState.spatial_value(v) for v in value)
        if isinstance(value, str):
            return bool(re.search(r'[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d', value))
        return False

    def _affected_since(self, scopes, seq):
        rows = self.memory._rows(['decision_execution']) if self._execution_rows is None else self._execution_rows
        for row in rows:
            if row['seq'] > seq:
                affected = set(row['payload'].get('affected', ['*']))
                if '*' in affected or '*' in scopes or affected.intersection(scopes):
                    return True
        return False

    def ingest_perception(self, payload, ref):
        """Project only already archived, matched public perception; never infer identity."""
        for entity in payload.get('entities', []):
            estimate = entity['estimate']
            if estimate.get('kind') != 'object_geometry':
                continue
            key = 'object:' + entity['entity_id'].rsplit(':', 1)[-1]
            value = {k: estimate[k] for k in ('label', 'center_m', 'size_m', 'top_m',
                'grasp_yaw_deg', 'uncertainty') if k in estimate}
            value['cameras'] = estimate.get('source', {}).get('camera_ids', [])
            self.memory.record('decision_fact', {'key': key, 'kind': 'relation', 'value': value,
                'status': 'supported', 'source': 'public_perception_estimate', 'spatial': True,
                'scopes': [key], 'basis': clock(self.public_state()), 'evidence_seq': int(ref[1:]),
                'dependencies': {}}, [ref])

    def progress(self):
        """Novel public geometry/verified interpretations, not phase names or RPC counts."""
        current = self.current()
        geometry, effects = [], []
        for fact in current['facts'].values():
            if not fact['valid'] or fact['status'] != 'supported':
                continue
            value = fact['value']
            if fact['source'] == 'public_perception_estimate':
                # Ignore event IDs, new aliases, small measurement jitter and crop wording.
                geometry.append([tuple(round(float(v) / .02) for v in value['center_m']),
                    tuple(round(float(v) / .02) for v in value['size_m']), tuple(value.get('cameras', []))])
            elif fact['kind'] == 'effect':
                effects.append(value)  # refreshing the same claim's event ID is not new progress
            elif fact['kind'] in {'identity', 'relation', 'question'}:
                geometry.append(['interpreted_answer', fact['kind'], value, fact.get('scopes', [])])
        # A confirmed new grasp/release advances an action stage without proving
        # placement or task completion. Reuse executor evidence; do not require
        # another agent-authored effect fact just to avoid a false stall warning.
        for row in self.memory._rows(['decision_execution']):
            e = row['payload']; report = e.get('gripper_report') or {}
            subjects = sorted(set(e.get('objects_in_hand_before', [])) | set(e.get('objects_in_hand_after', [])))
            position = e.get('hand_position_m')
            released = ((report.get('opening') or 0) > .85 and e.get('objects_in_hand_before')
                        and not e.get('objects_in_hand_after'))
            if (e['method'] != 'gripper' and not released) or e.get('error') or e.get('dropped') or not subjects or position is None:
                continue
            transition = 'holding' if report.get('holding') is True else (
                'released' if released else None)
            if transition:
                effects.append(['executor_gripper_transition', subjects, e.get('arm'), transition,
                                [round(float(x)/.02) for x in position]])
        return {'geometry': sorted(set(json.dumps(x, sort_keys=True) for x in geometry)),
                'effects': sorted(set(json.dumps(x, sort_keys=True) for x in effects))}


    def _latest(self):
        if self._staged_latest is not None:
            return dict(self._staged_latest)
        latest = {}
        for row in self.memory._rows(['decision_fact']):
            latest[row['payload']['key']] = row
        return latest

    def _evidence(self, refs):
        if not isinstance(refs, (list, tuple)) or len(refs) > 8:
            raise ValueError('Use at most eight public evidence event IDs')
        rows = []
        for ref in refs:
            if not isinstance(ref, str) or not 0 < len(ref) <= 64:
                raise ValueError("Evidence references must be short event ID strings")
            row = self.memory.db.execute(
                'SELECT record_json FROM events WHERE episode_id=? AND event_id=?',
                (self.memory.episode_id, ref)).fetchone()
            if row is None:
                raise ValueError('Unknown evidence in this episode: ' + str(ref))
            row = json.loads(row[0])
            if row['kind'] not in {'observation', 'perception', 'action', 'state', 'cell'}:
                raise ValueError('Plans and notes cannot serve as observation evidence')
            rows.append(row)
        return rows

    def remember(self, key, value, *, kind, status='hypothesis', evidence_refs=(),
                 depends_on=(), spatial=False, objects=(), _validate_only=False):
        if isinstance(key, str) and key.startswith('object:'):
            raise ValueError('object:N is reserved for matched public perception; use another key for interpretations')
        if not isinstance(key, str) or not 0 < len(key) <= 96 or kind not in KINDS:
            raise ValueError('Use a short key and a declared decision kind')
        if status not in {'planned', 'hypothesis', 'supported', 'unresolved'} or type(spatial) is not bool:
            raise ValueError('Invalid decision status or spatial flag')
        if len(json.dumps(value, ensure_ascii=False, allow_nan=False)) > 1024:
            raise ValueError('Decision value exceeds 1024 characters; keep evidence in the archive')
        latest = self._latest()
        if key not in latest and sum(r['payload']['source'] == 'agent_interpretation' for r in latest.values()) >= MAX_FACT_KEYS:
            raise ValueError('Decision state has 64 keys; update existing keys')
        if not isinstance(depends_on, (list, tuple)) or len(depends_on) > MAX_FACT_KEYS:
            raise ValueError('Dependencies cannot exceed the 64-key state capacity')
        if any(k == key or k not in latest for k in depends_on):
            raise ValueError('Dependencies must be existing, different decision keys')
        if kind == 'identity' and status == 'supported' and not evidence_refs and objects:
            grounded = [latest.get(obj) for obj in objects]
            # Object identity may cite an earlier matched measurement after an
            # approach. Pose validity is checked separately below for spatial values.
            # Requiring a fresh pose here made the automatic evidence path stricter
            # than explicitly citing the very same observation.
            if all(row and row['payload']['source'] == 'public_perception_estimate' for row in grounded):
                evidence_refs = list(dict.fromkeys(ref for row in grounded for ref in row['evidence_refs']))
        evidence = self._evidence(evidence_refs)
        observed = [r for r in evidence if r['kind'] in {'observation', 'perception'}]
        def missing(v):
            return v is None or isinstance(v, dict) and any(missing(x) for x in v.values()) or isinstance(v, (list, tuple)) and any(missing(x) for x in v)
        if status == 'supported' and (not observed or missing(value)):
            raise ValueError('Supported interpretations need public observation evidence and a value')
        if kind == 'effect' and status == 'planned':
            raise ValueError('An intended effect is a goal, not an observed effect')
        spatial = (spatial or self.spatial_value(value) or kind in {'relation', 'effect'}
                   or latest.get(key, {}).get('payload', {}).get('spatial', False))
        if not isinstance(objects, (list, tuple)) or len(objects) > MAX_FACT_KEYS or not all(isinstance(obj, str) for obj in objects):
            raise ValueError('objects must name grounded object/fact keys or an actual arm')
        scopes = set()
        for obj in objects:
            if obj.startswith('arm:') and obj[4:] in (self.public_state() or {}).get('arms', {}):
                scopes.add(obj)
            elif obj in latest and latest[obj]['payload'].get('scopes') and (latest[obj]['payload'].get('spatial') or (
                    latest[obj]['payload']['kind'] == 'identity' and latest[obj]['payload']['status'] == 'supported')):
                scopes.update(latest[obj]['payload']['scopes'])
            else:
                raise ValueError('Object scope has no public geometry/arm binding: ' + obj)
        for dep in depends_on:
            scopes.update(latest[dep]['payload'].get('scopes', []))
        for row in observed:
            for entity in row['payload'].get('entities', []):
                if entity['estimate'].get('kind') == 'object_geometry':
                    scopes.add('object:' + entity['entity_id'].rsplit(':', 1)[-1])
        for obj in objects:
            scopes.update(latest.get(obj, {}).get('payload', {}).get('scopes', []))
        if spatial and not scopes:
            scopes.add('*')  # unbound visual relations remain conservative
        basis = clock(self.public_state())
        observation_seqs = []
        for row in observed:
            self.memory.read_observation(row['payload']['snapshot_id'])  # verify archived pixels still match
            snap = self.memory._find('observation', 'snapshot_id', row['payload']['snapshot_id'])
            observation_seqs.append(snap['seq'])
        evidence_seq = min(observation_seqs) if observation_seqs else 0
        if spatial and status == 'supported' and (basis is None or self._affected_since(scopes, evidence_seq)):
            raise ValueError('Spatial interpretation requires current matched observations for affected objects')
        payload = {'key': key, 'kind': kind, 'value': value, 'status': status,
            'source': 'agent_interpretation', 'spatial': bool(spatial), 'basis': basis,
            'scopes': sorted(scopes), 'evidence_seq': evidence_seq,
            'dependencies': {k: latest[k]['event_id'] for k in depends_on}}
        if _validate_only:
            from nativerua.core.memory.store import _public
            _public(payload)
            return payload, evidence_refs
        return self.memory.record('decision_fact', payload, evidence_refs)

    def current(self):
        latest = self._latest()
        self._execution_rows = self.memory._rows(['decision_execution'])
        state = copy.deepcopy(self.public_state() or {})
        basis = clock(state)
        validity = {}

        def valid(key, visiting=()):
            if key in validity:
                return validity[key]
            if key in visiting:
                return False
            row = latest[key]; p = row['payload']
            okay = not p['spatial'] or (basis is not None and not self._affected_since(
                set(p.get('scopes', ['*'])), p.get('evidence_seq', row['seq'])))
            for dep, event in p['dependencies'].items():
                okay = okay and dep in latest and latest[dep]['event_id'] == event and valid(dep, (*visiting, key))
            validity[key] = bool(okay)
            return bool(okay)

        facts = {k: {**r['payload'], 'event_id': r['event_id'], 'evidence_refs': r['evidence_refs'],
                     'valid': valid(k)} for k, r in latest.items()}
        interactions = {}
        for row in self._execution_rows:
            execution = row['payload']
            # Wait/global home has no attributed hand pose. It cannot replace
            # the last meaningful object interaction with null fields.
            if execution.get('hand_position_m') is None:
                continue
            subjects = set(execution.get('objects_in_hand_before', [])) | set(execution.get('objects_in_hand_after', []))
            for obj in subjects:
                interactions[obj] = {'event_id': row['event_id'], 'method': execution['method'],
                    'arm': execution.get('arm'), 'hand_position_m': execution.get('hand_position_m'),
                    'gripper_report': execution.get('gripper_report'), 'dropped': execution.get('dropped', False),
                    'error': execution.get('error'), 'effect': 'unverified',
                    'association': 'candidate from public geometry and gripper receipt; not verified object pose'}
        interactions = dict(list(sorted(interactions.items(), key=lambda item: item[1]['event_id']))[-8:])
        self._execution_rows = None
        evidence = self.memory._rows(['observation', 'perception'])[-6:]
        return {'object_interactions': interactions, 'evidence_index': [{'event_id': r['event_id'], 'kind': r['kind'],
                    'snapshot_id': r['payload'].get('snapshot_id')} for r in evidence],
                'episode_id': self.memory.episode_id, 'state_basis': basis,
                'actual_arms': state.get('arms', {}), 'arm_source': 'executor.public_state', 'facts': facts,
                'last_execution': copy.deepcopy(self.last_execution), 'last_execution_event': self.execution_event,
                'pending_intent': copy.deepcopy(self.intent), 'pending_recovery': copy.deepcopy(self.recovery),
                'interpretation': 'Agent-supported estimates are not host-verified effects or task grades.'}

    def context(self):
        state = self.current()
        # The archive keeps full clocks/versions/receipts. The decision view
        # spends its budget on values and provenance, not repeated bookkeeping.
        fields = ('kind', 'value', 'status', 'source', 'spatial', 'scopes',
                  'evidence_refs', 'valid')
        state['facts'] = {k: {**{name:f[name] for name in fields},
            **({'depends_on':list(f['dependencies'])} if f['dependencies'] else {})}
            for k,f in state['facts'].items()}
        def display_pose(value):
            if isinstance(value, float):
                return round(value, 6)  # display only: <=0.5 micrometre in metres
            if isinstance(value, dict):
                return {k:display_pose(v) for k,v in value.items()}
            if isinstance(value, (list, tuple)):
                return [display_pose(v) for v in value]
            return value
        for fact in state['facts'].values():
            if fact['source'] == 'public_perception_estimate':
                fact['value'] = {k:display_pose(v) if k in {'center_m','size_m','top_m','grasp_yaw_deg'} else v
                                 for k,v in fact['value'].items()}
        state['actual_arms'] = {k: {n:display_pose(v) for n,v in arm.items()
            if n in {'pose','position','applied_opening_fraction'}}
            for k,arm in state['actual_arms'].items()}
        state['evidence_index'] = [{k:v for k,v in e.items() if k != 'snapshot_id'}
                                   for e in state['evidence_index']]
        state['object_interactions'] = {k:{n:display_pose(v) if n == 'hand_position_m' else v for n,v in e.items() if n != 'association'}
                                       for k,e in state['object_interactions'].items()}
        state['interaction_source'] = 'Public geometry/gripper candidates; hand positions do not prove object poses or placement.'
        if state['last_execution']:
            state['last_execution'] = {k:v for k,v in state['last_execution'].items()
                                      if k not in {'before','after'}}
        # Invalid poses yield space before valid geometry; constraints stay first.
        ordered = sorted(state['facts'], key=lambda k: (
            0 if state['facts'][k]['kind'] in {'goal','assignment','question'} else
            1 if state['facts'][k]['valid'] else 2, k))
        state['facts'] = {k: state['facts'][k] for k in ordered}
        omitted = []
        state['omitted_keys'] = omitted
        while len(json.dumps(state, ensure_ascii=False)) > 12000 and state['facts']:
            omitted.append(state['facts'].popitem()[0])
        return state

    def question(self, text):
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 512:
            raise ValueError('State one concrete question, at most 512 characters')
        self.remember('_question', text.strip(), kind='question', status='unresolved')
        return {'question': text.strip(), 'status': 'unresolved'}

    def intend(self, method, *, arm=None, requires=(), matches=(), relative=False):
        if method not in MOTIONS or type(relative) is not bool:
            raise ValueError('Intent must describe an existing motion method')
        if arm is not None and (not isinstance(arm, str) or len(arm) > 64):
            raise ValueError('Invalid arm')
        if not isinstance(requires, (list, tuple)) or len(requires) > 16 or not all(isinstance(k, str) for k in requires):
            raise ValueError('requires must contain at most 16 fact keys')
        if not isinstance(matches, (list, tuple)) or len(matches) > 8 or any(
                not isinstance(p, (list, tuple)) or len(p) != 2 or not all(isinstance(k, str) for k in p) for p in matches):
            raise ValueError('matches must contain pairs of fact keys')
        if relative and method != 'goto':
            raise ValueError('Relative precision applies to goto')
        self.intent = {'method': method, 'arm': arm, 'requires': list(requires),
                       'matches': [list(p) for p in matches], 'relative': relative}
        self.memory.record('decision_intent', self.intent)
        return copy.deepcopy(self.intent)

    def check(self, method, args, kwargs):
        if method not in MOTIONS:
            return
        # Perception tracks are uncertain hypotheses, not verified physical
        # objects. Requiring a semantic identity for every geometric candidate
        # turned segmentation fragments into mandatory action prerequisites.
        # Keep their provenance and conservative invalidation in executed();
        # only explicit factual prerequisites/comparisons authorize or block here.
        if self.cell_requirements:
            facts = self.current()['facts']
            missing = [key for key in self.cell_requirements if key not in facts or not facts[key]['valid']
                       or facts[key]['status'] != 'supported' or facts[key]['value'] in (None, False)]
            if missing:
                from nativerua.core.runtime.kernel import CallFailed
                raise CallFailed('NotExecuted', 'Cell prerequisites unconfirmed: ' + ', '.join(missing))
            if not kwargs.get('dry_run', False):
                self.cell_requirements = []  # readiness for this cell, not a durable motion license
        if self.intent is None:
            return
        intent = self.intent
        if not kwargs.get('dry_run', False):
            self.intent = None  # even a rejected or mismatched next motion consumes the plan
        issues = []
        arm = args[0] if args else kwargs.get('arm')
        if method != intent['method'] or intent['arm'] is not None and arm != intent['arm']:
            issues.append('next action differs from the declared method/arm')
        current = self.current(); facts = current['facts']

        def usable(key, assignment=False):
            f = facts.get(key)
            return f and f['valid'] and (f['status'] == 'supported' or
                assignment and f['kind'] == 'assignment' and f['status'] == 'planned') and f['value'] is not None

        for key in intent['requires']:
            if not usable(key) or facts[key]['value'] is False:
                issues.append('unconfirmed prerequisite: ' + key)
        for a, b in intent['matches']:
            if not usable(a, True) or not usable(b, True):
                issues.append('unconfirmed comparison: ' + a + ' / ' + b)
            elif facts[a]['value'] != facts[b]['value']:
                issues.append('assignment conflict: ' + a + ' / ' + b)
        if intent['relative']:
            xyz = args[1] if len(args) > 1 else kwargs.get('xyz')
            if xyz is not None or kwargs.get('by') is None or arm not in current['actual_arms']:
                issues.append('precision motion needs current arm state and goto(xyz=None, by=...)')
        if issues:
            from nativerua.core.runtime.kernel import CallFailed
            self.memory.record('decision_check', {'method': method, 'issues': issues, 'executed': False})
            raise CallFailed('NotExecuted', '尚未确认 / Not executed: ' + '; '.join(issues))

    def _grasp_candidates(self, receiving):
        """Public geometry candidates; never a verified object/contact assertion."""
        candidates = set()
        executions = self.memory._rows(['decision_execution'])
        for key, row in self._latest().items():
            p = row['payload']; v = p['value']
            if p['source'] != 'public_perception_estimate' or receiving is None:
                continue
            center, size = v.get('center_m'), v.get('size_m')
            if center is None or size is None:
                continue
            since = p.get('evidence_seq', row['seq'])
            if any(e['seq'] > since and key in set(e['payload'].get('objects_in_hand_before', []))
                   | set(e['payload'].get('objects_in_hand_after', [])) for e in executions):
                continue
            margin = .035 + ((v.get('uncertainty') or {}).get('position_error_m') or .02)
            dx, dy, dz = [receiving[i]-center[i] for i in range(3)]
            yaw = v.get('grasp_yaw_deg')
            # Thing.size is (long side, short side, height), not world
            # XYZ extents. grip_yaw points across the short side.
            if yaw is None:
                in_xy = math.hypot(dx, dy) <= math.hypot(*size[:2])/2 + margin
            else:
                theta = math.radians(yaw-90); c, s = math.cos(theta), math.sin(theta)
                in_xy = abs(c*dx+s*dy) <= size[0]/2+margin and abs(-s*dx+c*dy) <= size[1]/2+margin
            if in_xy and abs(dz) <= size[2]/2 + margin:
                candidates.add(key)
        return candidates

    @staticmethod
    def _position(arm):
        return arm.get('pose', {}).get('position_m', arm.get('position'))

    def executed(self, method, before, error=None, *, args=(), kwargs=None, before_state=None, result=None):
        if method not in MOTIONS:
            return
        kwargs = kwargs or {}
        after_state = self.public_state() or {}
        after = clock(after_state)
        arm = args[0] if args and isinstance(args[0], str) else kwargs.get('arm')
        if arm not in after_state.get('arms', {}):
            arm = None  # home('both')/wait is not a third physical hand
        # Use all acknowledged intermediate arm poses, not just the command endpoint.
        names = [arm] if arm in after_state.get('arms', {}) else list(after_state.get('arms', {}))
        affected = {'arm:' + name for name in names}
        states = [before_state or {}, after_state]
        if before_state is not None:
            for encoded, in self.memory.db.execute(
                    "SELECT record_json FROM events WHERE episode_id=? AND kind='action' AND seq>?",
                    (self.memory.episode_id, self._before_action_seq)):
                row = json.loads(encoded)
                receipt = row['payload'].get('receipt', {})
                state = receipt.get('after', {})
                if state.get('state_version', -1) > before_state.get('state_version', -1):
                    states.append(state)
        paths = {name: [self._position(s.get('arms', {}).get(name, {})) for s in states] for name in names}
        paths = {name: [p for p in points if p is not None] for name, points in paths.items()}
        if before_state is None or not names or any(not points for points in paths.values()):
            affected.add('*')
        facts = self._latest()
        held_by_arm = copy.deepcopy((self.last_execution or {}).get('held_by_arm', {}))
        held = set().union(*(set(held_by_arm.get(name, [])) for name in names))
        held_before = sorted(held)
        affected.update(held)
        held_radius = max((math.sqrt(sum(float(x)**2 for x in facts[k]['payload']['value'].get('size_m', [])))/2
                           for k in held if k in facts), default=0)
        for key, row in facts.items():
            if row['payload']['source'] != 'public_perception_estimate':
                continue
            v = row['payload']['value']; center = v.get('center_m'); size = v.get('size_m')
            if center is None or size is None:
                continue
            # Public geometry is uncertain: conservatively bound the gripper and
            # object extents around every acknowledged path point. This is not collision truth.
            uncertainty = (v.get('uncertainty') or {}).get('position_error_m') or .02
            radius = .035 + held_radius + math.sqrt(sum(float(x)**2 for x in size))/2 + uncertainty
            if any(sum((float(p[i])-center[i])**2 for i in range(3)) <= radius**2
                   for points in paths.values() for p in points):
                affected.add(key)
        def field(k, default=None):
            return result.get(k, default) if isinstance(result, dict) else getattr(result, k, default)
        observed_opening = after_state.get('arms', {}).get(arm, {}).get('applied_opening_fraction')
        dropped = bool(field('dropped', False) or getattr(error, 'kind', None) == 'Dropped'
                       or type(error).__name__ == 'Dropped')
        if method == 'gripper':
            if field('holding') is True:
                # A conservative motion influence bound is not a grasp binding.
                # In particular, a transported object's old table pose must not
                # identify a later grasp at that location. A normal approach can
                # invalidate pose precision without erasing the candidate's identity.
                receiving = self._position(after_state.get('arms', {}).get(arm, {}))
                candidates = self._grasp_candidates(receiving)
                held.update(candidates)
                affected.update(candidates)
                # The measured table pose is stale after a lift. For a close
                # beside the other holding hand, retain its object as a candidate
                # on both hands until release; never claim a verified transfer.
                for donor, candidates in held_by_arm.items():
                    giving = self._position(after_state.get('arms', {}).get(donor, {}))
                    if donor == arm or receiving is None or giving is None:
                        continue
                    for candidate in candidates:
                        size = facts.get(candidate, {}).get('payload', {}).get('value', {}).get('size_m', [])
                        reach = .06 + math.sqrt(sum(float(x)**2 for x in size))/2
                        if sum((receiving[i]-giving[i])**2 for i in range(3)) <= reach**2:
                            held.add(candidate)
                            affected.add(candidate)
            elif field('holding') is False or field('opening', 0) > .85:
                held.clear()
        # Errors can contain the only drop receipt; embedded goto(grip='open')
        # and home also release objects without a separate gripper RPC.
        requested_open = method == 'home' or kwargs.get('grip') == 'open'
        before_opening = (before_state or {}).get('arms', {}).get(arm, {}).get('applied_opening_fraction')
        opened = (observed_opening is not None and observed_opening > .85
                  and (requested_open or before_opening is not None and observed_opening > before_opening+.001)
                  and field('holding') is not True)
        if dropped or opened:
            held.clear()
        if arm:
            held_by_arm[arm] = sorted(held)
        else:
            for name in names:
                opening = after_state.get('arms', {}).get(name, {}).get('applied_opening_fraction')
                prior = (before_state or {}).get('arms', {}).get(name, {}).get('applied_opening_fraction')
                if opening is not None and opening > .85 and (method == 'home' or prior is not None and opening > prior+.001):
                    held_by_arm[name] = []
            held = set().union(*(set(held_by_arm.get(name, [])) for name in names))
        self.last_execution = {'method': method, 'arm': arm, 'before': before, 'after': after,
            'error': str(error)[:600] if error else None, 'effect': 'unverified',
            'state_changed': before != after, 'affected': sorted(affected), 'held_by_arm': held_by_arm,
            'objects_in_hand_before': held_before, 'objects_in_hand_after': sorted(held),
            'hand_position_m': self._position(after_state.get('arms', {}).get(arm, {})),
            'gripper_report': {'holding': field('holding'), 'opening': field('opening', observed_opening), 'width_m': field('width_m')},
            'public_notes': list(field('notes', []) or [])[:8], 'dropped': dropped}
        self.execution_event = self.memory.record('decision_execution', self.last_execution)
        self.camera_cache.clear()
