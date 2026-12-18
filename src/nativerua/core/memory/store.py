"""Episode memory backed by immutable evidence and a rebuildable SQLite index.

The separation of evidence, beliefs and hypotheses follows the inspected
EmbodiedEvo session archive and PhysicalRSI ResearchMemory designs. This is an
independent implementation; no benchmark state or evaluator is imported here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time


PRIVATE_KEYS = {
    "success", "score", "reward", "grader", "ground_truth", "native_info",
    "native_success", "target_predicates", "hidden_predicates", "object_poses",
    "episode_outcome", "final_outcome", "evaluation_result",
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _public(value):
    if isinstance(value, dict):
        forbidden = {str(key).lower() for key in value} & PRIVATE_KEYS
        if forbidden:
            raise ValueError("Private evaluator/truth fields cannot enter memory: " + ", ".join(sorted(forbidden)))
        for child in value.values():
            _public(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _public(child)


class MemoryService:
    """One append-only archive; queries are always scoped to the current episode."""

    def __init__(self, root, episode_id):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "events.jsonl"
        self.db = sqlite3.connect(self.root / "index.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL,
            episode_id TEXT NOT NULL, kind TEXT NOT NULL, semantic_key TEXT,
            record_json TEXT NOT NULL, record_sha256 TEXT NOT NULL,
            UNIQUE(episode_id, kind, semantic_key))""")
        self.db.execute("CREATE INDEX IF NOT EXISTS episode_kind ON events(episode_id,kind,seq)")
        self.db.commit()
        try:
            self._recover_index()
        except BaseException:
            self.db.close()
            raise
        self.episode_id = str(episode_id)
        self.record("episode", {"episode_id": self.episode_id, "event": "opened"})

    def _recover_index(self):
        """The durable JSONL is authoritative after a crash before index commit."""
        indexed = {row[0] for row in self.db.execute('SELECT seq FROM events')}
        if not self.path.exists():
            if indexed:
                raise ValueError('Evidence archive is missing but the index contains records; reconcile before resuming')
            return
        archived = set()
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Incomplete evidence archive at line {line_number}; reconcile before resuming") from exc
                digest = record.pop("record_sha256")
                if hashlib.sha256(_json(record).encode()).hexdigest() != digest:
                    raise ValueError(f"Evidence hash mismatch at line {line_number}")
                if record['seq'] != line_number:
                    raise ValueError(f'Evidence sequence mismatch at line {line_number}; reconcile before resuming')
                record["record_sha256"] = digest
                archived.add(record['seq'])
                existing = self.db.execute("SELECT record_sha256, record_json FROM events WHERE seq=?", (record["seq"],)).fetchone()
                if existing and (existing[0] != digest or existing[1] != _json(record)):
                    raise ValueError("Evidence/index mismatch; refusing to replace history")
                self._index(record)
        if indexed - archived:
            raise ValueError('Index contains evidence absent from the archive; reconcile before resuming')
        self.db.commit()

    def _index(self, record):
        self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?)", (
            record["seq"], record["event_id"], record["episode_id"], record["kind"],
            record.get("semantic_key"), _json(record), record["record_sha256"],
        ))

    def reset(self, episode_id):
        episode_id = str(episode_id)
        if not episode_id or self.db.execute("SELECT 1 FROM events WHERE episode_id=? LIMIT 1", (episode_id,)).fetchone():
            raise ValueError("reset requires a new, nonempty episode ID")
        self.episode_id = episode_id
        return self.record("episode", {"episode_id": self.episode_id, "event": "reset"})

    def record(self, kind, payload, evidence_refs=None):
        kind = str(kind)
        if kind.lower() in {"outcome", "evaluation", "grader", "reward", "ground_truth"}:
            raise ValueError("Private outcomes are not public memory events")
        _public(payload)
        payload = json.loads(_json(payload))
        if kind == "observation":
            if not isinstance(payload, dict):
                raise ValueError('Observation payload must be an object')
            if payload.get('episode_id', self.episode_id) != self.episode_id:
                raise ValueError('Observation episode_id differs from the current memory epoch')
            payload['episode_id'] = self.episode_id
            for frame in payload.get("frames", {}).values():
                for field in ("rgb_path", "depth_path"):
                    if frame.get(field):
                        path = Path(frame[field])
                        if not path.is_file():
                            raise ValueError("Observation artifact is missing: " + str(path))
                        digest = hashlib.sha256(path.read_bytes()).hexdigest()
                        digest_key = field.removesuffix("_path") + "_sha256"
                        if frame.get(digest_key) not in (None, digest):
                            raise ValueError("Observation artifact hash differs from its receipt")
                        frame[digest_key] = digest
        evidence_refs = list(evidence_refs or [])
        semantic_key = None
        identity_keys = {"observation": ("snapshot_id",), "cell": ("cell_id",),
                         "action": ("request_id",), "attempt": ("request_id",)}.get(kind, ())
        for key in identity_keys:
            if isinstance(payload, dict) and payload.get(key) is not None:
                semantic_key = key + ":" + str(payload[key])
                break
        if semantic_key is not None:
            row = self.db.execute(
                "SELECT record_json FROM events WHERE episode_id=? AND kind=? AND semantic_key=?",
                (self.episode_id, kind, semantic_key),
            ).fetchone()
            if row:
                existing = json.loads(row[0])
                if existing["payload"] != payload or existing["evidence_refs"] != evidence_refs:
                    raise ValueError("Evidence ID reused with different content")
                return existing["event_id"]
        seq = self.db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM events").fetchone()[0]
        record = {"seq": seq, "event_id": f"e{seq:08d}", "episode_id": self.episode_id,
                  "kind": kind, "payload": payload, "evidence_refs": evidence_refs,
                  "semantic_key": semantic_key, "wall_time_unix": time.time()}
        record["record_sha256"] = hashlib.sha256(_json(record).encode()).hexdigest()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_json(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        self._index(record)
        self.db.commit()
        return record["event_id"]

    def _rows(self, kinds=None):
        query = "SELECT record_json FROM events WHERE episode_id=?"
        args = [self.episode_id]
        if kinds:
            query += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
            args += list(kinds)
        return [json.loads(row[0]) for row in self.db.execute(query + " ORDER BY seq", args)]

    def recent(self, n=12):
        n = max(0, min(int(n), 200))
        return self._rows()[-n:] if n else []

    def events(self, kind=None, since=None, limit=100):
        rows = self._rows([kind] if kind else None)
        if isinstance(since, str):
            previous = next((row["seq"] for row in self._rows() if row["event_id"] == since), None)
            if previous is None:
                raise ValueError("Unknown event ID in the current episode")
            rows = [row for row in rows if row["seq"] > previous]
        elif since is not None:
            rows = [row for row in rows if row["payload"].get("sim_time_s", -1) >= float(since)]
        return rows[-max(1, min(int(limit), 500)):]

    def _find(self, kind, key, value):
        found = self.db.execute(
            "SELECT record_json FROM events WHERE episode_id=? AND kind=? "
            "AND (event_id=? OR semantic_key=?) ORDER BY seq DESC LIMIT 1",
            (self.episode_id, kind, value, key + ":" + str(value)),
        ).fetchone()
        if found:
            return json.loads(found[0])
        raise ValueError(f"Unknown {kind} reference in current episode: {value}")

    def read_observation(self, observation_id):
        snapshot = self._find("observation", "snapshot_id", observation_id)["payload"]
        for frame in snapshot.get("frames", {}).values():
            for field in ("rgb_path", "depth_path"):
                if frame.get(field):
                    path = Path(frame[field])
                    key = field.removesuffix("_path") + "_sha256"
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != frame[key]:
                        raise ValueError("Stored observation artifact changed: " + str(path))
        return snapshot

    def read_cell(self, cell_id):
        return self._find("cell", "cell_id", cell_id)["payload"]

    def _current_state(self):
        states = []
        for row in self._rows():
            if row["kind"] not in {"action", "receipt", "state", "observation"}:
                continue
            payload = row["payload"]
            if not isinstance(payload, dict):
                continue
            receipt = payload.get("receipt", payload)
            state = receipt.get("after", receipt.get("state", receipt))
            if isinstance(state, dict) and state.get("state_version") is not None:
                states.append(state)
        if not states:
            return {"state_version": None, "sim_time_s": None, "physics_frame": None}
        version = max(state["state_version"] for state in states)
        states = [state for state in states if state["state_version"] == version]
        current = {"state_version": version}
        for field in ("sim_time_s", "physics_frame"):
            values = [state[field] for state in states if state.get(field) is not None]
            current[field] = max(values) if values else None
        return current

    def world(self):
        """Only host-recorded perception may update beliefs; notes never do."""
        beliefs = {}
        current = self._current_state()
        snapshots = {}
        for row in self._rows(["perception"]):
            payload = row["payload"]
            snapshot_id = payload.get("snapshot_id")
            try:
                if snapshot_id not in snapshots:
                    snapshots[snapshot_id] = self.read_observation(snapshot_id)
                snapshot = snapshots[snapshot_id]
            except ValueError:
                continue  # A claim without observable evidence cannot update the world.
            entities = payload.get("entities", [payload] if payload.get("entity_id") else [])
            for entity in entities:
                entity_id = entity.get("entity_id")
                if not entity_id:
                    continue
                estimate = copy.deepcopy(entity.get("estimate", entity))
                fresh = snapshot.get("state_version") is not None and snapshot.get("state_version") == current["state_version"]
                for field in ("sim_time_s", "physics_frame"):
                    if current[field] is not None and snapshot.get(field) != current[field]:
                        fresh = False
                beliefs[str(entity_id)] = {
                    "entity_id": str(entity_id), "estimate": estimate,
                    "source_snapshot_id": snapshot_id, "evidence_event_id": row["event_id"],
                    "last_seen_sim_time_s": snapshot.get("sim_time_s"),
                    "last_seen_state_version": snapshot.get("state_version"),
                    "last_seen_physics_frame": snapshot.get("physics_frame"),
                    "status": "last_seen", "fresh": fresh, "requires_observation": not fresh,
                }
        return {"episode_id": self.episode_id, **current,
                "entities": beliefs, "interpretation": "Evidence-backed estimates, not simulator truth."}

    def entity(self, entity_id):
        return self.world()["entities"].get(str(entity_id), {
            "entity_id": str(entity_id), "status": "unknown", "requires_observation": True})

    def tried(self, subgoal=None, comparable_state_ref=None, limit=30):
        rows = self._rows(["action", "attempt"])
        if subgoal is not None:
            rows = [row for row in rows if row["payload"].get("subgoal") == subgoal]
        if comparable_state_ref is not None:
            rows = [row for row in rows if row["payload"].get("comparable_state_ref") == comparable_state_ref]
        return rows[-max(1, min(int(limit), 100)):]

    def note(self, text, evidence_refs=None, conditions=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("note requires nonempty text")
        return self.record("note", {"text": text, "status": "hypothesis",
                                    "conditions": dict(conditions or {})}, evidence_refs)

    def notes(self, context=None, limit=20):
        context = dict(context or {})
        rows = [row for row in self._rows(["note"])
                if all(context.get(key) == value for key, value in row["payload"].get("conditions", {}).items())]
        return rows[-max(1, min(int(limit), 100)):]

    def public_context(self):
        all_rows = self._rows()
        selected = {}
        groups = (({"action", "attempt"}, 4), ({"cell"}, 2), ({"observation"}, 2),
                  ({"event", "perception"}, 8), ({"episode"}, 1))
        for kinds, count in groups:
            for row in [row for row in all_rows if row["kind"] in kinds][-count:]:
                selected[row["seq"]] = row
        rows = [selected[seq] for seq in sorted(selected)]
        # Exact cell sources and full observations remain on demand, not repeated in every prompt.
        ledger = []
        for row in rows:
            payload = row["payload"]
            if row["kind"] == "cell":
                payload = {key: payload.get(key) for key in ("cell_id", "status", "exception", "defined", "source_sha256")}
            elif row["kind"] == "observation":
                payload = {key: payload.get(key) for key in ("snapshot_id", "state_version", "sim_time_s")}
            elif row['kind'] == 'perception':
                entities = payload.get('entities', [payload] if payload.get('entity_id') else [])
                compact = []
                for entity in entities[-8:]:
                    estimate = entity.get('estimate', entity)
                    compact.append({'entity_id': entity.get('entity_id'),
                                    **{key: entity[key] for key in ('fresh', 'requires_observation', 'status') if key in entity},
                                    'estimate': {
                        key: estimate[key] for key in ('kind', 'position_m', 'quaternion_wxyz',
                                                       'uncertainty', 'confidence') if key in estimate}})
                payload = {key: payload.get(key) for key in (
                    'snapshot_id', 'camera_id', 'source', 'sim_time_s', 'state_version', 'physics_frame',
                    'fresh', 'requires_observation')}
                payload.update(entities=compact, omitted_entity_count=max(0, len(entities) - len(compact)),
                               projection='compact_perception; use memory.events(kind="perception") for full evidence')
            elif row["kind"] in {"action", "attempt"}:
                receipt = payload.get("receipt", payload)
                before, after = receipt.get("before", {}), receipt.get("after", {})
                payload = {"method": payload.get("method"), "request_id": payload.get("request_id"),
                           "arguments": payload.get("arguments"),
                           **{key: receipt.get(key) for key in ("execution_state", "stop_reason", "errors", "counters", "actual_duration_s")},
                           "before_state_version": before.get("state_version"),
                           "after_state_version": after.get("state_version"), "actual_arms": after.get("arms"),
                           "snapshot_ids": [snapshot.get("snapshot_id") for snapshot in receipt.get("snapshots", [])]}
            ledger.append({"event_id": row["event_id"], "kind": row["kind"], "payload": payload,
                           "evidence_refs": row["evidence_refs"]})
        world = self.world()
        event_order = {row['event_id']: row['seq'] for row in all_rows}
        entities = sorted(world['entities'].items(),
                          key=lambda item: event_order[item[1]['evidence_event_id']])
        omitted = [entity_id for entity_id, _ in entities[:-8]]
        world.update(entities=dict(entities[-8:]), omitted_entity_count=len(omitted),
                     omitted_entity_ids=omitted[-16:], omitted_entity_ids_truncated=len(omitted) > 16,
                     query_hint='Use memory.entity(entity_id) or memory.world() for complete evidence-backed estimates.')
        return {"episode_id": self.episode_id, "recent": ledger, "world": world,
                "notes": self.notes(limit=5)}

    def dispatch(self, method, args=None, kwargs=None):
        methods = {name: getattr(self, name) for name in (
            "recent", "entity", "world", "events", "tried", "read_observation", "read_cell", "note", "notes")}
        if method not in methods:
            raise ValueError("Unsupported memory method: " + str(method))
        return methods[method](*(args or []), **(kwargs or {}))

    def close(self):
        self.db.close()
