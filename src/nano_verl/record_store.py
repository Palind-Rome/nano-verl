"""Append-only Attempt history with a disposable SQLite query index.

Storage component only: checkpoint validation, resource cleanup and the training
controller remain caller responsibilities. No legacy RunStore data is rewritten.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import os
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from nano_verl._record_journal import (
    Journal,
    RecordStoreError,
    canonical,
    decode,
    identifier,
    integer,
    make_directory,
    regular,
    require,
    sync_directory,
)

__all__ = ["CheckpointRef", "RecordStore", "RecordStoreError"]
INDEX_VERSION = 2

SCHEMA = """
CREATE TABLE meta (value TEXT NOT NULL);
CREATE TABLE frames (seq INTEGER PRIMARY KEY, digest TEXT NOT NULL);
CREATE TABLE checkpoint_refs (
    id TEXT PRIMARY KEY, source_attempt TEXT NOT NULL, source_step INTEGER NOT NULL);
CREATE TABLE attempts (
    id TEXT PRIMARY KEY, created_seq INTEGER NOT NULL, closed_seq INTEGER,
    state TEXT NOT NULL, reason TEXT, source_step INTEGER NOT NULL, data TEXT NOT NULL);
CREATE TABLE steps (
    attempt TEXT NOT NULL, step INTEGER NOT NULL, prepared_seq INTEGER NOT NULL,
    committed_seq INTEGER, evidence TEXT, PRIMARY KEY(attempt, step));
CREATE TABLE records (
    id INTEGER PRIMARY KEY, attempt TEXT NOT NULL, step INTEGER NOT NULL,
    kind TEXT NOT NULL, group_id TEXT, sample_id TEXT, data TEXT NOT NULL);
CREATE INDEX records_lookup ON records(kind, attempt, step, id);
CREATE TABLE lineage (
    view_attempt TEXT NOT NULL, step INTEGER NOT NULL, source_attempt TEXT NOT NULL,
    committed_seq INTEGER NOT NULL, PRIMARY KEY(view_attempt, step));
CREATE TABLE events (
    seq INTEGER PRIMARY KEY, attempt TEXT NOT NULL, step INTEGER,
    request_id TEXT, data TEXT NOT NULL);
"""


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    checkpoint_id: str
    attempt_id: str
    step_num: int

    def __post_init__(self):
        identifier(self.checkpoint_id, "checkpoint_id")
        identifier(self.attempt_id, "source attempt_id")
        integer(self.step_num, "checkpoint step_num")


class RecordStore:
    HEADER = "record-store.json"

    def __init__(self, run_dir: str | Path):
        self.path = Path(run_dir).expanduser().resolve()
        header = self.path / self.HEADER
        require(header.exists(), "schema 2 header missing; legacy data requires explicit migration")
        regular(header)
        self._header = decode(header.read_bytes())
        require(
            isinstance(self._header, dict)
            and set(self._header) == {"schema_version", "store_id", "run_id"},
            "invalid schema 2 header",
        )
        require(
            type(self._header["schema_version"]) is int and self._header["schema_version"] == 2,
            "unsupported record schema",
        )
        identifier(self._header["run_id"], "run_id")
        identifier(self._header["store_id"], "store_id")
        self.run_id = self._header["run_id"]
        self._journal = Journal(self.path, self._header)
        self.index_path = self.path / "record-index.sqlite3"

    @classmethod
    def create(cls, run_dir: str | Path, *, run_id: str) -> RecordStore:
        identifier(run_id, "run_id")
        path = Path(run_dir).expanduser().resolve()
        require(
            not path.exists() or (path.is_dir() and not any(path.iterdir())),
            "create needs an empty directory; legacy data is never migrated implicitly",
        )
        make_directory(path)
        with cls._lock_path(path):
            require(
                not any(p.name != ".record-store.lock" for p in path.iterdir()),
                "record store already exists or directory is not empty",
            )
            make_directory(path / "record-log")
            header = {"schema_version": 2, "store_id": uuid.uuid4().hex, "run_id": run_id}
            with (path / cls.HEADER).open("xb") as stream:
                stream.write(canonical(header) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            sync_directory(path)
        return cls(path)

    @staticmethod
    @contextlib.contextmanager
    def _lock_path(path):
        descriptor = os.open(
            path / ".record-store.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(descriptor, "r+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def journal_paths(self) -> list[Path]:
        return self._journal.paths()

    @staticmethod
    def _connect(path):
        connection = sqlite3.connect(path)
        connection.row_factory = sqlite3.Row
        return connection

    def _rebuild(self) -> sqlite3.Connection:
        temporary = self.path / f".record-index-{uuid.uuid4().hex}.tmp"
        connection = self._connect(temporary)
        try:
            connection.executescript(SCHEMA)
            connection.execute("BEGIN")
            seq, digest, warnings = 0, self._journal.genesis, []
            for frame in self._journal.scan(warnings=warnings):
                require(self._apply(connection, frame) is None, "duplicate commit in journal")
                seq, digest = frame["seq"], frame["digest"]
            state = {
                "schema_version": 2,
                "index_version": INDEX_VERSION,
                "store_id": self._header["store_id"],
                "genesis": self._journal.genesis,
                "seq": seq,
                "digest": digest,
                "signature": self._journal.signature(),
                "warnings": warnings,
            }
            connection.execute("INSERT INTO meta VALUES (?)", (canonical(state).decode(),))
            connection.commit()
            connection.close()
            os.replace(temporary, self.index_path)
            return self._connect(self.index_path)
        except BaseException:
            connection.close()
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def _state(connection):
        row = connection.execute("SELECT value FROM meta").fetchone()
        require(row is not None, "index metadata missing")
        return decode(row[0])

    def _index(self):
        require(not self.index_path.is_symlink(), "index must not be a symlink")
        if self.index_path.exists():
            regular(self.index_path)
            connection = self._connect(self.index_path)
            try:
                state = self._state(connection)
                if (
                    state["schema_version"] == 2
                    and state.get("index_version") == INDEX_VERSION
                    and state["store_id"] == self._header["store_id"]
                    and state.get("genesis") == self._journal.genesis
                    and state["signature"] == self._journal.signature()
                ):
                    return connection
            except (sqlite3.DatabaseError, RecordStoreError, KeyError, TypeError):
                pass  # Only the disposable cache is rebuilt; journal errors still propagate.
            connection.close()
        return self._rebuild()

    @contextlib.contextmanager
    def _session(self):
        with self._lock_path(self.path):
            connection = self._index()
            try:
                yield connection
            finally:
                connection.close()

    def rebuild_index(self) -> None:
        with self._lock_path(self.path):
            require(not self.index_path.is_symlink(), "index must not be a symlink")
            self._rebuild().close()

    def _snapshot_id(self, seq, digest):
        return f"rs2:{self._header['store_id']}:{seq}:{digest}"

    def _cutoff(self, connection, snapshot_id=None):
        state = self._state(connection)
        if snapshot_id is None:
            return state["seq"], self._snapshot_id(state["seq"], state["digest"])
        require(isinstance(snapshot_id, str), "snapshot_id must be a string")
        parts = snapshot_id.split(":")
        require(
            len(parts) == 4
            and parts[:2] == ["rs2", self._header["store_id"]]
            and parts[2].isdigit(),
            "snapshot belongs to another store or is malformed",
        )
        seq = int(parts[2])
        row = connection.execute("SELECT digest FROM frames WHERE seq=?", (seq,)).fetchone()
        digest = self._journal.genesis if seq == 0 else row[0] if row else None
        require(digest is not None and digest == parts[3], "snapshot anchor is unknown or invalid")
        return seq, snapshot_id

    def snapshot(self) -> str:
        with self._session() as connection:
            return self._cutoff(connection)[1]

    def summary(self, snapshot_id=None):
        """Small indexed metadata query; never scan sample payloads for progress."""
        with self._session() as connection:
            seq, snapshot = self._cutoff(connection, snapshot_id)
            row = connection.execute(
                "SELECT * FROM attempts WHERE created_seq<=? ORDER BY created_seq DESC LIMIT 1",
                (seq,),
            ).fetchone()
            result = {
                "schema_version": 2,
                "run_id": self.run_id,
                "snapshot_id": snapshot,
                "attempt_id": None,
                "completed_step": 0,
                "state": "not_started",
                "pending_step": None,
                "source_checkpoint": None,
                "warnings": self._state(connection)["warnings"],
            }
            if row is None:
                return result
            completed = connection.execute(
                "SELECT MAX(step) FROM lineage WHERE view_attempt=? AND committed_seq<=?",
                (row["id"], seq),
            ).fetchone()[0]
            pending = connection.execute(
                "SELECT MAX(step) FROM steps WHERE attempt=? AND prepared_seq<=? AND (committed_seq IS NULL OR committed_seq>?)",
                (row["id"], seq, seq),
            ).fetchone()[0]
            result.update(
                attempt_id=row["id"],
                completed_step=completed or 0,
                pending_step=pending,
                state=row["state"] if row["closed_seq"] and row["closed_seq"] <= seq else "open",
                source_checkpoint=decode(row["data"])["source_checkpoint"],
            )
            return result

    def _stamp(self, record, attempt, step):
        require(isinstance(record, dict), "sample/metrics must be a JSON object")
        for key in ("validity", "committed_seq"):
            require(key not in record, f"{key} is query metadata, not a stored field")
        identity = {
            "schema_version": 2,
            "run_id": self.run_id,
            "attempt_id": attempt,
            "step_num": step,
        }
        for key, value in identity.items():
            require(
                key not in record or (type(record[key]) is type(value) and record[key] == value),
                f"conflicting {key}",
            )
        return {**record, **identity}

    @staticmethod
    def _attempt(connection, attempt, *, active=False):
        row = connection.execute("SELECT * FROM attempts WHERE id=?", (attempt,)).fetchone()
        require(row is not None, f"unknown attempt: {attempt}")
        require(not active or row["closed_seq"] is None, "attempt is already finished")
        return row

    @staticmethod
    def _next_step(connection, attempt):
        last = connection.execute(
            "SELECT MAX(step) FROM lineage WHERE view_attempt=?", (attempt,)
        ).fetchone()[0]
        return (last or 0) + 1

    def _apply(self, connection, frame):
        p, seq = frame["payload"], frame["seq"]
        fields = {
            "attempt_started": {"kind", "attempt_id", "source_checkpoint", "metadata"},
            "step_prepared": {"kind", "attempt_id", "step_num", "samples", "metrics"},
            "step_committed": {"kind", "attempt_id", "step_num", "evidence"},
            "attempt_finished": {"kind", "attempt_id", "state", "reason"},
            "event": {"kind", "attempt_id", "event", "step_num", "details"},
        }
        kind, attempt, request_id = p.get("kind"), p.get("attempt_id"), None
        require(
            isinstance(kind, str) and kind in fields and set(p) == fields[kind],
            "invalid event fields",
        )
        identifier(attempt, "attempt_id")
        require(attempt not in {"current", "all"}, "attempt_id is a reserved query selector")
        event = {"schema_version": 2, "run_id": self.run_id, **p}
        if kind == "attempt_started":
            require(isinstance(p["metadata"], dict), "attempt metadata must be an object")
            require(
                connection.execute("SELECT 1 FROM attempts WHERE id=?", (attempt,)).fetchone()
                is None,
                "attempt id already exists",
            )
            current = connection.execute(
                "SELECT * FROM attempts ORDER BY created_seq DESC LIMIT 1"
            ).fetchone()
            require(
                current is None or current["closed_seq"] is not None,
                "current attempt is still open",
            )
            source = p["source_checkpoint"]
            if source is None:
                require(
                    current is None,
                    "another attempt needs a source checkpoint; use a new Run to start over",
                )
                source_step = 0
            else:
                require(
                    isinstance(source, dict)
                    and set(source) == {"checkpoint_id", "attempt_id", "step_num"},
                    "invalid checkpoint reference",
                )
                ref = CheckpointRef(**source)
                source_attempt = self._attempt(connection, ref.attempt_id)
                require(
                    ref.step_num >= source_attempt["source_step"],
                    "checkpoint predates its source Attempt's restored state",
                )
                existing_ref = connection.execute(
                    "SELECT source_attempt,source_step FROM checkpoint_refs WHERE id=?",
                    (ref.checkpoint_id,),
                ).fetchone()
                require(
                    existing_ref is None or tuple(existing_ref) == (ref.attempt_id, ref.step_num),
                    "checkpoint_id is already bound to a different source",
                )
                source_step = ref.step_num
                require(
                    source_step == 0
                    or connection.execute(
                        "SELECT 1 FROM lineage WHERE view_attempt=? AND step=?",
                        (ref.attempt_id, source_step),
                    ).fetchone()
                    is not None,
                    "checkpoint source step has no committed record",
                )
                connection.execute(
                    "INSERT INTO lineage SELECT ?,step,source_attempt,committed_seq FROM lineage WHERE view_attempt=? AND step<=?",
                    (attempt, ref.attempt_id, source_step),
                )
                connection.execute(
                    "INSERT OR IGNORE INTO checkpoint_refs VALUES (?,?,?)",
                    (ref.checkpoint_id, ref.attempt_id, source_step),
                )
            data = {
                "schema_version": 2,
                "run_id": self.run_id,
                "attempt_id": attempt,
                "source_checkpoint": source,
                "metadata": p["metadata"],
            }
            connection.execute(
                "INSERT INTO attempts VALUES (?,?,NULL,'open',NULL,?,?)",
                (attempt, seq, source_step, canonical(data).decode()),
            )
        elif kind == "step_prepared":
            self._attempt(connection, attempt, active=True)
            step = p["step_num"]
            integer(step, "step_num", 1)
            require(
                step == self._next_step(connection, attempt),
                "step must follow the last committed step",
            )
            require(
                connection.execute(
                    "SELECT 1 FROM steps WHERE attempt=? AND step=?", (attempt, step)
                ).fetchone()
                is None,
                "step records already exist; overwrite is forbidden",
            )
            require(
                isinstance(p["samples"], list) and bool(p["samples"]),
                "samples must be a nonempty list",
            )
            samples, ids = [], set()
            for item in p["samples"]:
                data = self._stamp(item, attempt, step)
                identifier(data.get("group_id"), "group_id")
                identifier(data.get("sample_id"), "sample_id")
                require(data["sample_id"] not in ids, "duplicated sample_id")
                ids.add(data["sample_id"])
                samples.append(data)
            metrics = self._stamp(p["metrics"], attempt, step)
            require(
                "sample_id" not in metrics and "group_id" not in metrics,
                "metrics are Step-level records",
            )
            connection.execute("INSERT INTO steps VALUES (?,?,?,NULL,NULL)", (attempt, step, seq))
            for data in samples:
                connection.execute(
                    "INSERT INTO records(attempt,step,kind,group_id,sample_id,data) VALUES (?,?,'samples',?,?,?)",
                    (attempt, step, data["group_id"], data["sample_id"], canonical(data).decode()),
                )
            connection.execute(
                "INSERT INTO records(attempt,step,kind,data) VALUES (?,?,'metrics',?)",
                (attempt, step, canonical(metrics).decode()),
            )
            event = {
                "schema_version": 2,
                "run_id": self.run_id,
                "kind": kind,
                "attempt_id": attempt,
                "step_num": step,
                "sample_count": len(samples),
            }
        elif kind == "step_committed":
            self._attempt(connection, attempt)
            step = p["step_num"]
            integer(step, "step_num", 1)
            require(isinstance(p["evidence"], dict), "commit evidence must be a JSON object")
            if "token" in p["evidence"]:
                evidence_token = p["evidence"]["token"]
                require(isinstance(evidence_token, dict), "commit token must be an object")
                for key, expected in {
                    "run_id": self.run_id,
                    "attempt_id": attempt,
                    "step_num": step,
                    "policy_version": step - 1,
                }.items():
                    require(
                        type(evidence_token.get(key)) is type(expected)
                        and evidence_token[key] == expected,
                        f"commit token has conflicting {key}",
                    )
            previous = connection.execute(
                "SELECT * FROM steps WHERE attempt=? AND step=?", (attempt, step)
            ).fetchone()
            require(previous is not None, "step must be prepared before commit")
            evidence = canonical(p["evidence"]).decode()
            if previous["committed_seq"] is not None:
                require(previous["evidence"] == evidence, "conflicting repeat commit")
                return previous["committed_seq"]
            self._attempt(connection, attempt, active=True)
            require(step == self._next_step(connection, attempt), "commit is out of order")
            connection.execute(
                "UPDATE steps SET committed_seq=?,evidence=? WHERE attempt=? AND step=?",
                (seq, evidence, attempt, step),
            )
            connection.execute(
                "INSERT INTO lineage VALUES (?,?,?,?)", (attempt, step, attempt, seq)
            )
        elif kind == "attempt_finished":
            self._attempt(connection, attempt, active=True)
            require(p["state"] in ("failed", "stopped", "completed"), "invalid terminal state")
            if p["state"] != "failed":
                require(
                    connection.execute(
                        "SELECT 1 FROM steps WHERE attempt=? AND committed_seq IS NULL", (attempt,)
                    ).fetchone()
                    is None,
                    "uncommitted Step cannot end as stopped/completed",
                )
            require(p["reason"] is None or isinstance(p["reason"], str), "reason must be text")
            require(
                p["state"] != "failed" or bool(p["reason"] and p["reason"].strip()),
                "failed attempt needs a reason",
            )
            connection.execute(
                "UPDATE attempts SET closed_seq=?,state=?,reason=? WHERE id=?",
                (seq, p["state"], p["reason"], attempt),
            )
        else:
            self._attempt(connection, attempt)
            identifier(p["event"], "event")
            require(p["event"] not in fields, "lifecycle events require their dedicated API")
            if p["step_num"] is not None:
                integer(p["step_num"], "step_num", 1)
            require(isinstance(p["details"], dict), "event details must be an object")
            request_id = p["details"].get("request_id")
            if request_id is not None:
                identifier(request_id, "request_id")
        connection.execute("INSERT INTO frames VALUES (?,?)", (seq, frame["digest"]))
        connection.execute(
            "INSERT INTO events VALUES (?,?,?,?,?)",
            (
                seq,
                attempt,
                p.get("step_num"),
                request_id if kind == "event" else None,
                canonical(event).decode(),
            ),
        )
        return None

    def _append(self, payload):
        payload = decode(canonical(payload))  # Freeze caller-owned values before validation/I/O.
        with self._session() as connection:
            state = self._state(connection)
            frame = self._journal.frame(state["seq"] + 1, state["digest"], payload)
            connection.execute("BEGIN")
            try:
                existing = self._apply(connection, frame)
                if existing is not None:
                    connection.rollback()
                    digest = connection.execute(
                        "SELECT digest FROM frames WHERE seq=?", (existing,)
                    ).fetchone()[0]
                    return self._snapshot_id(existing, digest)
                self._journal.append(frame)  # Source is durable before cache transaction commits.
                state.update(
                    seq=frame["seq"], digest=frame["digest"], signature=self._journal.signature()
                )
                connection.execute("UPDATE meta SET value=?", (canonical(state).decode(),))
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            return self._snapshot_id(frame["seq"], frame["digest"])

    def begin_attempt(
        self,
        attempt_id: str,
        *,
        source_checkpoint: CheckpointRef | None = None,
        metadata: dict | None = None,
    ) -> str:
        require(
            source_checkpoint is None or isinstance(source_checkpoint, CheckpointRef),
            "source_checkpoint must be a CheckpointRef",
        )
        return self._append(
            {
                "kind": "attempt_started",
                "attempt_id": attempt_id,
                "source_checkpoint": asdict(source_checkpoint) if source_checkpoint else None,
                "metadata": {} if metadata is None else metadata,
            }
        )

    def prepare_step(
        self, attempt_id: str, step_num: int, *, samples: list[dict], metrics: dict
    ) -> str:
        return self._append(
            {
                "kind": "step_prepared",
                "attempt_id": attempt_id,
                "step_num": step_num,
                "samples": samples,
                "metrics": metrics,
            }
        )

    def commit_step(self, attempt_id: str, step_num: int, *, evidence: dict | None = None) -> str:
        return self._append(
            {
                "kind": "step_committed",
                "attempt_id": attempt_id,
                "step_num": step_num,
                "evidence": {} if evidence is None else evidence,
            }
        )

    def finish_attempt(self, attempt_id: str, state: str, *, reason: str | None = None) -> str:
        return self._append(
            {"kind": "attempt_finished", "attempt_id": attempt_id, "state": state, "reason": reason}
        )

    def append_event(
        self,
        attempt_id: str,
        event: str,
        *,
        step_num: int | None = None,
        details: dict | None = None,
    ) -> str:
        return self._append(
            {
                "kind": "event",
                "attempt_id": attempt_id,
                "event": event,
                "step_num": step_num,
                "details": {} if details is None else details,
            }
        )

    def iter_snapshot(self, snapshot_id: str | None = None):
        """Yield all original payloads through a fixed prefix, including failed history."""
        with self._session() as connection:
            seq, _ = self._cutoff(connection, snapshot_id)
            paths = self._journal.paths()
        # No lock is held while the caller exports: API writes never alter this prefix.
        return (frame["payload"] for frame in self._journal.scan(through=seq, paths=paths))

    @staticmethod
    def _cursor(snapshot, query_hash, last):
        return base64.urlsafe_b64encode(
            canonical({"snapshot": snapshot, "query": query_hash, "last": last})
        ).decode()

    def query(
        self,
        kind="samples",
        *,
        attempt="current",
        step_num=None,
        group_id=None,
        sample_id=None,
        request_id=None,
        snapshot_id=None,
        cursor=None,
        limit=100,
        include_uncommitted=False,
    ):
        require(kind in ("samples", "metrics", "events", "attempts"), "unknown query kind")
        identifier(attempt, "attempt selector")
        integer(limit, "limit", 1)
        require(limit <= 1000, "limit must be <= 1000")
        require(type(include_uncommitted) is bool, "include_uncommitted must be boolean")
        require(
            not include_uncommitted or attempt != "current",
            "uncommitted diagnostics require an explicit Attempt or all",
        )
        if step_num is not None:
            integer(step_num, "step_num", 1)
        for name, value in (("group_id", group_id), ("sample_id", sample_id)):
            if value is not None:
                identifier(value, name)
                require(kind == "samples", "group/sample filters require samples")
        if request_id is not None:
            identifier(request_id, "request_id")
            require(kind == "events", "request_id filter requires events")
        require(kind != "attempts" or step_num is None, "attempt metadata has no step filter")
        query_hash = hashlib.sha256(
            canonical(
                [kind, attempt, step_num, group_id, sample_id, request_id, include_uncommitted]
            )
        ).hexdigest()
        last = 0
        if cursor is not None:
            try:
                require(isinstance(cursor, str) and len(cursor) <= 4096, "invalid cursor")
                value = decode(base64.b64decode(cursor, altchars=b"-_", validate=True))
                require(
                    isinstance(value, dict) and set(value) == {"snapshot", "query", "last"},
                    "invalid cursor fields",
                )
                require(value["query"] == query_hash, "cursor belongs to a different query")
                require(
                    snapshot_id is None or snapshot_id == value["snapshot"],
                    "cursor snapshot mismatch",
                )
                snapshot_id, last = value["snapshot"], value["last"]
                integer(last, "cursor position", 1)
            except (ValueError, TypeError, UnicodeError) as error:
                raise RecordStoreError(f"invalid cursor: {error}") from error
        with self._session() as connection:
            seq, snapshot = self._cutoff(connection, snapshot_id)
            current = connection.execute(
                "SELECT id FROM attempts WHERE created_seq<=? ORDER BY created_seq DESC LIMIT 1",
                (seq,),
            ).fetchone()
            current = current[0] if current else None
            selected = current if attempt == "current" else attempt
            known = selected == "all" or (
                selected is not None
                and connection.execute(
                    "SELECT 1 FROM attempts WHERE id=? AND created_seq<=?", (selected, seq)
                ).fetchone()
                is not None
            )
            if not known:
                rows, keys, missing = (
                    [],
                    [],
                    "no_attempt" if selected is None else "attempt_not_found",
                )
            else:
                rows, keys = self._query_rows(
                    connection,
                    kind,
                    selected,
                    current,
                    seq,
                    last,
                    limit + 1,
                    step_num,
                    group_id,
                    sample_id,
                    request_id,
                    attempt == "current",
                    include_uncommitted,
                )
                missing = (
                    None
                    if rows
                    else self._missing(connection, selected, step_num, seq, attempt == "current")
                )
            more = len(rows) > limit
            records = rows[:limit]
            return {
                "schema_version": 2,
                "run_id": self.run_id,
                "snapshot_id": snapshot,
                "records": records,
                "next_cursor": self._cursor(snapshot, query_hash, keys[limit - 1])
                if more
                else None,
                "validity": "uncommitted"
                if missing == "step_uncommitted"
                else "current"
                if attempt == "current"
                else "history",
                "missing_reason": missing,
                "warnings": self._state(connection)["warnings"],
            }

    @staticmethod
    def _failure_event(connection, attempt):
        # The controller's final summary can name the *last committed* step.
        # Only link to actual request/stage evidence from this closed interval.
        events = connection.execute(
            "SELECT data FROM events WHERE seq BETWEEN ? AND ? AND attempt=? "
            "AND step IS NOT NULL ORDER BY seq DESC",
            (attempt["created_seq"], attempt["closed_seq"], attempt["id"]),
        )
        stage_failure = None
        for item in events:
            event = decode(item["data"])
            details = event.get("details") or {}
            if event.get("event") == "ack_rejected":
                return event
            if event.get("event") == "fail" and (
                details.get("request_id") or "duration_s" in details
            ):
                stage_failure = event
                if details.get("stage") != "update":
                    break
        return stage_failure

    def _query_rows(
        self,
        c,
        kind,
        selected,
        current,
        seq,
        last,
        limit,
        step,
        group,
        sample,
        request,
        effective,
        include_uncommitted=False,
    ):
        if kind == "attempts":
            sql = "SELECT * FROM attempts WHERE created_seq<=? AND created_seq>?"
            args = [seq, last]
            if selected != "all":
                sql += " AND id=?"
                args.append(selected)
            fetched = c.execute(sql + " ORDER BY created_seq LIMIT ?", [*args, limit]).fetchall()
            rows = [
                {
                    **decode(r["data"]),
                    "state": r["state"] if r["closed_seq"] and r["closed_seq"] <= seq else "open",
                    "reason": r["reason"] if r["closed_seq"] and r["closed_seq"] <= seq else None,
                    "validity": "current" if r["id"] == current else "historical",
                }
                for r in fetched
            ]
            for row, attempt_row in zip(rows, fetched, strict=True):
                if row["state"] == "failed":
                    row["failure_event"] = self._failure_event(c, attempt_row)
            return rows, [r["created_seq"] for r in fetched]
        if kind == "events":
            sql, args = "SELECT * FROM events WHERE seq<=? AND seq>?", [seq, last]
            if selected != "all":
                sql += " AND attempt=?"
                args.append(selected)
            if step is not None:
                sql += " AND step=?"
                args.append(step)
            if request is not None:
                sql += " AND request_id=?"
                args.append(request)
            fetched = c.execute(sql + " ORDER BY seq LIMIT ?", [*args, limit]).fetchall()
            return [decode(r["data"]) for r in fetched], [r["seq"] for r in fetched]
        sql = """SELECT r.*,s.committed_seq,EXISTS(
            SELECT 1 FROM lineage l WHERE l.view_attempt=? AND l.step=r.step
            AND l.source_attempt=r.attempt AND l.committed_seq<=?) AS live
            FROM records r JOIN steps s ON s.attempt=r.attempt AND s.step=r.step
            WHERE r.kind=? AND s.prepared_seq<=? AND r.id>?"""
        args = [current, seq, kind, seq, last]
        if not include_uncommitted:
            sql += " AND s.committed_seq<=?"
            args.append(seq)
        if effective:
            sql += " AND EXISTS(SELECT 1 FROM lineage l WHERE l.view_attempt=? AND l.step=r.step AND l.source_attempt=r.attempt AND l.committed_seq<=?)"
            args.extend([selected, seq])
        elif selected != "all":
            sql += " AND r.attempt=?"
            args.append(selected)
        for column, value in (("step", step), ("group_id", group), ("sample_id", sample)):
            if value is not None:
                sql += f" AND r.{column}=?"
                args.append(value)
        fetched = c.execute(sql + " ORDER BY r.id LIMIT ?", [*args, limit]).fetchall()
        return [
            {
                **decode(r["data"]),
                "validity": "uncommitted"
                if r["committed_seq"] is None or r["committed_seq"] > seq
                else "current"
                if r["live"]
                else "historical",
                "committed_seq": r["committed_seq"]
                if r["committed_seq"] is not None and r["committed_seq"] <= seq
                else None,
            }
            for r in fetched
        ], [r["id"] for r in fetched]

    @staticmethod
    def _missing(c, selected, step, seq, effective):
        if step is None:
            return "record_not_found"
        sql = "SELECT committed_seq FROM steps WHERE step=? AND prepared_seq<=?"
        args = [step, seq]
        if selected != "all":
            sql += " AND attempt=?"
            args.append(selected)
        rows = c.execute(sql, args).fetchall()
        if rows:
            return (
                "record_not_found"
                if any(r[0] is not None and r[0] <= seq for r in rows)
                else "step_uncommitted"
            )
        if c.execute(
            "SELECT 1 FROM lineage WHERE view_attempt=? AND step=? AND committed_seq<=?",
            (selected, step, seq),
        ).fetchone():
            return "record_not_found" if effective else "step_inherited"
        return "step_not_recorded"
