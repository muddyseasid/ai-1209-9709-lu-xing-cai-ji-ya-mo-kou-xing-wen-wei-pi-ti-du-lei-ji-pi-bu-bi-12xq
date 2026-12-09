from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .contracts import (
    AuditEntry,
    BatchCommitReceipt,
    DieRulePolicy,
    ExtrudeCheckpoint,
    ShadowCandidateError,
    WalConflictError,
    WalFrozenError,
    WalNotFoundError,
)


class ExtrudeStateWalService:
    """SQLite WAL ledger for die rule versions, checkpoints, and idempotent commits."""

    def __init__(self, db_path: str = ":memory:", feature_dim: int = 5) -> None:
        self._db_path = db_path
        self._feature_dim = feature_dim
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self.initialize()

    def _configure_pragmas(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=3000")

    def initialize(self, default_policy: DieRulePolicy | None = None) -> None:
        policy = default_policy or DieRulePolicy()
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS die_rule_versions (
                    rule_version TEXT PRIMARY KEY,
                    policy_digest TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS extrude_checkpoints (
                    revision INTEGER PRIMARY KEY,
                    rule_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    bias REAL NOT NULL,
                    velocity_json TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    annealing_recommended INTEGER NOT NULL DEFAULT 0,
                    source_batch_id TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS batch_commits (
                    batch_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    rule_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    frozen INTEGER NOT NULL DEFAULT 0,
                    freeze_reason TEXT NOT NULL DEFAULT '',
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    rule_version TEXT NOT NULL,
                    max_parity_delta REAL NOT NULL,
                    quarantined_count INTEGER NOT NULL,
                    annealing_recommended INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shadow_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    rule_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    baseline_rule_version TEXT NOT NULL,
                    baseline_policy_digest TEXT NOT NULL,
                    min_trials INTEGER NOT NULL,
                    max_trials INTEGER NOT NULL,
                    perf_budget_ratio REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shadow_trials (
                    candidate_id TEXT NOT NULL,
                    trial_seq INTEGER NOT NULL,
                    batch_id TEXT NOT NULL,
                    baseline_revision INTEGER NOT NULL,
                    accepted_count INTEGER NOT NULL,
                    ground_truth_overheat INTEGER NOT NULL,
                    baseline_anneal INTEGER NOT NULL,
                    candidate_anneal INTEGER NOT NULL,
                    baseline_false_alarm INTEGER NOT NULL,
                    baseline_missed_overheat INTEGER NOT NULL,
                    candidate_false_alarm INTEGER NOT NULL,
                    candidate_missed_overheat INTEGER NOT NULL,
                    candidate_parity_passed INTEGER NOT NULL,
                    candidate_parity_delta REAL NOT NULL,
                    weight_max_abs_delta REAL NOT NULL,
                    bias_delta REAL NOT NULL,
                    peak_die_temp_c REAL NOT NULL,
                    elapsed_ratio REAL NOT NULL,
                    memory_ratio REAL NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (candidate_id, trial_seq),
                    UNIQUE (candidate_id, batch_id)
                );
                CREATE TABLE IF NOT EXISTS shadow_promotions (
                    candidate_id TEXT PRIMARY KEY,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    trial_count INTEGER NOT NULL,
                    promoted_revision INTEGER,
                    detail_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shadow_benchmarks (
                    candidate_id TEXT PRIMARY KEY,
                    items INTEGER NOT NULL,
                    baseline_elapsed_ms REAL NOT NULL,
                    candidate_elapsed_ms REAL NOT NULL,
                    elapsed_ratio REAL NOT NULL,
                    baseline_peak_kb REAL NOT NULL,
                    candidate_peak_kb REAL NOT NULL,
                    memory_ratio REAL NOT NULL,
                    perf_budget_ratio REAL NOT NULL,
                    within_budget INTEGER NOT NULL,
                    repetitions INTEGER NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                """
            )
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM extrude_checkpoints").fetchone()
            if row["cnt"] == 0:
                zeros = (0.0,) * self._feature_dim
                init_ckpt = ExtrudeCheckpoint(
                    revision=1,
                    rule_version=policy.rule_version,
                    policy_digest=policy.policy_digest(),
                    weights=zeros,
                    bias=0.0,
                    velocity=zeros,
                    step=0,
                    annealing_recommended=False,
                    source_batch_id="init",
                    created_at_ms=now_ms,
                )
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._upsert_rule_row(policy, now_ms)
                    self._insert_checkpoint_row(init_ckpt, 1, now_ms)
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def _upsert_rule_row(self, policy: DieRulePolicy, now_ms: int) -> None:
        self._conn.execute("UPDATE die_rule_versions SET is_active = 0")
        self._conn.execute(
            "INSERT INTO die_rule_versions(rule_version, policy_digest, policy_json, is_active, created_at_ms) "
            "VALUES (?, ?, ?, 1, ?) ON CONFLICT(rule_version) DO UPDATE SET "
            "policy_digest=excluded.policy_digest, policy_json=excluded.policy_json, is_active=1",
            (policy.rule_version, policy.policy_digest(), json.dumps(policy.to_dict()), now_ms),
        )

    def _insert_checkpoint_row(self, ckpt: ExtrudeCheckpoint, revision: int, now_ms: int) -> None:
        self._conn.execute(
            "INSERT INTO extrude_checkpoints(revision, rule_version, policy_digest, weights_json, bias, "
            "velocity_json, step, annealing_recommended, source_batch_id, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                revision,
                ckpt.rule_version,
                ckpt.policy_digest,
                json.dumps(list(ckpt.weights)),
                ckpt.bias,
                json.dumps(list(ckpt.velocity)),
                ckpt.step,
                int(ckpt.annealing_recommended),
                ckpt.source_batch_id,
                now_ms,
            ),
        )

    def _insert_audit_row(self, entry: AuditEntry, revision: int, now_ms: int) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO audit_log(audit_id, batch_id, event_type, revision, rule_version, "
            "max_parity_delta, quarantined_count, annealing_recommended, status, detail_json, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry.audit_id,
                entry.batch_id,
                entry.event_type,
                revision,
                entry.rule_version,
                entry.max_parity_delta,
                entry.quarantined_count,
                int(entry.annealing_recommended),
                entry.status,
                json.dumps(entry.detail, sort_keys=True),
                entry.created_at_ms or now_ms,
            ),
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> ExtrudeCheckpoint:
        return ExtrudeCheckpoint(
            revision=int(row["revision"]),
            rule_version=str(row["rule_version"]),
            policy_digest=str(row["policy_digest"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            velocity=tuple(float(v) for v in json.loads(row["velocity_json"])),
            step=int(row["step"]),
            annealing_recommended=bool(row["annealing_recommended"]),
            source_batch_id=str(row["source_batch_id"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def _latest_in_tx(self) -> ExtrudeCheckpoint:
        row = self._conn.execute("SELECT * FROM extrude_checkpoints ORDER BY revision DESC LIMIT 1").fetchone()
        if row is None:
            raise WalNotFoundError("no checkpoint initialized")
        return self._row_to_checkpoint(row)

    def get_active_policy(self) -> tuple[int, DieRulePolicy]:
        with self._lock:
            ckpt = self.get_latest_checkpoint()
            row = self._conn.execute("SELECT policy_json FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            return ckpt.revision, (DieRulePolicy.from_dict(json.loads(row["policy_json"])) if row else DieRulePolicy())

    def get_latest_checkpoint(self) -> ExtrudeCheckpoint:
        with self._lock:
            return self._latest_in_tx()

    def publish_rule_version(self, policy: DieRulePolicy, expected_revision: int) -> tuple[int, DieRulePolicy]:
        now_ms = int(time.time() * 1000)
        digest = policy.policy_digest()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"revision mismatch: expected {expected_revision}, active {current.revision}")
                self._upsert_rule_row(policy, now_ms)
                new_rev = current.revision + 1
                next_ckpt = ExtrudeCheckpoint(
                    revision=new_rev,
                    rule_version=policy.rule_version,
                    policy_digest=digest,
                    weights=current.weights,
                    bias=current.bias,
                    velocity=(0.0,) * len(current.weights),
                    step=current.step,
                    annealing_recommended=current.annealing_recommended,
                    source_batch_id=f"policy:{policy.rule_version}",
                    created_at_ms=now_ms,
                )
                self._insert_checkpoint_row(next_ckpt, new_rev, now_ms)
                self._insert_audit_row(
                    AuditEntry(
                        audit_id=f"audit-policy-{new_rev}",
                        batch_id=next_ckpt.source_batch_id,
                        event_type="policy_publish",
                        revision=new_rev,
                        rule_version=policy.rule_version,
                        max_parity_delta=0.0,
                        quarantined_count=0,
                        annealing_recommended=current.annealing_recommended,
                        status="applied",
                        detail={"policy_digest": digest, "prev_revision": current.revision},
                        created_at_ms=now_ms,
                    ),
                    new_rev,
                    now_ms,
                )
                self._conn.execute("COMMIT")
                return new_rev, policy
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def commit_batch(
        self,
        batch_id: str,
        payload_digest: str,
        expected_revision: int,
        rule_version: str,
        next_checkpoint: ExtrudeCheckpoint,
        audit_entry: AuditEntry | None = None,
    ) -> BatchCommitReceipt:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    if bool(existing["frozen"]):
                        raise WalFrozenError(f"batch {batch_id} is frozen: {existing['freeze_reason']}")
                    if str(existing["payload_digest"]) != payload_digest:
                        raise WalConflictError(f"batch {batch_id} payload digest mismatch")
                    self._conn.execute("COMMIT")
                    return BatchCommitReceipt(
                        batch_id=batch_id,
                        status="deduplicated",
                        revision=int(existing["revision"]),
                        rule_version=str(existing["rule_version"]),
                        policy_digest=str(existing["policy_digest"]),
                        payload_digest=payload_digest,
                        frozen=False,
                        message="idempotent replay returned existing commit",
                    )

                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"optimistic lock conflict: expected {expected_revision}, active {current.revision}")
                if current.rule_version != rule_version:
                    raise WalConflictError(f"rule version mismatch: batch {rule_version}, active {current.rule_version}")

                new_rev = current.revision + 1
                self._conn.execute(
                    "INSERT INTO batch_commits(batch_id, revision, rule_version, policy_digest, payload_digest, "
                    "frozen, freeze_reason, created_at_ms) VALUES (?, ?, ?, ?, ?, 0, '', ?)",
                    (batch_id, new_rev, rule_version, next_checkpoint.policy_digest, payload_digest, now_ms),
                )
                self._insert_checkpoint_row(
                    ExtrudeCheckpoint(
                        revision=new_rev,
                        rule_version=rule_version,
                        policy_digest=next_checkpoint.policy_digest,
                        weights=next_checkpoint.weights,
                        bias=next_checkpoint.bias,
                        velocity=next_checkpoint.velocity,
                        step=next_checkpoint.step,
                        annealing_recommended=next_checkpoint.annealing_recommended,
                        source_batch_id=batch_id,
                        created_at_ms=now_ms,
                    ),
                    new_rev,
                    now_ms,
                )
                if audit_entry is not None:
                    self._insert_audit_row(audit_entry, new_rev, now_ms)
                self._conn.execute("COMMIT")
                return BatchCommitReceipt(
                    batch_id=batch_id,
                    status="committed",
                    revision=new_rev,
                    rule_version=rule_version,
                    policy_digest=next_checkpoint.policy_digest,
                    payload_digest=payload_digest,
                    frozen=False,
                    message="committed batch checkpoint",
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _restore_in_tx(
        self,
        current: ExtrudeCheckpoint,
        target: ExtrudeCheckpoint,
        freeze_op: str,
        freeze_rev: int,
        reason: str,
        event_type: str,
        source_label: str,
        audit_status: str,
        detail: dict[str, Any],
        now_ms: int,
    ) -> ExtrudeCheckpoint:
        self._conn.execute(
            f"UPDATE batch_commits SET frozen = 1, freeze_reason = ? WHERE revision {freeze_op} ?",
            (reason, freeze_rev),
        )
        self._conn.execute("UPDATE die_rule_versions SET is_active = 0")
        self._conn.execute("UPDATE die_rule_versions SET is_active = 1 WHERE rule_version = ?", (target.rule_version,))
        new_rev = current.revision + 1
        restored = ExtrudeCheckpoint(
            revision=new_rev,
            rule_version=target.rule_version,
            policy_digest=target.policy_digest,
            weights=target.weights,
            bias=target.bias,
            velocity=target.velocity,
            step=target.step,
            annealing_recommended=target.annealing_recommended,
            source_batch_id=source_label,
            created_at_ms=now_ms,
        )
        self._insert_checkpoint_row(restored, new_rev, now_ms)
        self._insert_audit_row(
            AuditEntry(
                audit_id=f"audit-{event_type}-{new_rev}",
                batch_id=source_label,
                event_type=event_type,
                revision=new_rev,
                rule_version=target.rule_version,
                max_parity_delta=0.0,
                quarantined_count=0,
                annealing_recommended=target.annealing_recommended,
                status=audit_status,
                detail=detail,
                created_at_ms=now_ms,
            ),
            new_rev,
            now_ms,
        )
        return restored

    def rollback_to_revision(self, target_revision: int, expected_revision: int, reason: str = "policy_rollback") -> ExtrudeCheckpoint:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"rollback conflict: expected {expected_revision}, active {current.revision}")
                target_row = self._conn.execute("SELECT * FROM extrude_checkpoints WHERE revision = ?", (target_revision,)).fetchone()
                if target_row is None:
                    raise WalNotFoundError(f"target revision {target_revision} not found")
                restored = self._restore_in_tx(
                    current,
                    self._row_to_checkpoint(target_row),
                    ">",
                    target_revision,
                    reason,
                    "rollback",
                    f"rollback->{target_revision}",
                    "frozen_superseded",
                    {"target_revision": target_revision, "reason": reason},
                    now_ms,
                )
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_batch(self, batch_id: str, expected_revision: int, reason: str = "late_retraction") -> ExtrudeCheckpoint:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"retract conflict: expected {expected_revision}, active {current.revision}")
                batch_row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if batch_row is None:
                    raise WalNotFoundError(f"batch {batch_id} not found")
                batch_rev = int(batch_row["revision"])
                prior_row = self._conn.execute(
                    "SELECT * FROM extrude_checkpoints WHERE revision < ? ORDER BY revision DESC LIMIT 1", (batch_rev,)
                ).fetchone()
                if prior_row is None:
                    raise WalNotFoundError(f"no prior checkpoint before revision {batch_rev}")
                restored = self._restore_in_tx(
                    current,
                    self._row_to_checkpoint(prior_row),
                    ">=",
                    batch_rev,
                    reason,
                    "retraction",
                    batch_id,
                    "frozen_retracted",
                    {"retracted_revision": batch_rev, "restored_to": int(prior_row["revision"]), "reason": reason},
                    now_ms,
                )
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_audit(self, entry: AuditEntry) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_audit_row(entry, entry.revision, now_ms)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_audits(self, batch_id: str | None = None, limit: int = 50) -> list[AuditEntry]:
        with self._lock:
            if batch_id:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log WHERE batch_id = ? ORDER BY created_at_ms DESC, rowid DESC LIMIT ?",
                    (batch_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log ORDER BY created_at_ms DESC, rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                AuditEntry(
                    audit_id=str(r["audit_id"]),
                    batch_id=str(r["batch_id"]),
                    event_type=str(r["event_type"]),
                    revision=int(r["revision"]),
                    rule_version=str(r["rule_version"]),
                    max_parity_delta=float(r["max_parity_delta"]),
                    quarantined_count=int(r["quarantined_count"]),
                    annealing_recommended=bool(r["annealing_recommended"]),
                    status=str(r["status"]),
                    detail=json.loads(r["detail_json"]),
                    created_at_ms=int(r["created_at_ms"]),
                )
                for r in rows
            ]

    def is_batch_frozen(self, batch_id: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT frozen FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            return bool(row["frozen"]) if row is not None else False

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            rev, policy = self.get_active_policy()
            ckpt = self.get_latest_checkpoint()
            counts = self._conn.execute(
                "SELECT COUNT(*) AS total, SUM(CASE WHEN frozen = 1 THEN 1 ELSE 0 END) AS frozen_cnt FROM batch_commits"
            ).fetchone()
            return {
                "revision": rev,
                "rule_version": policy.rule_version,
                "policy_digest": policy.policy_digest(),
                "policy": policy.to_dict(),
                "checkpoint": ckpt.to_dict(),
                "committed_batch_count": int(counts["total"] or 0),
                "frozen_batch_count": int(counts["frozen_cnt"] or 0),
            }

    # ------------------------------------------------------------------
    # Shadow / canary candidate ledger (isolated from production tables)
    # ------------------------------------------------------------------

    def register_shadow_candidate(
        self,
        candidate_id: str,
        candidate_policy: DieRulePolicy,
        min_trials: int,
        max_trials: int,
        perf_budget_ratio: float,
    ) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        if min_trials <= 0 or max_trials < min_trials:
            raise ShadowCandidateError("require 0 < min_trials <= max_trials")
        if perf_budget_ratio <= 1.0:
            raise ShadowCandidateError("perf_budget_ratio must be > 1.0")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                dup = self._conn.execute(
                    "SELECT candidate_id, status FROM shadow_candidates WHERE candidate_id = ?",
                    (candidate_id,),
                ).fetchone()
                if dup is not None:
                    raise ShadowCandidateError(
                        f"shadow candidate {candidate_id} already registered (status={dup['status']})"
                    )
                active_row = self._conn.execute(
                    "SELECT policy_json FROM die_rule_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                baseline = (
                    DieRulePolicy.from_dict(json.loads(active_row["policy_json"]))
                    if active_row
                    else DieRulePolicy()
                )
                if candidate_policy.rule_version == baseline.rule_version:
                    raise ShadowCandidateError(
                        "candidate rule_version must differ from the active baseline rule_version"
                    )
                self._conn.execute(
                    "INSERT INTO shadow_candidates(candidate_id, rule_version, policy_digest, policy_json, "
                    "baseline_rule_version, baseline_policy_digest, min_trials, max_trials, perf_budget_ratio, "
                    "status, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'observing', ?)",
                    (
                        candidate_id,
                        candidate_policy.rule_version,
                        candidate_policy.policy_digest(),
                        json.dumps(candidate_policy.to_dict()),
                        baseline.rule_version,
                        baseline.policy_digest(),
                        int(min_trials),
                        int(max_trials),
                        float(perf_budget_ratio),
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT")
                return self.get_shadow_candidate(candidate_id)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_shadow_candidate(self, candidate_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_candidates WHERE candidate_id = ?", (candidate_id,)
            ).fetchone()
            if row is None:
                raise WalNotFoundError(f"shadow candidate {candidate_id} not found")
            return self._shadow_candidate_row(row)

    def _shadow_candidate_row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "candidate_id": str(row["candidate_id"]),
            "rule_version": str(row["rule_version"]),
            "policy_digest": str(row["policy_digest"]),
            "policy": DieRulePolicy.from_dict(json.loads(row["policy_json"])),
            "baseline_rule_version": str(row["baseline_rule_version"]),
            "baseline_policy_digest": str(row["baseline_policy_digest"]),
            "min_trials": int(row["min_trials"]),
            "max_trials": int(row["max_trials"]),
            "perf_budget_ratio": float(row["perf_budget_ratio"]),
            "status": str(row["status"]),
            "created_at_ms": int(row["created_at_ms"]),
        }

    def list_shadow_candidates(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM shadow_candidates ORDER BY created_at_ms ASC, candidate_id ASC"
            ).fetchall()
            return [self._shadow_candidate_row(r) for r in rows]

    def _next_shadow_trial_seq(self, candidate_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(trial_seq), 0) AS last_seq FROM shadow_trials WHERE candidate_id = ?",
            (candidate_id,),
        ).fetchone()
        return int(row["last_seq"]) + 1

    def record_shadow_trial(
        self, candidate_id: str, baseline_revision: int, evidence: dict[str, Any]
    ) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cand_row = self._conn.execute(
                    "SELECT * FROM shadow_candidates WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
                if cand_row is None:
                    raise WalNotFoundError(f"shadow candidate {candidate_id} not found")
                if str(cand_row["status"]) != "observing":
                    raise ShadowCandidateError(
                        f"shadow candidate {candidate_id} is no longer observing (status={cand_row['status']})"
                    )
                batch_id = str(evidence["batch_id"])
                dup = self._conn.execute(
                    "SELECT trial_seq FROM shadow_trials WHERE candidate_id = ? AND batch_id = ?",
                    (candidate_id, batch_id),
                ).fetchone()
                if dup is not None:
                    raise ShadowCandidateError(
                        f"shadow trial for batch {batch_id} already recorded (seq={dup['trial_seq']})"
                    )
                trial_count_row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM shadow_trials WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
                if int(trial_count_row["cnt"]) >= int(cand_row["max_trials"]):
                    raise ShadowCandidateError(
                        f"shadow candidate {candidate_id} reached max_trials={cand_row['max_trials']}"
                    )
                trial_seq = self._next_shadow_trial_seq(candidate_id)
                self._conn.execute(
                    "INSERT INTO shadow_trials(candidate_id, trial_seq, batch_id, baseline_revision, "
                    "accepted_count, ground_truth_overheat, baseline_anneal, candidate_anneal, "
                    "baseline_false_alarm, baseline_missed_overheat, candidate_false_alarm, "
                    "candidate_missed_overheat, candidate_parity_passed, candidate_parity_delta, "
                    "weight_max_abs_delta, bias_delta, peak_die_temp_c, elapsed_ratio, memory_ratio, "
                    "detail_json, created_at_ms) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        candidate_id,
                        trial_seq,
                        batch_id,
                        int(baseline_revision),
                        int(evidence["accepted_count"]),
                        int(bool(evidence["ground_truth_overheat"])),
                        int(bool(evidence["baseline_anneal"])),
                        int(bool(evidence["candidate_anneal"])),
                        int(bool(evidence["baseline_false_alarm"])),
                        int(bool(evidence["baseline_missed_overheat"])),
                        int(bool(evidence["candidate_false_alarm"])),
                        int(bool(evidence["candidate_missed_overheat"])),
                        int(bool(evidence["candidate_parity_passed"])),
                        float(evidence["candidate_parity_delta"]),
                        float(evidence["weight_max_abs_delta"]),
                        float(evidence["bias_delta"]),
                        float(evidence["peak_die_temp_c"]),
                        float(evidence["elapsed_ratio"]),
                        float(evidence["memory_ratio"]),
                        json.dumps(evidence.get("detail", {}), sort_keys=True),
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT")
                return self.get_shadow_trial(candidate_id, trial_seq)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_shadow_trial(self, candidate_id: str, trial_seq: int) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE candidate_id = ? AND trial_seq = ?",
                (candidate_id, trial_seq),
            ).fetchone()
            if row is None:
                raise WalNotFoundError(f"shadow trial {candidate_id}#{trial_seq} not found")
            return self._shadow_trial_row(row)

    def _shadow_trial_row(self, row: sqlite3.Row) -> dict[str, Any]:
        keys = (
            "candidate_id",
            "trial_seq",
            "batch_id",
            "baseline_revision",
            "accepted_count",
            "ground_truth_overheat",
            "baseline_anneal",
            "candidate_anneal",
            "baseline_false_alarm",
            "baseline_missed_overheat",
            "candidate_false_alarm",
            "candidate_missed_overheat",
            "candidate_parity_passed",
            "candidate_parity_delta",
            "weight_max_abs_delta",
            "bias_delta",
            "peak_die_temp_c",
            "elapsed_ratio",
            "memory_ratio",
        )
        out = {k: row[k] for k in keys}
        out["detail"] = json.loads(row["detail_json"])
        out["created_at_ms"] = int(row["created_at_ms"])
        return out

    def list_shadow_trials(self, candidate_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE candidate_id = ? ORDER BY trial_seq ASC", (candidate_id,)
            ).fetchall()
            return [self._shadow_trial_row(r) for r in rows]

    def mark_shadow_candidate(
        self, candidate_id: str, status: str, promotion_revision: int | None = None
    ) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT candidate_id FROM shadow_candidates WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
                if row is None:
                    raise WalNotFoundError(f"shadow candidate {candidate_id} not found")
                self._conn.execute(
                    "UPDATE shadow_candidates SET status = ? WHERE candidate_id = ?", (status, candidate_id)
                )
                self._conn.execute(
                    "INSERT INTO shadow_promotions(candidate_id, decision, reason, trial_count, "
                    "promoted_revision, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(candidate_id) DO UPDATE SET decision=excluded.decision, reason=excluded.reason, "
                    "trial_count=excluded.trial_count, promoted_revision=excluded.promoted_revision, "
                    "detail_json=excluded.detail_json, created_at_ms=excluded.created_at_ms",
                    (
                        candidate_id,
                        status,
                        status,
                        self._conn.execute(
                            "SELECT COUNT(*) AS cnt FROM shadow_trials WHERE candidate_id = ?", (candidate_id,)
                        ).fetchone()["cnt"],
                        promotion_revision,
                        json.dumps({"promoted_revision": promotion_revision}, sort_keys=True),
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_shadow_decision(
        self,
        candidate_id: str,
        decision: str,
        reason: str,
        trial_count: int,
        detail: dict[str, Any],
        promoted_revision: int | None = None,
    ) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO shadow_promotions(candidate_id, decision, reason, trial_count, "
                    "promoted_revision, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(candidate_id) DO UPDATE SET decision=excluded.decision, reason=excluded.reason, "
                    "trial_count=excluded.trial_count, promoted_revision=excluded.promoted_revision, "
                    "detail_json=excluded.detail_json, created_at_ms=excluded.created_at_ms",
                    (
                        candidate_id,
                        decision,
                        reason,
                        int(trial_count),
                        promoted_revision,
                        json.dumps(detail, sort_keys=True),
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_shadow_decision(self, candidate_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_promotions WHERE candidate_id = ?", (candidate_id,)
            ).fetchone()
            if row is None:
                return None
            return {
                "candidate_id": str(row["candidate_id"]),
                "decision": str(row["decision"]),
                "reason": str(row["reason"]),
                "trial_count": int(row["trial_count"]),
                "promoted_revision": None if row["promoted_revision"] is None else int(row["promoted_revision"]),
                "detail": json.loads(row["detail_json"]),
                "created_at_ms": int(row["created_at_ms"]),
            }

    def record_shadow_bench(self, candidate_id: str, report: dict[str, Any]) -> None:
        """Persist the authoritative 1000-billet performance/memory budget measurement."""
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cand = self._conn.execute(
                    "SELECT candidate_id FROM shadow_candidates WHERE candidate_id = ?", (candidate_id,)
                ).fetchone()
                if cand is None:
                    raise WalNotFoundError(f"shadow candidate {candidate_id} not found")
                self._conn.execute(
                    "INSERT INTO shadow_benchmarks(candidate_id, items, baseline_elapsed_ms, "
                    "candidate_elapsed_ms, elapsed_ratio, baseline_peak_kb, candidate_peak_kb, memory_ratio, "
                    "perf_budget_ratio, within_budget, repetitions, created_at_ms) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(candidate_id) DO UPDATE SET "
                    "items=excluded.items, baseline_elapsed_ms=excluded.baseline_elapsed_ms, "
                    "candidate_elapsed_ms=excluded.candidate_elapsed_ms, elapsed_ratio=excluded.elapsed_ratio, "
                    "baseline_peak_kb=excluded.baseline_peak_kb, candidate_peak_kb=excluded.candidate_peak_kb, "
                    "memory_ratio=excluded.memory_ratio, perf_budget_ratio=excluded.perf_budget_ratio, "
                    "within_budget=excluded.within_budget, repetitions=excluded.repetitions, "
                    "created_at_ms=excluded.created_at_ms",
                    (
                        candidate_id,
                        int(report["items"]),
                        float(report["baseline_elapsed_ms"]),
                        float(report["candidate_elapsed_ms"]),
                        float(report["elapsed_ratio"]),
                        float(report["baseline_peak_memory_kb"]),
                        float(report["candidate_peak_memory_kb"]),
                        float(report["memory_ratio"]),
                        float(report["perf_budget_ratio"]),
                        int(bool(report["within_budget"])),
                        int(report["repetitions"]),
                        now_ms,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_shadow_bench(self, candidate_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_benchmarks WHERE candidate_id = ?", (candidate_id,)
            ).fetchone()
            if row is None:
                return None
            return {
                "candidate_id": str(row["candidate_id"]),
                "items": int(row["items"]),
                "baseline_elapsed_ms": float(row["baseline_elapsed_ms"]),
                "candidate_elapsed_ms": float(row["candidate_elapsed_ms"]),
                "elapsed_ratio": float(row["elapsed_ratio"]),
                "baseline_peak_kb": float(row["baseline_peak_kb"]),
                "candidate_peak_kb": float(row["candidate_peak_kb"]),
                "memory_ratio": float(row["memory_ratio"]),
                "perf_budget_ratio": float(row["perf_budget_ratio"]),
                "within_budget": bool(row["within_budget"]),
                "repetitions": int(row["repetitions"]),
                "created_at_ms": int(row["created_at_ms"]),
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
