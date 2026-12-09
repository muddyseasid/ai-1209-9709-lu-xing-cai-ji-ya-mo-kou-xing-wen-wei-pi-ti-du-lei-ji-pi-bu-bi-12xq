from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from extrude_die_align.billet_batch_in.contracts import BilletObservation
from extrude_die_align.billet_bench_fuzz.service import ExtrudePipelineRunner
from extrude_die_align.die_check_audit.service import DieCheckAuditService
from extrude_die_align.extrude_state_wal.contracts import (
    DieRulePolicy,
    ShadowCandidateError,
    WalConflictError,
    WalFrozenError,
    WalNotFoundError,
)
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
from extrude_die_align.policy_shadow_switch import CutoverGates, PolicyShadowSwitchService

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL store check"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/v1/extrude/state", "summary": "Active rule version, weights, and annealing state"},
    {"method": "POST", "path": "/api/v1/extrude/batches", "summary": "Submit billet micro-batch for alignment and commit"},
    {"method": "POST", "path": "/api/v1/extrude/policies/rollback", "summary": "Rollback checkpoint revision or retract batch"},
    {"method": "GET", "path": "/api/v1/extrude/audit", "summary": "Query parity reconciliation and rollback audit trail"},
    {"method": "POST", "path": "/api/v1/extrude/shadow/candidates", "summary": "Register a candidate rule revision for shadow trials"},
    {"method": "GET", "path": "/api/v1/extrude/shadow/candidates", "summary": "List shadow candidates and their lifecycle status"},
    {"method": "GET", "path": "/api/v1/extrude/shadow/candidates/{candidate_id}", "summary": "Get one shadow candidate with trial evidence and cutover decision"},
    {"method": "POST", "path": "/api/v1/extrude/shadow/trials", "summary": "Dry-run a batch against baseline and candidate without touching production results"},
    {"method": "POST", "path": "/api/v1/extrude/shadow/cutover", "summary": "Evaluate evidence and automatically switch or reject the candidate"},
    {"method": "POST", "path": "/api/v1/extrude/shadow/bench", "summary": "1000-billet shadow performance and memory budget benchmark"},
)


def load_default_policy(config_path: Path | None = None) -> DieRulePolicy:
    target = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    if target.is_file():
        return DieRulePolicy.from_dict(json.loads(target.read_text(encoding="utf-8")))
    return DieRulePolicy()


class ExtrudeApiApp:
    """In-process HTTP router and dispatcher for extrusion die alignment endpoints."""

    def __init__(self, wal_service: ExtrudeStateWalService | None = None) -> None:
        if wal_service is None:
            db_path = os.environ.get("EXTRUDE_DB_PATH", ":memory:")
            wal_service = ExtrudeStateWalService(db_path)
            wal_service.initialize(load_default_policy())
        self.wal = wal_service
        self.runner = ExtrudePipelineRunner(self.wal)
        self.audit = DieCheckAuditService()
        self.shadow = PolicyShadowSwitchService(self.wal, self.runner)

    def _parse_body(self, raw_body: bytes | dict[str, Any] | None) -> dict[str, Any]:
        if raw_body is None:
            return {}
        if isinstance(raw_body, dict):
            return raw_body
        text = raw_body.decode("utf-8").strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def dispatch(
        self, method: str, target: str, raw_body: bytes | dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        parsed_url = urlparse(target)
        path = parsed_url.path
        query = parse_qs(parsed_url.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            snap = self.wal.get_state_snapshot()
            return 200, {
                "status": "ok",
                "service": "extrude_die_align",
                "revision": snap["revision"],
                "rule_version": snap["rule_version"],
            }

        if upper_method == "GET" and path == "/routes":
            return 200, {"routes": list(API_ROUTES)}

        if upper_method == "GET" and path == "/api/v1/extrude/state":
            return 200, self.wal.get_state_snapshot()

        if upper_method == "GET" and path == "/api/v1/extrude/audit":
            batch_id = query.get("batch_id", [None])[0]
            try:
                limit = max(1, min(500, int(query.get("limit", ["50"])[0])))
            except ValueError:
                return 400, {"error": "invalid_limit"}
            entries = self.audit.fetch_audit_history(self.wal, batch_id=batch_id, limit=limit)
            return 200, {"audits": entries, "count": len(entries)}

        if upper_method == "POST" and path == "/api/v1/extrude/batches":
            return self._handle_post_batch(raw_body)

        if upper_method == "POST" and path == "/api/v1/extrude/policies/rollback":
            return self._handle_post_rollback(raw_body)

        if upper_method == "POST" and path == "/api/v1/extrude/shadow/candidates":
            return self._handle_shadow_register(raw_body)

        if upper_method == "GET" and path == "/api/v1/extrude/shadow/candidates":
            return 200, {"candidates": self.wal.list_shadow_candidates()}

        if upper_method == "GET" and path.startswith("/api/v1/extrude/shadow/candidates/"):
            candidate_id = path.rsplit("/", 1)[1]
            return self._handle_shadow_get(candidate_id)

        if upper_method == "POST" and path == "/api/v1/extrude/shadow/trials":
            return self._handle_shadow_trial(raw_body)

        if upper_method == "POST" and path == "/api/v1/extrude/shadow/cutover":
            return self._handle_shadow_cutover(raw_body)

        if upper_method == "POST" and path == "/api/v1/extrude/shadow/bench":
            return self._handle_shadow_bench(raw_body)

        return 404, {"error": "not_found", "method": upper_method, "path": path}

    def _handle_post_batch(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            batch_id = str(payload["batch_id"])
            expected_revision = int(payload["expected_revision"])
            active_rev, active_policy = self.wal.get_active_policy()
            rule_version = str(payload.get("rule_version") or active_policy.rule_version)
            window_start_ms = int(payload["window_start_ms"])
            window_end_ms = int(payload["window_end_ms"])
            micro_batch_size = int(payload.get("micro_batch_size", 32))
            shadow_candidate_id = payload.get("shadow_candidate_id")
            raw_records = payload.get("records")
            if not isinstance(raw_records, list):
                raise ValueError("records must be a list")
            observations = [BilletObservation.from_dict(item) for item in raw_records]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_batch_payload", "detail": str(exc)}

        try:
            outcome = self.runner.run_batch(
                batch_id=batch_id,
                raw_records=observations,
                expected_revision=expected_revision,
                rule_version=rule_version,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                micro_batch_size=micro_batch_size,
                commit=True,
            )
        except WalFrozenError as exc:
            return 409, {"error": "batch_frozen", "detail": str(exc)}
        except WalConflictError as exc:
            return 409, {"error": "revision_or_policy_conflict", "detail": str(exc)}
        except ValueError as exc:
            return 400, {"error": "invalid_batch_window", "detail": str(exc)}

        response = {
            "batch_id": outcome.batch_id,
            "status": outcome.receipt.status,
            "revision": outcome.receipt.revision,
            "rule_version": outcome.receipt.rule_version,
            "policy_digest": outcome.receipt.policy_digest,
            "weights": list(outcome.step_result.next_state.weights),
            "bias": outcome.step_result.next_state.bias,
            "step": outcome.step_result.next_state.step,
            "rejected_future_count": outcome.ingestion.rejected_future_count,
            "rejected_expired_count": outcome.ingestion.rejected_expired_count,
            "sentinel_isolated_count": outcome.zone_stats.sentinel_isolated_count,
            "padding_masked_count": outcome.zone_stats.padding_masked_count,
            "quarantined_count": outcome.gate_decision.quarantined_count,
            "long_tail_count": outcome.gate_decision.long_tail_count,
            "annealing_recommended": outcome.gate_decision.annealing_recommended,
            "risk_level": outcome.gate_decision.risk_level,
            "max_parity_delta": outcome.parity_summary.max_weight_delta,
            "parity_passed": outcome.parity_summary.parity_passed,
        }

        # Optional at-the-entry shadow comparison: records a candidate trial but never changes
        # the production commit above. A shadow failure must not fail the committed batch.
        if shadow_candidate_id:
            try:
                comparison, stored = self.shadow.run_shadow_trial(
                    candidate_id=str(shadow_candidate_id),
                    batch_id=f"shadow:{batch_id}",
                    raw_records=observations,
                    window_start_ms=window_start_ms,
                    window_end_ms=window_end_ms,
                )
                response["shadow_comparison"] = self._comparison_payload(comparison, stored)
            except (ShadowCandidateError, WalConflictError, WalNotFoundError) as exc:
                response["shadow_comparison"] = {"skipped": True, "detail": str(exc)}

        return 200, response

    def _handle_post_rollback(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            expected_revision = int(payload["expected_revision"])
            reason = str(payload.get("reason", "api_rollback"))
            target_revision = payload.get("target_revision")
            retract_batch_id = payload.get("retract_batch_id")
            if target_revision is None and not retract_batch_id:
                raise ValueError("either target_revision or retract_batch_id is required")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_rollback_payload", "detail": str(exc)}

        try:
            if retract_batch_id:
                ckpt = self.wal.retract_batch(
                    batch_id=str(retract_batch_id),
                    expected_revision=expected_revision,
                    reason=reason,
                )
            else:
                ckpt = self.wal.rollback_to_revision(
                    target_revision=int(target_revision),
                    expected_revision=expected_revision,
                    reason=reason,
                )
        except WalNotFoundError as exc:
            return 404, {"error": "target_not_found", "detail": str(exc)}
        except WalConflictError as exc:
            return 409, {"error": "revision_conflict", "detail": str(exc)}

        snap = self.wal.get_state_snapshot()
        return 200, {
            "status": "rolled_back",
            "revision": ckpt.revision,
            "rule_version": ckpt.rule_version,
            "checkpoint": ckpt.to_dict(),
            "frozen_batch_count": snap["frozen_batch_count"],
        }

    # ------------------------------------------------------------------
    # Shadow / canary endpoints (never mutate production checkpoints)
    # ------------------------------------------------------------------

    def _comparison_payload(self, comparison, stored: dict[str, Any]) -> dict[str, Any]:
        base = comparison.baseline
        cand = comparison.candidate
        return {
            "candidate_id": stored["candidate_id"],
            "trial_seq": stored["trial_seq"],
            "batch_id": comparison.batch_id,
            "baseline_revision": comparison.baseline_revision,
            "accepted_count": comparison.accepted_count,
            "ground_truth": {
                "overheat": comparison.ground_truth_overheat,
                "peak_exit_temp_c": round(comparison.ground_truth_peak_exit_c, 3),
                "source": comparison.ground_truth_source,
            },
            "baseline": {
                "rule_version": base.rule_version,
                "annealing_recommended": base.anneal,
                "risk_level": base.gate.risk_level,
                "false_alarm": comparison.baseline_false_alarm,
                "missed_overheat": comparison.baseline_missed_overheat,
                "parity_passed": base.parity_passed,
                "parity_delta": base.parity_delta,
                "weights": list(base.weights),
                "bias": base.bias,
            },
            "candidate": {
                "rule_version": cand.rule_version,
                "annealing_recommended": cand.anneal,
                "risk_level": cand.gate.risk_level,
                "false_alarm": comparison.candidate_false_alarm,
                "missed_overheat": comparison.candidate_missed_overheat,
                "parity_passed": cand.parity_passed,
                "parity_delta": cand.parity_delta,
                "weights": list(cand.weights),
                "bias": cand.bias,
            },
            "compensation_delta": {
                "cross_weight_max_abs_delta": comparison.cross_weight_max_abs_delta,
                "cross_bias_delta": comparison.cross_bias_delta,
            },
            "performance": {
                "elapsed_ratio": round(comparison.elapsed_ratio, 3),
                "memory_ratio": round(comparison.memory_ratio, 3),
                "perf_budget_ratio": comparison.perf_budget_ratio,
                "note": "observational per-trial timing; authoritative gate uses /shadow/bench",
            },
        }

    def _handle_shadow_register(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            candidate_id = str(payload["candidate_id"])
            policy = DieRulePolicy.from_dict(payload["policy"])
            gates = CutoverGates.from_dict(payload.get("gates"))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_shadow_candidate_payload", "detail": str(exc)}

        try:
            row = self.shadow.register_candidate(candidate_id, policy, gates)
        except ShadowCandidateError as exc:
            return 409, {"error": "shadow_candidate_conflict", "detail": str(exc)}
        return 200, {
            "candidate_id": row["candidate_id"],
            "status": row["status"],
            "rule_version": row["rule_version"],
            "policy_digest": row["policy_digest"],
            "baseline_rule_version": row["baseline_rule_version"],
            "min_trials": row["min_trials"],
            "max_trials": row["max_trials"],
            "perf_budget_ratio": row["perf_budget_ratio"],
        }

    def _handle_shadow_get(self, candidate_id: str) -> tuple[int, dict[str, Any]]:
        try:
            candidate = self.wal.get_shadow_candidate(candidate_id)
        except WalNotFoundError as exc:
            return 404, {"error": "candidate_not_found", "detail": str(exc)}
        trials = self.wal.list_shadow_trials(candidate_id)
        decision = self.wal.get_shadow_decision(candidate_id)
        summary = self.shadow.summarize(candidate_id).to_dict()
        return 200, {
            "candidate_id": candidate_id,
            "status": candidate["status"],
            "rule_version": candidate["rule_version"],
            "policy_digest": candidate["policy_digest"],
            "baseline_rule_version": candidate["baseline_rule_version"],
            "summary": summary,
            "trials": trials,
            "decision": decision,
        }

    def _handle_shadow_trial(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            candidate_id = str(payload["candidate_id"])
            batch_id = str(payload["batch_id"])
            window_start_ms = int(payload["window_start_ms"])
            window_end_ms = int(payload["window_end_ms"])
            raw_records = payload.get("records")
            if not isinstance(raw_records, list):
                raise ValueError("records must be a list")
            observations = [BilletObservation.from_dict(item) for item in raw_records]
            auto_cutover = bool(payload.get("auto_cutover", False))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_shadow_trial_payload", "detail": str(exc)}

        try:
            comparison, stored = self.shadow.run_shadow_trial(
                candidate_id=candidate_id,
                batch_id=batch_id,
                raw_records=observations,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
            )
        except WalNotFoundError as exc:
            return 404, {"error": "candidate_not_found", "detail": str(exc)}
        except ShadowCandidateError as exc:
            return 409, {"error": "shadow_trial_conflict", "detail": str(exc)}
        except WalConflictError as exc:
            return 409, {"error": "baseline_drift_conflict", "detail": str(exc)}

        body = self._comparison_payload(comparison, stored)
        if auto_cutover:
            body["cutover"] = self.shadow.maybe_auto_cutover(candidate_id).to_dict()
        return 200, body

    def _handle_shadow_cutover(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            candidate_id = str(payload["candidate_id"])
            auto_promote = bool(payload.get("auto_promote", True))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_cutover_payload", "detail": str(exc)}
        try:
            decision = self.shadow.evaluate_cutover(candidate_id, auto_promote=auto_promote)
        except WalNotFoundError as exc:
            return 404, {"error": "candidate_not_found", "detail": str(exc)}
        except WalConflictError as exc:
            return 409, {"error": "revision_conflict", "detail": str(exc)}
        return 200, decision.to_dict()

    def _handle_shadow_bench(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            candidate_id = str(payload["candidate_id"])
            items = int(payload.get("items", 1000))
            repetitions = int(payload.get("repetitions", 3))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_shadow_bench_payload", "detail": str(exc)}
        try:
            report = self.shadow.run_shadow_bench(
                candidate_id, items=items, repetitions=repetitions
            )
        except WalNotFoundError as exc:
            return 404, {"error": "candidate_not_found", "detail": str(exc)}
        return 200, report.to_dict()


def create_http_server(
    host: str = "0.0.0.0", port: int = 8000, db_path: str | None = None
) -> tuple[ThreadingHTTPServer, ExtrudeApiApp]:
    resolved_db = db_path or os.environ.get("EXTRUDE_DB_PATH", ":memory:")
    wal = ExtrudeStateWalService(resolved_db)
    wal.initialize(load_default_policy())
    app = ExtrudeApiApp(wal)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, body = app.dispatch("POST", self.path, raw)
            self._send_json(status, body)

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, app
