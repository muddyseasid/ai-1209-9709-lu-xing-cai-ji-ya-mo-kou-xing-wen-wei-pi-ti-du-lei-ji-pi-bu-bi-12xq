from __future__ import annotations

import time
import tracemalloc
from statistics import median
from typing import Sequence

from extrude_die_align.billet_batch_in.contracts import BilletObservation
from extrude_die_align.billet_bench_fuzz.service import (
    BilletBenchFuzzService,
    ExtrudePipelineRunner,
)
from extrude_die_align.extrude_state_wal.contracts import (
    DieRulePolicy,
    ExtrudeCheckpoint,
    WalConflictError,
)
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
from extrude_die_align.profile_temp_accum.contracts import MomentumAccumState
from extrude_die_align.ram_padding_zero.contracts import MaskedBilletSlot
from extrude_die_align.tearing_risk_gate.service import TearingRiskGateService

from .contracts import (
    CutoverDecision,
    CutoverGates,
    ShadowBenchReport,
    ShadowComparison,
    ShadowPolicyRun,
    ShadowTrialSummary,
)


class PolicyShadowSwitchService:
    """Runs a candidate compensation rule revision in shadow against the active baseline.

    Shadow trials never touch production checkpoint/batch tables. Every candidate result is
    derived from a read-only snapshot of the active checkpoint plus the same batch input, so
    concurrent production commits cannot be altered by, nor interfere with, a trial run.
    """

    def __init__(
        self,
        wal_service: ExtrudeStateWalService,
        runner: ExtrudePipelineRunner | None = None,
        micro_batch_size: int = 32,
    ) -> None:
        self.wal = wal_service
        self.runner = runner or ExtrudePipelineRunner(wal_service)
        self.gate = TearingRiskGateService()
        self.micro_batch_size = max(1, int(micro_batch_size))

    # ------------------------------------------------------------------
    # Candidate lifecycle
    # ------------------------------------------------------------------

    def register_candidate(
        self,
        candidate_id: str,
        candidate_policy: DieRulePolicy,
        gates: CutoverGates | None = None,
    ) -> dict[str, Any]:
        cfg = gates or CutoverGates()
        return self.wal.register_shadow_candidate(
            candidate_id=candidate_id,
            candidate_policy=candidate_policy,
            min_trials=cfg.min_trials,
            max_trials=cfg.max_trials,
            perf_budget_ratio=cfg.perf_budget_ratio,
        )

    def cancel_candidate(self, candidate_id: str, reason: str = "operator_cancelled") -> dict[str, Any]:
        candidate = self.wal.get_shadow_candidate(candidate_id)
        trials = self.wal.list_shadow_trials(candidate_id)
        self.wal.record_shadow_decision(
            candidate_id=candidate_id,
            decision="cancelled",
            reason=reason,
            trial_count=len(trials),
            detail={"candidate_rule_version": candidate["rule_version"]},
        )
        self.wal.mark_shadow_candidate(candidate_id, "cancelled")
        return self.wal.get_shadow_candidate(candidate_id)

    # ------------------------------------------------------------------
    # Ground-truth overheat label from physical measurements only
    # ------------------------------------------------------------------

    def ground_truth_overheat(
        self, records: Sequence[BilletObservation], baseline_policy: DieRulePolicy
    ) -> tuple[bool, float]:
        """Label physical overheat from measured bearing temp + measured exit rise.

        The label deliberately excludes model predictions, so it is independent of either
        rule revision and can be used to score both versions' annealing alerts fairly.
        """
        peak_exit = 0.0
        for rec in records:
            if rec.is_padding:
                continue
            measured_exit = float(rec.die_bearing_temp_c) + max(0.0, float(rec.exit_temp_rise_c))
            if measured_exit > peak_exit:
                peak_exit = measured_exit
        return peak_exit >= float(baseline_policy.anneal_trigger_c), peak_exit

    # ------------------------------------------------------------------
    # Single-policy execution (functional + chunk/whole-batch parity)
    # ------------------------------------------------------------------

    def _initial_state(
        self, checkpoint: ExtrudeCheckpoint, policy: DieRulePolicy
    ) -> tuple[MomentumAccumState, bool]:
        return self.runner.accumulator.state_from_checkpoint(checkpoint, policy)

    def _execute_policy(
        self,
        batch_id: str,
        accepted: Sequence[BilletObservation],
        policy: DieRulePolicy,
        start_state: MomentumAccumState,
        window_start_ms: int,
        window_end_ms: int,
        expected_revision: int,
    ) -> tuple[ShadowPolicyRun, list[MaskedBilletSlot]]:
        # Chunked/micro-batch path (production-equivalent ingestion shape).
        ingestion, _zone_stats, norm_slots, step_res = self.runner._run_stateless_step(
            batch_id,
            accepted,
            policy,
            start_state,
            window_start_ms,
            window_end_ms,
            self.micro_batch_size,
            policy.num_shards,
            True,
            True,
        )
        # Whole-batch reference path on the identical accepted records.
        full_size = max(1, len(accepted))
        _ing, _zs, _ns, ref_step = self.runner._run_stateless_step(
            f"{batch_id}-whole",
            accepted,
            policy,
            start_state,
            window_start_ms,
            window_end_ms,
            full_size,
            1,
            False,
            True,
        )

        gate_decision = self.gate.evaluate_slots(
            batch_id=batch_id,
            slots=norm_slots,
            step_result=step_res,
            policy=policy,
            expected_revision=expected_revision,
            wal_service=None,
        )

        weight_delta = max(
            (abs(a - b) for a, b in zip(step_res.next_state.weights, ref_step.next_state.weights)),
            default=0.0,
        )
        bias_delta = abs(step_res.next_state.bias - ref_step.next_state.bias)
        parity_delta = max(weight_delta, bias_delta)
        parity_passed = (
            parity_delta <= policy.max_parity_delta
            and step_res.next_state.rule_version == policy.rule_version
        )

        run = ShadowPolicyRun(
            rule_version=policy.rule_version,
            policy_digest=policy.policy_digest(),
            step_rule_version=step_res.next_state.rule_version,
            weight_max_abs_delta=weight_delta,
            bias_delta=bias_delta,
            parity_passed=parity_passed,
            parity_delta=parity_delta,
            gate=gate_decision,
            anneal=gate_decision.annealing_recommended,
            peak_die_temp_c=gate_decision.peak_die_temp_c,
            accepted_count=len(accepted),
            quarantined_count=gate_decision.quarantined_count,
            long_tail_count=gate_decision.long_tail_count,
            masked_count=gate_decision.masked_count,
            weights=step_res.next_state.weights,
            bias=step_res.next_state.bias,
        )
        return run, norm_slots

    def _measure_policy(
        self,
        accepted: Sequence[BilletObservation],
        policy: DieRulePolicy,
        start_state: MomentumAccumState,
        window_start_ms: int,
        window_end_ms: int,
        repetitions: int = 3,
    ) -> tuple[float, float]:
        """Return (median elapsed_ms, peak_alloc_kb) for one stateless step under the policy."""
        reps = max(1, int(repetitions))
        # Warm-up so first-run allocation/import noise does not skew the timing ratio.
        self.runner._run_stateless_step(
            "measure-warmup",
            accepted,
            policy,
            start_state,
            window_start_ms,
            window_end_ms,
            self.micro_batch_size,
            policy.num_shards,
            True,
            True,
        )
        elapsed_samples: list[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            self.runner._run_stateless_step(
                "measure",
                accepted,
                policy,
                start_state,
                window_start_ms,
                window_end_ms,
                self.micro_batch_size,
                policy.num_shards,
                True,
                True,
            )
            elapsed_samples.append((time.perf_counter() - t0) * 1000.0)

        tracemalloc.start()
        self.runner._run_stateless_step(
            "measure-mem",
            accepted,
            policy,
            start_state,
            window_start_ms,
            window_end_ms,
            self.micro_batch_size,
            policy.num_shards,
            True,
            True,
        )
        _current, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return median(elapsed_samples), peak_bytes / 1024.0

    # ------------------------------------------------------------------
    # Side-by-side comparison on one batch (read-only against production)
    # ------------------------------------------------------------------

    def compare_batch(
        self,
        candidate_id: str,
        batch_id: str,
        raw_records: Sequence[BilletObservation],
        window_start_ms: int,
        window_end_ms: int,
    ) -> ShadowComparison:
        candidate_row = self.wal.get_shadow_candidate(candidate_id)
        if candidate_row["status"] != "observing":
            raise RuntimeError(
                f"candidate {candidate_id} is not observing (status={candidate_row['status']})"
            )
        candidate_policy: DieRulePolicy = candidate_row["policy"]

        # Read-only snapshot of production state. Nothing here mutates checkpoint/batch tables.
        baseline_revision, baseline_policy = self.wal.get_active_policy()
        checkpoint = self.wal.get_latest_checkpoint()
        if baseline_policy.rule_version != candidate_row["baseline_rule_version"]:
            raise WalConflictError(
                f"active baseline drifted to {baseline_policy.rule_version}; "
                f"candidate was registered against {candidate_row['baseline_rule_version']}"
            )

        # Shared, deterministic batch entry so both revisions score the exact same samples.
        ingestion = self.runner.ingestor.ingest_batch(
            batch_id,
            raw_records,
            window_start_ms,
            window_end_ms,
            allow_late_ms=baseline_policy.allow_late_ms,
            micro_batch_size=self.micro_batch_size,
            num_shards=baseline_policy.num_shards,
            pad_to_full=True,
            sort_canonical=True,
        )
        accepted = ingestion.accepted

        baseline_state, _ = self._initial_state(checkpoint, baseline_policy)
        candidate_state, candidate_reset = self._initial_state(checkpoint, candidate_policy)

        baseline_run, _ = self._execute_policy(
            batch_id, accepted, baseline_policy, baseline_state,
            window_start_ms, window_end_ms, baseline_revision,
        )
        candidate_run, _ = self._execute_policy(
            batch_id, accepted, candidate_policy, candidate_state,
            window_start_ms, window_end_ms, baseline_revision,
        )

        overheat, peak_exit = self.ground_truth_overheat(accepted, baseline_policy)
        baseline_fa = baseline_run.anneal and not overheat
        baseline_miss = (not baseline_run.anneal) and overheat
        candidate_fa = candidate_run.anneal and not overheat
        candidate_miss = (not candidate_run.anneal) and overheat

        cross_w = max(
            (abs(a - b) for a, b in zip(baseline_run.weights, candidate_run.weights)),
            default=0.0,
        )
        cross_b = abs(baseline_run.bias - candidate_run.bias)

        # Per-trial timing is observational only. The authoritative performance gate is the
        # dedicated warmed, median-of-repetitions 1000-billet benchmark (run_shadow_bench).
        base_ms, base_kb = self._measure_policy(
            accepted, baseline_policy, baseline_state, window_start_ms, window_end_ms
        )
        cand_ms, cand_kb = self._measure_policy(
            accepted, candidate_policy, candidate_state, window_start_ms, window_end_ms
        )
        elapsed_ratio = cand_ms / max(base_ms, 1e-9)
        memory_ratio = cand_kb / max(base_kb, 1e-9)

        comparison = ShadowComparison(
            batch_id=batch_id,
            baseline_revision=baseline_revision,
            accepted_count=len(accepted),
            ground_truth_overheat=overheat,
            ground_truth_peak_exit_c=peak_exit,
            ground_truth_source="measured_die_bearing_plus_measured_exit_rise",
            baseline=baseline_run,
            candidate=candidate_run,
            baseline_false_alarm=baseline_fa,
            baseline_missed_overheat=baseline_miss,
            candidate_false_alarm=candidate_fa,
            candidate_missed_overheat=candidate_miss,
            cross_weight_max_abs_delta=cross_w,
            cross_bias_delta=cross_b,
            elapsed_ratio=elapsed_ratio,
            memory_ratio=memory_ratio,
            perf_budget_ratio=float(candidate_row["perf_budget_ratio"]),
            window_ms=(window_start_ms, window_end_ms),
        )
        # Surface the candidate momentum reset for observability (version switch semantics).
        comparison.to_evidence()["detail"]["candidate_momentum_reset"] = candidate_reset
        return comparison

    def record_trial(self, candidate_id: str, comparison: ShadowComparison) -> dict[str, Any]:
        evidence = comparison.to_evidence()
        return self.wal.record_shadow_trial(
            candidate_id=candidate_id,
            baseline_revision=comparison.baseline_revision,
            evidence=evidence,
        )

    def run_shadow_trial(
        self,
        candidate_id: str,
        batch_id: str,
        raw_records: Sequence[BilletObservation],
        window_start_ms: int,
        window_end_ms: int,
    ) -> tuple[ShadowComparison, dict[str, Any]]:
        comparison = self.compare_batch(
            candidate_id, batch_id, raw_records, window_start_ms, window_end_ms
        )
        stored = self.record_trial(candidate_id, comparison)
        return comparison, stored

    # ------------------------------------------------------------------
    # Aggregation and automatic cutover timing
    # ------------------------------------------------------------------

    def summarize(self, candidate_id: str) -> ShadowTrialSummary:
        candidate = self.wal.get_shadow_candidate(candidate_id)
        rows = self.wal.list_shadow_trials(candidate_id)
        overheat = sum(1 for r in rows if r["ground_truth_overheat"])
        b_fa = sum(1 for r in rows if r["baseline_false_alarm"])
        c_fa = sum(1 for r in rows if r["candidate_false_alarm"])
        b_miss = sum(1 for r in rows if r["baseline_missed_overheat"])
        c_miss = sum(1 for r in rows if r["candidate_missed_overheat"])
        parity_fail = sum(1 for r in rows if not r["candidate_parity_passed"])
        worst_parity = max((r["candidate_parity_delta"] for r in rows), default=0.0)
        max_elapsed = max((r["elapsed_ratio"] for r in rows), default=0.0)
        max_mem = max((r["memory_ratio"] for r in rows), default=0.0)

        # Authoritative performance gate comes from the dedicated 1000-billet benchmark.
        bench = self.wal.get_shadow_bench(candidate_id)
        if bench is None:
            perf_failures = 0
            all_perf_ok = False
            bench_elapsed = 0.0
            bench_mem = 0.0
        else:
            all_perf_ok = bool(bench["within_budget"])
            perf_failures = 0 if all_perf_ok else 1
            bench_elapsed = float(bench["elapsed_ratio"])
            bench_mem = float(bench["memory_ratio"])
        return ShadowTrialSummary(
            candidate_id=candidate_id,
            trial_count=len(rows),
            min_trials=int(candidate["min_trials"]),
            max_trials=int(candidate["max_trials"]),
            overheat_events=overheat,
            baseline_false_alarms=b_fa,
            candidate_false_alarms=c_fa,
            baseline_missed_overheats=b_miss,
            candidate_missed_overheats=c_miss,
            candidate_parity_failures=parity_fail,
            perf_budget_failures=perf_failures,
            max_elapsed_ratio=max(max_elapsed, bench_elapsed),
            max_memory_ratio=max(max_mem, bench_mem),
            worst_parity_delta=worst_parity,
            all_candidate_parity_passed=parity_fail == 0,
            all_perf_budget_ok=all_perf_ok,
        )

    def evaluate_cutover(
        self, candidate_id: str, auto_promote: bool = False
    ) -> CutoverDecision:
        candidate = self.wal.get_shadow_candidate(candidate_id)
        gates = CutoverGates(
            min_trials=int(candidate["min_trials"]),
            max_trials=int(candidate["max_trials"]),
            perf_budget_ratio=float(candidate["perf_budget_ratio"]),
        )
        summary = self.summarize(candidate_id)
        bench = self.wal.get_shadow_bench(candidate_id)
        failures: list[str] = []

        # Hard safety gates: any single violation disqualifies the candidate immediately.
        if summary.candidate_missed_overheats > gates.max_candidate_missed_overheats:
            failures.append("safety_missed_overheat")
        if not summary.all_candidate_parity_passed:
            failures.append("candidate_parity_failure")
        if bench is not None and not summary.all_perf_budget_ok:
            failures.append("perf_budget_exceeded")
        if (
            gates.candidate_false_alarms_must_not_exceed_baseline
            and summary.candidate_false_alarms > summary.baseline_false_alarms
        ):
            failures.append("false_alarm_regression")

        if failures:
            decision = "rejected"
            reason = "hard_gate_failed:" + ",".join(failures)
            promoted_revision = None
            if auto_promote:
                self.wal.record_shadow_decision(
                    candidate_id, decision, reason, summary.trial_count, summary.to_dict()
                )
                self.wal.mark_shadow_candidate(candidate_id, "rejected")
            return CutoverDecision(
                candidate_id, candidate["rule_version"], decision, reason, gates,
                summary, promoted_revision, tuple(failures),
            )

        # Insufficient evidence: keep shadowing (do not switch too early).
        if summary.trial_count < gates.min_trials:
            return CutoverDecision(
                candidate_id, candidate["rule_version"], "observing",
                "insufficient_trials", gates, summary, None, tuple(failures),
            )
        if gates.require_overheat_event and summary.overheat_events == 0:
            return CutoverDecision(
                candidate_id, candidate["rule_version"], "observing",
                "insufficient_overheat_evidence", gates, summary, None, tuple(failures),
            )
        if bench is None:
            return CutoverDecision(
                candidate_id, candidate["rule_version"], "observing",
                "awaiting_perf_benchmark", gates, summary, None, tuple(failures),
            )

        # Minimum evidence reached and every hard gate passed -> the system decides to switch.
        if auto_promote:
            candidate_policy: DieRulePolicy = candidate["policy"]
            promoted_revision, _ = self.wal.publish_rule_version(
                candidate_policy, expected_revision=self.wal.get_latest_checkpoint().revision
            )
            self.wal.record_shadow_decision(
                candidate_id, "promoted", "all_gates_satisfied", summary.trial_count,
                summary.to_dict(), promoted_revision=promoted_revision,
            )
            self.wal.mark_shadow_candidate(candidate_id, "promoted", promoted_revision)
            return CutoverDecision(
                candidate_id, candidate["rule_version"], "promoted", "all_gates_satisfied",
                gates, summary, promoted_revision, tuple(failures),
            )
        return CutoverDecision(
            candidate_id, candidate["rule_version"], "ready_to_promote",
            "all_gates_satisfied", gates, summary, None, tuple(failures),
        )

    def maybe_auto_cutover(self, candidate_id: str) -> CutoverDecision:
        """Called after each trial; promotes or rejects automatically when confidence allows."""
        return self.evaluate_cutover(candidate_id, auto_promote=True)

    # ------------------------------------------------------------------
    # Dedicated 1000-billet performance budget benchmark
    # ------------------------------------------------------------------

    def run_shadow_bench(
        self,
        candidate_id: str,
        items: int = 1000,
        repetitions: int = 3,
        seed: int = 202,
    ) -> ShadowBenchReport:
        candidate = self.wal.get_shadow_candidate(candidate_id)
        candidate_policy: DieRulePolicy = candidate["policy"]
        _, baseline_policy = self.wal.get_active_policy()
        checkpoint = self.wal.get_latest_checkpoint()

        base_state, _ = self._initial_state(checkpoint, baseline_policy)
        cand_state, _ = self._initial_state(checkpoint, candidate_policy)

        fuzz = BilletBenchFuzzService()
        records = fuzz.generate_synthetic_billets(items, seed=seed)
        ts0, ts1 = 1_700_000_000_000, 1_700_005_000_000

        def timed(policy: DieRulePolicy, state: MomentumAccumState) -> float:
            samples = []
            for _ in range(max(1, repetitions)):
                t0 = time.perf_counter()
                self.runner._run_stateless_step(
                    "bench", records, policy, state, ts0, ts1,
                    self.micro_batch_size, policy.num_shards, True, True,
                )
                samples.append((time.perf_counter() - t0) * 1000.0)
            return median(samples)

        def peak_mem(policy: DieRulePolicy, state: MomentumAccumState) -> float:
            tracemalloc.start()
            self.runner._run_stateless_step(
                "bench-mem", records, policy, state, ts0, ts1,
                self.micro_batch_size, policy.num_shards, True, True,
            )
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return peak / 1024.0

        base_ms = timed(baseline_policy, base_state)
        cand_ms = timed(candidate_policy, cand_state)
        base_kb = peak_mem(baseline_policy, base_state)
        cand_kb = peak_mem(candidate_policy, cand_state)
        elapsed_ratio = cand_ms / max(base_ms, 1e-9)
        memory_ratio = cand_kb / max(base_kb, 1e-9)
        budget = float(candidate["perf_budget_ratio"])
        report = ShadowBenchReport(
            items=items,
            baseline_elapsed_ms=round(base_ms, 3),
            candidate_elapsed_ms=round(cand_ms, 3),
            elapsed_ratio=round(elapsed_ratio, 3),
            baseline_peak_kb=round(base_kb, 2),
            candidate_peak_kb=round(cand_kb, 2),
            memory_ratio=round(memory_ratio, 3),
            perf_budget_ratio=budget,
            within_budget=elapsed_ratio <= budget and memory_ratio <= budget,
            repetitions=max(1, repetitions),
        )
        # Persist as the authoritative performance evidence used by the cutover gate.
        self.wal.record_shadow_bench(candidate_id, report.to_dict())
        return report
