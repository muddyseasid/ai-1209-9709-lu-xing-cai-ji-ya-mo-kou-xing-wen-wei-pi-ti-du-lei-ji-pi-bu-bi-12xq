from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy
from extrude_die_align.tearing_risk_gate.contracts import TearingGateDecision


@dataclass(frozen=True)
class ShadowPolicyRun:
    """Result of evaluating one batch under a single (baseline or candidate) policy."""

    rule_version: str
    policy_digest: str
    step_rule_version: str
    weight_max_abs_delta: float
    bias_delta: float
    parity_passed: bool
    parity_delta: float
    gate: TearingGateDecision
    anneal: bool
    peak_die_temp_c: float
    accepted_count: int
    quarantined_count: int
    long_tail_count: int
    masked_count: int
    weights: tuple[float, ...]
    bias: float


@dataclass(frozen=True)
class ShadowComparison:
    """Side-by-side comparison of the two rule revisions on the same batch input."""

    batch_id: str
    baseline_revision: int
    accepted_count: int
    ground_truth_overheat: bool
    ground_truth_peak_exit_c: float
    ground_truth_source: str
    baseline: ShadowPolicyRun
    candidate: ShadowPolicyRun
    baseline_false_alarm: bool
    baseline_missed_overheat: bool
    candidate_false_alarm: bool
    candidate_missed_overheat: bool
    cross_weight_max_abs_delta: float
    cross_bias_delta: float
    elapsed_ratio: float
    memory_ratio: float
    perf_budget_ratio: float
    window_ms: tuple[int, int]

    def to_evidence(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "accepted_count": self.accepted_count,
            "ground_truth_overheat": self.ground_truth_overheat,
            "ground_truth_peak_exit_c": self.ground_truth_peak_exit_c,
            "ground_truth_source": self.ground_truth_source,
            "baseline_anneal": self.baseline.anneal,
            "candidate_anneal": self.candidate.anneal,
            "baseline_false_alarm": self.baseline_false_alarm,
            "baseline_missed_overheat": self.baseline_missed_overheat,
            "candidate_false_alarm": self.candidate_false_alarm,
            "candidate_missed_overheat": self.candidate_missed_overheat,
            "candidate_parity_passed": self.candidate.parity_passed,
            "candidate_parity_delta": self.candidate.parity_delta,
            "baseline_parity_passed": self.baseline.parity_passed,
            "weight_max_abs_delta": self.candidate.weight_max_abs_delta,
            "bias_delta": self.candidate.bias_delta,
            "cross_weight_max_abs_delta": self.cross_weight_max_abs_delta,
            "cross_bias_delta": self.cross_bias_delta,
            "peak_die_temp_c": self.ground_truth_peak_exit_c,
            "elapsed_ratio": self.elapsed_ratio,
            "memory_ratio": self.memory_ratio,
            "detail": {
                "baseline_rule_version": self.baseline.rule_version,
                "candidate_rule_version": self.candidate.rule_version,
                "baseline_peak_die_temp_c": self.baseline.peak_die_temp_c,
                "candidate_peak_die_temp_c": self.candidate.peak_die_temp_c,
                "baseline_risk_level": self.baseline.gate.risk_level,
                "candidate_risk_level": self.candidate.gate.risk_level,
                "candidate_quarantined_count": self.candidate.quarantined_count,
                "candidate_long_tail_count": self.candidate.long_tail_count,
                "candidate_masked_count": self.candidate.masked_count,
                "window_start_ms": self.window_ms[0],
                "window_end_ms": self.window_ms[1],
                "perf_note": "per-trial timing is observational; the 1000-billet benchmark gates cutover",
            },
        }


@dataclass(frozen=True)
class ShadowTrialSummary:
    candidate_id: str
    trial_count: int
    min_trials: int
    max_trials: int
    overheat_events: int
    baseline_false_alarms: int
    candidate_false_alarms: int
    baseline_missed_overheats: int
    candidate_missed_overheats: int
    candidate_parity_failures: int
    perf_budget_failures: int
    max_elapsed_ratio: float
    max_memory_ratio: float
    worst_parity_delta: float
    all_candidate_parity_passed: bool
    all_perf_budget_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "trial_count": self.trial_count,
            "min_trials": self.min_trials,
            "max_trials": self.max_trials,
            "overheat_events": self.overheat_events,
            "baseline_false_alarms": self.baseline_false_alarms,
            "candidate_false_alarms": self.candidate_false_alarms,
            "baseline_missed_overheats": self.baseline_missed_overheats,
            "candidate_missed_overheats": self.candidate_missed_overheats,
            "candidate_parity_failures": self.candidate_parity_failures,
            "perf_budget_failures": self.perf_budget_failures,
            "max_elapsed_ratio": self.max_elapsed_ratio,
            "max_memory_ratio": self.max_memory_ratio,
            "worst_parity_delta": self.worst_parity_delta,
            "all_candidate_parity_passed": self.all_candidate_parity_passed,
            "all_perf_budget_ok": self.all_perf_budget_ok,
        }


@dataclass(frozen=True)
class CutoverGates:
    """Configurable evidence thresholds governing automatic promotion timing."""

    min_trials: int = 5
    max_trials: int = 10
    perf_budget_ratio: float = 2.0
    require_overheat_event: bool = True
    max_candidate_missed_overheats: int = 0
    candidate_false_alarms_must_not_exceed_baseline: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "CutoverGates":
        raw = raw or {}
        return cls(
            min_trials=int(raw.get("min_trials", 5)),
            max_trials=int(raw.get("max_trials", 10)),
            perf_budget_ratio=float(raw.get("perf_budget_ratio", 2.0)),
            require_overheat_event=bool(raw.get("require_overheat_event", True)),
            max_candidate_missed_overheats=int(raw.get("max_candidate_missed_overheats", 0)),
            candidate_false_alarms_must_not_exceed_baseline=bool(
                raw.get("candidate_false_alarms_must_not_exceed_baseline", True)
            ),
        )


@dataclass(frozen=True)
class CutoverDecision:
    candidate_id: str
    candidate_rule_version: str
    decision: str
    reason: str
    gates: CutoverGates
    summary: ShadowTrialSummary
    promoted_revision: int | None = None
    failures: tuple[str, ...] = field(default_factory=tuple)

    def promotable(self) -> bool:
        return self.decision == "promoted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_rule_version": self.candidate_rule_version,
            "decision": self.decision,
            "reason": self.reason,
            "promoted_revision": self.promoted_revision,
            "failures": list(self.failures),
            "gates": {
                "min_trials": self.gates.min_trials,
                "max_trials": self.gates.max_trials,
                "perf_budget_ratio": self.gates.perf_budget_ratio,
                "require_overheat_event": self.gates.require_overheat_event,
                "max_candidate_missed_overheats": self.gates.max_candidate_missed_overheats,
                "candidate_false_alarms_must_not_exceed_baseline": (
                    self.gates.candidate_false_alarms_must_not_exceed_baseline
                ),
            },
            "summary": self.summary.to_dict(),
        }


@dataclass(frozen=True)
class ShadowBenchReport:
    items: int
    baseline_elapsed_ms: float
    candidate_elapsed_ms: float
    elapsed_ratio: float
    baseline_peak_kb: float
    candidate_peak_kb: float
    memory_ratio: float
    perf_budget_ratio: float
    within_budget: bool
    repetitions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "baseline_elapsed_ms": self.baseline_elapsed_ms,
            "candidate_elapsed_ms": self.candidate_elapsed_ms,
            "elapsed_ratio": self.elapsed_ratio,
            "baseline_peak_memory_kb": self.baseline_peak_kb,
            "candidate_peak_memory_kb": self.candidate_peak_kb,
            "memory_ratio": self.memory_ratio,
            "perf_budget_ratio": self.perf_budget_ratio,
            "within_budget": self.within_budget,
            "repetitions": self.repetitions,
        }
