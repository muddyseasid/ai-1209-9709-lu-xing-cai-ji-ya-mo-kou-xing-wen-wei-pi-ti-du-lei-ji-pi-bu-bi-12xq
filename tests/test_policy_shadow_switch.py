import unittest

from extrude_die_align.billet_batch_in import BilletObservation
from extrude_die_align.billet_bench_fuzz import BilletBenchFuzzService
from extrude_die_align.extrude_state_wal import (
    DieRulePolicy,
    ExtrudeStateWalService,
    ShadowCandidateError,
    WalConflictError,
)
from extrude_die_align.policy_shadow_switch import (
    CutoverGates,
    PolicyShadowSwitchService,
)

TS0 = 1_700_000_000_000
TS1 = 1_700_005_000_000


def _records(seed: int, hot: bool = False, n: int = 40) -> list[BilletObservation]:
    base = BilletBenchFuzzService().generate_synthetic_billets(n, seed=seed)
    if not hot:
        return list(base)
    out: list[BilletObservation] = []
    for idx, rec in enumerate(base):
        if idx % 5 == 0:
            data = rec.to_dict()
            data["die_bearing_temp_c"] = 585.0  # measured exit (585 + positive rise) >= 580C
            out.append(BilletObservation.from_dict(data))
        else:
            out.append(rec)
    return out


class TestPolicyShadowSwitch(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ExtrudeStateWalService(":memory:")
        self.svc = PolicyShadowSwitchService(self.wal)
        self.fuzz = BilletBenchFuzzService()

    def tearDown(self) -> None:
        self.wal.close()

    def _register(self, candidate: DieRulePolicy, gates: CutoverGates | None = None, cid: str = "C1") -> None:
        self.svc.register_candidate(cid, candidate, gates or CutoverGates(min_trials=3, max_trials=6))

    # ------------------------------------------------------------------
    # Ground-truth labeling independent of either policy
    # ------------------------------------------------------------------

    def test_ground_truth_overheat_uses_physical_measurements(self) -> None:
        policy = DieRulePolicy()
        hot, peak_hot = self.svc.ground_truth_overheat(_records(1, hot=True), policy)
        cold, peak_cold = self.svc.ground_truth_overheat(_records(1, hot=False), policy)
        self.assertTrue(hot)
        self.assertGreaterEqual(peak_hot, policy.anneal_trigger_c)
        self.assertFalse(cold)
        self.assertLess(peak_cold, policy.anneal_trigger_c)

    # ------------------------------------------------------------------
    # Shadow trial must never mutate production results
    # ------------------------------------------------------------------

    def test_shadow_trial_does_not_change_production_checkpoint_or_batches(self) -> None:
        self._register(DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=575.0))
        before = self.wal.get_state_snapshot()
        rev_before = before["revision"]
        weights_before = tuple(before["checkpoint"]["weights"])
        step_before = before["checkpoint"]["step"]

        for i in range(4):
            self.svc.run_shadow_trial("C1", f"sh-{i}", _records(10 + i, hot=(i % 2 == 0)), TS0, TS1)

        after = self.wal.get_state_snapshot()
        self.assertEqual(after["revision"], rev_before)
        self.assertEqual(tuple(after["checkpoint"]["weights"]), weights_before)
        self.assertEqual(after["checkpoint"]["step"], step_before)
        self.assertEqual(after["committed_batch_count"], 0)
        self.assertEqual(after["rule_version"], "die-rule-v1")
        # Evidence is persisted only in shadow tables.
        self.assertEqual(len(self.wal.list_shadow_trials("C1")), 4)

    def test_concurrent_production_commit_is_unaffected_by_shadow_trial(self) -> None:
        runner = self.svc.runner
        self._register(DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05))
        # A real production commit interleaved with shadow trials keeps its own revision lineage.
        recs = self.fuzz.generate_synthetic_billets(12, seed=77)
        outcome = runner.run_batch(
            "prod-b1", recs, expected_revision=1, rule_version="die-rule-v1",
            window_start_ms=TS0, window_end_ms=TS1,
        )
        self.assertEqual(outcome.receipt.status, "committed")
        self.assertEqual(outcome.receipt.revision, 2)

        comp, _ = self.svc.run_shadow_trial("C1", "sh-0", _records(5), TS0, TS1)
        # Shadow sees the latest production checkpoint but does not advance it.
        self.assertEqual(comp.baseline_revision, 2)
        self.assertEqual(self.wal.get_latest_checkpoint().revision, 2)
        self.assertEqual(self.wal.get_state_snapshot()["committed_batch_count"], 1)

    def test_shadow_trial_rejects_duplicate_batch_id(self) -> None:
        self._register(DieRulePolicy(rule_version="die-rule-v2"))
        self.svc.run_shadow_trial("C1", "dup", _records(3), TS0, TS1)
        with self.assertRaises(ShadowCandidateError):
            self.svc.run_shadow_trial("C1", "dup", _records(3), TS0, TS1)

    def test_register_rejects_same_rule_version_and_bad_gates(self) -> None:
        with self.assertRaises(ShadowCandidateError):
            self.svc.register_candidate("X", DieRulePolicy(rule_version="die-rule-v1"), CutoverGates())
        with self.assertRaises(ShadowCandidateError):
            self.svc.register_candidate(
                "Y", DieRulePolicy(rule_version="die-rule-v9"),
                CutoverGates(min_trials=5, max_trials=2),
            )
        with self.assertRaises(ShadowCandidateError):
            self.svc.register_candidate(
                "Z", DieRulePolicy(rule_version="die-rule-v9"),
                CutoverGates(perf_budget_ratio=1.0),
            )

    # ------------------------------------------------------------------
    # Chunked vs whole-batch compensation parity for BOTH revisions
    # ------------------------------------------------------------------

    def test_chunk_and_whole_batch_compensation_match_for_both_policies(self) -> None:
        candidate = DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05, momentum=0.9)
        self._register(candidate)
        comp, _ = self.svc.run_shadow_trial("C1", "parity-1", _records(11, hot=True), TS0, TS1)
        self.assertTrue(comp.baseline.parity_passed)
        self.assertLessEqual(comp.baseline.parity_delta, DieRulePolicy().max_parity_delta)
        self.assertTrue(comp.candidate.parity_passed)
        self.assertLessEqual(comp.candidate.parity_delta, candidate.max_parity_delta)

    def test_candidate_momentum_is_reset_against_production_checkpoint(self) -> None:
        # Advance production so checkpoint carries nonzero velocity, then verify the candidate
        # does not inherit the baseline momentum across the version boundary.
        runner = self.svc.runner
        runner.run_batch(
            "prod-seed", self.fuzz.generate_synthetic_billets(20, seed=88),
            expected_revision=1, rule_version="die-rule-v1",
            window_start_ms=TS0, window_end_ms=TS1,
        )
        ckpt = self.wal.get_latest_checkpoint()
        self.assertTrue(any(abs(v) > 0.0 for v in ckpt.velocity))
        self._register(DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05))
        state, reset = self.svc._initial_state(ckpt, DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05))
        self.assertTrue(reset)
        self.assertEqual(state.velocity, (0.0,) * len(state.velocity))

    # ------------------------------------------------------------------
    # Annealing alerts follow the new procedure; false alarm / miss scoring
    # ------------------------------------------------------------------

    def test_anneal_alert_reflects_each_policy_and_scores_false_alarm(self) -> None:
        # Candidate trips at a lower threshold -> more aggressive alerts on cold batches.
        self._register(DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=520.0))
        comp, _ = self.svc.run_shadow_trial("C1", "cold", _records(4, hot=False), TS0, TS1)
        self.assertFalse(comp.ground_truth_overheat)
        self.assertFalse(comp.baseline.anneal)
        self.assertTrue(comp.candidate.anneal)
        self.assertTrue(comp.candidate_false_alarm)
        self.assertFalse(comp.baseline_false_alarm)

    def test_missed_overheat_is_detected_when_candidate_stays_silent(self) -> None:
        # Candidate with a much higher trigger stays silent on a genuinely hot batch.
        self._register(DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=650.0))
        comp, _ = self.svc.run_shadow_trial("C1", "hot", _records(6, hot=True), TS0, TS1)
        self.assertTrue(comp.ground_truth_overheat)
        self.assertTrue(comp.baseline.anneal)
        self.assertFalse(comp.candidate.anneal)
        self.assertTrue(comp.candidate_missed_overheat)
        self.assertFalse(comp.baseline_missed_overheat)

    # ------------------------------------------------------------------
    # Automatic cutover timing
    # ------------------------------------------------------------------

    def test_cutover_keeps_observing_without_enough_trials(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=578.0),
            CutoverGates(min_trials=4, max_trials=8),
        )
        for i in range(3):
            self.svc.run_shadow_trial("C1", f"h{i}", _records(10 + i, hot=True), TS0, TS1)
        decision = self.svc.evaluate_cutover("C1")
        self.assertEqual(decision.decision, "observing")
        self.assertEqual(decision.reason, "insufficient_trials")
        self.assertIsNone(decision.promoted_revision)

    def test_cutover_keeps_observing_without_overheat_evidence(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=578.0),
            CutoverGates(min_trials=2, max_trials=6),
        )
        for i in range(3):
            self.svc.run_shadow_trial("C1", f"c{i}", _records(20 + i, hot=False), TS0, TS1)
        decision = self.svc.evaluate_cutover("C1")
        self.assertEqual(decision.decision, "observing")
        self.assertEqual(decision.reason, "insufficient_overheat_evidence")

    def test_cutover_waits_for_benchmark_before_promotion(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=578.0),
            CutoverGates(min_trials=2, max_trials=6),
        )
        self.svc.run_shadow_trial("C1", "h0", _records(10, hot=True), TS0, TS1)
        self.svc.run_shadow_trial("C1", "c0", _records(20, hot=False), TS0, TS1)
        waiting = self.svc.evaluate_cutover("C1")
        self.assertEqual(waiting.decision, "observing")
        self.assertEqual(waiting.reason, "awaiting_perf_benchmark")
        # After the authoritative 1000-billet benchmark, promotion is allowed.
        bench = self.svc.run_shadow_bench("C1", items=1000, repetitions=3)
        self.assertTrue(bench.within_budget)
        decision = self.svc.maybe_auto_cutover("C1")
        self.assertEqual(decision.decision, "promoted")
        self.assertEqual(decision.reason, "all_gates_satisfied")
        self.assertEqual(self.wal.get_active_policy()[1].rule_version, "die-rule-v2")
        self.assertEqual(self.wal.get_shadow_candidate("C1")["status"], "promoted")
        stored = self.wal.get_shadow_decision("C1")
        self.assertIsNotNone(stored)
        self.assertEqual(stored["decision"], "promoted")

    def test_benchmark_failure_blocks_promotion(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=578.0),
            CutoverGates(min_trials=2, max_trials=6, perf_budget_ratio=2.0),
        )
        self.svc.run_shadow_trial("C1", "h0", _records(10, hot=True), TS0, TS1)
        self.svc.run_shadow_trial("C1", "c0", _records(20, hot=False), TS0, TS1)
        # Simulate an out-of-budget benchmark being recorded.
        self.wal.record_shadow_bench(
            "C1",
            {
                "items": 1000,
                "baseline_elapsed_ms": 16.0,
                "candidate_elapsed_ms": 40.0,
                "elapsed_ratio": 2.5,
                "baseline_peak_memory_kb": 764.0,
                "candidate_peak_memory_kb": 764.0,
                "memory_ratio": 1.0,
                "perf_budget_ratio": 2.0,
                "within_budget": False,
                "repetitions": 3,
            },
        )
        decision = self.svc.evaluate_cutover("C1", auto_promote=True)
        self.assertEqual(decision.decision, "rejected")
        self.assertIn("perf_budget_exceeded", decision.failures)
        self.assertEqual(self.wal.get_active_policy()[1].rule_version, "die-rule-v1")

    def test_cutover_rejects_immediately_on_missed_overheat_safety_gate(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=650.0),
            CutoverGates(min_trials=2, max_trials=6),
        )
        self.svc.run_shadow_trial("C1", "h0", _records(10, hot=True), TS0, TS1)
        decision = self.svc.evaluate_cutover("C1", auto_promote=True)
        self.assertEqual(decision.decision, "rejected")
        self.assertIn("safety_missed_overheat", decision.failures)
        # Rejection must not change the active production rule.
        self.assertEqual(self.wal.get_active_policy()[1].rule_version, "die-rule-v1")
        self.assertEqual(self.wal.get_shadow_candidate("C1")["status"], "rejected")

    def test_cutover_rejects_on_false_alarm_regression(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", anneal_trigger_c=520.0),
            CutoverGates(min_trials=2, max_trials=6),
        )
        self.svc.run_shadow_trial("C1", "h0", _records(10, hot=True), TS0, TS1)
        self.svc.run_shadow_trial("C1", "c0", _records(20, hot=False), TS0, TS1)
        decision = self.svc.evaluate_cutover("C1", auto_promote=True)
        self.assertEqual(decision.decision, "rejected")
        self.assertIn("false_alarm_regression", decision.failures)

    def test_max_trials_blocks_further_trials(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2"),
            CutoverGates(min_trials=2, max_trials=2),
        )
        self.svc.run_shadow_trial("C1", "a", _records(1), TS0, TS1)
        self.svc.run_shadow_trial("C1", "b", _records(2), TS0, TS1)
        with self.assertRaises(ShadowCandidateError):
            self.svc.run_shadow_trial("C1", "c", _records(3), TS0, TS1)

    # ------------------------------------------------------------------
    # 1000-billet performance budget (<= 2x current time and peak memory)
    # ------------------------------------------------------------------

    def test_1000_billet_shadow_bench_within_two_x_budget(self) -> None:
        self._register(
            DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05, anneal_trigger_c=578.0),
            CutoverGates(perf_budget_ratio=2.0),
        )
        report = self.svc.run_shadow_bench("C1", items=1000, repetitions=3)
        self.assertEqual(report.items, 1000)
        self.assertLessEqual(report.elapsed_ratio, 2.0)
        self.assertLessEqual(report.memory_ratio, 2.0)
        self.assertTrue(report.within_budget)

    def test_baseline_drift_after_upstream_version_change_conflicts(self) -> None:
        self._register(DieRulePolicy(rule_version="die-rule-v2"))
        # Someone publishes another production version, invalidating the registered baseline.
        self.wal.publish_rule_version(
            DieRulePolicy(rule_version="die-rule-v3"), expected_revision=1
        )
        with self.assertRaises(WalConflictError):
            self.svc.run_shadow_trial("C1", "drift", _records(2), TS0, TS1)


if __name__ == "__main__":
    unittest.main()
