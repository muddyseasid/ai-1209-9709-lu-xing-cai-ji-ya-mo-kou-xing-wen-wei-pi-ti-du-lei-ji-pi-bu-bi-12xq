import unittest

from extrude_die_align.billet_bench_fuzz import BilletBenchFuzzService
from extrude_die_align.extrude_state_wal import ExtrudeStateWalService
from extrude_die_align.http_api import ExtrudeApiApp

TS0 = 1_700_000_000_000
TS1 = 1_700_005_000_000


def _hot_records(seed: int, n: int = 40):
    base = BilletBenchFuzzService().generate_synthetic_billets(n, seed=seed)
    out = []
    for idx, rec in enumerate(base):
        if idx % 5 == 0:
            data = rec.to_dict()
            data["die_bearing_temp_c"] = 585.0
            from extrude_die_align.billet_batch_in import BilletObservation

            out.append(BilletObservation.from_dict(data).to_dict())
        else:
            out.append(rec.to_dict())
    return out


class TestShadowHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = ExtrudeApiApp(ExtrudeStateWalService(":memory:"))
        self.fuzz = BilletBenchFuzzService()

    def tearDown(self) -> None:
        self.app.wal.close()

    def _register(self, policy_overrides=None, gates=None, cid="C1"):
        policy = {"rule_version": "die-rule-v2"}
        if policy_overrides:
            policy.update(policy_overrides)
        body = {"candidate_id": cid, "policy": policy, "gates": gates or {"min_trials": 2, "max_trials": 5}}
        status, resp = self.app.dispatch("POST", "/api/v1/extrude/shadow/candidates", body)
        self.assertEqual(status, 200, resp)
        return resp

    def test_routes_list_includes_shadow_endpoints(self) -> None:
        status, resp = self.app.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {r["path"] for r in resp["routes"]}
        self.assertIn("/api/v1/extrude/shadow/trials", paths)
        self.assertIn("/api/v1/extrude/shadow/cutover", paths)
        self.assertIn("/api/v1/extrude/shadow/bench", paths)

    def test_register_duplicate_returns_conflict(self) -> None:
        self._register()
        status, resp = self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/candidates",
            {"candidate_id": "C1", "policy": {"rule_version": "die-rule-v2"}},
        )
        self.assertEqual(status, 409)
        self.assertEqual(resp["error"], "shadow_candidate_conflict")

    def test_shadow_trial_compares_two_revisions_without_commit(self) -> None:
        self._register({"anneal_trigger_c": 578.0})
        status, resp = self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/trials",
            {
                "candidate_id": "C1",
                "batch_id": "sh-0",
                "window_start_ms": TS0,
                "window_end_ms": TS1,
                "records": _hot_records(10),
            },
        )
        self.assertEqual(status, 200, resp)
        self.assertEqual(resp["baseline"]["rule_version"], "die-rule-v1")
        self.assertEqual(resp["candidate"]["rule_version"], "die-rule-v2")
        self.assertIn("ground_truth", resp)
        self.assertIn("performance", resp)
        self.assertTrue(resp["candidate"]["parity_passed"])
        # Production ledger untouched.
        snap = self.app.wal.get_state_snapshot()
        self.assertEqual(snap["committed_batch_count"], 0)
        self.assertEqual(snap["revision"], 1)

    def test_shadow_trial_unknown_candidate_returns_404(self) -> None:
        status, resp = self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/trials",
            {
                "candidate_id": "nope",
                "batch_id": "x",
                "window_start_ms": TS0,
                "window_end_ms": TS1,
                "records": [],
            },
        )
        self.assertEqual(status, 404)

    def test_production_batch_with_shadow_compare_keeps_commit_isolated(self) -> None:
        self._register({"anneal_trigger_c": 578.0})
        recs = [r.to_dict() for r in self.fuzz.generate_synthetic_billets(12, seed=55)]
        status, resp = self.app.dispatch(
            "POST", "/api/v1/extrude/batches",
            {
                "batch_id": "prod-1",
                "expected_revision": 1,
                "rule_version": "die-rule-v1",
                "window_start_ms": TS0,
                "window_end_ms": TS1,
                "records": recs,
                "shadow_candidate_id": "C1",
            },
        )
        self.assertEqual(status, 200, resp)
        self.assertEqual(resp["status"], "committed")
        self.assertEqual(resp["revision"], 2)
        self.assertIn("shadow_comparison", resp)
        self.assertEqual(resp["shadow_comparison"]["candidate"]["rule_version"], "die-rule-v2")
        # Exactly one production commit; the shadow trial lives only in shadow tables.
        snap = self.app.wal.get_state_snapshot()
        self.assertEqual(snap["committed_batch_count"], 1)
        self.assertEqual(len(self.app.wal.list_shadow_trials("C1")), 1)

    def test_auto_cutover_promotes_candidate_through_cutover_endpoint(self) -> None:
        self._register({"anneal_trigger_c": 578.0}, gates={"min_trials": 2, "max_trials": 5})
        for i, hot in enumerate([True, False]):
            recs = _hot_records(30 + i) if hot else [
                r.to_dict() for r in self.fuzz.generate_synthetic_billets(30, seed=60 + i)
            ]
            st, _ = self.app.dispatch(
                "POST", "/api/v1/extrude/shadow/trials",
                {
                    "candidate_id": "C1",
                    "batch_id": f"t{i}",
                    "window_start_ms": TS0,
                    "window_end_ms": TS1,
                    "records": recs,
                },
            )
            self.assertEqual(st, 200)
        # The authoritative 1000-billet benchmark must pass before cutover.
        st_bench, bench = self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/bench",
            {"candidate_id": "C1", "items": 1000, "repetitions": 2},
        )
        self.assertEqual(st_bench, 200)
        self.assertTrue(bench["within_budget"])
        st, decision = self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/cutover",
            {"candidate_id": "C1", "auto_promote": True},
        )
        self.assertEqual(st, 200)
        self.assertEqual(decision["decision"], "promoted")
        self.assertEqual(self.app.wal.get_active_policy()[1].rule_version, "die-rule-v2")

    def test_shadow_bench_endpoint_reports_budget(self) -> None:
        self._register()
        st, resp = self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/bench",
            {"candidate_id": "C1", "items": 1000, "repetitions": 2},
        )
        self.assertEqual(st, 200)
        self.assertEqual(resp["items"], 1000)
        self.assertLessEqual(resp["elapsed_ratio"], 2.0)
        self.assertLessEqual(resp["memory_ratio"], 2.0)
        self.assertTrue(resp["within_budget"])

    def test_get_candidate_returns_summary_trials_and_decision(self) -> None:
        self._register({"anneal_trigger_c": 578.0})
        self.app.dispatch(
            "POST", "/api/v1/extrude/shadow/trials",
            {
                "candidate_id": "C1",
                "batch_id": "t0",
                "window_start_ms": TS0,
                "window_end_ms": TS1,
                "records": _hot_records(70),
            },
        )
        st, resp = self.app.dispatch("GET", "/api/v1/extrude/shadow/candidates/C1")
        self.assertEqual(st, 200)
        self.assertEqual(resp["summary"]["trial_count"], 1)
        self.assertEqual(len(resp["trials"]), 1)
        self.assertIn("decision", resp)


if __name__ == "__main__":
    unittest.main()
