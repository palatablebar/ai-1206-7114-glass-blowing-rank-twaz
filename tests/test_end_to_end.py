"""End-to-end integration tests for coordinator, CLI, and HTTP server."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from glass_blowing_rank import cli
from glass_blowing_rank.glass_coordinator import (
    DEFAULT_SEED_PATH,
    GlassCoordinator,
    load_json_file,
)
from glass_blowing_rank.server import create_server


class TestEndToEndGlassBlowingRank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e.sqlite3"
        self.coord = GlassCoordinator(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_full_pipeline_policy_publish_and_atomic_journal_export(self) -> None:
        seed = load_json_file(DEFAULT_SEED_PATH)
        export_path = Path(self.tmp_dir.name) / "exported_journal.json"
        res1 = self.coord.run_ranking_pipeline(
            seed["request"],
            seed["candidates"],
            maintenance_windows=seed["maintenance_windows"],
            export_journal_path=export_path,
        )
        self.assertEqual(res1["policy_version"], 1)
        self.assertTrue(export_path.is_file())
        blocked_ids = {b["slot_id"] for b in res1["skimming_rerank"]["blocked_slots"]}
        self.assertIn("SLOT-GH4-MAINT", blocked_ids)
        surviving_ids = [s["slot_id"] for s in res1["skimming_rerank"]["surviving_slots"]]
        self.assertIn("SLOT-GH1-A", surviving_ids)
        self.assertTrue(res1["color_zone_diversify"]["quota_allocation"]["conserved"])

        # Publish v2 policy and verify all three downstream caches are invalidated.
        active_policy = self.coord.get_policy_state().policy
        new_policy = dict(active_policy, temperature_tau=0.8, decay_lambda=0.012)
        pub = self.coord.publish_policy(new_policy, expected_version=1, author="e2e", reason="tune")
        self.assertEqual(pub.new_version, 2)
        self.assertEqual(
            set(pub.invalidated_targets),
            {"glory_hole_ranker", "skimming_age_rerank", "glass_rank_log"},
        )

    def test_cli_demo_and_degraded_succeed_with_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc1 = cli.main(["--db", str(self.db_path), "demo"])
        self.assertEqual(rc1, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["mode"], "demo")
        self.assertTrue(demo_out["journal_chain"]["verification"]["valid"])

        buf_deg = io.StringIO()
        with redirect_stdout(buf_deg):
            rc2 = cli.main(["--db", str(self.db_path), "degraded"])
        self.assertEqual(rc2, 0)
        deg_out = json.loads(buf_deg.getvalue())
        self.assertEqual(deg_out["mode"], "degraded")
        self.assertEqual(deg_out["quarantined_count"], 3)
        self.assertLess(deg_out["batch_invariance_max_diff"], 1e-6)
        self.assertEqual(deg_out["eval_buckets"]["EMPTY_RELEVANT_SET"], 1)
        self.assertEqual(deg_out["eval_buckets"]["ALL_NEGATIVE_BUCKET"], 1)

    def test_http_server_all_endpoints_and_bad_request_400(self) -> None:
        server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        def call(method: str, path: str, body: dict | bytes | None = None) -> tuple[int, dict]:
            data = None
            headers = {}
            if isinstance(body, dict):
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            elif isinstance(body, bytes):
                data = body
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        try:
            st, health = call("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st, routes = call("GET", "/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            seed = load_json_file(DEFAULT_SEED_PATH)
            st, ranked = call("POST", "/api/furnace/rank", seed)
            self.assertEqual(st, 200)
            self.assertEqual(ranked["policy_version"], 1)

            st, div = call(
                "POST",
                "/api/furnace/diversify",
                {"candidates": seed["candidates"], "total_seats": 5},
            )
            self.assertEqual(st, 200)
            self.assertEqual(div["total_seats_filled"], 5)

            st, skim = call(
                "POST",
                "/api/furnace/skimming-filter",
                {
                    "candidates": seed["candidates"],
                    "maintenance_windows": seed["maintenance_windows"],
                    "reference_time_min": 540,
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(len(skim["blocked_slots"]) >= 1)

            st, state = call("GET", "/api/policy/state")
            self.assertEqual(st, 200)
            self.assertEqual(state["version"], 1)

            updated_policy = dict(state["policy"], temperature_tau=0.9)
            st, pub = call(
                "POST",
                "/api/policy/publish",
                {"policy": updated_policy, "expected_version": 1, "author": "http-test"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(pub["new_version"], 2)

            # Stale version conflict returns HTTP 400 JSON.
            st, stale_err = call(
                "POST",
                "/api/policy/publish",
                {"policy": updated_policy, "expected_version": 1},
            )
            self.assertEqual(st, 400)
            self.assertEqual(stale_err["error"], "STALE_POLICY_VERSION")

            st, rb = call(
                "POST",
                "/api/policy/rollback",
                {"target_version": 1, "expected_version": 2},
            )
            self.assertEqual(st, 200)
            self.assertEqual(rb["new_version"], 3)

            st, ev = call(
                "POST",
                "/api/eval/ndcg",
                {"cases": [{"query_id": "Q1", "predictions": [], "ground_truth": {}}], "k": 5},
            )
            self.assertEqual(st, 200)
            self.assertEqual(ev["bucket_counts"]["EMPTY_RELEVANT_SET"], 1)

            st, chain = call("GET", "/api/journal/chain")
            self.assertEqual(st, 200)
            self.assertTrue(chain["verification"]["valid"])

            # Malformed JSON & missing fields return HTTP 400 JSON.
            st, bad_json = call("POST", "/api/furnace/rank", b"{not-json")
            self.assertEqual(st, 400)
            self.assertEqual(bad_json["error"], "INVALID_REQUEST")

            st, missing_fields = call("POST", "/api/furnace/rank", {"request": {}})
            self.assertEqual(st, 400)
            self.assertEqual(missing_fields["error"], "INVALID_REQUEST")
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_rank_policy_and_eval_subcommands(self) -> None:
        export_path = Path(self.tmp_dir.name) / "cli_journal.json"
        buf_rank = io.StringIO()
        with redirect_stdout(buf_rank):
            rc = cli.main(["--db", str(self.db_path), "rank", "--export-journal", str(export_path)])
        self.assertEqual(rc, 0)
        self.assertTrue(export_path.is_file())

        buf_pol = io.StringIO()
        with redirect_stdout(buf_pol):
            rc_pol = cli.main(["--db", str(self.db_path), "policy", "state"])
        self.assertEqual(rc_pol, 0)
        self.assertEqual(json.loads(buf_pol.getvalue())["version"], 1)

        buf_eval = io.StringIO()
        with redirect_stdout(buf_eval):
            rc_ev = cli.main(["--db", str(self.db_path), "eval", "--k", "5"])
        self.assertEqual(rc_ev, 0)
        self.assertEqual(json.loads(buf_eval.getvalue())["total_queries"], 5)

    def test_coordinator_rollback_restores_ranking_behavior_and_clears_caches(self) -> None:
        seed = load_json_file(DEFAULT_SEED_PATH)
        r1 = self.coord.run_ranking_pipeline(seed["request"], seed["candidates"], seed["maintenance_windows"])
        p1 = self.coord.get_policy_state().policy
        self.coord.publish_policy(dict(p1, temperature_tau=0.4), expected_version=1, author="test", reason="low-tau")
        self.coord.run_ranking_pipeline(seed["request"], seed["candidates"], seed["maintenance_windows"])
        rb = self.coord.rollback_policy(target_version=1, expected_version=2, author="test", reason="restore")
        self.assertEqual(rb.new_version, 3)
        r3 = self.coord.run_ranking_pipeline(seed["request"], seed["candidates"], seed["maintenance_windows"])
        self.assertEqual(
            [s["slot_id"] for s in r1["skimming_rerank"]["surviving_slots"]],
            [s["slot_id"] for s in r3["skimming_rerank"]["surviving_slots"]],
        )

    def test_http_unknown_route_returns_404_and_invalid_policy_returns_400(self) -> None:
        server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            req404 = urllib.request.Request(f"{base}/api/does-not-exist", method="GET")
            with self.assertRaises(urllib.error.HTTPError) as ctx404:
                urllib.request.urlopen(req404, timeout=5)
            self.assertEqual(ctx404.exception.code, 404)

            bad_pol = json.dumps({"policy": {"policy_name": "bad", "temperature_tau": -1}, "expected_version": 1}).encode("utf-8")
            req400 = urllib.request.Request(
                f"{base}/api/policy/publish",
                data=bad_pol,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx400:
                urllib.request.urlopen(req400, timeout=5)
            self.assertEqual(ctx400.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
