"""Unit and integration tests for furnace_calibration receipts and idempotent adjudication."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from glass_blowing_rank.furnace_calibration.contracts import (
    BASIS_BORROWED_FURNACE,
    BASIS_BORROWED_TECHNIQUE,
    BASIS_BORROWED_ZONE,
    BASIS_DIRECT_TECHNIQUE,
    BASIS_FALLBACK_POLICY,
    DECISION_ADMITTED,
    DECISION_REJECTED_OOD,
    VERIFY_STALE_RULE,
    VERIFY_TAMPERED,
    VERIFY_VALID,
)
from glass_blowing_rank.furnace_calibration.service import FurnaceCalibrationService
from glass_blowing_rank.glass_coordinator import GlassCoordinator
from glass_blowing_rank.server import create_server


def _record(
    record_id: str,
    furnace_id: str,
    technique: str,
    zone: str,
    drift_c: float,
    *,
    expected: float = 1150.0,
    passed: bool = True,
    at_min: int = 500,
) -> dict:
    return {
        "record_id": record_id,
        "furnace_id": furnace_id,
        "technique": technique,
        "anneal_zone": zone,
        "expected_temp_c": expected,
        "observed_temp_c": expected + drift_c,
        "passed": passed,
        "verified_at_min": at_min,
    }


def _request(request_id: str = "REQ-CAL-1", technique: str = "free_blown") -> dict:
    return {
        "request_id": request_id,
        "gaffer_name": "Mira Sol",
        "crucible_temp_min_c": 1080.0,
        "crucible_temp_max_c": 1190.0,
        "required_kiln_type": "borosilicate_high",
        "technique": technique,
        "duration_minutes": 60,
        "slot_start_min": 540,
        "slot_end_min": 600,
        "reference_time_min": 540,
    }


def _candidate(slot_id: str, furnace_id: str, prior: float, zone: str = "borosilicate_high") -> dict:
    return {
        "slot_id": slot_id,
        "furnace_id": furnace_id,
        "glory_hole_temp_c": 1160.0,
        "crucible_temp_c": 1140.0,
        "anneal_zone": zone,
        "supported_techniques": ["free_blown", "cased_overlay", "cane_pulling"],
        "bench_capacity": 2,
        "thermal_stability": 0.95,
        "residual_heat_kj": 400.0,
        "raw_logit_prior": prior,
        "window_start_min": 540,
        "window_end_min": 630,
        "last_charge_min": 500,
        "color_pot_hue": "cobalt",
    }


class TestFurnaceCalibrationService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FurnaceCalibrationService(config_hash="cfg-test", rule_version=1)

    def test_receipt_self_calibrated_by_recent_verification_drift(self) -> None:
        records = [
            _record(f"VR-{i}", "FURN-1", "free_blown", "borosilicate_high", 50.0, at_min=480 + i)
            for i in range(3)
        ]
        report = self.svc.ingest_verifications(records)
        self.assertEqual(report.accepted, 3)
        self.assertEqual(report.total_records, 3)

        receipt = self.svc.adjudicate(
            request_id="REQ-1",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=10.0,
        )
        self.assertEqual(receipt.basis.basis_kind, BASIS_DIRECT_TECHNIQUE)
        self.assertEqual(receipt.basis.sample_count, 3)
        self.assertAlmostEqual(receipt.basis.mean_abs_drift_c, 50.0, places=9)
        # raw factor 1/(1+50/25) = 1/3 clamped to min_tighten_factor 0.35 -> 18 * 0.35 = 6.3
        self.assertAlmostEqual(receipt.tighten_factor, 0.35, places=9)
        self.assertAlmostEqual(receipt.effective_threshold, 18.0 * 0.35, places=9)
        self.assertEqual(receipt.decision, DECISION_REJECTED_OOD)
        self.assertTrue(receipt.receipt_id.startswith("RCP-"))

        no_record_svc = FurnaceCalibrationService(config_hash="cfg-test", rule_version=1)
        plain = no_record_svc.adjudicate(
            request_id="REQ-1",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=10.0,
        )
        self.assertEqual(plain.basis.basis_kind, BASIS_FALLBACK_POLICY)
        self.assertEqual(plain.effective_threshold, 18.0)
        self.assertEqual(plain.decision, DECISION_ADMITTED)

    def test_drift_tightens_threshold_monotonically(self) -> None:
        thresholds = []
        for drift in (0.0, 25.0, 50.0):
            svc = FurnaceCalibrationService(config_hash="cfg-test", rule_version=1)
            svc.ingest_verifications(
                [
                    _record(f"VR-{i}", "FURN-1", "free_blown", "borosilicate_high", drift, at_min=480 + i)
                    for i in range(3)
                ]
            )
            receipt = svc.adjudicate(
                request_id="REQ-X",
                technique="free_blown",
                anneal_zone="borosilicate_high",
                furnace_ids=["FURN-1"],
                free_energy=-5.0,
            )
            thresholds.append(receipt.effective_threshold)
        self.assertAlmostEqual(thresholds[0], 18.0, places=9)
        self.assertAlmostEqual(thresholds[1], 18.0 * 0.5, places=9)
        self.assertAlmostEqual(thresholds[2], 18.0 * 0.35, places=9)
        self.assertLess(thresholds[1], thresholds[0])
        self.assertLess(thresholds[2], thresholds[1])

    def test_rare_technique_borrows_furnace_basis_with_damped_tightening(self) -> None:
        self.svc.ingest_verifications(
            [
                _record(f"VR-{i}", "FURN-1", "free_blown", "borosilicate_high", 50.0, at_min=480 + i)
                for i in range(3)
            ]
        )
        direct = self.svc.adjudicate(
            request_id="REQ-DIRECT",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=10.0,
        )
        borrowed = self.svc.adjudicate(
            request_id="REQ-RARE",
            technique="cane_pulling",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=10.0,
        )
        self.assertEqual(borrowed.basis.basis_kind, BASIS_BORROWED_FURNACE)
        self.assertEqual(borrowed.basis.sample_count, 3)
        # damped over the raw factor: 1 - (1 - 1/3) * 0.5 = 2/3 -> 18 * 2/3 = 12.0
        self.assertAlmostEqual(borrowed.tighten_factor, 2.0 / 3.0, places=9)
        self.assertAlmostEqual(borrowed.effective_threshold, 12.0, places=9)
        self.assertLess(direct.effective_threshold, borrowed.effective_threshold)
        self.assertLess(borrowed.effective_threshold, 18.0)
        # The rare technique is admitted where the blanket cut would have rejected it.
        self.assertEqual(direct.decision, DECISION_REJECTED_OOD)
        self.assertEqual(borrowed.decision, DECISION_ADMITTED)

    def test_borrow_precedence_technique_then_zone_then_fallback(self) -> None:
        svc = FurnaceCalibrationService(config_hash="cfg-test", rule_version=1)
        svc.ingest_verifications(
            [
                _record("VR-T1", "FURN-OTHER", "cane_pulling", "lead_crystal_low", 30.0),
                _record("VR-Z1", "FURN-ZONE", "mold_blown", "borosilicate_high", 20.0),
            ]
        )
        tech_borrow = svc.adjudicate(
            request_id="REQ-T",
            technique="cane_pulling",
            anneal_zone="lead_crystal_low",
            furnace_ids=["FURN-NEW"],
            free_energy=1.0,
        )
        self.assertEqual(tech_borrow.basis.basis_kind, BASIS_BORROWED_TECHNIQUE)
        self.assertEqual(tech_borrow.basis.source_record_ids, ("VR-T1",))

        zone_borrow = svc.adjudicate(
            request_id="REQ-Z",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-NEW"],
            free_energy=1.0,
        )
        self.assertEqual(zone_borrow.basis.basis_kind, BASIS_BORROWED_ZONE)
        self.assertEqual(zone_borrow.basis.source_record_ids, ("VR-Z1",))

        fallback = svc.adjudicate(
            request_id="REQ-F",
            technique="free_blown",
            anneal_zone="soda_lime_mid",
            furnace_ids=["FURN-NEW"],
            free_energy=1.0,
        )
        self.assertEqual(fallback.basis.basis_kind, BASIS_FALLBACK_POLICY)
        self.assertEqual(fallback.tighten_factor, 1.0)
        self.assertEqual(fallback.effective_threshold, 18.0)

    def test_ingestion_is_idempotent_and_conflicts_are_rejected(self) -> None:
        rec = _record("VR-1", "FURN-1", "free_blown", "borosilicate_high", 10.0)
        first = self.svc.ingest_verifications([rec])
        self.assertEqual(first.accepted, 1)
        second = self.svc.ingest_verifications([dict(rec)])
        self.assertEqual(second.accepted, 0)
        self.assertEqual(second.duplicates, 1)
        self.assertEqual(second.total_records, 1)

        conflict = dict(rec, observed_temp_c=999.0)
        third = self.svc.ingest_verifications([conflict])
        self.assertEqual(third.accepted, 0)
        self.assertEqual(third.duplicates, 0)
        self.assertEqual(len(third.rejected), 1)
        self.assertEqual(third.rejected[0].reason_code, "CONFLICTING_VERIFICATION_RECORD")

        bad = self.svc.ingest_verifications(
            [
                {"record_id": "VR-BAD-ZONE", "furnace_id": "FURN-1", "technique": "free_blown",
                 "anneal_zone": "outer_space", "expected_temp_c": 1000.0,
                 "observed_temp_c": 1001.0, "verified_at_min": 10},
                {"record_id": "", "furnace_id": "FURN-1", "technique": "free_blown",
                 "anneal_zone": "borosilicate_high", "expected_temp_c": 1000.0,
                 "observed_temp_c": 1001.0, "verified_at_min": 10},
            ]
        )
        self.assertEqual([r.reason_code for r in bad.rejected], ["UNKNOWN_ZONE", "MISSING_IDENTIFIER"])

    def test_same_version_retry_returns_identical_receipt(self) -> None:
        self.svc.ingest_verifications(
            [_record(f"VR-{i}", "FURN-1", "free_blown", "borosilicate_high", 10.0, at_min=480 + i) for i in range(3)]
        )
        kwargs = dict(
            request_id="REQ-RETRY",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=7.5,
        )
        r1 = self.svc.adjudicate(**kwargs)
        # New verification data arriving between retries must not flip a
        # same-version adjudication already issued for this request.
        self.svc.ingest_verifications(
            [_record("VR-LATE", "FURN-1", "free_blown", "borosilicate_high", 90.0, at_min=520)]
        )
        r2 = self.svc.adjudicate(**kwargs)
        self.assertEqual(r1.receipt_id, r2.receipt_id)
        self.assertEqual(r1.receipt_hash, r2.receipt_hash)
        self.assertEqual(r1.decision, r2.decision)
        self.assertEqual(self.svc.cache_stats()["receipts_registered"], 1)

    def test_rule_update_invalidates_old_receipts_immediately(self) -> None:
        receipt = self.svc.adjudicate(
            request_id="REQ-1",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=5.0,
        )
        ok = self.svc.verify_receipt(receipt.to_dict())
        self.assertTrue(ok.valid)
        self.assertEqual(ok.reason_code, VERIFY_VALID)

        evicted = self.svc.bind_rule("cfg-test-v2", 2, base_ood_threshold=12.0)
        self.assertEqual(evicted, 1)
        stale = self.svc.verify_receipt(receipt.to_dict())
        self.assertFalse(stale.valid)
        self.assertEqual(stale.reason_code, VERIFY_STALE_RULE)
        self.assertEqual(stale.receipt_id, receipt.receipt_id)

        # Rebinding to the identical rule is a no-op and keeps the registry.
        fresh = self.svc.adjudicate(
            request_id="REQ-1",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=5.0,
        )
        self.assertEqual(self.svc.bind_rule("cfg-test-v2", 2, base_ood_threshold=12.0), 0)
        again = self.svc.adjudicate(
            request_id="REQ-1",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=5.0,
        )
        self.assertEqual(fresh.receipt_id, again.receipt_id)

    def test_tampered_or_malformed_receipt_rejected(self) -> None:
        receipt = self.svc.adjudicate(
            request_id="REQ-1",
            technique="free_blown",
            anneal_zone="borosilicate_high",
            furnace_ids=["FURN-1"],
            free_energy=5.0,
        ).to_dict()
        tampered = dict(receipt, free_energy=-999.0)
        res = self.svc.verify_receipt(tampered)
        self.assertFalse(res.valid)
        self.assertEqual(res.reason_code, VERIFY_TAMPERED)

        self.assertEqual(self.svc.verify_receipt("not-a-dict").reason_code, "MALFORMED_RECEIPT")
        self.assertEqual(self.svc.verify_receipt({"receipt_id": "RCP-X"}).reason_code, "MALFORMED_RECEIPT")


class TestCalibrationPipelineIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "cal.sqlite3"
        self.coord = GlassCoordinator(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_rank_interface_returns_calibration_receipt(self) -> None:
        res = self.coord.run_ranking_pipeline(
            _request(), [_candidate("S-1", "FURN-1", 2.0), _candidate("S-2", "FURN-2", 1.5)]
        )
        receipt = res["calibration_receipt"]
        self.assertIsNotNone(receipt)
        self.assertEqual(res["adjudication"], DECISION_ADMITTED)
        self.assertEqual(receipt["request_id"], "REQ-CAL-1")
        self.assertEqual(receipt["rule_version"], 1)
        self.assertEqual(receipt["config_hash"], res["config_hash"])
        self.assertEqual(receipt["basis"]["basis_kind"], BASIS_FALLBACK_POLICY)
        self.assertEqual(
            res["glory_hole_rank"]["calibration"]["threshold_applied"],
            receipt["effective_threshold"],
        )
        self.assertIsNotNone(res["journal_entry"])
        self.assertFalse(res["journal_duplicate"])

    def test_rejected_request_skips_ranking_and_journal(self) -> None:
        # Deeply negative priors push free energy far above the threshold.
        cands = [_candidate("S-1", "FURN-1", -60.0), _candidate("S-2", "FURN-2", -62.0)]
        res = self.coord.run_ranking_pipeline(_request("REQ-OOD-1"), cands)
        self.assertEqual(res["adjudication"], DECISION_REJECTED_OOD)
        self.assertEqual(res["glory_hole_rank"]["status"], "OOD_REJECTED")
        self.assertEqual(res["glory_hole_rank"]["ranked_candidates"], [])
        self.assertEqual(res["skimming_rerank"]["surviving_slots"], [])
        self.assertIsNone(res["journal_entry"])

        chain = self.coord.get_journal_chain()
        self.assertEqual(chain["verification"]["total_entries"], 0)
        self.assertTrue(chain["verification"]["valid"])

        # The rejection receipt itself is well-formed and currently valid.
        verify = self.coord.verify_calibration_receipt(res["calibration_receipt"])
        self.assertTrue(verify["valid"])
        self.assertEqual(verify["decision"], DECISION_REJECTED_OOD)

    def test_same_request_retry_same_version_no_duplicate_journal(self) -> None:
        cands = [_candidate("S-1", "FURN-1", 2.0), _candidate("S-2", "FURN-2", 1.5)]
        r1 = self.coord.run_ranking_pipeline(_request("REQ-RETRY-1"), cands)
        r2 = self.coord.run_ranking_pipeline(_request("REQ-RETRY-1"), cands)
        self.assertEqual(
            r1["calibration_receipt"]["receipt_id"],
            r2["calibration_receipt"]["receipt_id"],
        )
        self.assertEqual(r1["adjudication"], r2["adjudication"])
        self.assertFalse(r1["journal_duplicate"])
        self.assertTrue(r2["journal_duplicate"])
        self.assertEqual(
            r1["journal_entry"]["entry_id"],
            r2["journal_entry"]["entry_id"],
        )
        chain = self.coord.get_journal_chain()
        self.assertEqual(chain["verification"]["total_entries"], 1)
        self.assertTrue(chain["verification"]["valid"])

    def test_policy_update_invalidates_old_receipt_and_allows_fresh_adjudication(self) -> None:
        cands = [_candidate("S-1", "FURN-1", 2.0)]
        r1 = self.coord.run_ranking_pipeline(_request("REQ-VER-1"), cands)
        old_receipt = r1["calibration_receipt"]
        self.assertTrue(self.coord.verify_calibration_receipt(old_receipt)["valid"])

        active = self.coord.get_policy_state().policy
        self.coord.publish_policy(
            dict(active, calibration_drift_sensitivity=2.0),
            expected_version=1,
            author="test",
            reason="tighten drift response",
        )
        stale = self.coord.verify_calibration_receipt(old_receipt)
        self.assertFalse(stale["valid"])
        self.assertEqual(stale["reason_code"], VERIFY_STALE_RULE)

        r2 = self.coord.run_ranking_pipeline(_request("REQ-VER-1"), cands)
        self.assertNotEqual(
            old_receipt["receipt_id"], r2["calibration_receipt"]["receipt_id"]
        )
        self.assertEqual(r2["calibration_receipt"]["rule_version"], 2)
        self.assertTrue(self.coord.verify_calibration_receipt(r2["calibration_receipt"])["valid"])

    def test_pipeline_uses_ingested_drift_to_tighten_threshold(self) -> None:
        self.coord.ingest_verifications(
            [
                _record(f"VR-{i}", "FURN-1", "free_blown", "borosilicate_high", 50.0, at_min=480 + i)
                for i in range(3)
            ]
        )
        res = self.coord.run_ranking_pipeline(
            _request("REQ-DRIFT-1"), [_candidate("S-1", "FURN-1", 2.0)]
        )
        receipt = res["calibration_receipt"]
        self.assertEqual(receipt["basis"]["basis_kind"], BASIS_DIRECT_TECHNIQUE)
        self.assertAlmostEqual(receipt["effective_threshold"], 18.0 * 0.35, places=9)
        state = self.coord.get_calibration_state()
        self.assertEqual(state["total_records"], 3)
        self.assertEqual(state["recent_records"], 3)
        drift_rows = {row["furnace_id"]: row for row in state["furnace_drift"]}
        self.assertAlmostEqual(drift_rows["FURN-1"]["mean_abs_drift_c"], 50.0, places=9)

        # Reopen the database: verification records persist across restarts.
        reopened = GlassCoordinator(db_path=self.db_path)
        self.assertEqual(reopened.get_calibration_state()["total_records"], 3)


class TestCalibrationHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.coord = GlassCoordinator(db_path=Path(self.tmp_dir.name) / "http.sqlite3")
        self.server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp_dir.cleanup()

    def _call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data else {}
        req = urllib.request.Request(f"{self.base}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_calibration_endpoints_round_trip_and_stale_after_publish(self) -> None:
        st, ing = self._call(
            "POST",
            "/api/calibration/verifications",
            {"records": [_record(f"VR-{i}", "FURN-1", "free_blown", "borosilicate_high", 40.0, at_min=480 + i) for i in range(3)]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(ing["accepted"], 3)

        st, state = self._call("GET", "/api/calibration/state")
        self.assertEqual(st, 200)
        self.assertEqual(state["rule_version"], 1)
        self.assertEqual(state["total_records"], 3)

        st, ranked = self._call(
            "POST",
            "/api/furnace/rank",
            {"request": _request("REQ-HTTP-1"), "candidates": [_candidate("S-1", "FURN-1", 2.0)]},
        )
        self.assertEqual(st, 200)
        receipt = ranked["calibration_receipt"]
        self.assertEqual(receipt["basis"]["basis_kind"], BASIS_DIRECT_TECHNIQUE)

        st, verified = self._call("POST", "/api/calibration/receipts/verify", {"receipt": receipt})
        self.assertEqual(st, 200)
        self.assertTrue(verified["valid"])

        st, policy_state = self._call("GET", "/api/policy/state")
        new_policy = dict(policy_state["policy"], calibration_borrow_damping=0.25)
        st, pub = self._call(
            "POST", "/api/policy/publish", {"policy": new_policy, "expected_version": 1}
        )
        self.assertEqual(st, 200)
        self.assertEqual(pub["new_version"], 2)

        st, stale = self._call("POST", "/api/calibration/receipts/verify", {"receipt": receipt})
        self.assertEqual(st, 200)
        self.assertFalse(stale["valid"])
        self.assertEqual(stale["reason_code"], VERIFY_STALE_RULE)

        st, bad = self._call("POST", "/api/calibration/verifications", {"records": "oops"})
        self.assertEqual(st, 400)
        st, bad2 = self._call("POST", "/api/calibration/receipts/verify", {})
        self.assertEqual(st, 400)


if __name__ == "__main__":
    unittest.main()
