"""Unit tests for furnace_policy_vault module."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from glass_blowing_rank.furnace_policy_vault.service import (
    FurnacePolicyVaultService,
    PolicyValidationError,
)
from glass_blowing_rank.furnace_wal_db import FurnaceWalDb, StaleVersionConflictError
from glass_blowing_rank.glass_rank_log.service import GlassRankLogService
from glass_blowing_rank.glory_hole_ranker.service import GloryHoleRankerService
from glass_blowing_rank.skimming_age_rerank.service import SkimmingAgeRerankService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestFurnacePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "vault.sqlite3"
        self.db = FurnaceWalDb(self.db_path)
        self.base_policy = json.loads(
            (PROJECT_ROOT / "configs" / "furnace_rank_policy.json").read_text(encoding="utf-8")
        )
        self.ranker = GloryHoleRankerService()
        self.skimming = SkimmingAgeRerankService()
        self.journal = GlassRankLogService(self.db)
        self.vault = FurnacePolicyVaultService(
            self.db,
            initial_policy=self.base_policy,
            ranker_service=self.ranker,
            skimming_service=self.skimming,
            journal_service=self.journal,
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_bootstrap_seeds_version_one_and_syncs_config_hash(self) -> None:
        state = self.vault.get_active_state()
        self.assertEqual(state.version, 1)
        self.assertEqual(self.ranker.active_config_hash, state.config_hash)
        self.assertEqual(self.skimming.active_config_hash, state.config_hash)
        self.assertEqual(self.journal.active_config_hash, state.config_hash)

    def test_stale_version_rejected_and_publish_invalidates_three_caches(self) -> None:
        cands = [
            {
                "slot_id": "S-1",
                "furnace_id": "F-1",
                "anneal_zone": "borosilicate_high",
                "temp_fit_score": 0.9,
                "technique_fit_score": 1.0,
                "kiln_match_score": 1.0,
                "raw_logit_prior": 1.5,
                "last_charge_min": 500,
                "window_start_min": 540,
                "window_end_min": 600,
                "diversified_score": 4.0,
            }
        ]
        # Populate all three downstream caches.
        self.ranker.rank(cands)
        self.skimming.rerank(cands, [], reference_time_min=540)
        self.journal.get_chain_snapshot()
        self.assertEqual(self.ranker.cache_stats()["entries"], 1)
        self.assertEqual(self.skimming.cache_stats()["entries"], 1)
        self.assertEqual(self.journal.cache_stats()["entries"], 1)

        updated = dict(self.base_policy, temperature_tau=0.75, decay_lambda=0.015)
        res = self.vault.publish_policy(updated, expected_version=1, author="alice", reason="tighten tau")
        self.assertEqual(res.old_version, 1)
        self.assertEqual(res.new_version, 2)
        self.assertNotEqual(res.old_config_hash, res.new_config_hash)
        self.assertEqual(
            set(res.invalidated_targets),
            {"glory_hole_ranker", "skimming_age_rerank", "glass_rank_log"},
        )
        self.assertEqual(res.evicted_counts["glory_hole_ranker"], 1)
        self.assertEqual(res.evicted_counts["skimming_age_rerank"], 1)
        self.assertEqual(res.evicted_counts["glass_rank_log"], 1)
        self.assertEqual(self.ranker.active_config_hash, res.new_config_hash)
        self.assertEqual(self.skimming.active_config_hash, res.new_config_hash)
        self.assertEqual(self.journal.active_config_hash, res.new_config_hash)

        # Now stale expected_version=1 must be rejected without altering active version v2.
        with self.assertRaises(StaleVersionConflictError) as ctx:
            self.vault.publish_policy(
                dict(self.base_policy, temperature_tau=2.0),
                expected_version=1,
                author="bob",
                reason="stale write",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.vault.get_active_state().version, 2)

    def test_rollback_restores_v1_payload_under_monotonic_v3(self) -> None:
        updated = dict(self.base_policy, temperature_tau=0.6)
        pub = self.vault.publish_policy(updated, expected_version=1, author="lead", reason="canary")
        rb = self.vault.rollback_policy(target_version=1, expected_version=2, author="lead", reason="revert")
        self.assertEqual(rb.action, "ROLLBACK")
        self.assertEqual(rb.new_version, 3)
        self.assertEqual(rb.new_config_hash, pub.old_config_hash)
        self.assertEqual(self.vault.get_active_state().policy["temperature_tau"], self.base_policy["temperature_tau"])

    def test_rollback_with_stale_expected_or_missing_target_fails(self) -> None:
        with self.assertRaises(PolicyValidationError):
            self.vault.rollback_policy(target_version=99, expected_version=1)
        self.vault.publish_policy(dict(self.base_policy, temperature_tau=1.8), expected_version=1)
        with self.assertRaises(StaleVersionConflictError):
            self.vault.rollback_policy(target_version=1, expected_version=1)

    def test_invalid_policy_parameters_rejected_before_db_write(self) -> None:
        bad_tau = dict(self.base_policy, temperature_tau=-0.5)
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(bad_tau, expected_version=1)

        bad_zones = dict(self.base_policy, zone_weights={"borosilicate_high": 0.0})
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(bad_zones, expected_version=1)

        self.assertEqual(self.vault.get_active_state().version, 1)

    def test_reopening_db_preserves_wal_policy_state_and_history(self) -> None:
        self.vault.publish_policy(dict(self.base_policy, total_seats=8), expected_version=1)
        reopened_db = FurnaceWalDb(self.db_path)
        reopened_vault = FurnacePolicyVaultService(reopened_db, initial_policy=self.base_policy)
        self.assertEqual(reopened_vault.get_active_state().version, 2)
        self.assertEqual(reopened_vault.get_active_state().policy["total_seats"], 8)
        self.assertEqual(len(reopened_vault.get_history()), 2)


if __name__ == "__main__":
    unittest.main()
