"""Unit tests for glass_rank_log module."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from glass_blowing_rank.furnace_wal_db import FurnaceWalDb
from glass_blowing_rank.glass_rank_log.service import GENESIS_HASH, GlassRankLogService


class TestGlassRankLog(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "journal.sqlite3"
        self.db = FurnaceWalDb(self.db_path)
        self.log = GlassRankLogService(self.db, config_hash="hash-v1")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_empty_chain_verifies_with_genesis_hash(self) -> None:
        snap = self.log.get_chain_snapshot()
        self.assertTrue(snap.verification.valid)
        self.assertEqual(snap.verification.total_entries, 0)
        self.assertEqual(snap.verification.head_hash, GENESIS_HASH)
        self.assertEqual(snap.verification.reason, "EMPTY_CHAIN")

    def test_appended_receipts_form_continuous_sha256_hash_chain(self) -> None:
        e1 = self.log.append_receipt(
            request_id="REQ-1",
            gaffer_name="Ada",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-1", "SLOT-2"],
            zone_quotas={"borosilicate_high": 1, "soda_lime_mid": 1},
            blocked_slot_ids=["SLOT-9"],
        )
        e2 = self.log.append_receipt(
            request_id="REQ-2",
            gaffer_name="Bram",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-3"],
            zone_quotas={"lead_crystal_low": 1},
        )
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        snap = self.log.get_chain_snapshot()
        self.assertTrue(snap.verification.valid)
        self.assertEqual(snap.verification.total_entries, 2)
        self.assertEqual(snap.verification.head_hash, e2.entry_hash)

    def test_tampering_persisted_row_is_detected_by_chain_verification(self) -> None:
        self.log.append_receipt(
            request_id="REQ-1",
            gaffer_name="Ada",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-1"],
            zone_quotas={"borosilicate_high": 1},
        )
        self.log.append_receipt(
            request_id="REQ-2",
            gaffer_name="Bram",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-2"],
            zone_quotas={"soda_lime_mid": 1},
        )
        # Mutate gaffer_name directly inside SQLite without updating entry_hash.
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("UPDATE schedule_journal SET gaffer_name = 'Mallory' WHERE seq_no = 1")
        conn.commit()
        conn.close()

        self.log.invalidate_for_config("hash-v1")
        snap = self.log.get_chain_snapshot()
        self.assertFalse(snap.verification.valid)
        self.assertEqual(snap.verification.broken_seq_no, 1)
        self.assertIn("tamper", snap.verification.reason)

    def test_config_hash_cache_hits_and_evicts_on_invalidation(self) -> None:
        self.log.append_receipt(
            request_id="REQ-1",
            gaffer_name="Ada",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-1"],
            zone_quotas={"borosilicate_high": 1},
        )
        s1 = self.log.get_chain_snapshot()
        self.assertFalse(s1.cache_hit)
        s2 = self.log.get_chain_snapshot()
        self.assertTrue(s2.cache_hit)

        evicted = self.log.invalidate_for_config("hash-v2")
        self.assertEqual(evicted, 1)
        s3 = self.log.get_chain_snapshot()
        self.assertFalse(s3.cache_hit)
        self.assertEqual(s3.config_hash, "hash-v2")

    def test_atomic_export_writes_valid_json_with_no_leftover_tmp(self) -> None:
        self.log.append_receipt(
            request_id="REQ-EXPORT",
            gaffer_name="Corin",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-1", "SLOT-3"],
            zone_quotas={"borosilicate_high": 1, "lead_crystal_low": 1},
        )
        out_file = Path(self.tmp_dir.name) / "exports" / "chain.json"
        meta = self.log.export_chain_atomic(out_file)
        self.assertTrue(out_file.is_file())
        self.assertTrue(meta["chain_valid"])
        self.assertEqual(meta["total_entries"], 1)
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded["entries"][0]["request_id"], "REQ-EXPORT")
        tmp_leftovers = [p for p in out_file.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(tmp_leftovers, [])

    def test_append_invalidates_prior_cached_snapshot(self) -> None:
        s1 = self.log.get_chain_snapshot()
        self.assertEqual(s1.verification.total_entries, 0)
        self.log.append_receipt(
            request_id="REQ-NEW",
            gaffer_name="Daria",
            config_hash="hash-v1",
            policy_version=1,
            selected_slot_ids=["SLOT-7"],
            zone_quotas={"soda_lime_mid": 1},
        )
        s2 = self.log.get_chain_snapshot()
        self.assertFalse(s2.cache_hit)
        self.assertEqual(s2.verification.total_entries, 1)


if __name__ == "__main__":
    unittest.main()
