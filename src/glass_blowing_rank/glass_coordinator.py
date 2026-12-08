"""Top-level coordinator wiring all eight glass-blowing ranking subsystems."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .anneal_welford_norm.service import AnnealWelfordNormService
from .color_zone_div_mix.service import ColorZoneDivMixService
from .furnace_calibration.service import FurnaceCalibrationService
from .furnace_ndcg_eval.service import FurnaceNdcgEvalService
from .furnace_policy_vault.contracts import PolicyMutationResult, PolicyStateSnapshot
from .furnace_policy_vault.service import FurnacePolicyVaultService
from .furnace_wal_db import FurnaceWalDb
from .gaffer_ctx_prep.service import GafferContextPrepService
from .glass_rank_log.service import GlassRankLogService
from .glory_hole_ranker.service import GloryHoleRankerService
from .skimming_age_rerank.service import SkimmingAgeRerankService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "furnace_rank_policy.json"
DEFAULT_SEED_PATH = PROJECT_ROOT / "configs" / "glory_hole_seed.json"
DEFAULT_DIRTY_CANDS_PATH = PROJECT_ROOT / "sample_data" / "gaffer_candidates_dirty.json"
DEFAULT_DIRTY_SKIM_PATH = PROJECT_ROOT / "sample_data" / "skimming_windows_dirty.json"
DEFAULT_EVAL_PATH = PROJECT_ROOT / "sample_data" / "furnace_eval_cases.json"


def load_json_file(path: str | Path) -> dict[str, Any]:
    """Read and parse a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


class GlassCoordinator:
    """Orchestrates end-to-end furnace ranking, policy management, logging, and evaluation."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
    ) -> None:
        resolved_db = db_path or os.environ.get("GLASS_RANK_DB") or ":memory:"
        resolved_policy = Path(
            policy_path or os.environ.get("GLASS_RANK_POLICY") or DEFAULT_POLICY_PATH
        )
        initial_policy = load_json_file(resolved_policy)

        self.db = FurnaceWalDb(resolved_db)
        self.ctx_prep = GafferContextPrepService()
        self.welford = AnnealWelfordNormService(eps=float(initial_policy.get("welford_eps", 1e-8)))
        self.ranker = GloryHoleRankerService(
            temperature_tau=float(initial_policy.get("temperature_tau", 1.25)),
            ood_energy_threshold=float(initial_policy.get("ood_energy_threshold", 18.0)),
            feature_weights=initial_policy.get("feature_weights"),
        )
        self.diversifier = ColorZoneDivMixService(
            window_size=int(initial_policy.get("window_size", 3)),
            max_per_window=int(initial_policy.get("max_per_window", 1)),
            max_consecutive=int(initial_policy.get("max_consecutive", 1)),
            diversity_penalty=float(initial_policy.get("diversity_penalty", 0.15)),
            zone_weights=initial_policy.get("zone_weights"),
        )
        self.skimming = SkimmingAgeRerankService(
            decay_lambda=float(initial_policy.get("decay_lambda", 0.008)),
            decay_alpha=float(initial_policy.get("decay_alpha", 0.35)),
            min_skim_buffer_min=int(initial_policy.get("min_skim_buffer_min", 5)),
        )
        self.journal = GlassRankLogService(self.db)
        self.calibration = FurnaceCalibrationService(self.db)
        self.ranker.attach_calibration_service(self.calibration)
        self.policy_vault = FurnacePolicyVaultService(
            self.db,
            initial_policy=initial_policy,
            ranker_service=self.ranker,
            skimming_service=self.skimming,
            journal_service=self.journal,
        )
        self.evaluator = FurnaceNdcgEvalService()
        self._sync_diversifier_and_welford(self.policy_vault.get_active_state().policy)
        self._sync_calibration(self.policy_vault.get_active_state())

    def _sync_calibration(self, state: PolicyStateSnapshot) -> None:
        """Bind the calibration service to the active threshold-rule version.

        Rebinding with an unchanged (config_hash, rule_version) pair is a no-op,
        so same-version retries keep their adjudication registry; any threshold
        rule update evicts all previously issued receipts immediately.
        """
        policy = state.policy
        self.calibration.bind_rule(
            config_hash=state.config_hash,
            rule_version=state.version,
            base_ood_threshold=float(policy.get("ood_energy_threshold", 18.0)),
            recent_window_min=int(policy.get("calibration_recent_window_min", 240)),
            min_direct_samples=int(policy.get("calibration_min_direct_samples", 3)),
            drift_reference_c=float(policy.get("calibration_drift_reference_c", 25.0)),
            drift_sensitivity=float(policy.get("calibration_drift_sensitivity", 1.0)),
            failure_tighten_weight=float(policy.get("calibration_failure_tighten_weight", 1.0)),
            borrow_damping=float(policy.get("calibration_borrow_damping", 0.5)),
            min_tighten_factor=float(policy.get("calibration_min_tighten_factor", 0.35)),
        )

    def _sync_diversifier_and_welford(self, policy: dict[str, Any]) -> None:
        self.welford = AnnealWelfordNormService(eps=float(policy.get("welford_eps", 1e-8)))
        self.diversifier = ColorZoneDivMixService(
            window_size=int(policy.get("window_size", 3)),
            max_per_window=int(policy.get("max_per_window", 1)),
            max_consecutive=int(policy.get("max_consecutive", 1)),
            diversity_penalty=float(policy.get("diversity_penalty", 0.15)),
            zone_weights=policy.get("zone_weights"),
        )

    def get_policy_state(self) -> PolicyStateSnapshot:
        """Return current active policy version and metadata."""
        return self.policy_vault.get_active_state()

    def publish_policy(
        self,
        new_policy: dict[str, Any],
        expected_version: int,
        author: str = "studio-lead",
        reason: str = "policy update",
    ) -> PolicyMutationResult:
        """Publish a new policy with optimistic locking and cache invalidation."""
        result = self.policy_vault.publish_policy(
            new_policy,
            expected_version=expected_version,
            author=author,
            reason=reason,
        )
        self._sync_diversifier_and_welford(result.policy)
        self._sync_calibration(self.policy_vault.get_active_state())
        return result

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        author: str = "studio-lead",
        reason: str | None = None,
    ) -> PolicyMutationResult:
        """Roll back to a prior policy version with cache invalidation."""
        result = self.policy_vault.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
            author=author,
            reason=reason,
        )
        self._sync_diversifier_and_welford(result.policy)
        self._sync_calibration(self.policy_vault.get_active_state())
        return result

    def run_ranking_pipeline(
        self,
        raw_request: dict[str, Any],
        raw_candidates: list[dict[str, Any]],
        maintenance_windows: list[dict[str, Any]] | None = None,
        total_seats: int | None = None,
        record_journal: bool = True,
        export_journal_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute full 7-stage furnace slot ranking, diversification, and audit logging.

        The fine-rank stage adjudicates against the self-calibrated free-energy
        threshold and returns a calibration receipt. OOD-rejected requests never
        enter candidate ranking and are never journalled as selected slots.
        Retrying the same request under the same policy content reuses the
        registered adjudication and does not book the ledger twice.
        """
        active_state = self.policy_vault.get_active_state()
        self._sync_diversifier_and_welford(active_state.policy)
        self._sync_calibration(active_state)

        prep_report = self.ctx_prep.prepare(raw_request, raw_candidates)
        prepared_dicts = [slot.to_dict() for slot in prep_report.prepared_slots]

        welford_report = self.welford.normalize_batch(prepared_dicts)
        z_map = {row.slot_id: row.z_scores for row in welford_report.normalized_rows}

        rank_report = self.ranker.rank(
            prepared_dicts,
            z_scores_by_slot=z_map,
            request_context={
                "request_id": prep_report.request.request_id,
                "technique": prep_report.request.technique,
                "anneal_zone": prep_report.request.required_kiln_type,
            },
        )
        rejected = rank_report.status == "OOD_REJECTED"
        ranked_dicts = [c.to_dict() for c in rank_report.ranked_candidates]

        seats = int(total_seats if total_seats is not None else active_state.policy.get("total_seats", 6))
        div_schedule = self.diversifier.diversify(
            ranked_dicts,
            total_seats=seats,
            zone_weights=active_state.policy.get("zone_weights"),
        )
        div_dicts = [item.to_dict() for item in div_schedule.items]

        skim_report = self.skimming.rerank(
            div_dicts,
            maintenance_windows=maintenance_windows or [],
            reference_time_min=prep_report.request.reference_time_min,
        )

        journal_entry_dict: dict[str, Any] | None = None
        journal_duplicate: bool | None = None
        if record_journal and not rejected:
            entry, created = self.journal.append_receipt_once(
                request_id=prep_report.request.request_id,
                gaffer_name=prep_report.request.gaffer_name,
                config_hash=active_state.config_hash,
                policy_version=active_state.version,
                selected_slot_ids=[s.slot_id for s in skim_report.surviving_slots],
                zone_quotas=div_schedule.quota_allocation.quotas,
                blocked_slot_ids=[b.slot_id for b in skim_report.blocked_slots],
            )
            journal_entry_dict = entry.to_dict()
            journal_duplicate = not created

        export_info: dict[str, Any] | None = None
        if export_journal_path is not None:
            export_info = self.journal.export_chain_atomic(export_journal_path)

        receipt = rank_report.calibration_receipt
        return {
            "policy_version": active_state.version,
            "config_hash": active_state.config_hash,
            "adjudication": receipt.decision if receipt is not None else None,
            "calibration_receipt": receipt.to_dict() if receipt is not None else None,
            "context_prep": prep_report.to_dict(),
            "welford_norm": welford_report.to_dict(),
            "glory_hole_rank": rank_report.to_dict(),
            "color_zone_diversify": div_schedule.to_dict(),
            "skimming_rerank": skim_report.to_dict(),
            "journal_entry": journal_entry_dict,
            "journal_duplicate": journal_duplicate,
            "journal_export": export_info,
        }

    def ingest_verifications(self, raw_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Ingest recent furnace verification records used for threshold self-calibration."""
        report = self.calibration.ingest_verifications(raw_records)
        return report.to_dict()

    def get_calibration_state(self) -> dict[str, Any]:
        """Return the active calibration rule, drift telemetry, and receipt registry size."""
        self._sync_calibration(self.policy_vault.get_active_state())
        return self.calibration.get_state().to_dict()

    def verify_calibration_receipt(self, receipt_payload: dict[str, Any]) -> dict[str, Any]:
        """Verify a calibration receipt against the active threshold-rule version.

        Receipts issued before a threshold-rule update fail verification and
        therefore cannot be used to confirm furnace slots.
        """
        self._sync_calibration(self.policy_vault.get_active_state())
        return self.calibration.verify_receipt(receipt_payload).to_dict()

    def diversify_only(
        self,
        candidates: list[dict[str, Any]],
        total_seats: int,
        zone_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run standalone color-zone diversification and Hamilton quota allocation."""
        active_state = self.policy_vault.get_active_state()
        self._sync_diversifier_and_welford(active_state.policy)
        schedule = self.diversifier.diversify(
            candidates,
            total_seats=total_seats,
            zone_weights=zone_weights or active_state.policy.get("zone_weights"),
        )
        return schedule.to_dict()

    def skimming_filter_only(
        self,
        candidates: list[dict[str, Any]],
        maintenance_windows: list[dict[str, Any]],
        reference_time_min: int,
    ) -> dict[str, Any]:
        """Run standalone half-open skimming exclusion and residual-heat reranking."""
        report = self.skimming.rerank(
            candidates,
            maintenance_windows=maintenance_windows,
            reference_time_min=reference_time_min,
        )
        return report.to_dict()

    def evaluate_cases(
        self,
        cases: list[dict[str, Any]],
        k: int = 5,
        required_zones: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run offline NDCG@k, MRR, and color-zone coverage evaluation."""
        report = self.evaluator.evaluate_dataset(cases, k=k, required_zones=required_zones)
        return report.to_dict()

    def get_journal_chain(self) -> dict[str, Any]:
        """Return verified hash-chained schedule receipts."""
        return self.journal.get_chain_snapshot().to_dict()

    def run_demo(self, export_journal_path: str | Path | None = None) -> dict[str, Any]:
        """Execute clean workshop demo across ranking, policy update/rollback, and eval."""
        seed = load_json_file(os.environ.get("GLASS_RANK_SEED") or DEFAULT_SEED_PATH)
        eval_data = load_json_file(DEFAULT_EVAL_PATH)

        pipeline_res = self.run_ranking_pipeline(
            seed["request"],
            seed["candidates"],
            maintenance_windows=seed.get("maintenance_windows", []),
            export_journal_path=export_journal_path,
        )
        eval_res = self.evaluate_cases(
            eval_data["cases"],
            k=int(eval_data.get("k", 5)),
            required_zones=eval_data.get("required_zones"),
        )
        chain_res = self.get_journal_chain()
        return {
            "mode": "demo",
            "pipeline": pipeline_res,
            "evaluation": eval_res,
            "journal_chain": chain_res,
        }

    def run_degraded(self) -> dict[str, Any]:
        """Execute degraded dirty-data resilience showcase with extreme inputs."""
        dirty_cands = load_json_file(DEFAULT_DIRTY_CANDS_PATH)
        dirty_skim = load_json_file(DEFAULT_DIRTY_SKIM_PATH)
        eval_data = load_json_file(DEFAULT_EVAL_PATH)

        pipeline_res = self.run_ranking_pipeline(
            dirty_cands["request"],
            dirty_cands["candidates"],
            maintenance_windows=dirty_skim["maintenance_windows"],
            total_seats=4,
        )

        # Demonstrate mixed-length batch invariance on prepared dirty slots.
        prepared_dicts = pipeline_res["context_prep"]["prepared_slots"]
        by_id = {c["slot_id"]: c for c in prepared_dicts}
        batch_inputs = [
            ([by_id[sid] for sid in req["slot_ids"] if sid in by_id], int(req["reference_time_min"]))
            for req in dirty_skim["mixed_batch_requests"]
        ]
        batch_out = self.skimming.rerank_batch(
            batch_inputs,
            maintenance_windows=dirty_skim["maintenance_windows"],
        )
        single_out = [
            self.skimming.rerank(cands, dirty_skim["maintenance_windows"], ref_t)
            for cands, ref_t in batch_inputs
        ]
        max_batch_diff = 0.0
        for b_res, s_res in zip(batch_out, single_out):
            for bs, ss in zip(b_res.report.surviving_slots, s_res.surviving_slots):
                max_batch_diff = max(max_batch_diff, abs(bs.final_score - ss.final_score))

        # Demonstrate extreme +-500 logits stability.
        lse, probs, _ = self.ranker.rank(
            prepared_dicts, direct_logits=[500.0, -500.0, 120.0, 498.0][: len(prepared_dicts)]
        ).calibration.log_sum_exp, [], []
        extreme_rank = self.ranker.rank(
            prepared_dicts,
            direct_logits=[500.0, -500.0, 120.0, 498.0][: len(prepared_dicts)],
        )

        eval_res = self.evaluate_cases(
            eval_data["cases"],
            k=int(eval_data.get("k", 5)),
            required_zones=eval_data.get("required_zones"),
        )
        return {
            "mode": "degraded",
            "quarantined_count": pipeline_res["context_prep"]["quarantined_count"],
            "quarantined": pipeline_res["context_prep"]["quarantined"],
            "welford_stats": pipeline_res["welford_norm"]["feature_stats"],
            "extreme_logits_calibration": extreme_rank.calibration.to_dict(),
            "batch_invariance_max_diff": max_batch_diff,
            "skimming_blocked": pipeline_res["skimming_rerank"]["blocked_slots"],
            "invalid_windows": pipeline_res["skimming_rerank"]["invalid_windows"],
            "eval_buckets": eval_res["bucket_counts"],
            "pipeline_summary": {
                "surviving_slots": [
                    s["slot_id"] for s in pipeline_res["skimming_rerank"]["surviving_slots"]
                ],
                "quota_conserved": pipeline_res["color_zone_diversify"]["quota_allocation"]["conserved"],
            },
            "lse_sample": lse,
            "probs_sample": probs,
        }
