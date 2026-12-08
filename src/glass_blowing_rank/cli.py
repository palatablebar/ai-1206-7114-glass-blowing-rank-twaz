"""Command-line interface for glass_blowing_rank workshop scheduling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .furnace_policy_vault.service import PolicyValidationError
from .furnace_wal_db import StaleVersionConflictError
from .gaffer_ctx_prep.service import RequestValidationError
from .glass_coordinator import (
    DEFAULT_EVAL_PATH,
    DEFAULT_SEED_PATH,
    GlassCoordinator,
    load_json_file,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with demo, degraded, rank, policy, and eval subcommands."""
    parser = argparse.ArgumentParser(
        prog="glass_blowing_rank.cli",
        description="Hot glass blowing workshop furnace ranking, zone diversification, and skimming gate CLI",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite WAL database (default: :memory:)")
    parser.add_argument("--policy-config", default=None, help="Path to seed policy JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full seeded studio ranking and evaluation demo")
    p_demo.add_argument("--export-journal", default=None, help="Optional atomic JSON export path")

    sub.add_parser("degraded", help="Run dirty-data and extreme numerical stability demo")

    p_rank = sub.add_parser("rank", help="Execute end-to-end ranking pipeline on JSON inputs")
    p_rank.add_argument("--input", default=str(DEFAULT_SEED_PATH), help="JSON file with request/candidates/maintenance_windows")
    p_rank.add_argument("--seats", type=int, default=None, help="Override total seats")
    p_rank.add_argument("--export-journal", default=None, help="Optional atomic JSON export path")

    p_policy = sub.add_parser("policy", help="Inspect, publish, or roll back furnace ranking policies")
    policy_sub = p_policy.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("state", help="Show active policy version and history count")

    p_pub = policy_sub.add_parser("publish", help="Publish a new policy version with optimistic lock")
    p_pub.add_argument("--policy-file", required=True, help="JSON file containing policy dictionary")
    p_pub.add_argument("--expected-version", type=int, required=True, help="Expected active policy version")
    p_pub.add_argument("--author", default="cli-operator")
    p_pub.add_argument("--reason", default="cli publish")

    p_rb = policy_sub.add_parser("rollback", help="Roll back to a historical policy version")
    p_rb.add_argument("--target-version", type=int, required=True)
    p_rb.add_argument("--expected-version", type=int, required=True)
    p_rb.add_argument("--author", default="cli-operator")
    p_rb.add_argument("--reason", default=None)

    p_eval = sub.add_parser("eval", help="Compute offline NDCG@k, MRR, and color-zone coverage")
    p_eval.add_argument("--cases", default=str(DEFAULT_EVAL_PATH), help="Evaluation dataset JSON path")
    p_eval.add_argument("--k", type=int, default=5, help="Ranking cutoff k")

    p_cal = sub.add_parser("calibration", help="Inspect calibration rule, ingest verifications, or verify receipts")
    cal_sub = p_cal.add_subparsers(dest="calibration_action", required=True)
    cal_sub.add_parser("state", help="Show active calibration rule and furnace drift telemetry")

    p_cal_ing = cal_sub.add_parser("ingest", help="Ingest furnace verification records from a JSON file")
    p_cal_ing.add_argument("--file", required=True, help="JSON file containing a 'records' list")

    p_cal_ver = cal_sub.add_parser("verify", help="Verify a calibration receipt from a JSON file")
    p_cal_ver.add_argument("--file", required=True, help="JSON file containing a receipt object")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI command and emit JSON output to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)
    coord = GlassCoordinator(db_path=args.db, policy_path=args.policy_config)

    try:
        if args.command == "demo":
            result = coord.run_demo(export_journal_path=args.export_journal)
        elif args.command == "degraded":
            result = coord.run_degraded()
        elif args.command == "rank":
            payload = load_json_file(Path(args.input))
            result = coord.run_ranking_pipeline(
                payload["request"],
                payload["candidates"],
                maintenance_windows=payload.get("maintenance_windows", []),
                total_seats=args.seats,
                export_journal_path=args.export_journal,
            )
        elif args.command == "policy":
            if args.policy_action == "state":
                state = coord.get_policy_state().to_dict()
                state["history_count"] = len(coord.policy_vault.get_history())
                state["downstream_caches"] = {
                    "glory_hole_ranker": coord.ranker.cache_stats(),
                    "skimming_age_rerank": coord.skimming.cache_stats(),
                    "glass_rank_log": coord.journal.cache_stats(),
                }
                result = state
            elif args.policy_action == "publish":
                policy_payload = load_json_file(args.policy_file)
                result = coord.publish_policy(
                    policy_payload,
                    expected_version=args.expected_version,
                    author=args.author,
                    reason=args.reason,
                ).to_dict()
            elif args.policy_action == "rollback":
                result = coord.rollback_policy(
                    target_version=args.target_version,
                    expected_version=args.expected_version,
                    author=args.author,
                    reason=args.reason,
                ).to_dict()
            else:
                parser.error(f"Unknown policy action: {args.policy_action}")
                return 2
        elif args.command == "eval":
            eval_payload = load_json_file(args.cases)
            result = coord.evaluate_cases(
                eval_payload["cases"],
                k=args.k,
                required_zones=eval_payload.get("required_zones"),
            )
        elif args.command == "calibration":
            if args.calibration_action == "state":
                result = coord.get_calibration_state()
            elif args.calibration_action == "ingest":
                payload = load_json_file(args.file)
                if "records" not in payload:
                    raise ValueError("verification file must contain a 'records' list")
                result = coord.ingest_verifications(payload["records"])
            elif args.calibration_action == "verify":
                payload = load_json_file(args.file)
                receipt = payload.get("receipt", payload)
                result = coord.verify_calibration_receipt(receipt)
            else:
                parser.error(f"Unknown calibration action: {args.calibration_action}")
                return 2
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RequestValidationError, PolicyValidationError, StaleVersionConflictError, ValueError, KeyError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
