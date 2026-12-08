"""Standard-library ThreadingHTTPServer JSON API for glass_blowing_rank."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .furnace_policy_vault.service import PolicyValidationError
from .furnace_wal_db import StaleVersionConflictError
from .gaffer_ctx_prep.service import RequestValidationError
from .glass_coordinator import GlassCoordinator

ROUTE_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy hash probe"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/furnace/rank", "summary": "Full furnace ranking, zone mixing, skimming gate, and journal logging"},
    {"method": "POST", "path": "/api/furnace/diversify", "summary": "Annealing color-zone sliding-window diversification and Hamilton quotas"},
    {"method": "POST", "path": "/api/furnace/skimming-filter", "summary": "Half-open skimming window filtering and residual-heat decay reranking"},
    {"method": "GET", "path": "/api/policy/state", "summary": "Inspect active policy version, config_hash, and cache telemetry"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Optimistic-locked policy publish with downstream cache invalidation"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Optimistic-locked policy rollback to a historical version"},
    {"method": "POST", "path": "/api/eval/ndcg", "summary": "Offline NDCG@k, MRR, and color-zone coverage evaluation"},
    {"method": "GET", "path": "/api/journal/chain", "summary": "Fetch and verify SHA-256 hash-chained schedule receipts"},
    {"method": "POST", "path": "/api/calibration/verifications", "summary": "Ingest recent furnace verification records for threshold self-calibration"},
    {"method": "GET", "path": "/api/calibration/state", "summary": "Inspect active calibration rule, drift telemetry, and receipt registry"},
    {"method": "POST", "path": "/api/calibration/receipts/verify", "summary": "Verify a calibration receipt against the active threshold-rule version"},
]


class BadRequestError(ValueError):
    """Raised when an HTTP client sends malformed JSON or missing/invalid parameters."""


def _make_handler(coordinator: GlassCoordinator) -> type[BaseHTTPRequestHandler]:
    class GlassRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise BadRequestError("Content-Length header is required")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("Invalid Content-Length header") from exc
            if length <= 0 or length > 8 * 1024 * 1024:
                raise BadRequestError("Request body must be non-empty and <= 8 MiB")
            raw_bytes = self.rfile.read(length)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequestError(f"Malformed JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise BadRequestError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/healthz":
                state = coordinator.get_policy_state()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "glass_blowing_rank",
                        "policy_version": state.version,
                        "config_hash": state.config_hash,
                    },
                )
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_MANIFEST})
                return
            if path == "/api/policy/state":
                state = coordinator.get_policy_state().to_dict()
                state["history_count"] = len(coordinator.policy_vault.get_history())
                state["downstream_caches"] = {
                    "glory_hole_ranker": coordinator.ranker.cache_stats(),
                    "skimming_age_rerank": coordinator.skimming.cache_stats(),
                    "glass_rank_log": coordinator.journal.cache_stats(),
                    "furnace_calibration": coordinator.calibration.cache_stats(),
                }
                self._send_json(HTTPStatus.OK, state)
                return
            if path == "/api/journal/chain":
                self._send_json(HTTPStatus.OK, coordinator.get_journal_chain())
                return
            if path == "/api/calibration/state":
                self._send_json(HTTPStatus.OK, coordinator.get_calibration_state())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/furnace/rank":
                    if "request" not in body or "candidates" not in body:
                        raise BadRequestError("Fields 'request' and 'candidates' are required")
                    windows = body.get("maintenance_windows", [])
                    if not isinstance(windows, list):
                        raise BadRequestError("Field 'maintenance_windows' must be a list")
                    seats = body.get("total_seats")
                    if seats is not None and (isinstance(seats, bool) or not isinstance(seats, int) or seats < 1):
                        raise BadRequestError("Field 'total_seats' must be a positive integer")
                    record_journal = bool(body.get("record_journal", True))
                    result = coordinator.run_ranking_pipeline(
                        body["request"],
                        body["candidates"],
                        maintenance_windows=windows,
                        total_seats=seats,
                        record_journal=record_journal,
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/furnace/diversify":
                    cands = body.get("candidates")
                    total_seats = body.get("total_seats")
                    if not isinstance(cands, list):
                        raise BadRequestError("Field 'candidates' must be a list")
                    if isinstance(total_seats, bool) or not isinstance(total_seats, int) or total_seats < 0:
                        raise BadRequestError("Field 'total_seats' must be a non-negative integer")
                    zone_weights = body.get("zone_weights")
                    if zone_weights is not None and not isinstance(zone_weights, dict):
                        raise BadRequestError("Field 'zone_weights' must be an object")
                    result = coordinator.diversify_only(cands, total_seats=total_seats, zone_weights=zone_weights)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/furnace/skimming-filter":
                    cands = body.get("candidates")
                    windows = body.get("maintenance_windows")
                    ref_time = body.get("reference_time_min")
                    if not isinstance(cands, list) or not isinstance(windows, list):
                        raise BadRequestError("Fields 'candidates' and 'maintenance_windows' must be lists")
                    if isinstance(ref_time, bool) or not isinstance(ref_time, int):
                        raise BadRequestError("Field 'reference_time_min' must be an integer")
                    result = coordinator.skimming_filter_only(
                        cands, maintenance_windows=windows, reference_time_min=ref_time
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/policy/publish":
                    if "policy" not in body or "expected_version" not in body:
                        raise BadRequestError("Fields 'policy' and 'expected_version' are required")
                    expected_ver = body["expected_version"]
                    if isinstance(expected_ver, bool) or not isinstance(expected_ver, int):
                        raise BadRequestError("Field 'expected_version' must be an integer")
                    result = coordinator.publish_policy(
                        body["policy"],
                        expected_version=expected_ver,
                        author=str(body.get("author", "api-client")),
                        reason=str(body.get("reason", "api publish")),
                    ).to_dict()
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/policy/rollback":
                    if "target_version" not in body or "expected_version" not in body:
                        raise BadRequestError("Fields 'target_version' and 'expected_version' are required")
                    target_ver = body["target_version"]
                    expected_ver = body["expected_version"]
                    if (
                        isinstance(target_ver, bool)
                        or not isinstance(target_ver, int)
                        or isinstance(expected_ver, bool)
                        or not isinstance(expected_ver, int)
                    ):
                        raise BadRequestError("target_version and expected_version must be integers")
                    result = coordinator.rollback_policy(
                        target_version=target_ver,
                        expected_version=expected_ver,
                        author=str(body.get("author", "api-client")),
                        reason=body.get("reason"),
                    ).to_dict()
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/eval/ndcg":
                    cases = body.get("cases")
                    if not isinstance(cases, list):
                        raise BadRequestError("Field 'cases' must be a list")
                    k = body.get("k", 5)
                    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                        raise BadRequestError("Field 'k' must be a positive integer")
                    req_zones = body.get("required_zones")
                    if req_zones is not None and not isinstance(req_zones, list):
                        raise BadRequestError("Field 'required_zones' must be a list")
                    result = coordinator.evaluate_cases(cases, k=k, required_zones=req_zones)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/calibration/verifications":
                    records = body.get("records")
                    if not isinstance(records, list):
                        raise BadRequestError("Field 'records' must be a list")
                    result = coordinator.ingest_verifications(records)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/calibration/receipts/verify":
                    if "receipt" not in body:
                        raise BadRequestError("Field 'receipt' is required")
                    result = coordinator.verify_calibration_receipt(body["receipt"])
                    self._send_json(HTTPStatus.OK, result)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
            except StaleVersionConflictError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": "STALE_POLICY_VERSION",
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                        "detail": str(exc),
                    },
                )
            except (
                BadRequestError,
                RequestValidationError,
                PolicyValidationError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "INVALID_REQUEST", "detail": str(exc)},
                )

    return GlassRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    coordinator: GlassCoordinator | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the provided GlassCoordinator."""
    coord = coordinator or GlassCoordinator()
    handler_cls = _make_handler(coord)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    """Start the HTTP API server."""
    parser = argparse.ArgumentParser(description="Glass Blowing Rank HTTP API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=None)
    parser.add_argument("--policy-config", default=None)
    args = parser.parse_args(argv)

    coord = GlassCoordinator(db_path=args.db, policy_path=args.policy_config)
    server = create_server(host=args.host, port=args.port, coordinator=coord)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
