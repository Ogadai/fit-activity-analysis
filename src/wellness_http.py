"""Shared HTTP endpoints for daily wellness/biometric ingestion and internal rider proxying."""

from __future__ import annotations

import logging
import secrets
from typing import Any

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src import config, db

logger = logging.getLogger(__name__)

_MAX_BATCH_RECORDS = 366


def _expected_wellness_token() -> str:
    """Return configured WELLNESS_API_TOKEN, falling back to WORKOUT_SYNC_TOKEN if unset."""
    return (config.WELLNESS_API_TOKEN or config.WORKOUT_SYNC_TOKEN or "").strip()


def is_wellness_authorized(request: Request) -> bool:
    """Verify optional Authorization: Bearer token on HTTP wellness endpoints."""
    expected = _expected_wellness_token()
    if not expected:
        return True
    auth_header = request.headers.get("authorization", "")
    if not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return bool(provided) and secrets.compare_digest(provided, expected)


def _parse_proxy_targets() -> dict[str, str]:
    """Parse WELLNESS_PROXY_TARGETS ('chris=http://cycling-mcp-chris:8050,...') into a dict."""
    raw = (config.WELLNESS_PROXY_TARGETS or "").strip()
    targets: dict[str, str] = {}
    if not raw:
        return targets
    for entry in raw.split(","):
        item = entry.strip()
        if not item or "=" not in item:
            continue
        rider, url = item.split("=", 1)
        clean_rider = rider.strip().lower()
        clean_url = url.strip().rstrip("/")
        if clean_rider and clean_url:
            targets[clean_rider] = clean_url
    return targets


async def http_ingest_wellness(request: Request) -> Response:
    """
    POST /wellness — Upsert one or more daily wellness/biometric records into this container's DB.

    Accepts:
    - Single JSON object: {"date": "2026-12-18", "resting_hr": 52, "hrv_rmssd": 68, "weight_kg": 74.5, ...}
    - Batch list of objects: [{"date": ...}, ...]
    - Wrapped batch object: {"records": [...]} or {"entries": [...]}
    """
    if not is_wellness_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    overwrite = False
    records: list[Any]
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        overwrite = bool(payload.get("overwrite", False))
        if isinstance(payload.get("records"), list):
            records = payload["records"]
        elif isinstance(payload.get("entries"), list):
            records = payload["entries"]
        else:
            records = [payload]
    else:
        return JSONResponse(
            {"error": "Expected a JSON object or array of wellness records."},
            status_code=400,
        )

    if not records:
        return JSONResponse({"error": "No wellness records provided."}, status_code=400)
    if len(records) > _MAX_BATCH_RECORDS:
        return JSONResponse(
            {"error": f"Batch size exceeds maximum of {_MAX_BATCH_RECORDS} records."},
            status_code=400,
        )

    results: list[dict[str, Any]] = []
    saved_count = 0
    skipped_count = 0
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            return JSONResponse(
                {"error": f"Record at index {idx} must be a JSON object."},
                status_code=400,
            )
        rec = dict(item)
        rec.setdefault("source", "home_assistant")
        rec_overwrite = bool(rec.get("overwrite", overwrite))
        try:
            res = db.upsert_daily_wellness(rec, overwrite=rec_overwrite)
        except ValueError as exc:
            return JSONResponse(
                {"error": f"Record at index {idx}: {exc}"},
                status_code=400,
            )
        if res.get("saved"):
            saved_count += 1
        elif res.get("skipped"):
            skipped_count += 1
        results.append(res)

    return JSONResponse(
        {
            "ok": True,
            "rider": config.RIDER_NAME,
            "saved_count": saved_count,
            "skipped_count": skipped_count,
            "results": results,
        }
    )


async def http_get_wellness(request: Request) -> Response:
    """GET /wellness?days=14 — Return wellness summary and recent daily rows for verification."""
    if not is_wellness_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    raw_days = request.query_params.get("days", "14")
    try:
        days = max(1, min(int(raw_days), 365))
    except ValueError:
        return JSONResponse({"error": "Query parameter 'days' must be an integer."}, status_code=400)

    summary = db.compute_wellness_summary(recent_days=min(days, 60))
    history = db.get_daily_wellness(days=days, compact=True)
    return JSONResponse(
        {
            "rider": config.RIDER_NAME,
            "days": days,
            "summary": summary,
            "records": history,
        }
    )


async def http_wellness_for_rider(request: Request) -> Response:
    """
    GET/POST /wellness/{rider} — Single-port router for household riders.
    Writes locally when {rider} matches this container's RIDER_NAME, or forwards over
    Docker's internal network using WELLNESS_PROXY_TARGETS.
    """
    if not is_wellness_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    rider = (request.path_params.get("rider") or "").strip().lower()
    if not rider:
        return JSONResponse({"error": "Missing rider name."}, status_code=400)

    if rider == config.RIDER_NAME:
        if request.method.upper() == "GET":
            return await http_get_wellness(request)
        return await http_ingest_wellness(request)

    targets = _parse_proxy_targets()
    base_url = targets.get(rider)
    if not base_url:
        known = sorted({config.RIDER_NAME, *targets.keys()})
        return JSONResponse(
            {
                "error": f"Unknown wellness rider '{rider}'. Configured riders: {', '.join(known)}."
            },
            status_code=404,
        )

    target_url = f"{base_url}/wellness"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    forward_headers: dict[str, str] = {}
    auth_header = request.headers.get("authorization")
    if auth_header:
        forward_headers["Authorization"] = auth_header
    content_type = request.headers.get("content-type")
    if content_type:
        forward_headers["Content-Type"] = content_type

    body = await request.body() if request.method.upper() == "POST" else None
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            upstream = await client.request(
                method=request.method,
                url=target_url,
                headers=forward_headers,
                content=body,
            )
    except httpx.HTTPError as exc:
        logger.warning("Failed to proxy wellness request for rider '%s' to %s: %s", rider, base_url, exc)
        return JSONResponse(
            {"error": f"Upstream wellness service for '{rider}' is unreachable."},
            status_code=502,
        )

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
    )
