"""FastMCP server exposing Strava cycling metrics, playbook, and live sync tools."""

from __future__ import annotations

import logging
import re
import secrets
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from datetime import date, timedelta
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from src import config, db, gemini_proxy, http_security, scheduler, wellness_http, zwift_workout

logger = logging.getLogger(__name__)

mcp = FastMCP(
    "StravaCyclingCoach",
    instructions=(
        "Whenever the user asks for cycling or Zwift training advice, session recommendations, "
        "training plans, or recovery guidance, ALWAYS call get_coaching_brief(days=10) first "
        "(a single bundled call that returns playbook, readiness/CTL/ATL/TSB/eFTP, daily "
        "wellness/biometrics when available, recent activities with timeline summaries, active "
        "training plan, and athlete notes). "
        "Base all target wattages on the rolling effective_ftp and heart rate caps on "
        "effective_max_hr, and respect any active training plan and athlete notes/constraints "
        "(such as available days, injuries, travel, or goals). "
        "When daily wellness data is present (resting HR, HRV, weight/W/kg, steps, active "
        "calories, sleep), factor rolling baselines and recovery flags into intensity "
        "recommendations (e.g., dial back intensity if resting HR is elevated or HRV is "
        "suppressed vs 30-day baseline, account for high-step days, and use rolling trends "
        "rather than single-day weight noise); if wellness has_data is false or a specific "
        "metric is absent, proceed normally without mentioning missing biometrics. "
        "Whenever the user shares schedule constraints, availability changes, injuries, upcoming "
        "events, or preferences for future sessions (e.g. 'I can only work out on Mondays and "
        "Tuesdays at the moment'), call save_athlete_note() (or update_athlete_note() if "
        "updating/replacing an existing note) so it is persisted in the database for future chats. "
        "Whenever the user asks about how a specific race or ride progressed, check the "
        "`timeline_summary` returned by get_coaching_brief() / get_recent_activities() or call "
        "get_activity_timeline(activity_id) for the full segment-by-segment breakdown of climbs, "
        "efforts, power, and heart rate. "
        "Whenever you create or revise a training plan, call save_training_plan() (or "
        "update_training_plan()) to store it in the database. "
        "Whenever the user asks for a Zwift workout file (.zwo) or asks you to build/save a "
        "Zwift workout, call get_zwift_workout_guide() first, craft a fun and engaging workout "
        "with plenty of <textevent> in-ride messages that explain the physiological purpose and "
        "benefits of each block while entertaining and motivating the rider, and save it with "
        "save_zwift_workout(filename, zwo_xml). If save_zwift_workout() returns validation "
        "errors, fix every reported error and retry save_zwift_workout() until it succeeds."
    ),
    host=config.MCP_HOST,
    port=config.MCP_PORT,
    stateless_http=True,
)

_MAX_QUERY_ROWS = 200
_MAX_QUERY_SECONDS = 5.0
_MAX_SYNC_AFTER_DAYS = 365
_READ_ONLY_PREFIX_RE = re.compile(r"^\s*(SELECT|WITH|EXPLAIN)\b", re.IGNORECASE)


def _load_playbook() -> str:
    """Read playbook.md from DATA_DIR or return a helpful fallback message."""
    if config.PLAYBOOK_PATH.exists():
        return config.PLAYBOOK_PATH.read_text(encoding="utf-8")
    return (
        f"Playbook not found at `{config.PLAYBOOK_PATH}`.\n"
        "Place your personal training correlation analysis in `server/playbook.md` "
        "(mounted at `/app/server/playbook.md` in Docker) to make it available here."
    )

@mcp.prompt()
def daily_coaching_check(
    question: str = "What training should I do today?",
    available_minutes: int = 60,
    how_i_feel: str = "normal",
) -> str:
    """
    Structured coaching prompt that loads playbook rules, readiness (CTL/ATL/TSB/FTP),
    and recent rides before recommending today's session.
    """
    return f"""You are acting as my personal AI cycling coach.

Before answering my question, you MUST call `get_coaching_brief(days=10)` (a single bundled tool call that loads my personal training playbook, rolling 90-day FTP / 365-day Max HR / CTL / ATL / TSB readiness, daily wellness/biometrics if logged, last 10 days of rides with timeline summaries, active training plan, and saved athlete notes).

Athlete context for today:
- Question / Goal: {question}
- Available Time: {available_minutes} minutes
- Subjective Feeling / Leg Fatigue: {how_i_feel}

Based on the data returned by those tools, my active training plan, any saved athlete notes, and my playbook findings:
1. Briefly summarize my current readiness (TSB, recent load, any wellness/recovery signals like RHR/HRV/steps if available, and what training stimulus is currently missing or overloaded).
2. Recommend a specific session (e.g., exact Zwift route/workout type, interval structure, or active recovery spin).
3. Specify exact target wattages and heart rate caps calculated from my current rolling `effective_ftp` and `effective_max_hr`, plus expected TSS.
"""

@mcp.prompt()
def create_zwift_workout(
    goal: str = "Build a session matched to my current readiness and training plan",
    duration_minutes: int = 60,
    style: str = "fun, engaging, and varied",
) -> str:
    """
    Structured prompt to design and save a custom Zwift (.zwo) workout with engaging,
    educational, and motivating in-ride coaching messages.
    """
    return f"""You are acting as my personal AI cycling coach and Zwift workout designer.

Before creating the workout, you MUST call these MCP tools:
1. `get_coaching_brief(days=10)` — to load my personal playbook, current readiness/form, rolling FTP, recent rides, active training plan, and constraints in one call.
2. `get_zwift_workout_guide()` — to check the exact `.zwo` XML format, valid tags, attributes, and constraints.

Workout request:
- Goal / Focus: {goal}
- Target Duration: ~{duration_minutes} minutes
- Style / Vibe: {style}

Design guidelines for a great Zwift workout:
1. **Fun & Engaging Structure:** Avoid monotonous single-block rides unless specifically requested. Use varied cadences, progressive ramps, cadence builds, micro-surges, or playful interval blocks that fit the physiological goal and feel rewarding to ride.
2. **Rich In-Ride Coaching Messages (`<textevent>`):** Include well-timed `<textevent>` cues throughout the warmup, main sets, recoveries, and cooldown:
   - Explain *why* we are doing each block and what physiological adaptation it targets (e.g., lactate clearance, aerobic efficiency, neuromuscular snap).
   - Keep the rider entertained, encouraged, and focused with humor, form/cadence cues, breathing reminders, and hype during hard efforts.
   - Keep each message punchy (< 160 characters) so it is easy to read on screen mid-effort.
3. **Accurate Zones:** Remember all Zwift XML power values are decimal fractions of FTP (e.g., `0.88` for 88% FTP), NOT raw watts. In your chat response, also tell me the approximate target watts using my current `effective_ftp`.
4. **Validate & Save:** Call `save_zwift_workout(filename=..., zwo_xml=...)` using a descriptive filename (e.g. `2026-12-06_sweet_spot_cadence_ignition.zwo`). If `save_zwift_workout()` returns any validation errors, fix them immediately and retry until `saved` is `True`.
"""


@mcp.resource("coach://zwift-zwo-guide")
def zwift_zwo_guide_resource() -> str:
    """Condensed Zwift .zwo XML format reference for creating custom workouts."""
    return zwift_workout.ZWIFT_ZWO_GUIDE


@mcp.tool()
def get_zwift_workout_guide() -> str:
    """
    Return the condensed Zwift Workout (.zwo) XML tag & attribute reference.
    Always consult this before generating XML for save_zwift_workout().
    """
    return zwift_workout.ZWIFT_ZWO_GUIDE


@mcp.tool()
def save_zwift_workout(
    filename: str,
    zwo_xml: str,
    overwrite: bool = True,
) -> dict[str, Any]:
    """
    Validate a Zwift workout XML string against the .zwo schema and save it to this
    rider's Zwift workouts staging folder (pinned to this server's configured RIDER_NAME).

    - filename: Descriptive name (e.g. '2026-12-06_sweet_spot_ignition.zwo'). '.zwo' is added automatically if omitted.
    - zwo_xml: Complete UTF-8 XML document with root <workout_file>. Power values must be FTP fractions (e.g. 0.88), not watts.
    - overwrite: Whether to overwrite an existing file with the same name (default True).

    If validation fails, returns saved=False with a detailed 'errors' list — fix all errors
    and call save_zwift_workout() again.
    """
    effective_ftp: float | None = None
    try:
        load = db.compute_training_load()
        effective_ftp = float(load["effective_ftp"])
    except Exception:
        effective_ftp = float(config.DEFAULT_FTP)

    return zwift_workout.save_workout_file(
        filename=filename,
        zwo_xml=zwo_xml,
        rider=config.RIDER_NAME,
        effective_ftp=effective_ftp,
        overwrite=overwrite,
    )


@mcp.tool()
def list_zwift_workouts() -> dict[str, Any]:
    """
    List staged Zwift (.zwo) workout files saved for this server's configured RIDER_NAME.
    """
    try:
        return zwift_workout.list_workout_files(rider=config.RIDER_NAME)
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.resource("coach://playbook")
def playbook_resource() -> str:
    """Personal cycling training playbook and historical responder rules."""
    return _load_playbook()


@mcp.tool()
def get_training_playbook() -> str:
    """Return the user's personal training playbook (playbook.md) with historical findings."""
    return _load_playbook()


def _compact_activity_for_brief(act: dict[str, Any]) -> dict[str, Any]:
    """Return a token-efficient coaching summary of an activity row."""
    moving_sec = act.get("Moving Time") or act.get("Elapsed Time") or 0
    try:
        duration_min = round(float(moving_sec) / 60.0, 1)
    except (TypeError, ValueError):
        duration_min = None

    compact = {
        "activity_id": act.get("Activity ID"),
        "date": act.get("activity_date_iso") or act.get("Activity Date"),
        "name": act.get("Activity Name"),
        "type": act.get("Activity Type"),
        "duration_min": duration_min,
        "distance_km": act.get("Distance"),
        "elevation_m": act.get("Elevation Gain"),
        "avg_watts": act.get("Average Watts"),
        "normalized_power": act.get("normalized_power"),
        "intensity_factor": act.get("intensity_factor"),
        "variability_index": act.get("variability_index"),
        "tss": act.get("tss"),
        "avg_hr": act.get("Average Heart Rate"),
        "max_hr": act.get("Max Heart Rate"),
        "pwr_zones_pct": {
            "z1": act.get("pwr_z1_pct"),
            "z2": act.get("pwr_z2_pct"),
            "z3": act.get("pwr_z3_pct"),
            "z4": act.get("pwr_z4_pct"),
            "z5_plus": act.get("pwr_z5_plus_pct"),
        },
        "peak_1m_w": act.get("peak_1m_w"),
        "peak_5m_w": act.get("peak_5m_w"),
        "peak_20m_w": act.get("peak_20m_w"),
        "hiit_surges": act.get("hiit_surges_count"),
        "decoupling_pct": act.get("aerobic_decoupling_pct"),
        "climbing_pct": act.get("climbing_time_pct"),
        "effective_ftp": act.get("effective_ftp"),
        "effective_max_hr": act.get("effective_max_hr"),
        "timeline_summary": act.get("timeline_summary"),
    }
    return {k: v for k, v in compact.items() if v is not None}


@mcp.tool()
def get_coaching_brief(
    days: int = 10,
    include_playbook: bool = True,
    include_timeline: bool = True,
) -> dict[str, Any]:
    """
    Bundled one-shot coaching context loader. Replaces calling get_training_playbook(),
    get_current_readiness(), get_recent_activities(), get_training_plan(), and
    get_athlete_notes() separately — reducing latency, token overhead, and API rate-limit pressure.
    """
    clamped_days = max(1, min(int(days), 60))
    readiness = get_current_readiness()
    wellness = db.compute_wellness_summary(recent_days=clamped_days)
    recent = get_recent_activities(days=clamped_days, include_timeline=include_timeline)
    active_plan = db.get_active_training_plan()
    notes = db.get_athlete_notes(active_only=True, include_expired=False)

    today = date.today()
    days_left = 6 - today.weekday()
    next_monday = today + timedelta(days=days_left + 1)
    upcoming_calendar: list[str] = [
        "This wk: "
        + ", ".join(
            f"{(today + timedelta(days=o)).strftime('%a %b')} {(today + timedelta(days=o)).day}"
            for o in range(days_left + 1)
        )
    ]
    for wk_idx in range(1, 5):
        ws = next_monday + timedelta(days=(wk_idx - 1) * 7)
        upcoming_calendar.append(
            f"Wk +{wk_idx}: "
            + ", ".join(
                f"{(ws + timedelta(days=d)).strftime('%a %b')} {(ws + timedelta(days=d)).day}"
                for d in range(7)
            )
        )

    result: dict[str, Any] = {
        "as_of_date": readiness["as_of_date"],
        "today_weekday": today.strftime("%A"),
        "upcoming_4w_calendar": upcoming_calendar,
        "readiness": readiness,
        "wellness": wellness,
        "recent_activities_days": clamped_days,
        "recent_activities_count": recent["count"],
        "recent_activities": [_compact_activity_for_brief(a) for a in recent["activities"]],
        "active_training_plan": active_plan,
        "athlete_notes": notes,
    }
    if include_playbook:
        result["playbook"] = _load_playbook()
    return result


@mcp.tool()
def get_current_readiness() -> dict[str, Any]:
    """
    Compute current CTL (fitness), ATL (fatigue), TSB (form),
    live rolling 90-day effective_ftp, 365-day effective_max_hr,
    the source activity/date for the 90-day peak power, and the last 14 days of load.
    """
    load = db.compute_training_load()
    tsb = load["tsb"]
    if tsb > 5.0:
        status = "Fresh / Race Ready"
    elif tsb >= -10.0:
        status = "Optimal / Neutral"
    elif tsb >= -25.0:
        status = "Productive Training / Fatigued"
    else:
        status = "High Fatigue / Overreaching Risk"

    result: dict[str, Any] = {
        "as_of_date": load["as_of_date"],
        "ctl": load["ctl"],
        "atl": load["atl"],
        "tsb": tsb,
        "readiness_status": status,
        "effective_ftp": load["effective_ftp"],
        "effective_max_hr": load["effective_max_hr"],
        "peak_power_90d_source": load["peak_power_90d_source"],
        "rolling_90d_ftp": load["rolling_90d_ftp"],
        "rolling_90d_peak_20m_w": load["rolling_90d_peak_20m_w"],
        "default_ftp": config.DEFAULT_FTP,
        "default_max_hr": config.DEFAULT_MAX_HR,
        "total_activities": load["total_activities"],
        "recent_14d_load": load["history"][-14:],
    }

    wellness = db.compute_wellness_summary(recent_days=7)
    if wellness.get("has_data"):
        w_metrics = wellness.get("metrics", {})
        if "weight_kg" in w_metrics:
            latest_w = float(w_metrics["weight_kg"]["latest"])
            result["latest_weight_kg"] = latest_w
            result["latest_weight_date"] = w_metrics["weight_kg"]["latest_date"]
            if latest_w > 0 and load["effective_ftp"]:
                result["ftp_w_per_kg"] = round(float(load["effective_ftp"]) / latest_w, 2)
        result["wellness_recovery_status"] = wellness.get("recovery_status")
        if wellness.get("flags"):
            result["wellness_flags"] = wellness["flags"]

    return result


@mcp.resource("coach://status-summary")
def status_summary_resource() -> str:
    """Live summary of CTL, ATL, TSB, rolling 90-day effective FTP, and 365-day Max HR."""
    r = get_current_readiness()
    peak = r["peak_power_90d_source"]
    if peak:
        peak_line = (
            f"{peak['watts']} W ({peak['metric']}) on {peak['date']} "
            f"— {peak['activity_name']} (ID: {peak['activity_id']})"
        )
    else:
        peak_line = "No 5m/20m power peaks recorded in the last 90 days (using fallback/carry-forward)"

    lines = [
        f"# Cycling Readiness Summary ({r['as_of_date']})",
        "",
        f"- **Readiness Status:** {r['readiness_status']}",
        f"- **Fitness (CTL, 42d):** {r['ctl']}",
        f"- **Fatigue (ATL, 7d):** {r['atl']}",
        f"- **Form (TSB):** {r['tsb']}",
        f"- **Effective FTP (90d rolling):** {r['effective_ftp']} W",
    ]
    if r.get("latest_weight_kg") is not None:
        wkg_part = f" ({r['ftp_w_per_kg']} W/kg)" if r.get("ftp_w_per_kg") is not None else ""
        lines.append(
            f"- **Weight / W/kg:** {r['latest_weight_kg']} kg{wkg_part} (as of {r.get('latest_weight_date')})"
        )
    if r.get("wellness_recovery_status"):
        flags_str = f" — {'; '.join(r['wellness_flags'])}" if r.get("wellness_flags") else ""
        lines.append(f"- **Biometric Recovery:** {r['wellness_recovery_status']}{flags_str}")
    lines.extend(
        [
            f"- **90d Peak Power Source:** {peak_line}",
            f"- **Effective Max HR (365d rolling):** {r['effective_max_hr']} bpm",
            f"- **Total Activities Indexed:** {r['total_activities']}",
        ]
    )
    return "\n".join(lines) + "\n"


@mcp.tool()
def get_wellness_history(days: int = 30) -> dict[str, Any]:
    """
    Return daily wellness/biometric history (resting HR, HRV, weight, body fat, steps,
    active calories, sleep) along with 7-day/30-day rolling baselines and recovery flags.
    """
    clamped_days = max(1, min(int(days), 365))
    summary = db.compute_wellness_summary(recent_days=min(clamped_days, 60))
    records = db.get_daily_wellness(days=clamped_days, compact=True)
    return {
        "days": clamped_days,
        "count": len(records),
        "summary": summary,
        "records": records,
    }


@mcp.tool()
def log_wellness(
    wellness_date: str | None = None,
    resting_hr: float | None = None,
    hrv_rmssd: float | None = None,
    weight_kg: float | None = None,
    body_fat_pct: float | None = None,
    steps: int | None = None,
    active_calories: int | None = None,
    sleep_hours: float | None = None,
    sleep_score: int | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """
    Manually log or update daily wellness/biometric readings for a date (YYYY-MM-DD, defaults to today).
    All metric fields are optional; omitted fields preserve any existing values for that date.
    """
    try:
        return db.upsert_daily_wellness(
            {
                "wellness_date": wellness_date,
                "resting_hr": resting_hr,
                "hrv_rmssd": hrv_rmssd,
                "weight_kg": weight_kg,
                "body_fat_pct": body_fat_pct,
                "steps": steps,
                "active_calories": active_calories,
                "sleep_hours": sleep_hours,
                "sleep_score": sleep_score,
                "notes": notes,
                "source": "manual",
            }
        )
    except ValueError as exc:
        return {"saved": False, "error": str(exc)}


@mcp.tool()
def get_recent_activities(days: int = 14, include_timeline: bool = True) -> dict[str, Any]:
    """
    Return enriched activities from the last N days (default: 14, max: 365).
    When include_timeline=True (default), attaches `timeline_summary` and
    `timeline_highlights` (climbs, hard efforts, power/HR progression) for any
    activity with a compiled timeline in activity_timelines.
    """
    clamped_days = max(1, min(int(days), 365))
    cutoff = (date.today() - timedelta(days=clamped_days)).isoformat()

    db.init_db()
    with closing(db.get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM activities
            WHERE activity_date_iso >= ?
            ORDER BY activity_date_iso DESC, "Activity ID" DESC
            """,
            (cutoff,),
        ).fetchall()

    activities = [dict(r) for r in rows]
    if include_timeline and activities:
        act_ids = [int(a["Activity ID"]) for a in activities if a.get("Activity ID") is not None]
        timelines_map = db.get_activity_timelines_map(act_ids)
        for act in activities:
            aid = act.get("Activity ID")
            tl = timelines_map.get(int(aid)) if aid is not None else None
            act["timeline_summary"] = tl["summary_text"] if tl else None
            act["timeline_highlights"] = tl["highlights"] if tl else None

    return {
        "days": clamped_days,
        "cutoff_date": cutoff,
        "count": len(activities),
        "activities": activities,
    }


@mcp.tool()
def get_activity_timeline(activity_id: int) -> dict[str, Any]:
    """
    Return the full compiled chronological timeline (summary_text, structured segments
    with climbs/efforts/power/HR/grade, and key highlights) for a single activity_id.
    """
    db.init_db()
    timeline = db.get_activity_timeline(int(activity_id))
    with closing(db.get_connection()) as conn:
        act_row = conn.execute(
            """
            SELECT
                "Activity ID",
                "Activity Date",
                "Activity Name",
                "Activity Type",
                "Moving Time",
                "Distance",
                "Elevation Gain",
                "Average Watts",
                normalized_power,
                "Average Heart Rate",
                "Max Heart Rate",
                effective_ftp,
                effective_max_hr
            FROM activities
            WHERE "Activity ID" = ?
            """,
            (int(activity_id),),
        ).fetchone()

    if timeline is None:
        return {
            "found": False,
            "activity_id": int(activity_id),
            "activity": dict(act_row) if act_row is not None else None,
            "error": (
                f"No compiled timeline found for activity {activity_id}. "
                "Timelines are compiled during Intervals.icu/Strava syncs; run "
                "sync_intervals_now(backfill_timelines=True) to backfill recent activities."
            ),
        }

    return {
        "found": True,
        "activity_id": int(activity_id),
        "activity": dict(act_row) if act_row is not None else None,
        "timeline": timeline,
    }


@mcp.tool()
def sync_activities_now(
    limit: int = 30,
    after_days: int | None = None,
    source: str = "auto",
    backfill_timelines: bool = False,
) -> dict[str, Any]:
    """
    Trigger an immediate activity sync from the configured provider.
    source: 'auto' (prefers Intervals.icu if INTERVALS_API_KEY is set, else Strava),
    'intervals', or 'strava'.
    Set backfill_timelines=True (with Intervals.icu) to also compile timelines for
    already-synced activities in the lookback window that do not yet have one.
    """
    clamped_limit = max(1, min(int(limit), 200))
    clamped_after_days = (
        max(1, min(int(after_days), _MAX_SYNC_AFTER_DAYS))
        if after_days is not None
        else None
    )
    return scheduler.run_sync(
        limit=clamped_limit,
        after_days=clamped_after_days,
        source=source,
        backfill_timelines=backfill_timelines,
    )


@mcp.tool()
def sync_intervals_now(
    limit: int = 30,
    after_days: int | None = None,
    backfill_timelines: bool = False,
) -> dict[str, Any]:
    """
    Trigger an immediate Intervals.icu API sync for recent activities (default limit: 30, lookback: 90 days, max 365 days).
    Set backfill_timelines=True to also compile timelines for already-synced activities missing one.
    """
    clamped_limit = max(1, min(int(limit), 200))
    clamped_after_days = (
        max(1, min(int(after_days), _MAX_SYNC_AFTER_DAYS))
        if after_days is not None
        else None
    )
    return scheduler.run_sync(
        limit=clamped_limit,
        after_days=clamped_after_days,
        source="intervals",
        backfill_timelines=backfill_timelines,
    )


@mcp.tool()
def sync_strava_now(limit: int = 30) -> dict[str, Any]:
    """Trigger an immediate Strava API sync for recent activities (default limit: 30)."""
    clamped_limit = max(1, min(int(limit), 200))
    return scheduler.run_sync(limit=clamped_limit, source="strava")


@mcp.tool()
def query_training_database(sql_query: str) -> dict[str, Any]:
    """
    Execute a read-only SQLite query (SELECT / WITH / EXPLAIN) against cycling.db.
    Results are capped at 200 rows and execution is limited to 5 seconds.
    """
    cleaned = sql_query.strip().rstrip(";").strip()
    if not cleaned:
        return {"error": "SQL query cannot be empty."}
    if ";" in cleaned:
        return {"error": "Multiple SQL statements are not permitted."}
    if not _READ_ONLY_PREFIX_RE.match(cleaned):
        return {"error": "Only read-only SELECT, WITH, or EXPLAIN queries are permitted."}

    db.init_db()
    ro_uri = f"file:{config.DB_PATH.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(ro_uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        deadline = time.monotonic() + _MAX_QUERY_SECONDS

        def _progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress_handler, 10_000)
        try:
            cursor = conn.execute(cleaned)
            rows = cursor.fetchmany(_MAX_QUERY_ROWS + 1)
            truncated = len(rows) > _MAX_QUERY_ROWS
            if truncated:
                rows = rows[:_MAX_QUERY_ROWS]
            return {
                "row_count": len(rows),
                "truncated": truncated,
                "rows": [dict(r) for r in rows],
            }
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            return {
                "error": f"SQL query timed out after {int(_MAX_QUERY_SECONDS)} seconds. Simplify the query or add tighter filters."
            }
        return {"error": f"SQLite error: {exc}"}
    except sqlite3.Error as exc:
        return {"error": f"SQLite error: {exc}"}


@mcp.resource("coach://training-plan")
def training_plan_resource() -> str:
    """Currently active cycling training plan stored in SQLite."""
    plan = db.get_active_training_plan()
    if not plan:
        return "No active training plan is currently stored."
    lines = [f"# {plan['title']} (Plan ID: {plan['id']})"]
    if plan.get("goal"):
        lines.append(f"- **Goal:** {plan['goal']}")
    if plan.get("start_date") or plan.get("end_date"):
        lines.append(
            f"- **Dates:** {plan.get('start_date') or 'unspecified'} to {plan.get('end_date') or 'unspecified'}"
        )
    lines.append(f"- **Status:** {plan['status']}")
    lines.append(f"- **Updated:** {plan['updated_at']}")
    lines.append("")
    lines.append(plan["plan_content"])
    return "\n".join(lines)


@mcp.resource("coach://athlete-notes")
def athlete_notes_resource() -> str:
    """Active athlete constraints, availability, injuries, and planning notes."""
    notes = db.get_athlete_notes(active_only=True, include_expired=False)
    if not notes:
        return "No active athlete notes or constraints are currently stored."
    lines = ["# Active Athlete Notes & Constraints", ""]
    for note in notes:
        window = ""
        if note.get("effective_from") or note.get("effective_until"):
            window = f" ({note.get('effective_from') or '...'} -> {note.get('effective_until') or '...'})"
        lines.append(f"- **[ID {note['id']} | {note['category']}{window}]** {note['content']}")
    return "\n".join(lines)


@mcp.tool()
def save_training_plan(
    title: str,
    plan_content: str,
    goal: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    replace_active: bool = True,
) -> dict[str, Any]:
    """
    Save a training plan to SQLite for reference in future chats.
    By default, any previously active plan is archived (replace_active=True).
    Dates must be YYYY-MM-DD if provided.
    """
    try:
        plan = db.save_training_plan(
            title=title,
            plan_content=plan_content,
            goal=goal,
            start_date=start_date,
            end_date=end_date,
            replace_active=replace_active,
        )
        return {"saved": True, "plan": plan}
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_training_plan(
    include_archived: bool = False,
    plan_id: int | None = None,
) -> dict[str, Any]:
    """
    Retrieve the currently active training plan (or a specific plan by plan_id).
    Set include_archived=True to also list past/archived plans.
    """
    if plan_id is not None:
        plan = db.get_training_plan_by_id(plan_id)
        if plan is None:
            return {"found": False, "plan": None, "error": f"Training plan {plan_id} not found."}
        return {"found": True, "plan": plan}

    active_plan = db.get_active_training_plan()
    result: dict[str, Any] = {
        "has_active_plan": active_plan is not None,
        "active_plan": active_plan,
    }
    if include_archived:
        result["plans"] = db.list_training_plans(include_archived=True, limit=25)
    return result


@mcp.tool()
def update_training_plan(
    plan_id: int,
    title: str | None = None,
    plan_content: str | None = None,
    goal: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """
    Update an existing training plan's title, content, goal, dates, or status
    ('active', 'completed', or 'archived').
    """
    try:
        updated = db.update_training_plan(
            plan_id=plan_id,
            title=title,
            plan_content=plan_content,
            goal=goal,
            start_date=start_date,
            end_date=end_date,
            status=status,
        )
    except ValueError as exc:
        return {"error": str(exc)}

    if updated is None:
        return {"updated": False, "error": f"Training plan {plan_id} not found."}
    return {"updated": True, "plan": updated}


@mcp.tool()
def save_athlete_note(
    content: str,
    category: str = "general",
    effective_from: str | None = None,
    effective_until: str | None = None,
) -> dict[str, Any]:
    """
    Save persistent information about the athlete for future planning and recommendations
    (e.g. 'I can only work out on Mondays and Tuesdays at the moment').
    Suggested categories: 'schedule', 'availability', 'injury', 'goal', 'equipment', 'preference', 'general'.
    Optional effective_from / effective_until dates must be YYYY-MM-DD.
    """
    try:
        note = db.save_athlete_note(
            content=content,
            category=category,
            effective_from=effective_from,
            effective_until=effective_until,
        )
        return {"saved": True, "note": note}
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_athlete_notes(
    active_only: bool = True,
    include_expired: bool = False,
    category: str | None = None,
) -> dict[str, Any]:
    """
    Retrieve saved athlete notes, schedule constraints, injuries, and preferences.
    By default returns only active, non-expired notes.
    """
    notes = db.get_athlete_notes(
        active_only=active_only,
        include_expired=include_expired,
        category=category,
    )
    return {
        "count": len(notes),
        "notes": notes,
    }


@mcp.tool()
def update_athlete_note(
    note_id: int,
    content: str | None = None,
    category: str | None = None,
    effective_from: str | None = None,
    effective_until: str | None = None,
    is_active: bool | None = None,
    clear_effective_until: bool = False,
) -> dict[str, Any]:
    """
    Update an existing athlete note by note_id, or deactivate it (is_active=False)
    when a constraint no longer applies.
    """
    try:
        updated = db.update_athlete_note(
            note_id=note_id,
            content=content,
            category=category,
            effective_from=effective_from,
            effective_until=effective_until,
            is_active=is_active,
            clear_effective_until=clear_effective_until,
        )
    except ValueError as exc:
        return {"error": str(exc)}

    if updated is None:
        return {"updated": False, "error": f"Athlete note {note_id} not found."}
    return {"updated": True, "note": updated}


@asynccontextmanager
async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
    """Manage the background Strava scheduler, Gemini proxy client, and FastMCP session manager."""
    sched = scheduler.start_scheduler(run_on_startup=True)
    try:
        async with mcp.session_manager.run():
            yield
    finally:
        await gemini_proxy.close_http_client()
        scheduler.stop_scheduler(sched)


def _is_workout_sync_authorized(request: Request) -> bool:
    """Verify optional Authorization: Bearer token on HTTP workout sync endpoints (header-only)."""
    expected = config.WORKOUT_SYNC_TOKEN
    if not expected:
        return True
    auth_header = request.headers.get("authorization", "")
    if not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return bool(provided) and secrets.compare_digest(provided, expected)


async def _http_list_workouts(request: Request) -> Response:
    """HTTP manifest endpoint: GET /workouts/{rider} -> JSON list of staged .zwo files."""
    if not _is_workout_sync_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    rider = request.path_params.get("rider", "")
    try:
        manifest = zwift_workout.list_workout_files(rider=rider)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(manifest)


async def _http_download_workout(request: Request) -> Response:
    """HTTP file endpoint: GET /workouts/{rider}/{filename} -> raw .zwo XML."""
    if not _is_workout_sync_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    rider = request.path_params.get("rider", "")
    filename = request.path_params.get("filename", "")
    try:
        rider_dir = zwift_workout.get_rider_workouts_dir(rider)
        safe_name = zwift_workout.sanitize_workout_filename(filename)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    target = (rider_dir / safe_name).resolve()
    if rider_dir not in target.parents or not target.is_file():
        return JSONResponse({"error": f"Workout '{safe_name}' not found."}, status_code=404)

    return PlainTextResponse(
        target.read_text(encoding="utf-8"),
        media_type="application/xml; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


def create_app() -> Starlette:
    """Build the combined ASGI app exposing Streamable HTTP (/mcp), SSE (/sse), Gemini proxy (/gemini/v1), and Zwift workout sync (/workouts)."""
    http_app = mcp.streamable_http_app()
    sse_app = mcp.sse_app()
    proxy_route = Route(
        "/gemini/v1/{path:path}",
        gemini_proxy.gemini_proxy_endpoint,
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
    workout_routes = [
        Route("/workouts/{rider}", _http_list_workouts, methods=["GET"]),
        Route("/workouts/{rider}/{filename}", _http_download_workout, methods=["GET"]),
    ]
    wellness_routes = [
        Route("/wellness", wellness_http.http_ingest_wellness, methods=["POST"]),
        Route("/wellness", wellness_http.http_get_wellness, methods=["GET"]),
        Route("/wellness/{rider}", wellness_http.http_wellness_for_rider, methods=["GET", "POST"]),
    ]
    return Starlette(
        routes=[proxy_route, *workout_routes, *wellness_routes, *http_app.routes, *sse_app.routes],
        lifespan=_lifespan,
        middleware=[Middleware(http_security.ServerSecurityMiddleware)],
    )


def main() -> None:
    """Start background Strava scheduler and run FastMCP over Streamable HTTP and SSE."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info(
        "Starting StravaCyclingCoach FastMCP server on %s:%s "
        "(Streamable HTTP /mcp, SSE /sse, Gemini proxy /gemini/v1)...",
        config.MCP_HOST,
        config.MCP_PORT,
    )
    app = create_app()
    uvicorn.run(app, host=config.MCP_HOST, port=config.MCP_PORT)


if __name__ == "__main__":
    main()
