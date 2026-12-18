"""FastMCP server for non-cycling fitness coaching (gym, kickboxing, cardio, mobility).

Supports manual workout logging via chat today AND automatic Intervals.icu / Strava
device syncing whenever wearable tracking is enabled later, while leaving the cycling
MCP server (`src/mcp_server.py`) completely untouched.
"""

from __future__ import annotations

import logging
import re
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
from starlette.routing import Route

from src import config, db, gemini_proxy, http_security, scheduler, wellness_http

logger = logging.getLogger(__name__)

mcp = FastMCP(
    "FitnessCoach",
    instructions=(
        "Whenever the user asks for workout advice, session recommendations, training plans, "
        "or recovery guidance, ALWAYS call get_training_playbook(), get_current_readiness(), "
        "get_recent_workouts(days=14), get_training_plan(), and get_athlete_notes() first. "
        "Base heart rate zone guidance on effective_max_hr (never mention cycling FTP or watts "
        "unless the user specifically asks about cycling). Balance training volume, intensity, "
        "muscle-group recovery, and soreness across strength/gym work, kickboxing/martial arts, "
        "cardio, and mobility. "
        "Whenever the user reports completing a workout (e.g. a gym session, kickboxing class, "
        "run, HIIT, or mobility session), call log_workout() to persist it in the database with "
        "workout_type, duration_min, rpe (1-10), muscle_groups, exercises/rounds/weights in "
        "details, and any soreness notes (or call update_workout_log() if correcting a logged "
        "session). "
        "Whenever the user shares schedule constraints, availability changes, injuries, soreness "
        "patterns, upcoming goals, equipment access, or preferences, call save_athlete_note() "
        "(or update_athlete_note() if updating an existing note) so it is persisted for future "
        "chats. "
        "Whenever you create or revise a training plan, call save_training_plan() (or "
        "update_training_plan()) to store it in the database. "
        "If daily wellness/biometric data is present in get_current_readiness() (e.g. resting HR, "
        "HRV, weight, steps, sleep), factor rolling baselines and recovery flags into intensity "
        "recommendations; if no wellness data is logged, proceed normally without mentioning it. "
        "If device tracking is connected and the user asks how a synced session progressed, "
        "check `timeline_summary` from get_recent_workouts() or call get_activity_timeline()."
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
        "Place your personal training profile and preferences in `playbook.md` "
        "(mounted at `/app/server/playbook.md` in Docker) to make it available here."
    )


def _format_synced_activity_for_fitness(
    row: dict[str, Any],
    timeline: dict[str, Any] | None = None,
    linked_log: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a clean fitness-oriented summary of a synced device activity."""
    moving = row.get("Moving Time")
    elapsed = row.get("Elapsed Time")
    dur_sec = moving if (moving and moving > 0) else elapsed
    duration_min = round(float(dur_sec) / 60.0, 1) if dur_sec else None

    hr_zones = {
        k: row.get(k)
        for k in ("hr_z1_pct", "hr_z2_pct", "hr_z3_pct", "hr_z4_pct", "hr_z5_pct")
        if row.get(k) is not None
    }
    entry: dict[str, Any] = {
        "source": "device",
        "activity_id": row.get("Activity ID"),
        "date": row.get("activity_date_iso"),
        "activity_date_raw": row.get("Activity Date"),
        "title": row.get("Activity Name"),
        "workout_type": (row.get("Activity Type") or "activity").strip().lower(),
        "duration_min": duration_min,
        "distance_km": row.get("Distance") if (row.get("Distance") or 0) > 0 else None,
        "avg_hr": row.get("Average Heart Rate"),
        "max_hr": row.get("Max Heart Rate"),
        "hr_zones_pct": hr_zones or None,
        "session_load": db.estimate_activity_fitness_load(row),
        "description": row.get("Activity Description") or None,
    }
    if timeline is not None:
        entry["timeline_summary"] = timeline.get("summary_text")
        entry["timeline_highlights"] = timeline.get("highlights")
    if linked_log is not None:
        entry["linked_log_id"] = linked_log.get("id")
        entry["rpe"] = linked_log.get("rpe")
        entry["muscle_groups"] = linked_log.get("muscle_groups")
        entry["details"] = linked_log.get("details")
        entry["soreness"] = linked_log.get("soreness")
    return entry


def _format_manual_log_for_fitness(log: dict[str, Any]) -> dict[str, Any]:
    """Return a clean unified summary of a manually logged workout."""
    return {
        "source": "manual",
        "log_id": log.get("id"),
        "date": log.get("workout_date"),
        "title": log.get("title"),
        "workout_type": log.get("workout_type"),
        "duration_min": log.get("duration_min"),
        "rpe": log.get("rpe"),
        "session_load": log.get("session_load"),
        "muscle_groups": log.get("muscle_groups"),
        "details": log.get("details"),
        "avg_hr": log.get("avg_hr"),
        "max_hr": log.get("max_hr"),
        "soreness": log.get("soreness"),
        "linked_activity_id": log.get("linked_activity_id"),
    }


@mcp.prompt()
def daily_coaching_check(
    question: str = "What workout should I do today?",
    available_minutes: int = 60,
    how_i_feel: str = "normal",
    soreness: str = "none",
) -> str:
    """
    Structured coaching prompt that loads playbook rules, readiness (load, fatigue,
    Max HR, recent session mix), recent workouts, active plan, and athlete notes
    before recommending today's session.
    """
    return f"""You are acting as my personal AI fitness and strength/conditioning coach.

Before answering my question, you MUST call these MCP tools:
1. `get_training_playbook()` — to review my training background, preferred modalities (e.g. gym, kickboxing, conditioning), and goals.
2. `get_current_readiness()` — to check my recent load (CTL/ATL/TSB), rolling effective Max HR, and 7-day / 28-day session mix.
3. `get_recent_workouts(days=14)` — to review recent gym sessions, kickboxing classes, RPE, muscle groups trained, and any soreness.
4. `get_training_plan()` — to check my active training plan and where today fits into it.
5. `get_athlete_notes()` — to check any saved schedule constraints, availability, injuries, equipment, or preferences.

Athlete context for today:
- Question / Goal: {question}
- Available Time: {available_minutes} minutes
- Subjective Energy / Fatigue: {how_i_feel}
- Soreness / Tightness: {soreness}

Based on the data returned by those tools, my active training plan, any saved athlete notes, and my playbook:
1. Briefly summarize my current readiness, recent session balance, and muscle-group recovery.
2. Recommend a specific session tailored to my available time, equipment, and goals (e.g., exact strength exercises with sets/reps/RPE targets, kickboxing/conditioning structure, or mobility/recovery work).
3. Include target RPE (1-10) and, where relevant for conditioning/cardio, heart rate zone targets calculated from my `effective_max_hr`.
"""


@mcp.resource("coach://playbook")
def playbook_resource() -> str:
    """Personal fitness training playbook, goals, and coaching preferences."""
    return _load_playbook()


@mcp.tool()
def get_training_playbook() -> str:
    """Return the user's personal training playbook (playbook.md) with goals, equipment, and preferences."""
    return _load_playbook()


@mcp.tool()
def get_current_readiness() -> dict[str, Any]:
    """
    Compute current general-fitness training load (CTL fitness, ATL fatigue, TSB form),
    rolling 365-day effective_max_hr, 7-day and 28-day session mix by workout type,
    average RPE, HR zone averages (when device HR data exists), and the last 14 days of load.
    Combines both manually logged workouts and synced wearable activities without double-counting.
    """
    load = db.compute_fitness_readiness()
    tsb = load["tsb"]
    if load["total_synced_activities"] == 0 and load["total_logged_workouts"] == 0:
        status = "Cold Start (No Workouts Logged Yet)"
    elif tsb > 5.0:
        status = "Fresh / Ready for High Intensity"
    elif tsb >= -10.0:
        status = "Optimal / Balanced"
    elif tsb >= -25.0:
        status = "Productive Training / Moderately Fatigued"
    else:
        status = "High Fatigue / Prioritize Recovery"

    result: dict[str, Any] = {
        "as_of_date": load["as_of_date"],
        "ctl": load["ctl"],
        "atl": load["atl"],
        "tsb": tsb,
        "readiness_status": status,
        "effective_max_hr": load["effective_max_hr"],
        "default_max_hr": load["default_max_hr"],
        "total_logged_workouts": load["total_logged_workouts"],
        "total_synced_activities": load["total_synced_activities"],
        "last_7d_summary": load["last_7d_summary"],
        "last_28d_summary": load["last_28d_summary"],
        "recent_14d_load": load["history"][-14:],
    }

    wellness = db.compute_wellness_summary(recent_days=10)
    if wellness.get("has_data"):
        result["wellness"] = wellness

    return result


@mcp.resource("coach://status-summary")
def status_summary_resource() -> str:
    """Live summary of fitness readiness, training load, Max HR, and recent 7-day session mix."""
    r = get_current_readiness()
    w7 = r["last_7d_summary"]
    mix_parts = [
        f"{wtype}: {info['sessions']} ({info['minutes']} min)"
        for wtype, info in sorted(w7["by_type"].items())
    ]
    mix_line = ", ".join(mix_parts) if mix_parts else "No sessions logged in the last 7 days"

    lines = [
        f"# Fitness Readiness Summary ({r['as_of_date']})",
        "",
        f"- **Readiness Status:** {r['readiness_status']}",
        f"- **Fitness Load (CTL, 42d):** {r['ctl']}",
        f"- **Fatigue Load (ATL, 7d):** {r['atl']}",
        f"- **Form (TSB):** {r['tsb']}",
        f"- **Effective Max HR (365d rolling):** {r['effective_max_hr']} bpm",
    ]
    wellness = r.get("wellness")
    if isinstance(wellness, dict) and wellness.get("has_data"):
        flags = wellness.get("flags") or []
        flags_str = f" — {'; '.join(flags)}" if flags else ""
        lines.append(
            f"- **Biometric Recovery:** {wellness.get('recovery_status')}{flags_str}"
        )
    lines.extend(
        [
            f"- **Last 7 Days:** {w7['session_count']} sessions, {w7['total_minutes']} min, "
            f"load {w7['total_load']} (avg RPE: {w7['avg_rpe'] or 'n/a'})",
            f"- **7d Mix:** {mix_line}",
            f"- **Total Sessions Indexed:** {r['total_logged_workouts']} manual logs, "
            f"{r['total_synced_activities']} synced device activities",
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
def log_workout(
    title: str,
    workout_type: str = "general",
    duration_min: float | None = None,
    rpe: float | None = None,
    workout_date: str | None = None,
    muscle_groups: str | None = None,
    details: str | None = None,
    avg_hr: int | None = None,
    max_hr: int | None = None,
    soreness: str | None = None,
    session_load: float | None = None,
    linked_activity_id: int | None = None,
) -> dict[str, Any]:
    """
    Log a completed workout reported by the user in chat so it persists in SQLite and counts
    toward readiness and training load.
    - title: short descriptive name (e.g. 'Upper Body Strength', 'Evening Kickboxing Class')
    - workout_type: e.g. 'strength', 'kickboxing', 'hiit', 'cardio', 'running', 'mobility', 'sport', 'recovery', 'general'
    - duration_min: total workout duration in minutes
    - rpe: session Rating of Perceived Exertion from 1 (very easy) to 10 (max effort)
    - workout_date: YYYY-MM-DD (defaults to today if omitted)
    - muscle_groups: optional comma-separated focus (e.g. 'chest, back, shoulders' or 'full body, legs')
    - details: exercises, sets/reps/weights, kickboxing rounds, drills, or notes
    - avg_hr / max_hr: optional heart rate stats in bpm if known
    - soreness: optional post-session tightness, soreness, or niggle notes
    - session_load: optional explicit training load (auto-estimated from duration + RPE/HR if omitted)
    - linked_activity_id: optional synced device Activity ID to attach exercise notes without double-counting load
    """
    try:
        saved = db.save_workout_log(
            title=title,
            workout_type=workout_type,
            duration_min=duration_min,
            rpe=rpe,
            workout_date=workout_date,
            muscle_groups=muscle_groups,
            details=details,
            avg_hr=avg_hr,
            max_hr=max_hr,
            soreness=soreness,
            session_load=session_load,
            linked_activity_id=linked_activity_id,
        )
        return {"saved": True, "workout": saved}
    except ValueError as exc:
        return {"saved": False, "error": str(exc)}


@mcp.tool()
def update_workout_log(
    log_id: int,
    title: str | None = None,
    workout_type: str | None = None,
    duration_min: float | None = None,
    rpe: float | None = None,
    workout_date: str | None = None,
    muscle_groups: str | None = None,
    details: str | None = None,
    avg_hr: int | None = None,
    max_hr: int | None = None,
    soreness: str | None = None,
    session_load: float | None = None,
    linked_activity_id: int | None = None,
) -> dict[str, Any]:
    """
    Update an existing manual workout log by log_id (e.g. to fix sets/reps, duration, RPE,
    soreness, or link it to a newly synced device activity_id).
    """
    try:
        updated = db.update_workout_log(
            log_id=log_id,
            title=title,
            workout_type=workout_type,
            duration_min=duration_min,
            rpe=rpe,
            workout_date=workout_date,
            muscle_groups=muscle_groups,
            details=details,
            avg_hr=avg_hr,
            max_hr=max_hr,
            soreness=soreness,
            session_load=session_load,
            linked_activity_id=linked_activity_id,
        )
    except ValueError as exc:
        return {"updated": False, "error": str(exc)}

    if updated is None:
        return {"updated": False, "error": f"Workout log {log_id} not found."}
    return {"updated": True, "workout": updated}


@mcp.tool()
def delete_workout_log(log_id: int) -> dict[str, Any]:
    """Delete a manually logged workout by log_id (e.g. if logged twice or in error)."""
    deleted = db.delete_workout_log(log_id)
    if not deleted:
        return {"deleted": False, "error": f"Workout log {log_id} not found."}
    return {"deleted": True, "log_id": int(log_id)}


@mcp.tool()
def get_recent_workouts(
    days: int = 14,
    workout_type: str | None = None,
    include_timeline: bool = True,
) -> dict[str, Any]:
    """
    Return a unified chronological list of recent workouts from the last N days
    (default: 14, max: 365), combining both manually logged workouts and synced
    device activities (newest first). Optionally filter by workout_type.
    """
    clamped_days = max(1, min(int(days), 365))
    cutoff = (date.today() - timedelta(days=clamped_days)).isoformat()
    type_filter = workout_type.strip().lower() if workout_type and workout_type.strip() else None

    db.init_db()
    with closing(db.get_connection()) as conn:
        act_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT *
                FROM activities
                WHERE activity_date_iso >= ?
                ORDER BY activity_date_iso DESC, "Activity ID" DESC
                """,
                (cutoff,),
            ).fetchall()
        ]
    manual_logs = db.get_workout_logs(start_date=cutoff, limit=200)

    # Index any manual logs that enrich a synced device activity
    linked_logs_by_act_id: dict[int, dict[str, Any]] = {}
    standalone_logs: list[dict[str, Any]] = []
    synced_id_set = {int(a["Activity ID"]) for a in act_rows if a.get("Activity ID") is not None}
    for log in manual_logs:
        lid = log.get("linked_activity_id")
        if lid is not None and int(lid) in synced_id_set:
            linked_logs_by_act_id[int(lid)] = log
        else:
            standalone_logs.append(log)

    timelines_map: dict[int, dict[str, Any]] = {}
    if include_timeline and act_rows:
        act_ids = [int(a["Activity ID"]) for a in act_rows if a.get("Activity ID") is not None]
        timelines_map = db.get_activity_timelines_map(act_ids)

    unified: list[dict[str, Any]] = []
    for act in act_rows:
        aid = act.get("Activity ID")
        aid_int = int(aid) if aid is not None else None
        entry = _format_synced_activity_for_fitness(
            act,
            timeline=timelines_map.get(aid_int) if aid_int is not None else None,
            linked_log=linked_logs_by_act_id.get(aid_int) if aid_int is not None else None,
        )
        if type_filter is None or entry["workout_type"] == type_filter:
            unified.append(entry)

    for log in standalone_logs:
        entry = _format_manual_log_for_fitness(log)
        if type_filter is None or entry["workout_type"] == type_filter:
            unified.append(entry)

    unified.sort(
        key=lambda item: (
            item.get("date") or "",
            item.get("log_id") or item.get("activity_id") or 0,
        ),
        reverse=True,
    )

    return {
        "days": clamped_days,
        "cutoff_date": cutoff,
        "workout_type_filter": type_filter,
        "count": len(unified),
        "workouts": unified,
    }


@mcp.tool()
def get_activity_timeline(activity_id: int) -> dict[str, Any]:
    """
    Return the compiled chronological heart-rate / effort timeline for a single
    device-synced activity_id (available once Intervals.icu or Strava tracking is connected).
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
                "Average Heart Rate",
                "Max Heart Rate",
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
                "Timelines are compiled during Intervals.icu/Strava device syncs."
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
    Trigger an immediate wearable/device activity sync from the configured provider
    ('auto', 'intervals', or 'strava'). When SYNC_SOURCE=none (manual-only mode),
    this cleanly returns fetched=0 until a device provider is configured.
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
    """Trigger an immediate Intervals.icu API sync for recent device-tracked activities."""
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
    """Trigger an immediate Strava API sync for recent device-tracked activities."""
    clamped_limit = max(1, min(int(limit), 200))
    return scheduler.run_sync(limit=clamped_limit, source="strava")


@mcp.tool()
def query_training_database(sql_query: str) -> dict[str, Any]:
    """
    Execute a read-only SQLite query (SELECT / WITH / EXPLAIN) against the user's
    training database (tables: workout_logs, activities, activity_timelines,
    training_plans, athlete_notes). Results are capped at 200 rows and 5 seconds.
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
    """Currently active fitness training plan stored in SQLite."""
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
    """Active athlete constraints, availability, injuries, equipment, and planning notes."""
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
    (e.g. 'Kickboxing classes are on Tuesdays and Thursdays at 19:00', 'Left shoulder tweak').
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
    Retrieve saved athlete notes, schedule constraints, injuries, equipment, and preferences.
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
    """Manage the background sync scheduler, Gemini proxy client, and FastMCP session manager."""
    sched = scheduler.start_scheduler(run_on_startup=True)
    try:
        async with mcp.session_manager.run():
            yield
    finally:
        await gemini_proxy.close_http_client()
        scheduler.stop_scheduler(sched)


def create_app() -> Starlette:
    """Build the combined ASGI app exposing Streamable HTTP (/mcp), SSE (/sse), and Gemini proxy (/gemini/v1)."""
    http_app = mcp.streamable_http_app()
    sse_app = mcp.sse_app()
    proxy_route = Route(
        "/gemini/v1/{path:path}",
        gemini_proxy.gemini_proxy_endpoint,
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
    wellness_routes = [
        Route("/wellness", wellness_http.http_ingest_wellness, methods=["POST"]),
        Route("/wellness", wellness_http.http_get_wellness, methods=["GET"]),
        Route("/wellness/{rider}", wellness_http.http_wellness_for_rider, methods=["GET", "POST"]),
    ]
    return Starlette(
        routes=[proxy_route, *wellness_routes, *http_app.routes, *sse_app.routes],
        lifespan=_lifespan,
        middleware=[Middleware(http_security.ServerSecurityMiddleware)],
    )


def main() -> None:
    """Start background sync scheduler and run FitnessCoach FastMCP over Streamable HTTP and SSE."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info(
        "Starting FitnessCoach FastMCP server on %s:%s "
        "(Streamable HTTP /mcp, SSE /sse, Gemini proxy /gemini/v1)...",
        config.MCP_HOST,
        config.MCP_PORT,
    )
    app = create_app()
    uvicorn.run(app, host=config.MCP_HOST, port=config.MCP_PORT)


if __name__ == "__main__":
    main()
