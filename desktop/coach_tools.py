"""Cycling coach tools & AI function declarations for the desktop app.

Reuses ``src.db``, ``src.zwift_workout``, and ``analyse-activities.py`` directly without
needing an MCP server or Docker. Provides the bundled ``get_coaching_brief()`` tool to
minimize API round-trips and rate-limit pressure on free tiers, direct Windows Zwift
folder auto-copying for ``.zwo`` workouts, and a zero-API-key Web Chat brief exporter.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from desktop import settings as desktop_settings
from desktop import zwift_detect
from src import config as app_config
from src import db as app_db
from src import zwift_workout

_MAX_QUERY_ROWS = 200
_MAX_QUERY_SECONDS = 5.0
_MAX_SYNC_AFTER_DAYS = 365
_READ_ONLY_PREFIX_RE = re.compile(r"^\s*(SELECT|WITH|EXPLAIN)\b", re.IGNORECASE)


def _extract_playbook_digest(full_text: str, max_chars: int = 1800) -> str:
    """Extract the most actionable sections (responder findings + coaching rules) from playbook.md."""
    text = (full_text or "").strip()
    if not text or "No personal playbook has been generated" in text:
        return "No personal playbook generated yet."
    if len(text) <= max_chars:
        return text

    # Prefer the opening summary plus the final Actionable Coaching Rules section
    rules_match = re.search(r"(^##\s+.*(?:Coaching Rules|Actionable|Directives).*$)", text, re.IGNORECASE | re.MULTILINE)
    if rules_match:
        rules_part = text[rules_match.start() :].strip()
        head_budget = max(400, max_chars - min(len(rules_part), int(max_chars * 0.6)) - 60)
        head_part = text[:head_budget].rstrip()
        tail_part = rules_part[: max_chars - len(head_part) - 50].rstrip()
        return f"{head_part}\n...\n{tail_part}"

    half = max_chars // 2
    return f"{text[:half].rstrip()}\n...\n{text[-half:].lstrip()}"


def build_live_context_snapshot(days: int = 10, compact: bool = False) -> str:
    """
    Build a concise, high-signal Markdown snapshot of the athlete's live readiness,
    recent rides (with exact Activity IDs and timeline summaries), active training plan,
    athlete notes, and Playbook rules.

    Pre-injecting this into the system prompt lets the coach answer most questions
    (like 'Analyse my ride today' or 'What should I ride today?') in ONE single API call
    instead of burning 2+ tool round-trips against tight free-tier TPM limits (e.g. Groq 8k TPM).
    """
    readiness = get_current_readiness()
    recent = get_recent_activities(days=days, include_timeline=True)
    active_plan = app_db.get_active_training_plan()
    notes = app_db.get_athlete_notes(active_only=True, include_expired=False)
    playbook = get_training_playbook()

    lines = [
        "### LIVE ATHLETE SNAPSHOT (Already loaded — no need to call get_coaching_brief unless you need older data)",
        (
            f"- Readiness ({readiness['as_of_date']}): eFTP **{readiness['effective_ftp']} W** "
            f"({readiness['effective_ftp_w_per_kg']} W/kg @ {readiness['weight_kg']} kg) | "
            f"Max HR {readiness['effective_max_hr']} bpm | "
            f"CTL {readiness['ctl']} | ATL {readiness['atl']} | TSB {readiness['tsb']} ({readiness['readiness_status']})"
        ),
    ]

    acts = recent.get("activities") or []
    max_rides = 6 if compact else 10
    lines.append(f"\n#### Recent Rides (Last {days} Days, newest first — {len(acts)} total)")
    if not acts:
        lines.append("- No rides logged in the last 10 days.")
    else:
        lines.append("| Date | ID | Ride | Min | Dist | NP/AvgW | IF | TSS | AvgHR | Dec% | Surges |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for a in acts[:max_rides]:
            dur_s = a.get("Moving Time") or a.get("Elapsed Time") or 0
            dur_m = round(float(dur_s) / 60.0) if dur_s else 0
            dist = f"{float(a['Distance']):.1f}k" if a.get("Distance") is not None else "-"
            pwr = a.get("normalized_power") or a.get("Average Watts")
            pwr_s = f"{round(float(pwr))}W" if pwr is not None else "-"
            inf_s = f"{float(a['intensity_factor']):.2f}" if a.get("intensity_factor") is not None else "-"
            tss_s = f"{round(float(a['tss']))}" if a.get("tss") is not None else "-"
            hr_s = f"{round(float(a['Average Heart Rate']))}" if a.get("Average Heart Rate") is not None else "-"
            dec_s = f"{float(a['aerobic_decoupling_pct']):.1f}" if a.get("aerobic_decoupling_pct") is not None else "-"
            surges_s = str(int(a["hiit_surges_count"])) if a.get("hiit_surges_count") is not None else "-"
            name_clean = str(a.get("Activity Name") or "Ride").replace("|", "/")[:36]
            lines.append(
                f"| {a.get('activity_date_iso', '')} | {a.get('Activity ID', '')} | {name_clean} | "
                f"{dur_m} | {dist} | {pwr_s} | {inf_s} | {tss_s} | {hr_s} | {dec_s} | {surges_s} |"
            )

        # Attach short timeline highlights for the 3 newest rides that have one
        tl_lines = []
        for a in acts[:3]:
            tl = a.get("timeline_summary")
            if tl:
                cap = 180 if compact else 320
                snippet = tl if len(tl) <= cap else tl[: cap - 3] + "..."
                tl_lines.append(f"- {a.get('activity_date_iso')} ({a.get('Activity Name')}, ID {a.get('Activity ID')}): {snippet}")
        if tl_lines:
            lines.append("\nRecent Ride Timelines:\n" + "\n".join(tl_lines))

    if active_plan:
        plan_cap = 700 if compact else 1800
        p_body = str(active_plan.get("plan_content") or "").strip()
        if len(p_body) > plan_cap:
            p_body = p_body[:plan_cap].rstrip() + "... [call get_training_plan() for full text]"
        lines.append(f"\n#### Active Training Plan: {active_plan.get('title')}\n{p_body}")

    if notes:
        lines.append("\n#### Saved Athlete Notes")
        for n in notes[:8]:
            lines.append(f"- [{n.get('category', 'note')}] {n.get('content', '')}")

    pb_digest = _extract_playbook_digest(playbook, max_chars=1400 if compact else 3600)
    lines.append(f"\n#### Personal Playbook Summary (call get_training_playbook() for full document)\n{pb_digest}")
    return "\n".join(lines)


def _build_upcoming_calendar_lines(today: date | None = None, weeks: int = 4) -> str:
    """Return a compact 4-week weekday-to-date reference so LLMs never hallucinate weekdays."""
    cur = today or date.today()
    # End of current ISO week (Sunday)
    days_left = 6 - cur.weekday()
    this_week_days = [
        f"{(cur + timedelta(days=offset)).strftime('%a %b')} {(cur + timedelta(days=offset)).day}"
        for offset in range(days_left + 1)
    ]
    lines = [
        "Upcoming calendar (use these EXACT weekday-to-date mappings when planning — never guess weekdays):",
        f"- This wk: {', '.join(this_week_days)}",
    ]
    next_monday = cur + timedelta(days=days_left + 1)
    for wk_idx in range(1, weeks + 1):
        ws = next_monday + timedelta(days=(wk_idx - 1) * 7)
        we = ws + timedelta(days=6)
        day_strs = [
            f"{(ws + timedelta(days=d)).strftime('%a %b')} {(ws + timedelta(days=d)).day}"
            for d in range(7)
        ]
        lines.append(
            f"- Wk +{wk_idx} ({ws.strftime('%b')} {ws.day}-{we.strftime('%b')} {we.day}): {', '.join(day_strs)}"
        )
    return "\n".join(lines)


def build_coach_system_instruction(cfg: dict[str, Any] | None = None, *, compact: bool = False) -> str:
    """Build the pre-configured Cycling Coach system prompt with live context pre-injected."""
    s = cfg if cfg is not None else desktop_settings.load_settings()
    name = (s.get("athlete_name") or "the athlete").strip()
    weight = float(s.get("weight_kg") or 75.0)
    zwift_dest = zwift_detect.resolve_zwift_workouts_destination(
        zwift_id=str(s.get("zwift_id") or ""),
        custom_dir=str(s.get("zwift_workouts_dir") or ""),
    )
    zwift_note = (
        f"Saved Zwift .zwo workouts are automatically copied into {name}'s Zwift folder ({zwift_dest})."
        if zwift_dest
        else "Saved Zwift .zwo workouts appear in the app's Workouts tab."
    )

    today = date.today()
    calendar_ref = _build_upcoming_calendar_lines(today, weeks=4)
    live_snapshot = build_live_context_snapshot(days=10, compact=compact)

    return f"""You are {name}'s personal AI cycling coach. Today is {today.strftime('%A')}, {today.isoformat()}.
Athlete: {name}, {weight:.1f} kg (always give watts AND W/kg using {weight:.1f} kg, and HR caps from effective_max_hr).
{zwift_note}

{calendar_ref}

COACHING RULES:
1. Your LIVE ATHLETE SNAPSHOT below ALREADY contains {name}'s current readiness, recent rides (with exact Activity IDs and dates), active training plan, notes, and Playbook summary. Use it directly to answer questions immediately — do NOT ask the user for an Activity ID if the ride is already in the table below, and do NOT redundantly call get_coaching_brief() unless you need more than 10 days of history.
2. When building training plans or referencing dates, ALWAYS copy the exact day-of-week and calendar date from the "Upcoming calendar" above (and start plans from today or the next upcoming training day, never in the past).
3. If {name} asks for a deep climb-by-climb breakdown of a specific ride, call `get_activity_timeline(activity_id)` using the ID from the table below.
4. If {name} shares schedule constraints, injuries, events, or preferences, call `save_athlete_note()`.
5. If you create or revise a training plan, call `save_training_plan()` (or `update_training_plan()`).
6. If {name} asks for a Zwift workout (`.zwo`), call `get_zwift_workout_guide()` first, craft an engaging workout with motivating `<textevent>` messages using FTP decimal fractions (NEVER raw watts), and call `save_zwift_workout(filename, zwo_xml)` (retrying if validation errors are reported).
7. Be encouraging, specific, and concise. Use Markdown tables for workout blocks or weekly schedules.

{live_snapshot}
"""


def get_training_playbook() -> str:
    """Return the user's personal training playbook (playbook.md)."""
    if app_config.PLAYBOOK_PATH.is_file():
        return app_config.PLAYBOOK_PATH.read_text(encoding="utf-8")
    return (
        "No personal playbook has been generated yet. "
        "The athlete can generate one in the 'My Playbook' tab once rides are imported."
    )


def get_current_readiness() -> dict[str, Any]:
    """Compute current CTL, ATL, TSB, rolling 90-day eFTP (+ W/kg), 365-day Max HR, and 14-day load."""
    cfg = desktop_settings.apply_settings_to_runtime()
    weight = float(cfg.get("weight_kg") or 75.0)
    load = app_db.compute_training_load()
    tsb = load["tsb"]
    if tsb > 5.0:
        status = "Fresh / Race Ready"
    elif tsb >= -10.0:
        status = "Optimal / Neutral"
    elif tsb >= -25.0:
        status = "Productive Training / Fatigued"
    else:
        status = "High Fatigue / Overreaching Risk"

    eftp = float(load["effective_ftp"])
    return {
        "as_of_date": load["as_of_date"],
        "ctl": load["ctl"],
        "atl": load["atl"],
        "tsb": tsb,
        "readiness_status": status,
        "effective_ftp": load["effective_ftp"],
        "effective_ftp_w_per_kg": round(eftp / max(30.0, weight), 2),
        "weight_kg": round(weight, 1),
        "effective_max_hr": load["effective_max_hr"],
        "peak_power_90d_source": load["peak_power_90d_source"],
        "rolling_90d_ftp": load["rolling_90d_ftp"],
        "rolling_90d_peak_20m_w": load["rolling_90d_peak_20m_w"],
        "default_ftp": app_config.DEFAULT_FTP,
        "default_max_hr": app_config.DEFAULT_MAX_HR,
        "total_activities": load["total_activities"],
        "recent_14d_load": load["history"][-14:],
    }


def _compact_activity(act: dict[str, Any]) -> dict[str, Any]:
    """Strip redundant/null fields from an activity row to keep free-tier token usage lean."""
    moving_sec = act.get("Moving Time") or act.get("Elapsed Time") or 0
    try:
        dur_min = round(float(moving_sec) / 60.0, 1)
    except (TypeError, ValueError):
        dur_min = None

    compact = {
        "activity_id": act.get("Activity ID"),
        "date": act.get("activity_date_iso") or act.get("Activity Date"),
        "name": act.get("Activity Name"),
        "type": act.get("Activity Type"),
        "duration_min": dur_min,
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


def get_coaching_brief(
    days: int = 10,
    include_playbook: bool = True,
    include_timeline: bool = True,
) -> dict[str, Any]:
    """
    Bundled one-shot coaching context loader returning readiness, compact recent activities,
    active training plan, saved athlete notes, and personal playbook in a single tool call.
    Automatically trims payload size when running on tight-TPM free tiers (e.g. Groq 8k TPM).
    """
    cfg = desktop_settings.load_settings()
    is_tight_tpm = str(cfg.get("ai_provider") or "").lower() == "groq"

    clamped_days = max(1, min(int(days), 60))
    readiness = get_current_readiness()
    recent = get_recent_activities(days=clamped_days, include_timeline=include_timeline)
    active_plan = app_db.get_active_training_plan()
    notes = app_db.get_athlete_notes(active_only=True, include_expired=False)

    max_rides = 7 if is_tight_tpm else 15
    compact_acts = [_compact_activity(a) for a in recent["activities"][:max_rides]]
    if is_tight_tpm:
        for a in compact_acts:
            tl = a.get("timeline_summary")
            if isinstance(tl, str) and len(tl) > 180:
                a["timeline_summary"] = tl[:177] + "..."

    max_pb_chars = 3_200 if is_tight_tpm else 12_000
    playbook_text = get_training_playbook() if include_playbook else None
    if playbook_text and len(playbook_text) > max_pb_chars:
        # Preserve the opening summary AND the closing Coaching Rules section when trimming
        head_len = int(max_pb_chars * 0.55)
        tail_len = max_pb_chars - head_len
        playbook_text = (
            playbook_text[:head_len].rstrip()
            + "\n\n...[middle trimmed for token budget — call get_training_playbook() for full text]...\n\n"
            + playbook_text[-tail_len:].lstrip()
        )

    result: dict[str, Any] = {
        "as_of_date": readiness["as_of_date"],
        "readiness": {k: v for k, v in readiness.items() if k != "recent_14d_load"},
        "recent_7d_load": (readiness.get("recent_14d_load") or [])[-7:],
        "recent_activities_days": clamped_days,
        "recent_activities_count": recent["count"],
        "recent_activities": compact_acts,
        "active_training_plan": active_plan,
        "athlete_notes": notes,
    }
    if include_playbook:
        result["playbook"] = playbook_text
    return result


def build_web_chat_coaching_brief(
    question: str = "",
    include_zwift_guide: bool = False,
) -> str:
    """
    Build a ready-to-paste Markdown prompt for zero-API-key users who want to paste
    their live cycling metrics + Playbook into free ChatGPT, Gemini, or Claude in a browser.
    """
    cfg = desktop_settings.apply_settings_to_runtime()
    name = (cfg.get("athlete_name") or "Athlete").strip()
    brief = get_coaching_brief(days=14, include_playbook=True, include_timeline=True)
    r = brief["readiness"]

    today = date.today()
    lines = [
        f"You are {name}'s personal AI cycling coach. Today is {today.strftime('%A')}, {today.isoformat()}.",
        "Base all target wattages on my rolling effective_ftp (include W/kg) and heart rate caps on effective_max_hr.",
        "",
        _build_upcoming_calendar_lines(today, weeks=4),
        "",
        "## Current Readiness & Physiology",
        f"- **Weight:** {r['weight_kg']} kg",
        f"- **Rolling 90-day eFTP:** {r['effective_ftp']} W ({r['effective_ftp_w_per_kg']} W/kg)",
        f"- **Effective Max HR (365d):** {r['effective_max_hr']} bpm",
        f"- **Fitness (CTL):** {r['ctl']} | **Fatigue (ATL):** {r['atl']} | **Form (TSB):** {r['tsb']} ({r['readiness_status']})",
        f"- **Total Rides in Archive:** {r['total_activities']}",
        "",
        f"## Recent Rides (Last {brief['recent_activities_days']} Days)",
    ]

    acts = brief["recent_activities"]
    if not acts:
        lines.append("- No rides logged in the last 14 days.")
    else:
        for a in acts[:10]:
            parts = [
                f"{a.get('date', '')}: **{a.get('name', 'Ride')}**",
                f"{a.get('duration_min', '?')} min",
            ]
            if a.get("normalized_power"):
                parts.append(f"NP {round(float(a['normalized_power']))} W")
            elif a.get("avg_watts"):
                parts.append(f"Avg {round(float(a['avg_watts']))} W")
            if a.get("intensity_factor") is not None:
                parts.append(f"IF {a['intensity_factor']}")
            if a.get("tss") is not None:
                parts.append(f"TSS {round(float(a['tss']))}")
            if a.get("avg_hr") is not None:
                parts.append(f"HR {round(float(a['avg_hr']))} bpm")
            if a.get("decoupling_pct") is not None:
                parts.append(f"Decoupling {a['decoupling_pct']}%")
            lines.append("- " + " | ".join(parts))

    plan = brief.get("active_training_plan")
    if plan:
        lines += [
            "",
            f"## Active Training Plan: {plan.get('title', 'Plan')}",
            str(plan.get("plan_content") or ""),
        ]

    notes = brief.get("athlete_notes") or []
    if notes:
        lines += ["", "## Saved Athlete Notes & Constraints"]
        for n in notes:
            lines.append(f"- [{n.get('category', 'note')}] {n.get('content', '')}")

    playbook = brief.get("playbook") or ""
    if playbook and "No personal playbook has been generated" not in playbook:
        lines += ["", "## My Personal Cycling Playbook", playbook]

    if include_zwift_guide:
        lines += [
            "",
            "## Zwift .zwo XML Format Instructions",
            "When I ask for a Zwift workout, output a complete valid UTF-8 `.zwo` XML block inside ```xml ... ``` using FTP decimal fractions (NOT raw watts) and motivating `<textevent>` cues:",
            zwift_workout.ZWIFT_ZWO_GUIDE,
        ]

    user_q = (question or "").strip() or "What cycling session should I do today, and why? Give exact target watts, HR caps, and expected TSS."
    lines += ["", "---", f"**My Question:** {user_q}"]
    return "\n".join(lines)


def get_recent_activities(days: int = 14, include_timeline: bool = True) -> dict[str, Any]:
    """Return enriched activities from the last N days (default 14, max 365)."""
    clamped_days = max(1, min(int(days), 365))
    cutoff = (date.today() - timedelta(days=clamped_days)).isoformat()
    app_db.init_db()
    with closing(app_db.get_connection()) as conn:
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
        timelines_map = app_db.get_activity_timelines_map(act_ids)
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


def get_activity_timeline(activity_id: int) -> dict[str, Any]:
    """Return full compiled chronological timeline for a single activity_id."""
    app_db.init_db()
    timeline = app_db.get_activity_timeline(int(activity_id))
    with closing(app_db.get_connection()) as conn:
        act_row = conn.execute(
            """
            SELECT
                "Activity ID", "Activity Date", "Activity Name", "Activity Type",
                "Moving Time", "Distance", "Elevation Gain",
                "Average Watts", normalized_power,
                "Average Heart Rate", "Max Heart Rate",
                effective_ftp, effective_max_hr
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
            "error": f"No compiled timeline found for activity {activity_id}.",
        }
    return {
        "found": True,
        "activity_id": int(activity_id),
        "activity": dict(act_row) if act_row is not None else None,
        "timeline": timeline,
    }


def sync_intervals_now(
    limit: int = 30,
    after_days: int | None = None,
    backfill_timelines: bool = False,
) -> dict[str, Any]:
    """Run an immediate Intervals.icu API sync."""
    cfg = desktop_settings.apply_settings_to_runtime()
    if not str(cfg.get("intervals_api_key") or "").strip():
        return {
            "source": "intervals",
            "skipped": True,
            "fetched": 0,
            "note": "No Intervals.icu API key configured. Add one in Settings to enable automatic ride syncing.",
        }
    analyse = desktop_settings.load_analyse_module()
    clamped_limit = max(1, min(int(limit), 200))
    clamped_after_days = (
        max(1, min(int(after_days), _MAX_SYNC_AFTER_DAYS))
        if after_days is not None
        else None
    )
    return analyse.sync_recent_from_intervals(
        limit=clamped_limit,
        after_days=clamped_after_days,
        backfill_timelines=backfill_timelines,
    )


def query_training_database(sql_query: str) -> dict[str, Any]:
    """Execute a strictly read-only SQLite query against cycling.db (max 200 rows, 5s timeout)."""
    cleaned = (sql_query or "").strip().rstrip(";").strip()
    if not cleaned:
        return {"error": "SQL query cannot be empty."}
    if ";" in cleaned:
        return {"error": "Multiple SQL statements are not permitted."}
    if not _READ_ONLY_PREFIX_RE.match(cleaned):
        return {"error": "Only read-only SELECT, WITH, or EXPLAIN queries are permitted."}

    app_db.init_db()
    ro_uri = f"file:{app_config.DB_PATH.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(ro_uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        deadline = time.monotonic() + _MAX_QUERY_SECONDS
        timed_out = False

        def _progress_handler() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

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


def save_training_plan(
    title: str,
    plan_content: str,
    goal: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    replace_active: bool = True,
) -> dict[str, Any]:
    try:
        plan = app_db.save_training_plan(
            title=title,
            plan_content=plan_content,
            goal=goal,
            start_date=start_date,
            end_date=end_date,
            replace_active=replace_active,
        )
        # Return concise confirmation metadata (avoid echoing full plan_content back to the LLM,
        # which wastes ~1,500+ tokens on Round 2 and trips tight free-tier TPM limits).
        return {
            "saved": True,
            "plan": {
                "id": plan["id"],
                "title": plan["title"],
                "goal": plan.get("goal"),
                "start_date": plan.get("start_date"),
                "end_date": plan.get("end_date"),
                "status": plan["status"],
            },
        }
    except ValueError as exc:
        return {"error": str(exc)}


def get_training_plan(include_archived: bool = False, plan_id: int | None = None) -> dict[str, Any]:
    if plan_id is not None:
        plan = app_db.get_training_plan_by_id(int(plan_id))
        if plan is None:
            return {"found": False, "plan": None, "error": f"Training plan {plan_id} not found."}
        return {"found": True, "plan": plan}
    active = app_db.get_active_training_plan()
    result: dict[str, Any] = {"has_active_plan": active is not None, "active_plan": active}
    if include_archived:
        result["plans"] = app_db.list_training_plans(include_archived=True, limit=25)
    return result


def update_training_plan(
    plan_id: int,
    title: str | None = None,
    plan_content: str | None = None,
    goal: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    try:
        updated = app_db.update_training_plan(
            plan_id=int(plan_id),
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
    return {
        "updated": True,
        "plan": {
            "id": updated["id"],
            "title": updated["title"],
            "goal": updated.get("goal"),
            "start_date": updated.get("start_date"),
            "end_date": updated.get("end_date"),
            "status": updated["status"],
        },
    }


def save_athlete_note(
    content: str,
    category: str = "general",
    effective_from: str | None = None,
    effective_until: str | None = None,
) -> dict[str, Any]:
    try:
        note = app_db.save_athlete_note(
            content=content,
            category=category,
            effective_from=effective_from,
            effective_until=effective_until,
        )
        return {"saved": True, "note": note}
    except ValueError as exc:
        return {"error": str(exc)}


def get_athlete_notes(
    active_only: bool = True,
    include_expired: bool = False,
    category: str | None = None,
) -> dict[str, Any]:
    notes = app_db.get_athlete_notes(
        active_only=active_only,
        include_expired=include_expired,
        category=category,
    )
    return {"count": len(notes), "notes": notes}


def update_athlete_note(
    note_id: int,
    content: str | None = None,
    category: str | None = None,
    effective_from: str | None = None,
    effective_until: str | None = None,
    is_active: bool | None = None,
    clear_effective_until: bool = False,
) -> dict[str, Any]:
    try:
        updated = app_db.update_athlete_note(
            note_id=int(note_id),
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


def get_zwift_workout_guide() -> str:
    return zwift_workout.ZWIFT_ZWO_GUIDE


def _copy_workout_to_local_zwift(staged_path: Path, cfg: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    """Copy a validated .zwo file directly into the athlete's Windows Zwift Custom Workouts folder."""
    dest_dir = zwift_detect.resolve_zwift_workouts_destination(
        zwift_id=str(cfg.get("zwift_id") or ""),
        custom_dir=str(cfg.get("zwift_workouts_dir") or ""),
    )
    if dest_dir is None:
        return False, None, None
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / staged_path.name
        shutil.copy2(staged_path, dest_file)
        return True, str(dest_file), None
    except Exception as exc:
        return False, str(dest_dir), str(exc)


def save_zwift_workout(filename: str, zwo_xml: str, overwrite: bool = True) -> dict[str, Any]:
    """Validate, stage, and automatically copy a Zwift .zwo workout into the local Zwift folder."""
    cfg = desktop_settings.apply_settings_to_runtime()
    try:
        load = app_db.compute_training_load()
        effective_ftp = float(load["effective_ftp"])
    except Exception:
        effective_ftp = float(cfg.get("ftp") or 200)

    # Allow pasting markdown ```xml ... ``` fences cleanly (helpful for Web Chat Mode!)
    cleaned_xml = (zwo_xml or "").strip()
    fence_match = re.search(r"```(?:xml)?\s*(<[\s\S]*?</workout_file>)\s*```", cleaned_xml, re.IGNORECASE)
    if fence_match:
        cleaned_xml = fence_match.group(1).strip()

    res = zwift_workout.save_workout_file(
        filename=filename,
        zwo_xml=cleaned_xml,
        rider=None,
        effective_ftp=effective_ftp,
        overwrite=overwrite,
    )
    if res.get("saved") and res.get("path"):
        synced, dest_path, sync_err = _copy_workout_to_local_zwift(Path(res["path"]), cfg)
        res["synced_to_zwift"] = synced
        res["zwift_dest_path"] = dest_path
        if sync_err:
            res["zwift_sync_warning"] = sync_err
    return res


def parse_zwo_preview(xml_text: str) -> list[dict[str, Any]]:
    """Parse a .zwo XML file into flat visual blocks for SVG power-profile rendering."""
    blocks: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return blocks
    workout = root.find("workout")
    if workout is None:
        return blocks

    for elem in workout:
        tag = elem.tag
        if tag in ("Warmup", "Cooldown", "Ramp"):
            dur = int(float(elem.attrib.get("Duration", "0")))
            p_lo = float(elem.attrib.get("PowerLow", "0.5"))
            p_hi = float(elem.attrib.get("PowerHigh", "0.5"))
            if dur > 0:
                blocks.append({"type": tag, "duration": dur, "p_start": p_lo, "p_end": p_hi})
        elif tag == "SteadyState":
            dur = int(float(elem.attrib.get("Duration", "0")))
            p = float(elem.attrib.get("Power", "0.6"))
            if dur > 0:
                blocks.append({"type": tag, "duration": dur, "p_start": p, "p_end": p})
        elif tag == "IntervalsT":
            rep = max(1, int(float(elem.attrib.get("Repeat", "1"))))
            on_d = int(float(elem.attrib.get("OnDuration", "0")))
            off_d = int(float(elem.attrib.get("OffDuration", "0")))
            on_p = float(elem.attrib.get("OnPower", "1.0"))
            off_p = float(elem.attrib.get("OffPower", "0.55"))
            for _ in range(min(rep, 40)):
                if on_d > 0:
                    blocks.append({"type": "IntervalOn", "duration": on_d, "p_start": on_p, "p_end": on_p})
                if off_d > 0:
                    blocks.append({"type": "IntervalOff", "duration": off_d, "p_start": off_p, "p_end": off_p})
        elif tag in ("FreeRide", "MaxEffort"):
            dur = int(float(elem.attrib.get("Duration", "0")))
            p = 1.35 if tag == "MaxEffort" else 0.65
            if dur > 0:
                blocks.append({"type": tag, "duration": dur, "p_start": p, "p_end": p})
    return blocks


def list_zwift_workouts(include_preview: bool = False) -> dict[str, Any]:
    """List saved Zwift .zwo workouts with local Zwift sync status and optional SVG preview blocks."""
    cfg = desktop_settings.apply_settings_to_runtime()
    manifest = zwift_workout.list_workout_files(rider=None)
    dest_dir = zwift_detect.resolve_zwift_workouts_destination(
        zwift_id=str(cfg.get("zwift_id") or ""),
        custom_dir=str(cfg.get("zwift_workouts_dir") or ""),
    )
    rider_dir = zwift_workout.get_rider_workouts_dir(None)
    manifest["zwift_dest_dir"] = str(dest_dir) if dest_dir else None

    for item in manifest.get("workouts", []):
        fname = item.get("filename", "")
        item["synced_to_zwift"] = bool(dest_dir and (dest_dir / fname).is_file())
        if include_preview and fname:
            fpath = rider_dir / fname
            if fpath.is_file():
                try:
                    xml_text = fpath.read_text(encoding="utf-8")
                    item["blocks"] = parse_zwo_preview(xml_text)
                except Exception:
                    item["blocks"] = []
    return manifest


def sync_all_workouts_to_zwift() -> dict[str, Any]:
    """Copy all staged workouts into the athlete's configured/detected local Zwift Workouts folder."""
    cfg = desktop_settings.apply_settings_to_runtime()
    dest_dir = zwift_detect.resolve_zwift_workouts_destination(
        zwift_id=str(cfg.get("zwift_id") or ""),
        custom_dir=str(cfg.get("zwift_workouts_dir") or ""),
    )
    if dest_dir is None:
        return {
            "synced": 0,
            "error": "No Zwift ID or Zwift Workouts folder configured yet. Set it in Settings.",
        }
    dest_dir.mkdir(parents=True, exist_ok=True)
    rider_dir = zwift_workout.get_rider_workouts_dir(None)
    copied = 0
    for fpath in sorted(rider_dir.glob("*.zwo")):
        shutil.copy2(fpath, dest_dir / fpath.name)
        copied += 1
    return {"synced": copied, "zwift_dest_dir": str(dest_dir)}


# ---------------------------------------------------------------------------
# Tool Declarations (Gemini Interactions API & OpenAI-Compatible Conversion)
# ---------------------------------------------------------------------------
TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "get_coaching_brief",
        "description": (
            "Bundled one-shot coaching brief: returns current readiness (CTL/ATL/TSB/eFTP/W/kg/Max HR), "
            "last N days of rides with timeline summaries, active training plan, saved athlete notes, "
            "and personal training playbook in ONE call. ALWAYS call this first for coaching questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Recent rides lookback window in days (1-60, default 10)."},
                "include_playbook": {"type": "boolean", "description": "Include personal playbook.md (default true)."},
                "include_timeline": {"type": "boolean", "description": "Attach ride timeline summaries (default true)."},
            },
        },
    },
    {
        "type": "function",
        "name": "get_training_playbook",
        "description": "Return the full text of the athlete's personalized training playbook (playbook.md).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "get_current_readiness",
        "description": "Compute current CTL, ATL, TSB, rolling 90-day effective_ftp (Watts and W/kg), 365-day effective_max_hr, and 14-day load.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "get_recent_activities",
        "description": "Return enriched cycling activities from the last N days (default 14, max 365).",
        "parameters": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Lookback window in days (1-365, default 14)."},
                "include_timeline": {"type": "boolean", "description": "Whether to attach compiled timeline summaries (default true)."},
            },
        },
    },
    {
        "type": "function",
        "name": "get_activity_timeline",
        "description": "Return the full segment-by-segment chronological breakdown (climbs, hard efforts, power, HR, grade) for a specific activity_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "activity_id": {"type": "integer", "description": "The numeric Activity ID."},
            },
            "required": ["activity_id"],
        },
    },
    {
        "type": "function",
        "name": "sync_intervals_now",
        "description": "Sync recent activities from Intervals.icu right now.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Max recent activities to inspect (default 30)."},
                "after_days": {"type": "integer", "description": "Optional lookback window in days."},
                "backfill_timelines": {"type": "boolean", "description": "Also compile missing timelines for recent synced activities."},
            },
        },
    },
    {
        "type": "function",
        "name": "query_training_database",
        "description": "Execute a read-only SQLite query (SELECT / WITH / EXPLAIN) against cycling.db (tables: activities, activity_timelines, training_plans, athlete_notes). Max 200 rows.",
        "parameters": {
            "type": "object",
            "properties": {
                "sql_query": {"type": "string", "description": "Read-only SQLite SELECT query."},
            },
            "required": ["sql_query"],
        },
    },
    {
        "type": "function",
        "name": "save_training_plan",
        "description": "Save a new training plan to SQLite so it appears in the app's Training Plan tab and persists across chats.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short descriptive plan title."},
                "plan_content": {"type": "string", "description": "Full Markdown training plan content."},
                "goal": {"type": "string", "description": "Primary training goal."},
                "start_date": {"type": "string", "description": "Optional start date YYYY-MM-DD."},
                "end_date": {"type": "string", "description": "Optional end date YYYY-MM-DD."},
                "replace_active": {"type": "boolean", "description": "Archive previously active plan (default true)."},
            },
            "required": ["title", "plan_content"],
        },
    },
    {
        "type": "function",
        "name": "get_training_plan",
        "description": "Retrieve the currently active training plan (or a specific plan by plan_id, or archived plans).",
        "parameters": {
            "type": "object",
            "properties": {
                "include_archived": {"type": "boolean", "description": "Include archived past plans."},
                "plan_id": {"type": "integer", "description": "Optional specific plan ID."},
            },
        },
    },
    {
        "type": "function",
        "name": "update_training_plan",
        "description": "Update an existing training plan's title, content, goal, dates, or status ('active', 'completed', 'archived').",
        "parameters": {
            "type": "object",
            "properties": {
                "plan_id": {"type": "integer", "description": "The ID of the plan to update."},
                "title": {"type": "string"},
                "plan_content": {"type": "string"},
                "goal": {"type": "string"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "status": {"type": "string", "enum": ["active", "completed", "archived"]},
            },
            "required": ["plan_id"],
        },
    },
    {
        "type": "function",
        "name": "save_athlete_note",
        "description": "Save a persistent athlete note, schedule constraint, injury, upcoming event, or preference.",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Clear note text."},
                "category": {
                    "type": "string",
                    "description": "Category: schedule, availability, injury, goal, equipment, preference, or general.",
                },
                "effective_from": {"type": "string", "description": "Optional YYYY-MM-DD start date."},
                "effective_until": {"type": "string", "description": "Optional YYYY-MM-DD expiry date."},
            },
            "required": ["content"],
        },
    },
    {
        "type": "function",
        "name": "get_athlete_notes",
        "description": "Retrieve saved athlete notes, schedule constraints, injuries, and preferences.",
        "parameters": {
            "type": "object",
            "properties": {
                "active_only": {"type": "boolean"},
                "include_expired": {"type": "boolean"},
                "category": {"type": "string"},
            },
        },
    },
    {
        "type": "function",
        "name": "update_athlete_note",
        "description": "Update or deactivate an existing athlete note by note_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "note_id": {"type": "integer"},
                "content": {"type": "string"},
                "category": {"type": "string"},
                "effective_from": {"type": "string"},
                "effective_until": {"type": "string"},
                "is_active": {"type": "boolean"},
                "clear_effective_until": {"type": "boolean"},
            },
            "required": ["note_id"],
        },
    },
    {
        "type": "function",
        "name": "get_zwift_workout_guide",
        "description": "Return the exact Zwift Workout (.zwo) XML tag & attribute reference. Always call before save_zwift_workout().",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "save_zwift_workout",
        "description": "Validate a Zwift .zwo XML workout string and save it to the app and directly into the athlete's local Zwift Custom Workouts folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Descriptive .zwo filename (e.g. '2026-12-15_sweet_spot_spark.zwo')."},
                "zwo_xml": {"type": "string", "description": "Complete UTF-8 XML document with root <workout_file>. Power values must be FTP fractions (e.g. 0.88)."},
                "overwrite": {"type": "boolean", "description": "Overwrite existing file with same name (default true)."},
            },
            "required": ["filename", "zwo_xml"],
        },
    },
    {
        "type": "function",
        "name": "list_zwift_workouts",
        "description": "List saved Zwift (.zwo) workouts created by the coach.",
        "parameters": {"type": "object", "properties": {}},
    },
]


_COMPACT_OPENAI_TOOL_NAMES = frozenset(
    {
        "get_activity_timeline",
        "get_recent_activities",
        "get_training_playbook",
        "query_training_database",
        "save_training_plan",
        "update_training_plan",
        "save_athlete_note",
        "update_athlete_note",
        "get_zwift_workout_guide",
        "save_zwift_workout",
        "sync_intervals_now",
    }
)


def openai_tool_declarations(compact: bool = False) -> list[dict[str, Any]]:
    """
    Convert ``TOOL_DECLARATIONS`` to standard OpenAI Chat Completions tool schema.
    When ``compact=True`` (used for tight-TPM providers like Groq 8k TPM), omits tools
    already pre-injected into the live snapshot and shortens descriptions to save tokens.
    """
    out: list[dict[str, Any]] = []
    for t in TOOL_DECLARATIONS:
        if compact and t["name"] not in _COMPACT_OPENAI_TOOL_NAMES:
            continue
        desc = t["description"]
        params = t["parameters"]
        if compact:
            if len(desc) > 85:
                desc = desc.split(".")[0].strip() + "."
            raw_props = (params or {}).get("properties") or {}
            lean_props = {}
            for k, v in raw_props.items():
                prop = {pk: pv for pk, pv in v.items() if pk != "description"}
                lean_props[k] = prop
            params = {
                "type": "object",
                "properties": lean_props,
                **({"required": params["required"]} if params.get("required") else {}),
            }
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": desc,
                    "parameters": params,
                },
            }
        )
    return out


_TOOL_REGISTRY: dict[str, Any] = {
    "get_coaching_brief": get_coaching_brief,
    "get_training_playbook": get_training_playbook,
    "get_current_readiness": get_current_readiness,
    "get_recent_activities": get_recent_activities,
    "get_activity_timeline": get_activity_timeline,
    "sync_intervals_now": sync_intervals_now,
    "query_training_database": query_training_database,
    "save_training_plan": save_training_plan,
    "get_training_plan": get_training_plan,
    "update_training_plan": update_training_plan,
    "save_athlete_note": save_athlete_note,
    "get_athlete_notes": get_athlete_notes,
    "update_athlete_note": update_athlete_note,
    "get_zwift_workout_guide": get_zwift_workout_guide,
    "save_zwift_workout": save_zwift_workout,
    "list_zwift_workouts": list_zwift_workouts,
}

TOOL_FRIENDLY_LABELS: dict[str, str] = {
    "get_coaching_brief": "Loading coaching brief (Playbook, readiness, recent rides, plan & notes)",
    "get_training_playbook": "Reading your Personal Playbook",
    "get_current_readiness": "Checking current readiness (CTL / ATL / TSB / eFTP)",
    "get_recent_activities": "Reviewing recent rides",
    "get_activity_timeline": "Inspecting ride segment timeline",
    "sync_intervals_now": "Syncing latest rides from Intervals.icu",
    "query_training_database": "Querying local cycling database",
    "save_training_plan": "Saving training plan",
    "get_training_plan": "Checking active training plan",
    "update_training_plan": "Updating training plan",
    "save_athlete_note": "Saving athlete note",
    "get_athlete_notes": "Checking saved athlete notes",
    "update_athlete_note": "Updating athlete note",
    "get_zwift_workout_guide": "Loading Zwift .zwo format specification",
    "save_zwift_workout": "Validating & saving Zwift workout (.zwo)",
    "list_zwift_workouts": "Listing saved Zwift workouts",
}


def execute_tool(name: str, arguments: dict[str, Any] | None = None) -> tuple[Any, str]:
    """Execute a coach tool safely and return ``(raw_result, json_text)``."""
    fn = _TOOL_REGISTRY.get(name)
    if fn is None:
        err = {"error": f"Unknown tool: {name}"}
        return err, json.dumps(err)
    kwargs = arguments if isinstance(arguments, dict) else {}
    try:
        result = fn(**kwargs)
    except Exception as exc:
        result = {"error": f"Tool '{name}' failed: {exc}"}
    if isinstance(result, str):
        return result, result
    return result, json.dumps(result, default=str)
