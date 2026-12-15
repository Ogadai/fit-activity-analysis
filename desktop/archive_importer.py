"""Historical cycling archive importer for unzipped Zwift exports (and Strava exports).

Scans an unzipped Zwift account archive (or local ``Documents\\Zwift\\Activities``
folder, or a Strava bulk export containing ``activities.csv``), extracts 1Hz streams
and FIT session metadata, computes chronologically accurate rolling 90-day Morton 3P
eFTP, 365-day Max HR, training zones, peak powers, HIIT surges, aerobic decoupling,
and activity timelines, and saves everything into the local ``cycling.db`` and
``enriched_activities.csv`` without duplicating existing rides.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitdecode
import numpy as np
import pandas as pd

from desktop import settings as desktop_settings
from src import db as app_db

ProgressCallback = Callable[[int, int, str, str], None]

_DATE_IN_NAME_RE = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})")
_LONG_INT_ID_RE = re.compile(r"(\d{7,15})")


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _format_activity_date(dt: datetime) -> str:
    """Format timestamp to match Strava/Intervals CSV format (e.g. 'Mar 14, 2025, 6:02:11 PM')."""
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    hour_12 = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{dt.strftime('%b')} {dt.day}, {dt.year}, {hour_12}:{dt.strftime('%M:%S')} {ampm}"


def _derive_activity_id(source_name: str, start_dt: datetime, elapsed_sec: float | None) -> int:
    """Derive a stable positive 64-bit integer Activity ID for a FIT file."""
    m = _LONG_INT_ID_RE.search(source_name)
    if m:
        candidate = int(m.group(1))
        # Avoid interpreting YYYYMMDDHHMMSS-style dates cleanly? Keep large Zwift numeric IDs
        if not source_name.startswith(m.group(1)[:4] + "-"):
            return candidate
    key = f"zwift:{start_dt.strftime('%Y-%m-%dT%H:%M:%S')}:{int(round(elapsed_sec or 0))}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:7], "big")


def _normalize_fit_sport(sport: Any, sub_sport: Any) -> str:
    s = str(sport or "").strip().lower()
    sub = str(sub_sport or "").strip().lower()
    if "virtual" in sub or "virtual" in s:
        return "Virtual Ride"
    if "cycling" in s or "biking" in s or "ride" in s:
        if "indoor" in sub or "trainer" in sub:
            return "Virtual Ride"
        return "Ride"
    if "run" in s:
        return "Virtual Run" if "virtual" in sub or "treadmill" in sub else "Run"
    return "Virtual Ride"


def _parse_fit_full(stream: Any, source_name: str) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    """
    Single-pass FIT parser extracting 1Hz records, lap count, and session/workout metadata.
    """
    records: list[dict[str, Any]] = []
    lap_count = 0
    meta: dict[str, Any] = {
        "start_time": None,
        "elapsed_time": None,
        "moving_time": None,
        "distance_m": None,
        "elevation_gain": None,
        "avg_hr": None,
        "max_hr": None,
        "avg_power": None,
        "normalized_power": None,
        "tss": None,
        "sport": None,
        "sub_sport": None,
        "workout_name": None,
        "activity_name": None,
    }

    try:
        with fitdecode.FitReader(stream) as fit:
            for frame in fit:
                if not isinstance(frame, fitdecode.FitDataMessage):
                    continue
                fname = frame.name
                if fname == "lap":
                    lap_count += 1
                elif fname == "record":
                    records.append(
                        {
                            "timestamp": frame.get_value("timestamp", fallback=None),
                            "distance": frame.get_value("distance", fallback=np.nan),
                            "hr": frame.get_value("heart_rate", fallback=np.nan),
                            "power": frame.get_value("power", fallback=np.nan),
                            "cadence": frame.get_value("cadence", fallback=np.nan),
                            "speed": frame.get_value(
                                "enhanced_speed",
                                fallback=frame.get_value("speed", fallback=np.nan),
                            ),
                            "altitude": frame.get_value(
                                "enhanced_altitude",
                                fallback=frame.get_value("altitude", fallback=np.nan),
                            ),
                        }
                    )
                elif fname == "session":
                    if meta["start_time"] is None:
                        meta["start_time"] = frame.get_value("start_time", fallback=None)
                    meta["elapsed_time"] = frame.get_value("total_elapsed_time", fallback=meta["elapsed_time"])
                    meta["moving_time"] = frame.get_value("total_timer_time", fallback=meta["moving_time"])
                    meta["distance_m"] = frame.get_value("total_distance", fallback=meta["distance_m"])
                    meta["elevation_gain"] = frame.get_value("total_ascent", fallback=meta["elevation_gain"])
                    meta["avg_hr"] = frame.get_value("avg_heart_rate", fallback=meta["avg_hr"])
                    meta["max_hr"] = frame.get_value("max_heart_rate", fallback=meta["max_hr"])
                    meta["avg_power"] = frame.get_value("avg_power", fallback=meta["avg_power"])
                    meta["normalized_power"] = frame.get_value("normalized_power", fallback=meta["normalized_power"])
                    meta["tss"] = frame.get_value("training_stress_score", fallback=meta["tss"])
                    meta["sport"] = frame.get_value("sport", fallback=meta["sport"])
                    meta["sub_sport"] = frame.get_value("sub_sport", fallback=meta["sub_sport"])
                elif fname == "sport":
                    if meta["sport"] is None:
                        meta["sport"] = frame.get_value("sport", fallback=None)
                    if meta["sub_sport"] is None:
                        meta["sub_sport"] = frame.get_value("sub_sport", fallback=None)
                    sport_name = frame.get_value("name", fallback=None)
                    if sport_name and not meta["activity_name"]:
                        meta["activity_name"] = str(sport_name).strip()
                elif fname == "workout":
                    wkt = frame.get_value("wkt_name", fallback=None)
                    if wkt:
                        meta["workout_name"] = str(wkt).strip()
                elif fname == "file_id":
                    if meta["start_time"] is None:
                        meta["start_time"] = frame.get_value("time_created", fallback=None)
    except Exception:
        return pd.DataFrame(), 0, meta

    df = pd.DataFrame(records) if records else pd.DataFrame()
    return df, lap_count, meta


def _parse_fit_path_or_bytes(
    source_name: str,
    file_path: Path | None = None,
    raw_bytes: bytes | None = None,
) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    """Open a ``.fit`` or ``.fit.gz`` from disk or raw bytes and parse it."""
    if raw_bytes is not None:
        if raw_bytes[:2] == b"\x1f\x8b":
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as gz:
                    return _parse_fit_full(gz, source_name)
            except Exception:
                return pd.DataFrame(), 0, {}
        return _parse_fit_full(io.BytesIO(raw_bytes), source_name)

    if file_path is None or not file_path.is_file():
        return pd.DataFrame(), 0, {}

    opener = gzip.open if file_path.name.lower().endswith(".gz") else open
    try:
        with opener(file_path, "rb") as fh:
            return _parse_fit_full(fh, source_name)
    except Exception:
        return pd.DataFrame(), 0, {}


def _load_zwift_metadata_lookup(archive_dir: Path) -> dict[str, dict[str, Any]]:
    """
    If a Zwift GDPR/data export includes JSON or CSV activity metadata alongside FIT files,
    index activity names/descriptions by activity ID and filename stem.
    """
    lookup: dict[str, dict[str, Any]] = {}

    for json_path in archive_dir.rglob("*.json"):
        if json_path.stat().st_size > 25_000_000:
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        items = payload if isinstance(payload, list) else (
            payload.get("activities") if isinstance(payload, dict) else None
        )
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("title") or item.get("activityName")
            if not name:
                continue
            aid = item.get("id") or item.get("id_str") or item.get("activityId")
            fit_ref = item.get("fitFileBucket") or item.get("fitFileKey") or item.get("filename") or ""
            entry = {
                "name": str(name).strip(),
                "description": str(item.get("description") or "").strip(),
                "sport": str(item.get("sport") or "").strip(),
            }
            if aid is not None:
                lookup[str(aid).strip()] = entry
            if fit_ref:
                lookup[Path(str(fit_ref)).stem.lower()] = entry

    return lookup


def _collect_fit_sources(archive_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """
    Inspect a user-selected archive folder (or single .zip file).
    Returns ``(archive_type, items)`` where ``archive_type`` is ``'strava'`` or ``'zwift_fit'``.
    """
    if archive_path.is_file() and archive_path.suffix.lower() == ".zip":
        items: list[dict[str, Any]] = []
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                low = info.filename.lower()
                if low.endswith((".fit", ".fit.gz")) and "__macosx" not in low:
                    items.append({"kind": "zip_member", "zip_path": archive_path, "member": info.filename})
        return "zwift_fit", items

    if not archive_path.is_dir():
        raise FileNotFoundError(f"Archive path does not exist: {archive_path}")

    # Check if this is a Strava bulk export (activities.csv containing Filename & Activity ID)
    strava_csv = archive_path / "activities.csv"
    if strava_csv.is_file():
        try:
            header = pd.read_csv(strava_csv, nrows=2)
            if {"Activity ID", "Activity Date", "Filename"}.issubset(set(header.columns)):
                return "strava", [{"kind": "strava_csv", "csv_path": strava_csv, "root": archive_path}]
        except Exception:
            pass

    # Otherwise treat as Zwift archive (or general folder of .fit / .fit.gz / nested .zip files)
    items = []
    for path in sorted(archive_path.rglob("*")):
        if not path.is_file():
            continue
        low = path.name.lower()
        if low.endswith((".fit", ".fit.gz")):
            # Skip Zwift's in-progress crash recovery stub if present
            if "inprogressactivity" in low:
                continue
            items.append({"kind": "file", "path": path})
        elif low.endswith(".zip"):
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        ml = info.filename.lower()
                        if ml.endswith((".fit", ".fit.gz")) and "__macosx" not in ml:
                            items.append({"kind": "zip_member", "zip_path": path, "member": info.filename})
            except Exception:
                continue

    return "zwift_fit", items


def _load_existing_index(csv_path: Path) -> tuple[pd.DataFrame, set[int], list[pd.Timestamp], list[dict[str, Any]], int | None]:
    """Load existing enriched CSV rows to deduplicate and preserve rolling physiology continuity."""
    existing_df = pd.DataFrame()
    existing_ids: set[int] = set()
    existing_timestamps: list[pd.Timestamp] = []
    history_records: list[dict[str, Any]] = []
    last_known_ftp: int | None = None

    if csv_path.is_file():
        try:
            existing_df = pd.read_csv(csv_path)
        except Exception:
            existing_df = pd.DataFrame()

    if not existing_df.empty:
        if "Activity ID" in existing_df.columns:
            existing_ids = set(
                pd.to_numeric(existing_df["Activity ID"], errors="coerce").dropna().astype(int)
            )
        if "Activity Date" in existing_df.columns:
            hist = existing_df.copy()
            hist["_ts"] = pd.to_datetime(hist["Activity Date"], format="mixed", errors="coerce")
            hist = hist.sort_values("_ts", kind="mergesort", na_position="last")
            for _, hrow in hist.iterrows():
                ts = hrow.get("_ts")
                if pd.notna(ts):
                    if getattr(ts, "tzinfo", None) is not None:
                        ts = ts.tz_localize(None)
                    existing_timestamps.append(ts)
                else:
                    ts = None
                h_ftp = _safe_float(hrow.get("effective_ftp"))
                if h_ftp and h_ftp > 0:
                    last_known_ftp = int(round(h_ftp))
                history_records.append(
                    {
                        "ts": ts,
                        "peak_1m_w": hrow.get("peak_1m_w"),
                        "peak_20m_w": hrow.get("peak_20m_w"),
                        "peak_5m_w": hrow.get("peak_5m_w"),
                        "Max Heart Rate": hrow.get("Max Heart Rate"),
                        "effective_ftp": h_ftp,
                    }
                )

    return existing_df, existing_ids, existing_timestamps, history_records, last_known_ftp


def import_archive(
    archive_path: str | Path,
    progress_callback: ProgressCallback | None = None,
    max_timelines: int = 60,
) -> dict[str, Any]:
    """
    Import an unzipped Zwift archive (or Strava bulk export) into ``enriched_activities.csv``
    and ``cycling.db``.

    Args:
        archive_path: Path to the unzipped Zwift export folder, ``Documents\\Zwift\\Activities``,
            a ``.zip`` archive of FIT files, or a Strava bulk export folder.
        progress_callback: Optional ``(current, total, stage, message)`` callback for UI progress.
        max_timelines: Compile rich segment timelines for the N most recent imported rides.
    """
    def _emit(cur: int, tot: int, stage: str, msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(cur, tot, stage, msg)
            except Exception:
                pass

    target = Path(archive_path).expanduser().resolve()
    analyse = desktop_settings.load_analyse_module()
    app_db.init_db()
    csv_path = desktop_settings.get_data_dir() / "enriched_activities.csv"

    _emit(0, 1, "scanning", f"Scanning {target.name} for cycling FIT files...")
    archive_type, sources = _collect_fit_sources(target)

    if archive_type == "strava":
        return _import_strava_folder(target, analyse, csv_path, _emit, max_timelines=max_timelines)

    total_files = len(sources)
    if total_files == 0:
        return {
            "imported": 0,
            "skipped_duplicates": 0,
            "skipped_invalid": 0,
            "total_files": 0,
            "total_activities": app_db.compute_training_load()["total_activities"],
            "archive_type": "zwift_fit",
            "message": (
                "No .fit or .fit.gz activity files were found in that folder. "
                "Make sure you unzipped your Zwift export archive and selected the extracted folder."
            ),
        }

    metadata_lookup = _load_zwift_metadata_lookup(target) if target.is_dir() else {}

    # Phase 1: Parse all FIT files so we can sort them strictly chronologically before rolling eFTP
    parsed_entries: list[dict[str, Any]] = []
    skipped_invalid = 0

    for idx, src in enumerate(sources, start=1):
        if src["kind"] == "file":
            file_path: Path = src["path"]
            source_name = file_path.name
            _emit(idx, total_files, "parsing", f"Reading FIT file {idx}/{total_files}: {source_name}")
            df, lap_count, meta = _parse_fit_path_or_bytes(source_name, file_path=file_path)
        else:
            zip_path: Path = src["zip_path"]
            member: str = src["member"]
            source_name = Path(member).name
            _emit(idx, total_files, "parsing", f"Reading zipped FIT {idx}/{total_files}: {source_name}")
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    raw_bytes = zf.read(member)
                df, lap_count, meta = _parse_fit_path_or_bytes(source_name, raw_bytes=raw_bytes)
            except Exception:
                df, lap_count, meta = pd.DataFrame(), 0, {}

        if df.empty:
            skipped_invalid += 1
            continue

        # Determine start timestamp (prefer session start_time, else first record timestamp)
        start_val = meta.get("start_time")
        if start_val is None and "timestamp" in df.columns:
            ts_series = df["timestamp"].dropna()
            if not ts_series.empty:
                start_val = ts_series.iloc[0]

        start_ts = analyse._to_naive_ts(start_val)
        if start_ts is None:
            m_date = _DATE_IN_NAME_RE.search(source_name)
            if m_date:
                start_ts = pd.Timestamp(f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}")
        if start_ts is None:
            skipped_invalid += 1
            continue

        start_dt = start_ts.to_pydatetime()
        elapsed_sec = _safe_float(meta.get("elapsed_time"))
        moving_sec = _safe_float(meta.get("moving_time"))
        if elapsed_sec is None or elapsed_sec <= 0:
            elapsed_sec = float(len(df))
        if moving_sec is None or moving_sec <= 0:
            moving_sec = elapsed_sec

        # Ignore tiny accidental recordings under 90 seconds
        if elapsed_sec < 90:
            skipped_invalid += 1
            continue

        peaks = analyse.extract_stream_peaks(df)
        if analyse._valid_num(peaks.get("clean_max_hr")) is None:
            peaks["max_hr"] = _safe_float(meta.get("max_hr"))

        parsed_entries.append(
            {
                "source_name": source_name,
                "stem": Path(source_name).stem.replace(".fit", "").lower(),
                "start_ts": start_ts,
                "start_dt": start_dt,
                "elapsed_sec": elapsed_sec,
                "moving_sec": moving_sec,
                "df": df,
                "lap_count": max(1, int(lap_count)),
                "meta": meta,
                "peaks": peaks,
            }
        )

    if not parsed_entries:
        return {
            "imported": 0,
            "skipped_duplicates": 0,
            "skipped_invalid": skipped_invalid,
            "total_files": total_files,
            "total_activities": app_db.compute_training_load()["total_activities"],
            "archive_type": "zwift_fit",
            "message": "Found FIT files, but none contained valid cycling telemetry (>= 90 seconds).",
        }

    # Sort oldest-to-newest for exact rolling 90d eFTP & 365d Max HR progression
    parsed_entries.sort(key=lambda e: e["start_ts"])

    existing_df, existing_ids, existing_timestamps, history_records, last_known_ftp = _load_existing_index(
        csv_path
    )

    new_rows: list[dict[str, Any]] = []
    new_timelines: list[dict[str, Any]] = []
    skipped_duplicates = 0
    total_parsed = len(parsed_entries)
    timeline_start_idx = max(0, total_parsed - max(0, int(max_timelines)))

    for idx, entry in enumerate(parsed_entries):
        _emit(
            idx + 1,
            total_parsed,
            "analyzing",
            f"Computing power & HR metrics ({idx + 1}/{total_parsed}): {entry['start_dt'].strftime('%Y-%m-%d')}",
        )
        start_ts: pd.Timestamp = entry["start_ts"]
        start_dt: datetime = entry["start_dt"]
        source_name: str = entry["source_name"]
        meta: dict[str, Any] = entry["meta"]
        df: pd.DataFrame = entry["df"]
        peaks: dict[str, Any] = entry["peaks"]

        act_id = _derive_activity_id(source_name, start_dt, entry["elapsed_sec"])
        if act_id in existing_ids or analyse._is_duplicate_timestamp(
            start_ts, existing_timestamps, tolerance_sec=90
        ):
            skipped_duplicates += 1
            continue

        eff_ftp, eff_max_hr = analyse.resolve_dynamic_physiology(
            activity_ts=start_ts,
            history_records=history_records,
            current_peaks=peaks,
            last_known_ftp=last_known_ftp,
        )
        metrics = analyse.compute_stream_metrics(
            df,
            lap_count=entry["lap_count"],
            effective_ftp=eff_ftp,
            effective_max_hr=eff_max_hr,
            peaks=peaks,
        )

        if idx >= timeline_start_idx:
            tl = analyse.compile_activity_timeline(
                df,
                effective_ftp=eff_ftp,
                effective_max_hr=eff_max_hr,
            )
            if tl is not None:
                tl["activity_id"] = act_id
                tl["source"] = "zwift_archive"
                new_timelines.append(tl)

        last_known_ftp = eff_ftp
        existing_ids.add(act_id)
        existing_timestamps.append(start_ts)
        history_records.append(
            {
                "ts": start_ts,
                "mmp_curve": peaks.get("mmp_curve"),
                "peak_1m_w": peaks.get("peak_1m_w"),
                "peak_20m_w": peaks.get("peak_20m_w"),
                "peak_5m_w": peaks.get("peak_5m_w"),
                "clean_max_hr": peaks.get("clean_max_hr"),
                "Max Heart Rate": _safe_float(meta.get("max_hr")),
                "effective_ftp": eff_ftp,
            }
        )

        # Resolve human-friendly activity name
        meta_hit = metadata_lookup.get(str(act_id)) or metadata_lookup.get(entry["stem"])
        act_name = (
            (meta_hit["name"] if meta_hit else None)
            or meta.get("workout_name")
            or meta.get("activity_name")
            or f"Zwift Ride ({start_dt.strftime('%b %d, %Y')})"
        )
        act_desc = meta_hit["description"] if meta_hit else ""
        act_type = _normalize_fit_sport(meta.get("sport"), meta.get("sub_sport"))

        dist_m = _safe_float(meta.get("distance_m"))
        if dist_m is None and "distance" in df.columns:
            d_vals = pd.to_numeric(df["distance"], errors="coerce").dropna()
            if not d_vals.empty:
                dist_m = float(d_vals.max() - d_vals.min())
        dist_km = round((dist_m or 0.0) / 1000.0, 2)

        elev = _safe_float(meta.get("elevation_gain"))
        if elev is None and "altitude" in df.columns:
            alt = pd.to_numeric(df["altitude"], errors="coerce").dropna()
            if len(alt) > 10:
                diffs = alt.diff().dropna()
                elev = round(float(diffs[diffs > 0].sum()), 1)

        avg_hr = _safe_float(meta.get("avg_hr"))
        if avg_hr is None and "hr" in df.columns:
            hrs = pd.to_numeric(df["hr"], errors="coerce").dropna()
            avg_hr = round(float(hrs.mean()), 1) if not hrs.empty else np.nan
        max_hr = _safe_float(meta.get("max_hr"))
        if max_hr is None and "hr" in df.columns:
            hrs = pd.to_numeric(df["hr"], errors="coerce").dropna()
            max_hr = round(float(hrs.max()), 1) if not hrs.empty else np.nan

        avg_watts = _safe_float(meta.get("avg_power"))
        if avg_watts is None:
            avg_watts = metrics.get("avg_power_fit", np.nan)
        np_watts = _safe_float(meta.get("normalized_power"))
        if np_watts is None:
            np_watts = metrics.get("normalized_power", np.nan)

        row_data = {
            "Activity ID": act_id,
            "Activity Date": _format_activity_date(start_dt),
            "Activity Name": act_name,
            "Activity Type": act_type,
            "Activity Description": act_desc,
            "Elapsed Time": round(entry["elapsed_sec"], 1),
            "Moving Time": round(entry["moving_sec"], 1),
            "Distance": dist_km,
            "Elevation Gain": elev if elev is not None else np.nan,
            "Average Heart Rate": avg_hr if avg_hr is not None else np.nan,
            "Max Heart Rate": max_hr if max_hr is not None else np.nan,
            "Average Watts": avg_watts,
            "Weighted Average Power": np_watts,
            "Relative Effort": _safe_float(meta.get("tss")) or np.nan,
            **metrics,
        }
        new_rows.append(row_data)

    _emit(total_parsed, total_parsed, "saving", f"Saving {len(new_rows)} activities to local database...")
    db_inserted = 0
    timelines_saved = 0
    if new_rows:
        final_cols = list(analyse.BASE_COLS) + list(analyse.METRIC_COLS)
        new_df = pd.DataFrame(new_rows)
        for col in final_cols:
            if col not in new_df.columns:
                new_df[col] = np.nan

        if not existing_df.empty:
            for col in final_cols:
                if col not in existing_df.columns:
                    existing_df[col] = np.nan
            combined = pd.concat([existing_df[final_cols], new_df[final_cols]], ignore_index=True)
        else:
            combined = new_df[final_cols]

        combined["_sort_ts"] = pd.to_datetime(combined["Activity Date"], format="mixed", errors="coerce")
        combined = combined.sort_values("_sort_ts", kind="mergesort").drop(columns=["_sort_ts"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(csv_path, index=False)

        db_inserted = app_db.insert_activities(new_rows)
        timelines_saved = app_db.upsert_activity_timelines(new_timelines)

    load = app_db.compute_training_load()
    desktop_settings.save_settings({"last_archive_dir": str(target)})

    return {
        "imported": len(new_rows),
        "db_inserted": db_inserted,
        "timelines_saved": timelines_saved,
        "skipped_duplicates": skipped_duplicates,
        "skipped_invalid": skipped_invalid,
        "total_files": total_files,
        "total_activities": load["total_activities"],
        "effective_ftp": load["effective_ftp"],
        "effective_max_hr": load["effective_max_hr"],
        "archive_type": "zwift_fit",
        "message": (
            f"Imported {len(new_rows)} rides from {target.name} "
            f"(skipped {skipped_duplicates} duplicate(s), {skipped_invalid} non-ride/short file(s)). "
            f"Detected rolling eFTP: {load['effective_ftp']} W."
        ),
    }


def _import_strava_folder(
    strava_dir: Path,
    analyse: Any,
    csv_path: Path,
    emit: ProgressCallback,
    max_timelines: int = 60,
) -> dict[str, Any]:
    """Import a Strava bulk export folder (activities.csv + FIT files) with progress updates."""
    activities_csv = strava_dir / "activities.csv"
    base_df = pd.read_csv(activities_csv)
    if "Activity Date" in base_df.columns:
        base_df["_parsed_ts"] = pd.to_datetime(base_df["Activity Date"], format="mixed", errors="coerce")
        base_df = base_df.sort_values("_parsed_ts", kind="mergesort", na_position="last").reset_index(drop=True)
    else:
        base_df["_parsed_ts"] = pd.NaT

    total = len(base_df)
    existing_df, existing_ids, existing_timestamps, history_records, last_known_ftp = _load_existing_index(
        csv_path
    )
    new_rows: list[dict[str, Any]] = []
    new_timelines: list[dict[str, Any]] = []
    skipped_duplicates = 0
    timeline_start_idx = max(0, total - max(0, int(max_timelines)))

    for idx, row in base_df.iterrows():
        emit(idx + 1, total, "analyzing", f"Processing Strava archive {idx + 1}/{total}...")
        act_id_num = _safe_float(row.get("Activity ID"))
        act_id = int(act_id_num) if act_id_num is not None else None
        row_ts = analyse._to_naive_ts(row.get("_parsed_ts"))

        if (act_id is not None and act_id in existing_ids) or analyse._is_duplicate_timestamp(
            row_ts, existing_timestamps, tolerance_sec=90
        ):
            skipped_duplicates += 1
            continue

        rel_filename = str(row.get("Filename", "")).strip()
        stream_df = pd.DataFrame()
        lap_count = 0
        if rel_filename and rel_filename != "nan":
            target_path = strava_dir / rel_filename
            if target_path.name.lower().endswith((".fit", ".fit.gz")) and target_path.is_file():
                stream_df, lap_count = analyse.parse_fit_records(target_path)

        peaks = analyse.extract_stream_peaks(stream_df)
        if analyse._valid_num(peaks.get("clean_max_hr")) is None:
            peaks["max_hr"] = _safe_float(row.get("Max Heart Rate"))

        eff_ftp, eff_max_hr = analyse.resolve_dynamic_physiology(
            activity_ts=row_ts,
            history_records=history_records,
            current_peaks=peaks,
            last_known_ftp=last_known_ftp,
        )

        if stream_df.empty:
            fit_metrics = {col: np.nan for col in analyse.METRIC_COLS}
            fit_metrics["effective_ftp"] = eff_ftp
            fit_metrics["effective_max_hr"] = eff_max_hr
        else:
            fit_metrics = analyse.compute_stream_metrics(
                stream_df,
                lap_count=lap_count,
                effective_ftp=eff_ftp,
                effective_max_hr=eff_max_hr,
                peaks=peaks,
            )
            if idx >= timeline_start_idx and act_id is not None:
                tl = analyse.compile_activity_timeline(
                    stream_df,
                    effective_ftp=eff_ftp,
                    effective_max_hr=eff_max_hr,
                )
                if tl is not None:
                    tl["activity_id"] = act_id
                    tl["source"] = "strava_archive"
                    new_timelines.append(tl)

        last_known_ftp = eff_ftp
        if act_id is not None:
            existing_ids.add(act_id)
        if row_ts is not None:
            existing_timestamps.append(row_ts)
        history_records.append(
            {
                "ts": row_ts,
                "mmp_curve": peaks.get("mmp_curve"),
                "peak_1m_w": peaks.get("peak_1m_w"),
                "peak_20m_w": peaks.get("peak_20m_w"),
                "peak_5m_w": peaks.get("peak_5m_w"),
                "clean_max_hr": peaks.get("clean_max_hr"),
                "Max Heart Rate": row.get("Max Heart Rate"),
                "effective_ftp": eff_ftp,
            }
        )

        base_dict = {col: row.get(col, np.nan) for col in analyse.BASE_COLS if col in base_df.columns}
        new_rows.append({**base_dict, **fit_metrics})

    emit(total, total, "saving", f"Saving {len(new_rows)} Strava archive activities...")
    db_inserted = 0
    timelines_saved = 0
    if new_rows:
        final_cols = list(analyse.BASE_COLS) + list(analyse.METRIC_COLS)
        new_df = pd.DataFrame(new_rows)
        for col in final_cols:
            if col not in new_df.columns:
                new_df[col] = np.nan
        if not existing_df.empty:
            for col in final_cols:
                if col not in existing_df.columns:
                    existing_df[col] = np.nan
            combined = pd.concat([existing_df[final_cols], new_df[final_cols]], ignore_index=True)
        else:
            combined = new_df[final_cols]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(csv_path, index=False)
        db_inserted = app_db.insert_activities(new_rows)
        timelines_saved = app_db.upsert_activity_timelines(new_timelines)

    load = app_db.compute_training_load()
    desktop_settings.save_settings({"last_archive_dir": str(strava_dir)})
    return {
        "imported": len(new_rows),
        "db_inserted": db_inserted,
        "timelines_saved": timelines_saved,
        "skipped_duplicates": skipped_duplicates,
        "skipped_invalid": 0,
        "total_files": total,
        "total_activities": load["total_activities"],
        "effective_ftp": load["effective_ftp"],
        "effective_max_hr": load["effective_max_hr"],
        "archive_type": "strava",
        "message": (
            f"Imported {len(new_rows)} rides from Strava archive "
            f"(skipped {skipped_duplicates} duplicate(s)). Detected rolling eFTP: {load['effective_ftp']} W."
        ),
    }
