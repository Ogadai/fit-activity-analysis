"""SQLite database engine, CSV seeder, and CTL/ATL/TSB training load calculations."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config

# Morton's 3-parameter Critical Power model (Morton, 1996) constants
# (kept aligned with analyse-activities.py for consistent eFTP backfill & readiness)
_MORTON_ALPHA_PRIOR: float = 68.0
_MORTON_TAU_PRIOR: float = 68.0 / 3.0
_MORTON_ALPHAS = np.linspace(35.0, 110.0, 76)
_MORTON_TAUS = np.geomspace(6.0, 55.0, 30)
_MORTON_ALPHA_GRID, _MORTON_TAU_GRID = np.meshgrid(
    _MORTON_ALPHAS, _MORTON_TAUS, indexing="ij"
)
_MORTON_REG_GRID = (
    0.0015 * ((_MORTON_ALPHA_GRID - _MORTON_ALPHA_PRIOR) / 20.0) ** 2
    + 0.0008 * ((_MORTON_TAU_GRID - _MORTON_TAU_PRIOR) / 15.0) ** 2
)


def estimate_eftp_morton3p(
    mmp_watts: dict[int, float],
    min_duration_sec: int | None = None,
) -> dict[str, Any] | None:
    """
    Estimate automated eFTP using Morton's 3-parameter Critical Power model:
        P(t) = CP + W' / (t + tau),  tau = W' / (P_max - CP)
    """
    if not mmp_watts:
        return None

    pts = sorted(
        (int(t), float(p))
        for t, p in mmp_watts.items()
        if t is not None and p is not None and int(t) > 0 and float(p) > 0
    )
    if not pts:
        return None

    ts = np.array([t for t, _ in pts], dtype=float)
    ps = np.array([p for _, p in pts], dtype=float)
    for i in range(len(ps) - 2, -1, -1):
        if ps[i] < ps[i + 1]:
            ps[i] = ps[i + 1]

    min_dur = max(
        60,
        int(config.EFTP_MIN_DURATION_SEC if min_duration_sec is None else min_duration_sec),
    )
    aerobic_mask = ts >= min_dur
    if not np.any(aerobic_mask):
        return None

    ts_a = ts[aerobic_mask]
    ps_a = ps[aerobic_mask]

    scale_a = 1.0 + _MORTON_ALPHA_GRID[:, :, None] / (
        ts_a[None, None, :] + _MORTON_TAU_GRID[:, :, None]
    )
    cp_grid = np.max(ps_a[None, None, :] / scale_a, axis=2)

    scale_all = 1.0 + _MORTON_ALPHA_GRID[:, :, None] / (
        ts[None, None, :] + _MORTON_TAU_GRID[:, :, None]
    )
    pred_all = cp_grid[:, :, None] * scale_all
    rel_err = (pred_all - ps[None, None, :]) / ps[None, None, :]

    delta = 0.08
    weights = np.where(aerobic_mask, 1.0, 0.35)[None, None, :]
    err_sq = np.minimum(rel_err ** 2, delta ** 2)
    loss_grid = np.sum(weights * err_sq, axis=2) + _MORTON_REG_GRID

    best_flat = int(np.argmin(loss_grid))
    ia, it = divmod(best_flat, _MORTON_TAUS.size)
    cp = float(cp_grid[ia, it])
    alpha = float(_MORTON_ALPHAS[ia])
    tau = float(_MORTON_TAUS[it])
    w_prime = cp * alpha
    p_max = cp * (1.0 + alpha / tau)

    implied_a = ps_a / (1.0 + alpha / (ts_a + tau))
    best_a_idx = int(np.argmax(implied_a))

    return {
        "eftp": int(round(cp)),
        "cp": round(cp, 1),
        "w_prime": round(w_prime, 0),
        "p_max": round(p_max, 0),
        "tau": round(tau, 1),
        "source_duration_sec": int(ts_a[best_a_idx]),
        "source_watts": round(float(ps_a[best_a_idx]), 1),
    }

BASE_COLS: list[str] = [
    "Activity ID",
    "Activity Date",
    "Activity Name",
    "Activity Type",
    "Activity Description",
    "Elapsed Time",
    "Moving Time",
    "Distance",
    "Elevation Gain",
    "Average Heart Rate",
    "Max Heart Rate",
    "Average Watts",
    "Weighted Average Power",
    "Relative Effort",
]

METRIC_COLS: list[str] = [
    "fit_lap_count",
    "effective_ftp",
    "effective_max_hr",
    "hr_z1_pct",
    "hr_z2_pct",
    "hr_z3_pct",
    "hr_z4_pct",
    "hr_z5_pct",
    "avg_power_fit",
    "normalized_power",
    "intensity_factor",
    "variability_index",
    "pwr_z1_pct",
    "pwr_z2_pct",
    "pwr_z3_pct",
    "pwr_z4_pct",
    "pwr_z5_plus_pct",
    "peak_1m_w",
    "peak_5m_w",
    "peak_20m_w",
    "hiit_surges_count",
    "aerobic_decoupling_pct",
    "climbing_time_pct",
]

DERIVED_COLS: list[str] = [
    "activity_timestamp",
    "activity_date_iso",
    "tss",
]

ALL_COLS: list[str] = BASE_COLS + METRIC_COLS + DERIVED_COLS

_INT_COLS = {
    "Activity ID",
    "fit_lap_count",
    "effective_ftp",
    "effective_max_hr",
    "hiit_surges_count",
}
_TEXT_COLS = {
    "Activity Date",
    "Activity Name",
    "Activity Type",
    "Activity Description",
    "activity_timestamp",
    "activity_date_iso",
}


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory enabled."""
    target = Path(db_path or config.DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create the activities table and date index if they do not exist."""
    col_defs: list[str] = []
    for col in ALL_COLS:
        if col == "Activity ID":
            col_defs.append(f'"{col}" INTEGER PRIMARY KEY')
        elif col in _INT_COLS:
            col_defs.append(f'"{col}" INTEGER')
        elif col in _TEXT_COLS:
            col_defs.append(f'"{col}" TEXT')
        else:
            col_defs.append(f'"{col}" REAL')

    ddl = f"""
    CREATE TABLE IF NOT EXISTS activities (
        {", ".join(col_defs)}
    );
    CREATE INDEX IF NOT EXISTS idx_activities_date_iso
        ON activities (activity_date_iso);

    CREATE TABLE IF NOT EXISTS training_plans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        goal TEXT,
        start_date TEXT,
        end_date TEXT,
        plan_content TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_training_plans_status
        ON training_plans (status, updated_at);

    CREATE TABLE IF NOT EXISTS athlete_notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        category TEXT NOT NULL DEFAULT 'general',
        content TEXT NOT NULL,
        effective_from TEXT,
        effective_until TEXT,
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_athlete_notes_active
        ON athlete_notes (is_active, effective_until);

    CREATE TABLE IF NOT EXISTS activity_timelines (
        activity_id INTEGER PRIMARY KEY,
        source TEXT,
        duration_sec INTEGER,
        segment_count INTEGER NOT NULL DEFAULT 0,
        summary_text TEXT NOT NULL,
        segments_json TEXT NOT NULL,
        highlights_json TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (activity_id) REFERENCES activities ("Activity ID") ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS workout_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workout_date TEXT NOT NULL,
        workout_type TEXT NOT NULL DEFAULT 'general',
        title TEXT NOT NULL,
        duration_min REAL,
        rpe REAL,
        session_load REAL,
        muscle_groups TEXT,
        details TEXT,
        avg_hr INTEGER,
        max_hr INTEGER,
        soreness TEXT,
        linked_activity_id INTEGER,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (linked_activity_id) REFERENCES activities ("Activity ID") ON DELETE SET NULL
    );
    CREATE INDEX IF NOT EXISTS idx_workout_logs_date
        ON workout_logs (workout_date DESC, id DESC);

    CREATE TABLE IF NOT EXISTS daily_wellness (
        wellness_date TEXT PRIMARY KEY,
        resting_hr REAL,
        hrv_rmssd REAL,
        weight_kg REAL,
        body_fat_pct REAL,
        steps INTEGER,
        active_calories INTEGER,
        sleep_hours REAL,
        sleep_score INTEGER,
        source TEXT,
        notes TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_daily_wellness_date
        ON daily_wellness (wellness_date DESC);
    """
    with contextlib.closing(get_connection(db_path)) as conn:
        conn.executescript(ddl)
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(activities)").fetchall()
        }
        for col_name in ("effective_ftp", "effective_max_hr"):
            if col_name not in existing_cols:
                conn.execute(f'ALTER TABLE activities ADD COLUMN "{col_name}" INTEGER;')
        conn.commit()


def _clean_value(val: Any, col: str) -> Any:
    """Normalize pandas/numpy values to native Python types or None for SQLite."""
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass

    if col in _TEXT_COLS:
        return str(val)

    if isinstance(val, str):
        val = val.strip().replace(",", "")
        if not val or val.lower() == "nan":
            return None

    if col in _INT_COLS:
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        try:
            return int(val)
        except (TypeError, ValueError):
            pass

    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None

    if col in _INT_COLS:
        return int(num)
    return num


def parse_activity_timestamp(raw_date: Any) -> tuple[str | None, str | None]:
    """Parse an activity date string into (ISO-8601 timestamp, YYYY-MM-DD)."""
    if raw_date is None or (isinstance(raw_date, float) and math.isnan(raw_date)):
        return None, None
    text = str(raw_date).strip()
    if not text or text.lower() == "nan":
        return None, None

    dt = pd.to_datetime(text, errors="coerce")
    if pd.isna(dt):
        return None, None

    return dt.isoformat(), dt.strftime("%Y-%m-%d")


def compute_tss(row: dict[str, Any], ftp: int | None = None) -> float | None:
    """Compute Coggan Training Stress Score (TSS) from activity power and duration."""
    row_ftp = _clean_value(row.get("effective_ftp"), "effective_ftp")
    effective_ftp = ftp or row_ftp or config.DEFAULT_FTP
    if effective_ftp <= 0:
        return None

    moving_time = _clean_value(row.get("Moving Time"), "Moving Time")
    elapsed_time = _clean_value(row.get("Elapsed Time"), "Elapsed Time")
    duration_sec = moving_time if (moving_time and moving_time > 0) else elapsed_time
    if not duration_sec or duration_sec <= 0:
        return None

    np_val = (
        _clean_value(row.get("normalized_power"), "normalized_power")
        or _clean_value(row.get("Weighted Average Power"), "Weighted Average Power")
        or _clean_value(row.get("Average Watts"), "Average Watts")
    )
    if not np_val or np_val <= 0:
        return None

    if_val = _clean_value(row.get("intensity_factor"), "intensity_factor")
    if not if_val or if_val <= 0:
        if_val = np_val / float(effective_ftp)

    tss = (duration_sec * np_val * if_val) / (float(effective_ftp) * 3600.0) * 100.0
    return round(tss, 1)


def _prepare_row_tuple(raw_row: dict[str, Any]) -> tuple[Any, ...] | None:
    """Enrich a raw activity dictionary and return an ordered tuple for INSERT."""
    act_id = _clean_value(raw_row.get("Activity ID"), "Activity ID")
    if act_id is None:
        return None

    enriched = dict(raw_row)
    ts_iso, date_iso = parse_activity_timestamp(enriched.get("Activity Date"))
    enriched["activity_timestamp"] = enriched.get("activity_timestamp") or ts_iso
    enriched["activity_date_iso"] = enriched.get("activity_date_iso") or date_iso
    if _clean_value(enriched.get("tss"), "tss") is None:
        enriched["tss"] = compute_tss(enriched)

    return tuple(_clean_value(enriched.get(col), col) for col in ALL_COLS)


def insert_activities(rows: list[dict[str, Any]], db_path: Path | None = None) -> int:
    """Enrich and insert activity rows into SQLite using INSERT OR IGNORE."""
    if not rows:
        return 0

    init_db(db_path)
    quoted_cols = ", ".join(f'"{col}"' for col in ALL_COLS)
    placeholders = ", ".join("?" for _ in ALL_COLS)
    sql = f'INSERT OR IGNORE INTO activities ({quoted_cols}) VALUES ({placeholders})'

    tuples = []
    for row in rows:
        prepared = _prepare_row_tuple(row)
        if prepared is not None:
            tuples.append(prepared)

    if not tuples:
        return 0

    with contextlib.closing(get_connection(db_path)) as conn:
        before = conn.total_changes
        conn.executemany(sql, tuples)
        conn.commit()
        return conn.total_changes - before


def _backfill_dynamic_physiology(df: pd.DataFrame) -> pd.DataFrame:
    """
    Chronologically backfill missing effective_ftp and effective_max_hr using
    Morton's 3-parameter eFTP model over peak_1m_w, peak_5m_w, peak_20m_w,
    and 365-day Max Heart Rate, and recalculate intensity_factor and tss.
    """
    work = df.copy()
    if "Activity Date" in work.columns:
        work["_ts"] = pd.to_datetime(work["Activity Date"], errors="coerce")
        if work["_ts"].dt.tz is not None:
            work["_ts"] = work["_ts"].dt.tz_localize(None)
        work = work.sort_values("_ts", kind="mergesort", na_position="last").reset_index(drop=True)
    else:
        work["_ts"] = pd.NaT

    history: list[dict[str, Any]] = []
    last_known_ftp: int | None = None

    for idx, row in work.iterrows():
        ts = row["_ts"]
        has_ts = pd.notna(ts)

        existing_eff_ftp = _clean_value(row.get("effective_ftp"), "effective_ftp")
        existing_eff_hr = _clean_value(row.get("effective_max_hr"), "effective_max_hr")

        p1_cur = _clean_value(row.get("peak_1m_w"), "peak_1m_w")
        p5_cur = _clean_value(row.get("peak_5m_w"), "peak_5m_w")
        p20_cur = _clean_value(row.get("peak_20m_w"), "peak_20m_w")
        hr_cur = _clean_value(row.get("Max Heart Rate"), "Max Heart Rate")

        if existing_eff_ftp is None:
            mmp_envelope: dict[int, float] = {}
            if has_ts:
                ftp_cutoff = ts - timedelta(days=config.EFTP_WINDOW_DAYS)
                for h in history:
                    hts = h["ts"]
                    if hts is not None and ftp_cutoff <= hts <= ts:
                        for secs, key in ((60, "p1"), (300, "p5"), (1200, "p20")):
                            val = h[key]
                            if val and val > mmp_envelope.get(secs, 0.0):
                                mmp_envelope[secs] = val
            for secs, val in ((60, p1_cur), (300, p5_cur), (1200, p20_cur)):
                if val and val > mmp_envelope.get(secs, 0.0):
                    mmp_envelope[secs] = val

            eftp_res = estimate_eftp_morton3p(mmp_envelope)
            if eftp_res is not None and eftp_res["eftp"] > 0:
                eff_ftp = eftp_res["eftp"]
            elif last_known_ftp and last_known_ftp > 0:
                eff_ftp = int(last_known_ftp)
            else:
                eff_ftp = config.DEFAULT_FTP

            work.at[idx, "effective_ftp"] = eff_ftp

            np_val = _clean_value(row.get("normalized_power"), "normalized_power")
            if np_val and np_val > 0 and eff_ftp > 0:
                work.at[idx, "intensity_factor"] = round(np_val / float(eff_ftp), 2)

            row_dict = work.loc[idx].to_dict()
            work.at[idx, "tss"] = compute_tss(row_dict, ftp=eff_ftp)
        else:
            eff_ftp = int(existing_eff_ftp)

        if existing_eff_hr is None:
            hr_candidates: list[float] = []
            if has_ts:
                hr_cutoff = ts - timedelta(days=365)
                for h in history:
                    hts = h["ts"]
                    if hts is not None and hr_cutoff <= hts <= ts:
                        if h["hr"] is not None and 135 <= h["hr"] <= 208:
                            hr_candidates.append(h["hr"])
            if hr_cur is not None and 135 <= hr_cur <= 208:
                hr_candidates.append(hr_cur)

            eff_hr = int(round(max(hr_candidates))) if hr_candidates else config.DEFAULT_MAX_HR
            work.at[idx, "effective_max_hr"] = eff_hr

        last_known_ftp = eff_ftp
        history.append({
            "ts": ts if has_ts else None,
            "p1": p1_cur,
            "p20": p20_cur,
            "p5": p5_cur,
            "hr": hr_cur,
        })

    return work.drop(columns=["_ts"], errors="ignore")


def seed_from_csv(
    csv_path: Path | None = None,
    db_path: Path | None = None,
) -> int:
    """Seed cycling.db with any activities from enriched_activities.csv not yet in DB."""
    init_db(db_path)
    target_csv = Path(csv_path or config.CSV_PATH)
    if not target_csv.exists():
        return 0

    df = pd.read_csv(target_csv)
    if df.empty or "Activity ID" not in df.columns:
        return 0

    needs_backfill = (
        "effective_ftp" not in df.columns
        or "effective_max_hr" not in df.columns
        or df["effective_ftp"].isna().any()
        or df["effective_max_hr"].isna().any()
    )
    if needs_backfill:
        df = _backfill_dynamic_physiology(df)

    with contextlib.closing(get_connection(db_path)) as conn:
        existing_ids = {
            row[0]
            for row in conn.execute('SELECT "Activity ID" FROM activities').fetchall()
        }

    df["_act_id_num"] = pd.to_numeric(df["Activity ID"], errors="coerce")
    df = df.dropna(subset=["_act_id_num"])
    new_df = df[~df["_act_id_num"].astype(int).isin(existing_ids)].drop(columns=["_act_id_num"])

    if new_df.empty:
        return 0

    return insert_activities(new_df.to_dict(orient="records"), db_path=db_path)


def compute_training_load(
    db_path: Path | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """
    Build a continuous daily date series from the first recorded activity up to today,
    aggregate daily TSS, and calculate CTL (42d), ATL (7d), TSB (CTL - ATL),
    and 90-day rolling FTP (0.95 * max(peak_20m_w)).
    """
    init_db(db_path)
    end_dt = date.fromisoformat(as_of_date) if as_of_date else date.today()

    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT
                "Activity ID",
                "Activity Name",
                activity_date_iso,
                tss,
                peak_1m_w,
                peak_20m_w,
                peak_5m_w,
                "Max Heart Rate",
                effective_ftp,
                effective_max_hr
            FROM activities
            WHERE activity_date_iso IS NOT NULL
            ORDER BY activity_date_iso ASC, "Activity ID" ASC
            """
        ).fetchall()
        total_activities = conn.execute("SELECT COUNT(*) FROM activities").fetchone()[0]

    if not rows:
        return {
            "as_of_date": end_dt.isoformat(),
            "ctl": 0.0,
            "atl": 0.0,
            "tsb": 0.0,
            "effective_ftp": config.DEFAULT_FTP,
            "effective_max_hr": config.DEFAULT_MAX_HR,
            "peak_power_90d_source": None,
            "rolling_90d_ftp": None,
            "rolling_90d_peak_20m_w": None,
            "configured_ftp": config.DEFAULT_FTP,
            "total_activities": total_activities,
            "history": [],
        }

    df = pd.DataFrame([dict(r) for r in rows])
    df["date"] = pd.to_datetime(df["activity_date_iso"]).dt.date
    df["tss"] = pd.to_numeric(df["tss"], errors="coerce").fillna(0.0)
    df["peak_1m_w"] = pd.to_numeric(df["peak_1m_w"], errors="coerce")
    df["peak_20m_w"] = pd.to_numeric(df["peak_20m_w"], errors="coerce")
    df["peak_5m_w"] = pd.to_numeric(df["peak_5m_w"], errors="coerce")
    df["Max Heart Rate"] = pd.to_numeric(df["Max Heart Rate"], errors="coerce")
    df["effective_ftp"] = pd.to_numeric(df["effective_ftp"], errors="coerce")
    df["effective_max_hr"] = pd.to_numeric(df["effective_max_hr"], errors="coerce")

    start_dt = df["date"].min()
    if end_dt < start_dt:
        end_dt = start_dt

    daily_tss_series = df.groupby("date")["tss"].sum()

    ctl = 0.0
    atl = 0.0
    history: list[dict[str, Any]] = []
    current_dt = start_dt
    while current_dt <= end_dt:
        day_tss = float(daily_tss_series.get(current_dt, 0.0))
        ctl = ctl + (day_tss - ctl) / 42.0
        atl = atl + (day_tss - atl) / 7.0
        tsb = ctl - atl
        history.append(
            {
                "date": current_dt.isoformat(),
                "tss": round(day_tss, 1),
                "ctl": round(ctl, 1),
                "atl": round(atl, 1),
                "tsb": round(tsb, 1),
            }
        )
        current_dt += timedelta(days=1)

    window_90_start = end_dt - timedelta(days=max(1, config.EFTP_WINDOW_DAYS) - 1)
    recent_90_df = df[(df["date"] >= window_90_start) & (df["date"] <= end_dt)]

    mmp_90d: dict[int, float] = {}
    peak_source_by_sec: dict[int, dict[str, Any]] = {}
    for _, r in recent_90_df.iterrows():
        for secs, col_name in ((60, "peak_1m_w"), (300, "peak_5m_w"), (1200, "peak_20m_w")):
            val = r[col_name]
            if pd.notna(val) and float(val) > mmp_90d.get(secs, 0.0):
                w = float(val)
                mmp_90d[secs] = w
                peak_source_by_sec[secs] = {
                    "date": r["activity_date_iso"],
                    "activity_id": int(r["Activity ID"]),
                    "activity_name": r["Activity Name"],
                    "metric": col_name,
                    "watts": round(w, 1),
                }

    eftp_res = estimate_eftp_morton3p(mmp_90d)
    peak_power_source: dict[str, Any] | None = None
    if eftp_res is not None and eftp_res["eftp"] > 0:
        effective_ftp = eftp_res["eftp"]
        src_sec = eftp_res["source_duration_sec"]
        if src_sec in peak_source_by_sec:
            peak_power_source = {
                **peak_source_by_sec[src_sec],
                "estimated_ftp": effective_ftp,
                "model": "morton_3p_eftp",
                "w_prime_j": eftp_res["w_prime"],
                "p_max_w": eftp_res["p_max"],
            }
    else:
        prior_ftps = df[df["date"] <= end_dt]["effective_ftp"].dropna()
        effective_ftp = int(round(float(prior_ftps.iloc[-1]))) if not prior_ftps.empty else config.DEFAULT_FTP

    recent_peaks = recent_90_df["peak_20m_w"].dropna()
    if not recent_peaks.empty:
        peak_20m = round(float(recent_peaks.max()), 1)
        rolling_90d_ftp = round(0.95 * peak_20m, 1)
    else:
        peak_20m = None
        rolling_90d_ftp = None

    window_365_start = end_dt - timedelta(days=364)
    recent_365_df = df[(df["date"] >= window_365_start) & (df["date"] <= end_dt)]
    valid_hr_series = recent_365_df["Max Heart Rate"].dropna()
    valid_hr_series = valid_hr_series[(valid_hr_series >= 135) & (valid_hr_series <= 208)]
    if not valid_hr_series.empty:
        effective_max_hr = int(round(float(valid_hr_series.max())))
    else:
        eff_hr_series = recent_365_df["effective_max_hr"].dropna()
        eff_hr_series = eff_hr_series[(eff_hr_series >= 135) & (eff_hr_series <= 208)]
        effective_max_hr = (
            int(round(float(eff_hr_series.max())))
            if not eff_hr_series.empty
            else config.DEFAULT_MAX_HR
        )

    latest = history[-1]
    return {
        "as_of_date": end_dt.isoformat(),
        "ctl": latest["ctl"],
        "atl": latest["atl"],
        "tsb": latest["tsb"],
        "effective_ftp": effective_ftp,
        "effective_max_hr": effective_max_hr,
        "peak_power_90d_source": peak_power_source,
        "rolling_90d_ftp": rolling_90d_ftp,
        "rolling_90d_peak_20m_w": peak_20m,
        "configured_ftp": config.DEFAULT_FTP,
        "total_activities": total_activities,
        "history": history,
    }


_VALID_PLAN_STATUSES = {"active", "completed", "archived"}


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _validate_iso_date(value: str | None, field_name: str) -> str | None:
    """Validate and normalize an optional YYYY-MM-DD date string."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned).isoformat()
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid YYYY-MM-DD date, got {value!r}") from exc


def _row_to_note_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert an athlete_notes SQLite row into a JSON-serializable dict."""
    data = dict(row)
    data["is_active"] = bool(data["is_active"])
    return data


def save_training_plan(
    title: str,
    plan_content: str,
    goal: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    replace_active: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Store a new training plan in SQLite, optionally archiving prior active plans."""
    clean_title = title.strip()
    clean_content = plan_content.strip()
    if not clean_title:
        raise ValueError("title cannot be empty.")
    if not clean_content:
        raise ValueError("plan_content cannot be empty.")

    clean_goal = goal.strip() if goal and goal.strip() else None
    clean_start = _validate_iso_date(start_date, "start_date")
    clean_end = _validate_iso_date(end_date, "end_date")
    now = _utc_now_iso()

    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        if replace_active:
            conn.execute(
                "UPDATE training_plans SET status = 'archived', updated_at = ? WHERE status = 'active'",
                (now,),
            )
        cursor = conn.execute(
            """
            INSERT INTO training_plans (
                title, goal, start_date, end_date, plan_content, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (clean_title, clean_goal, clean_start, clean_end, clean_content, now, now),
        )
        plan_id = cursor.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM training_plans WHERE id = ?", (plan_id,)).fetchone()
    return dict(row)


def get_active_training_plan(db_path: Path | None = None) -> dict[str, Any] | None:
    """Return the most recently updated active training plan, if one exists."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM training_plans
            WHERE status = 'active'
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
    return dict(row) if row is not None else None


def get_training_plan_by_id(plan_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return a single training plan by ID, or None if not found."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute("SELECT * FROM training_plans WHERE id = ?", (int(plan_id),)).fetchone()
    return dict(row) if row is not None else None


def list_training_plans(
    include_archived: bool = False,
    limit: int = 10,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List stored training plans ordered by most recently updated."""
    init_db(db_path)
    clamped_limit = max(1, min(int(limit), 100))
    with contextlib.closing(get_connection(db_path)) as conn:
        if include_archived:
            rows = conn.execute(
                "SELECT * FROM training_plans ORDER BY updated_at DESC, id DESC LIMIT ?",
                (clamped_limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT *
                FROM training_plans
                WHERE status = 'active'
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (clamped_limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def update_training_plan(
    plan_id: int,
    title: str | None = None,
    plan_content: str | None = None,
    goal: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    status: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Update an existing training plan's fields or status."""
    init_db(db_path)
    updates: list[str] = []
    params: list[Any] = []

    if title is not None:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("title cannot be empty.")
        updates.append("title = ?")
        params.append(clean_title)

    if plan_content is not None:
        clean_content = plan_content.strip()
        if not clean_content:
            raise ValueError("plan_content cannot be empty.")
        updates.append("plan_content = ?")
        params.append(clean_content)

    if goal is not None:
        updates.append("goal = ?")
        params.append(goal.strip() or None)

    if start_date is not None:
        updates.append("start_date = ?")
        params.append(_validate_iso_date(start_date, "start_date"))

    if end_date is not None:
        updates.append("end_date = ?")
        params.append(_validate_iso_date(end_date, "end_date"))

    clean_status: str | None = None
    if status is not None:
        clean_status = status.strip().lower()
        if clean_status not in _VALID_PLAN_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_VALID_PLAN_STATUSES)}, got {status!r}"
            )
        updates.append("status = ?")
        params.append(clean_status)

    now = _utc_now_iso()
    with contextlib.closing(get_connection(db_path)) as conn:
        existing = conn.execute(
            "SELECT id FROM training_plans WHERE id = ?", (int(plan_id),)
        ).fetchone()
        if existing is None:
            return None

        if clean_status == "active":
            conn.execute(
                """
                UPDATE training_plans
                SET status = 'archived', updated_at = ?
                WHERE status = 'active' AND id != ?
                """,
                (now, int(plan_id)),
            )

        if updates:
            updates.append("updated_at = ?")
            params.append(now)
            params.append(int(plan_id))
            conn.execute(
                f"UPDATE training_plans SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            conn.commit()

        row = conn.execute("SELECT * FROM training_plans WHERE id = ?", (int(plan_id),)).fetchone()
    return dict(row) if row is not None else None


def save_athlete_note(
    content: str,
    category: str = "general",
    effective_from: str | None = None,
    effective_until: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Save a persistent athlete constraint, schedule rule, preference, or goal."""
    clean_content = content.strip()
    if not clean_content:
        raise ValueError("content cannot be empty.")

    clean_category = (category or "general").strip().lower() or "general"
    clean_from = _validate_iso_date(effective_from, "effective_from")
    clean_until = _validate_iso_date(effective_until, "effective_until")
    now = _utc_now_iso()

    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO athlete_notes (
                category, content, effective_from, effective_until, is_active, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, 1, ?, ?)
            """,
            (clean_category, clean_content, clean_from, clean_until, now, now),
        )
        note_id = cursor.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM athlete_notes WHERE id = ?", (note_id,)).fetchone()
    return _row_to_note_dict(row)


def get_athlete_notes(
    active_only: bool = True,
    include_expired: bool = False,
    category: str | None = None,
    as_of_date: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored athlete notes, defaulting to active and non-expired entries."""
    init_db(db_path)
    today_iso = _validate_iso_date(as_of_date, "as_of_date") or date.today().isoformat()

    clauses: list[str] = []
    params: list[Any] = []

    if active_only:
        clauses.append("is_active = 1")
    if not include_expired:
        clauses.append("(effective_until IS NULL OR effective_until >= ?)")
        params.append(today_iso)
    if category is not None and category.strip():
        clauses.append("category = ?")
        params.append(category.strip().lower())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT *
        FROM athlete_notes
        {where_sql}
        ORDER BY category ASC, updated_at DESC, id DESC
    """
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_note_dict(r) for r in rows]


def update_athlete_note(
    note_id: int,
    content: str | None = None,
    category: str | None = None,
    effective_from: str | None = None,
    effective_until: str | None = None,
    is_active: bool | None = None,
    clear_effective_until: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Update or deactivate an existing athlete note by ID."""
    init_db(db_path)
    updates: list[str] = []
    params: list[Any] = []

    if content is not None:
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("content cannot be empty.")
        updates.append("content = ?")
        params.append(clean_content)

    if category is not None:
        clean_category = category.strip().lower()
        if not clean_category:
            raise ValueError("category cannot be empty.")
        updates.append("category = ?")
        params.append(clean_category)

    if effective_from is not None:
        updates.append("effective_from = ?")
        params.append(_validate_iso_date(effective_from, "effective_from"))

    if clear_effective_until:
        updates.append("effective_until = NULL")
    elif effective_until is not None:
        updates.append("effective_until = ?")
        params.append(_validate_iso_date(effective_until, "effective_until"))

    if is_active is not None:
        updates.append("is_active = ?")
        params.append(1 if is_active else 0)

    now = _utc_now_iso()
    with contextlib.closing(get_connection(db_path)) as conn:
        existing = conn.execute(
            "SELECT id FROM athlete_notes WHERE id = ?", (int(note_id),)
        ).fetchone()
        if existing is None:
            return None

        if updates:
            updates.append("updated_at = ?")
            params.append(now)
            params.append(int(note_id))
            conn.execute(
                f"UPDATE athlete_notes SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            conn.commit()

        row = conn.execute("SELECT * FROM athlete_notes WHERE id = ?", (int(note_id),)).fetchone()
    return _row_to_note_dict(row) if row is not None else None


def _row_to_timeline_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert an activity_timelines SQLite row into a JSON-serializable dict."""
    data = dict(row)
    raw_segments = data.pop("segments_json", "[]")
    raw_highlights = data.pop("highlights_json", None)
    try:
        data["segments"] = json.loads(raw_segments) if raw_segments else []
    except (TypeError, ValueError):
        data["segments"] = []
    try:
        data["highlights"] = json.loads(raw_highlights) if raw_highlights else {}
    except (TypeError, ValueError):
        data["highlights"] = {}
    return data


def upsert_activity_timelines(
    timelines: list[dict[str, Any]],
    db_path: Path | None = None,
) -> int:
    """
    Insert or update compiled activity timeline summaries in activity_timelines.
    Each item should contain: activity_id, summary_text, segments (list),
    and optional source, duration_sec, highlights (dict).
    """
    if not timelines:
        return 0

    init_db(db_path)
    now = _utc_now_iso()
    sql = """
        INSERT INTO activity_timelines (
            activity_id, source, duration_sec, segment_count,
            summary_text, segments_json, highlights_json, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(activity_id) DO UPDATE SET
            source = excluded.source,
            duration_sec = excluded.duration_sec,
            segment_count = excluded.segment_count,
            summary_text = excluded.summary_text,
            segments_json = excluded.segments_json,
            highlights_json = excluded.highlights_json,
            updated_at = excluded.updated_at
    """

    rows_to_write: list[tuple[Any, ...]] = []
    for item in timelines:
        act_id = _clean_value(item.get("activity_id"), "Activity ID")
        summary_text = (item.get("summary_text") or "").strip()
        if act_id is None or not summary_text:
            continue
        segments = item.get("segments") or []
        highlights = item.get("highlights") or {}
        duration_sec = item.get("duration_sec")
        if duration_sec is not None:
            try:
                duration_sec = int(round(float(duration_sec)))
            except (TypeError, ValueError):
                duration_sec = None
        rows_to_write.append(
            (
                int(act_id),
                (item.get("source") or "intervals").strip() or "intervals",
                duration_sec,
                len(segments),
                summary_text,
                json.dumps(segments, ensure_ascii=False),
                json.dumps(highlights, ensure_ascii=False),
                now,
                now,
            )
        )

    if not rows_to_write:
        return 0

    with contextlib.closing(get_connection(db_path)) as conn:
        conn.executemany(sql, rows_to_write)
        conn.commit()
    return len(rows_to_write)


def upsert_activity_timeline(
    activity_id: int,
    timeline: dict[str, Any],
    source: str = "intervals",
    db_path: Path | None = None,
) -> bool:
    """Insert or update a single compiled activity timeline."""
    payload = dict(timeline)
    payload["activity_id"] = activity_id
    payload.setdefault("source", source)
    return upsert_activity_timelines([payload], db_path=db_path) > 0


def get_activity_timeline(
    activity_id: int,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve the compiled timeline (summary, segments, highlights) for an activity."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM activity_timelines WHERE activity_id = ?",
            (int(activity_id),),
        ).fetchone()
    return _row_to_timeline_dict(row) if row is not None else None


def get_activity_timelines_map(
    activity_ids: list[int],
    db_path: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Retrieve a mapping of activity_id -> parsed timeline dict for the given IDs."""
    if not activity_ids:
        return {}
    init_db(db_path)
    clean_ids = [int(aid) for aid in activity_ids]
    placeholders = ", ".join("?" for _ in clean_ids)
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            f"SELECT * FROM activity_timelines WHERE activity_id IN ({placeholders})",
            clean_ids,
        ).fetchall()
    return {int(row["activity_id"]): _row_to_timeline_dict(row) for row in rows}


def get_existing_timeline_ids(db_path: Path | None = None) -> set[int]:
    """Return the set of activity_ids that already have a compiled timeline stored."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT activity_id FROM activity_timelines").fetchall()
    return {int(row[0]) for row in rows}


# =====================================================================
# FITNESS / NON-CYCLING WORKOUT LOGS & MULTI-SPORT READINESS
# =====================================================================

_HR_ZONE_LOAD_RATES: tuple[tuple[str, float], ...] = (
    ("hr_z1_pct", 30.0),
    ("hr_z2_pct", 50.0),
    ("hr_z3_pct", 70.0),
    ("hr_z4_pct", 90.0),
    ("hr_z5_pct", 115.0),
)


def estimate_rpe_session_load(
    duration_min: float | None,
    rpe: float | None = None,
    avg_hr: int | None = None,
    max_hr: int | None = None,
) -> float | None:
    """
    Estimate a TSS-equivalent training load for a manually logged workout so manual
    sessions sit on the same ~0-120/hr scale as Intervals.icu HR/power training load.

    Priority:
      1. Session RPE + duration: (duration_min / 60) * ((rpe / 10) ** 1.5) * 120
         (60 min @ RPE 5 -> ~42, RPE 7 -> ~70, RPE 8 -> ~86, RPE 9 -> ~102)
      2. Average HR + duration (when avg_hr is known and rpe is omitted)
      3. Moderate default (RPE 5.0) when only duration is provided
    """
    if duration_min is None or duration_min <= 0:
        return None
    hours = float(duration_min) / 60.0

    if rpe is not None and rpe > 0:
        clamped_rpe = max(1.0, min(float(rpe), 10.0))
        return round(hours * ((clamped_rpe / 10.0) ** 1.5) * 120.0, 1)

    if avg_hr is not None and avg_hr > 0:
        ref_max_hr = float(max_hr if (max_hr and max_hr > 0) else config.DEFAULT_MAX_HR)
        hr_ratio = float(avg_hr) / ref_max_hr
        if_hr = max(0.30, min((hr_ratio - 0.45) / 0.45, 1.10))
        return round(hours * (if_hr ** 2) * 100.0, 1)

    # Default moderate intensity (~RPE 5 -> ~42 load/hr)
    return round(hours * ((5.0 / 10.0) ** 1.5) * 120.0, 1)


def estimate_activity_fitness_load(
    row: dict[str, Any],
    effective_max_hr: int | None = None,
) -> float:
    """
    Compute a TSS-equivalent training load for any synced activity (cycling or
    non-cycling) without altering the cycling-specific `compute_tss()` behavior.

    Priority:
      1. Existing power `tss`
      2. Provider load in `Relative Effort` (Intervals.icu `icu_training_load` / Strava suffer score)
      3. HR-zone weighted load (`hr_z1_pct`..`hr_z5_pct` * duration)
      4. Average Heart Rate + duration estimate
      5. Duration-only moderate fallback (~45 load/hr)
    """
    tss_val = _clean_value(row.get("tss"), "tss")
    if tss_val is not None and float(tss_val) > 0:
        return round(float(tss_val), 1)

    rel_effort = _clean_value(row.get("Relative Effort"), "Relative Effort")
    if rel_effort is not None and float(rel_effort) > 0:
        return round(float(rel_effort), 1)

    moving_time = _clean_value(row.get("Moving Time"), "Moving Time")
    elapsed_time = _clean_value(row.get("Elapsed Time"), "Elapsed Time")
    duration_sec = moving_time if (moving_time and moving_time > 0) else elapsed_time
    if not duration_sec or float(duration_sec) <= 0:
        return 0.0
    hours = float(duration_sec) / 3600.0

    zone_pct_sum = 0.0
    weighted_rate = 0.0
    for col, rate in _HR_ZONE_LOAD_RATES:
        val = _clean_value(row.get(col), col)
        if val is not None and float(val) > 0:
            pct = float(val)
            zone_pct_sum += pct
            weighted_rate += (pct / 100.0) * rate
    if zone_pct_sum >= 20.0:
        return round(hours * weighted_rate, 1)

    avg_hr = _clean_value(row.get("Average Heart Rate"), "Average Heart Rate")
    if avg_hr is not None and float(avg_hr) > 0:
        ref_max_hr = float(
            effective_max_hr
            or _clean_value(row.get("effective_max_hr"), "effective_max_hr")
            or config.DEFAULT_MAX_HR
        )
        hr_ratio = float(avg_hr) / ref_max_hr
        if_hr = max(0.30, min((hr_ratio - 0.45) / 0.45, 1.10))
        return round(hours * (if_hr ** 2) * 100.0, 1)

    return round(hours * 45.0, 1)


def _validate_rpe(value: float | None) -> float | None:
    if value is None:
        return None
    rpe = float(value)
    if rpe < 1.0 or rpe > 10.0:
        raise ValueError(f"rpe must be between 1 and 10, got {value!r}")
    return round(rpe, 1)


def _validate_positive_float(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None
    num = float(value)
    if num <= 0:
        raise ValueError(f"{field_name} must be positive, got {value!r}")
    return round(num, 1)


def _validate_optional_hr(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    hr = int(round(float(value)))
    if hr < 30 or hr > 240:
        raise ValueError(f"{field_name} must be between 30 and 240 bpm, got {value!r}")
    return hr


def save_workout_log(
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
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Store a manually logged fitness workout (gym, kickboxing, cardio, mobility, etc.)."""
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("title cannot be empty.")

    clean_type = (workout_type or "general").strip().lower() or "general"
    clean_date = _validate_iso_date(workout_date, "workout_date") or date.today().isoformat()
    clean_duration = _validate_positive_float(duration_min, "duration_min")
    clean_rpe = _validate_rpe(rpe)
    clean_avg_hr = _validate_optional_hr(avg_hr, "avg_hr")
    clean_max_hr = _validate_optional_hr(max_hr, "max_hr")
    clean_muscles = muscle_groups.strip() if muscle_groups and muscle_groups.strip() else None
    clean_details = details.strip() if details and details.strip() else None
    clean_soreness = soreness.strip() if soreness and soreness.strip() else None
    clean_linked_id = int(linked_activity_id) if linked_activity_id is not None else None

    if session_load is not None:
        clean_load = _validate_positive_float(session_load, "session_load")
    else:
        clean_load = estimate_rpe_session_load(
            duration_min=clean_duration,
            rpe=clean_rpe,
            avg_hr=clean_avg_hr,
            max_hr=clean_max_hr,
        )

    now = _utc_now_iso()
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO workout_logs (
                workout_date, workout_type, title, duration_min, rpe, session_load,
                muscle_groups, details, avg_hr, max_hr, soreness, linked_activity_id,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_date,
                clean_type,
                clean_title,
                clean_duration,
                clean_rpe,
                clean_load,
                clean_muscles,
                clean_details,
                clean_avg_hr,
                clean_max_hr,
                clean_soreness,
                clean_linked_id,
                now,
                now,
            ),
        )
        log_id = cursor.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM workout_logs WHERE id = ?", (log_id,)).fetchone()
    return dict(row)


def get_workout_log_by_id(log_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return a single manual workout log by ID, or None if not found."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute("SELECT * FROM workout_logs WHERE id = ?", (int(log_id),)).fetchone()
    return dict(row) if row is not None else None


def get_workout_logs(
    days: int | None = None,
    start_date: str | None = None,
    workout_type: str | None = None,
    limit: int = 50,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List manually logged workouts ordered newest-first."""
    init_db(db_path)
    clamped_limit = max(1, min(int(limit), 200))
    clauses: list[str] = []
    params: list[Any] = []

    if start_date is not None:
        clean_start = _validate_iso_date(start_date, "start_date")
        if clean_start:
            clauses.append("workout_date >= ?")
            params.append(clean_start)
    elif days is not None:
        clamped_days = max(1, min(int(days), 365))
        cutoff = (date.today() - timedelta(days=clamped_days)).isoformat()
        clauses.append("workout_date >= ?")
        params.append(cutoff)

    if workout_type is not None and workout_type.strip():
        clauses.append("workout_type = ?")
        params.append(workout_type.strip().lower())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(clamped_limit)

    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            f"""
            SELECT *
            FROM workout_logs
            {where_sql}
            ORDER BY workout_date DESC, id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [dict(r) for r in rows]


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
    recalculate_load: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Update an existing manual workout log by ID."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        existing_row = conn.execute(
            "SELECT * FROM workout_logs WHERE id = ?", (int(log_id),)
        ).fetchone()
        if existing_row is None:
            return None
        existing = dict(existing_row)

        updates: list[str] = []
        params: list[Any] = []
        load_inputs_changed = False

        if title is not None:
            clean_title = title.strip()
            if not clean_title:
                raise ValueError("title cannot be empty.")
            updates.append("title = ?")
            params.append(clean_title)

        if workout_type is not None:
            clean_type = workout_type.strip().lower()
            if not clean_type:
                raise ValueError("workout_type cannot be empty.")
            updates.append("workout_type = ?")
            params.append(clean_type)

        new_duration = existing["duration_min"]
        if duration_min is not None:
            new_duration = _validate_positive_float(duration_min, "duration_min")
            updates.append("duration_min = ?")
            params.append(new_duration)
            load_inputs_changed = True

        new_rpe = existing["rpe"]
        if rpe is not None:
            new_rpe = _validate_rpe(rpe)
            updates.append("rpe = ?")
            params.append(new_rpe)
            load_inputs_changed = True

        if workout_date is not None:
            clean_date = _validate_iso_date(workout_date, "workout_date")
            if clean_date is None:
                raise ValueError("workout_date cannot be empty.")
            updates.append("workout_date = ?")
            params.append(clean_date)

        if muscle_groups is not None:
            updates.append("muscle_groups = ?")
            params.append(muscle_groups.strip() or None)

        if details is not None:
            updates.append("details = ?")
            params.append(details.strip() or None)

        new_avg_hr = existing["avg_hr"]
        if avg_hr is not None:
            new_avg_hr = _validate_optional_hr(avg_hr, "avg_hr")
            updates.append("avg_hr = ?")
            params.append(new_avg_hr)
            load_inputs_changed = True

        new_max_hr = existing["max_hr"]
        if max_hr is not None:
            new_max_hr = _validate_optional_hr(max_hr, "max_hr")
            updates.append("max_hr = ?")
            params.append(new_max_hr)

        if soreness is not None:
            updates.append("soreness = ?")
            params.append(soreness.strip() or None)

        if linked_activity_id is not None:
            updates.append("linked_activity_id = ?")
            params.append(int(linked_activity_id))

        if session_load is not None:
            updates.append("session_load = ?")
            params.append(_validate_positive_float(session_load, "session_load"))
        elif recalculate_load and load_inputs_changed:
            recomputed = estimate_rpe_session_load(
                duration_min=new_duration,
                rpe=new_rpe,
                avg_hr=new_avg_hr,
                max_hr=new_max_hr,
            )
            updates.append("session_load = ?")
            params.append(recomputed)

        if updates:
            updates.append("updated_at = ?")
            params.append(_utc_now_iso())
            params.append(int(log_id))
            conn.execute(
                f"UPDATE workout_logs SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            conn.commit()

        row = conn.execute("SELECT * FROM workout_logs WHERE id = ?", (int(log_id),)).fetchone()
    return dict(row) if row is not None else None


def delete_workout_log(log_id: int, db_path: Path | None = None) -> bool:
    """Delete a manual workout log by ID. Returns True if a row was removed."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        before = conn.total_changes
        conn.execute("DELETE FROM workout_logs WHERE id = ?", (int(log_id),))
        conn.commit()
        return (conn.total_changes - before) > 0


def compute_fitness_readiness(
    db_path: Path | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """
    Compute general-fitness training load (CTL/ATL/TSB), rolling 365-day effective
    Max HR, and 7d/28d session mix across BOTH synced device activities (using
    power/HR/Relative Effort load fallbacks) and manually logged workouts.

    Manual workout logs that set `linked_activity_id` matching a synced activity
    are not double-counted in daily training load or session totals.
    """
    init_db(db_path)
    end_dt = date.fromisoformat(as_of_date) if as_of_date else date.today()

    with contextlib.closing(get_connection(db_path)) as conn:
        activity_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    "Activity ID",
                    "Activity Name",
                    "Activity Type",
                    activity_date_iso,
                    "Moving Time",
                    "Elapsed Time",
                    "Average Heart Rate",
                    "Max Heart Rate",
                    "Relative Effort",
                    tss,
                    effective_max_hr,
                    hr_z1_pct,
                    hr_z2_pct,
                    hr_z3_pct,
                    hr_z4_pct,
                    hr_z5_pct
                FROM activities
                WHERE activity_date_iso IS NOT NULL
                ORDER BY activity_date_iso ASC, "Activity ID" ASC
                """
            ).fetchall()
        ]
        log_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT *
                FROM workout_logs
                WHERE workout_date IS NOT NULL
                ORDER BY workout_date ASC, id ASC
                """
            ).fetchall()
        ]

    synced_ids = {int(r["Activity ID"]) for r in activity_rows if r.get("Activity ID") is not None}

    # Resolve 365-day rolling effective_max_hr from synced activities and manual logs
    window_365_start = end_dt - timedelta(days=364)
    hr_candidates: list[float] = []
    for r in activity_rows:
        try:
            d = date.fromisoformat(str(r["activity_date_iso"]))
        except ValueError:
            continue
        if window_365_start <= d <= end_dt:
            for key in ("Max Heart Rate", "effective_max_hr"):
                val = _clean_value(r.get(key), key)
                if val is not None and 135 <= float(val) <= 220:
                    hr_candidates.append(float(val))
    for log in log_rows:
        try:
            d = date.fromisoformat(str(log["workout_date"]))
        except ValueError:
            continue
        if window_365_start <= d <= end_dt and log.get("max_hr") is not None:
            val = float(log["max_hr"])
            if 135 <= val <= 220:
                hr_candidates.append(val)

    effective_max_hr = int(round(max(hr_candidates))) if hr_candidates else config.DEFAULT_MAX_HR

    # Build unified session list for load + 7d/28d summaries
    sessions: list[dict[str, Any]] = []
    for r in activity_rows:
        try:
            d = date.fromisoformat(str(r["activity_date_iso"]))
        except ValueError:
            continue
        moving = _clean_value(r.get("Moving Time"), "Moving Time")
        elapsed = _clean_value(r.get("Elapsed Time"), "Elapsed Time")
        dur_sec = moving if (moving and moving > 0) else (elapsed or 0.0)
        load_val = estimate_activity_fitness_load(r, effective_max_hr=effective_max_hr)
        act_type = (r.get("Activity Type") or "activity").strip().lower() or "activity"
        sessions.append(
            {
                "date": d,
                "source": "device",
                "type": act_type,
                "duration_min": round(float(dur_sec) / 60.0, 1) if dur_sec else 0.0,
                "load": load_val,
                "rpe": None,
                "hr_zones": {
                    col: float(r[col])
                    for col, _ in _HR_ZONE_LOAD_RATES
                    if r.get(col) is not None and not (isinstance(r[col], float) and math.isnan(r[col]))
                },
            }
        )

    for log in log_rows:
        try:
            d = date.fromisoformat(str(log["workout_date"]))
        except ValueError:
            continue
        linked_id = log.get("linked_activity_id")
        if linked_id is not None and int(linked_id) in synced_ids:
            # Already accounted for by the linked device activity
            continue
        dur_min = float(log["duration_min"]) if log.get("duration_min") else 0.0
        load_val = log.get("session_load")
        if load_val is None:
            load_val = (
                estimate_rpe_session_load(
                    duration_min=dur_min if dur_min > 0 else None,
                    rpe=log.get("rpe"),
                    avg_hr=log.get("avg_hr"),
                    max_hr=log.get("max_hr") or effective_max_hr,
                )
                or 0.0
            )
        sessions.append(
            {
                "date": d,
                "source": "manual",
                "type": (log.get("workout_type") or "general").strip().lower() or "general",
                "duration_min": round(dur_min, 1),
                "load": round(float(load_val), 1),
                "rpe": float(log["rpe"]) if log.get("rpe") is not None else None,
                "hr_zones": {},
            }
        )

    def _summarize_window(days_back: int) -> dict[str, Any]:
        win_start = end_dt - timedelta(days=days_back - 1)
        win_sessions = [s for s in sessions if win_start <= s["date"] <= end_dt]
        by_type: dict[str, dict[str, Any]] = {}
        rpes: list[float] = []
        zone_acc: dict[str, list[float]] = {col: [] for col, _ in _HR_ZONE_LOAD_RATES}
        for s in win_sessions:
            t = s["type"]
            bucket = by_type.setdefault(t, {"sessions": 0, "minutes": 0.0, "load": 0.0})
            bucket["sessions"] += 1
            bucket["minutes"] = round(bucket["minutes"] + s["duration_min"], 1)
            bucket["load"] = round(bucket["load"] + s["load"], 1)
            if s["rpe"] is not None:
                rpes.append(s["rpe"])
            for col, val in s["hr_zones"].items():
                zone_acc[col].append(val)

        avg_hr_zones = {
            col: round(sum(vals) / len(vals), 1)
            for col, vals in zone_acc.items()
            if vals
        }
        return {
            "session_count": len(win_sessions),
            "total_minutes": round(sum(s["duration_min"] for s in win_sessions), 1),
            "total_load": round(sum(s["load"] for s in win_sessions), 1),
            "avg_rpe": round(sum(rpes) / len(rpes), 1) if rpes else None,
            "by_type": by_type,
            "avg_hr_zones_pct": avg_hr_zones or None,
        }

    if not sessions:
        return {
            "as_of_date": end_dt.isoformat(),
            "ctl": 0.0,
            "atl": 0.0,
            "tsb": 0.0,
            "effective_max_hr": effective_max_hr,
            "default_max_hr": config.DEFAULT_MAX_HR,
            "total_synced_activities": len(activity_rows),
            "total_logged_workouts": len(log_rows),
            "last_7d_summary": _summarize_window(7),
            "last_28d_summary": _summarize_window(28),
            "history": [],
        }

    daily_load: dict[date, float] = {}
    for s in sessions:
        daily_load[s["date"]] = daily_load.get(s["date"], 0.0) + s["load"]

    start_dt = min(daily_load.keys())
    if end_dt < start_dt:
        end_dt = start_dt

    ctl = 0.0
    atl = 0.0
    history: list[dict[str, Any]] = []
    current_dt = start_dt
    while current_dt <= end_dt:
        day_load = float(daily_load.get(current_dt, 0.0))
        ctl = ctl + (day_load - ctl) / 42.0
        atl = atl + (day_load - atl) / 7.0
        tsb = ctl - atl
        history.append(
            {
                "date": current_dt.isoformat(),
                "load": round(day_load, 1),
                "ctl": round(ctl, 1),
                "atl": round(atl, 1),
                "tsb": round(tsb, 1),
            }
        )
        current_dt += timedelta(days=1)

    latest = history[-1]
    return {
        "as_of_date": end_dt.isoformat(),
        "ctl": latest["ctl"],
        "atl": latest["atl"],
        "tsb": latest["tsb"],
        "effective_max_hr": effective_max_hr,
        "default_max_hr": config.DEFAULT_MAX_HR,
        "total_synced_activities": len(activity_rows),
        "total_logged_workouts": len(log_rows),
        "last_7d_summary": _summarize_window(7),
        "last_28d_summary": _summarize_window(28),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Daily Wellness / Biometrics (Fitbit / Home Assistant / Manual)
# ---------------------------------------------------------------------------

_HA_EMPTY_STATES = frozenset(
    {"", "none", "null", "nan", "unknown", "unavailable", "n/a", "na", "-"}
)

_WELLNESS_METRIC_SPECS: dict[str, tuple[str, float, float, int]] = {
    # field_name: (kind, min_val, max_val, decimals)
    "resting_hr": ("float", 25.0, 140.0, 1),
    "hrv_rmssd": ("float", 5.0, 300.0, 1),
    "weight_kg": ("float", 25.0, 250.0, 2),
    "body_fat_pct": ("float", 3.0, 70.0, 1),
    "steps": ("int", 0.0, 200_000.0, 0),
    "active_calories": ("int", 0.0, 20_000.0, 0),
    "sleep_hours": ("float", 0.5, 24.0, 2),
    "sleep_score": ("int", 1.0, 100.0, 0),
}

_LBS_TO_KG = 0.45359237


def _clean_wellness_number(
    val: Any,
    kind: str,
    min_val: float,
    max_val: float,
    decimals: int,
) -> float | int | None:
    """Parse a wellness metric value, ignoring Home Assistant empty/unknown states and out-of-range glitches."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        if cleaned.lower() in _HA_EMPTY_STATES:
            return None
        val = cleaned
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    if num < min_val or num > max_val:
        return None
    if kind == "int":
        return int(round(num))
    return round(num, decimals)


def _clean_wellness_text(val: Any) -> str | None:
    """Normalize optional wellness text fields (notes/source), ignoring HA empty states."""
    if val is None or isinstance(val, bool):
        return None
    cleaned = str(val).strip()
    if cleaned.lower() in _HA_EMPTY_STATES:
        return None
    return cleaned


def _compact_wellness_row(row: dict[str, Any], include_timestamps: bool = False) -> dict[str, Any]:
    """Strip None fields (and optionally timestamps) from a wellness row for token efficiency."""
    out: dict[str, Any] = {"date": row["wellness_date"]}
    for field in (
        "resting_hr",
        "hrv_rmssd",
        "weight_kg",
        "body_fat_pct",
        "steps",
        "active_calories",
        "sleep_hours",
        "sleep_score",
        "source",
        "notes",
    ):
        val = row.get(field)
        if val is not None:
            out[field] = val
    if include_timestamps:
        if row.get("created_at"):
            out["created_at"] = row["created_at"]
        if row.get("updated_at"):
            out["updated_at"] = row["updated_at"]
    return out


def upsert_daily_wellness(
    record: dict[str, Any],
    db_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Insert or partial-merge a single day's wellness/biometric record into daily_wellness.

    - Accepts `wellness_date` or `date` (YYYY-MM-DD); defaults to today if omitted.
    - Accepts `weight_kg` (or converts `weight_lbs` if `weight_kg` is absent).
    - Automatically ignores None, '', 'unknown', 'unavailable', and out-of-range sensor glitches.
    - When `overwrite=False` (default), preserves existing non-null fields for that date so
      morning and evening Home Assistant pushes merge cleanly.
    """
    raw_date = record.get("wellness_date") or record.get("date")
    if isinstance(raw_date, str) and raw_date.strip().lower() in _HA_EMPTY_STATES:
        raw_date = None
    wellness_date = (
        _validate_iso_date(str(raw_date), "wellness_date")
        if raw_date is not None
        else date.today().isoformat()
    )
    assert wellness_date is not None

    cleaned: dict[str, Any] = {}
    for field, (kind, min_v, max_v, dec) in _WELLNESS_METRIC_SPECS.items():
        cleaned[field] = _clean_wellness_number(record.get(field), kind, min_v, max_v, dec)

    # Support optional weight_lbs alias if weight_kg was not provided
    if cleaned["weight_kg"] is None and "weight_lbs" in record:
        lbs = _clean_wellness_number(record.get("weight_lbs"), "float", 55.0, 550.0, 2)
        if lbs is not None:
            cleaned["weight_kg"] = round(float(lbs) * _LBS_TO_KG, 2)

    # Support common aliases (e.g. hrv -> hrv_rmssd, rhr -> resting_hr)
    if cleaned["resting_hr"] is None and "rhr" in record:
        cleaned["resting_hr"] = _clean_wellness_number(record.get("rhr"), "float", 25.0, 140.0, 1)
    if cleaned["hrv_rmssd"] is None and "hrv" in record:
        cleaned["hrv_rmssd"] = _clean_wellness_number(record.get("hrv"), "float", 5.0, 300.0, 1)

    source = _clean_wellness_text(record.get("source"))
    notes = _clean_wellness_text(record.get("notes"))

    has_any_metric = any(v is not None for v in cleaned.values()) or notes is not None
    if not has_any_metric and not overwrite:
        return {
            "saved": False,
            "skipped": True,
            "wellness_date": wellness_date,
            "reason": "No valid wellness metrics in payload (all values null/unknown/unavailable).",
        }

    now = _utc_now_iso()
    init_db(db_path)

    if overwrite:
        conflict_clause = """
            resting_hr = excluded.resting_hr,
            hrv_rmssd = excluded.hrv_rmssd,
            weight_kg = excluded.weight_kg,
            body_fat_pct = excluded.body_fat_pct,
            steps = excluded.steps,
            active_calories = excluded.active_calories,
            sleep_hours = excluded.sleep_hours,
            sleep_score = excluded.sleep_score,
            source = COALESCE(excluded.source, daily_wellness.source),
            notes = excluded.notes,
            updated_at = excluded.updated_at
        """
    else:
        conflict_clause = """
            resting_hr = COALESCE(excluded.resting_hr, daily_wellness.resting_hr),
            hrv_rmssd = COALESCE(excluded.hrv_rmssd, daily_wellness.hrv_rmssd),
            weight_kg = COALESCE(excluded.weight_kg, daily_wellness.weight_kg),
            body_fat_pct = COALESCE(excluded.body_fat_pct, daily_wellness.body_fat_pct),
            steps = COALESCE(excluded.steps, daily_wellness.steps),
            active_calories = COALESCE(excluded.active_calories, daily_wellness.active_calories),
            sleep_hours = COALESCE(excluded.sleep_hours, daily_wellness.sleep_hours),
            sleep_score = COALESCE(excluded.sleep_score, daily_wellness.sleep_score),
            source = COALESCE(excluded.source, daily_wellness.source),
            notes = COALESCE(excluded.notes, daily_wellness.notes),
            updated_at = excluded.updated_at
        """

    sql = f"""
    INSERT INTO daily_wellness (
        wellness_date, resting_hr, hrv_rmssd, weight_kg, body_fat_pct,
        steps, active_calories, sleep_hours, sleep_score, source, notes,
        created_at, updated_at
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(wellness_date) DO UPDATE SET
        {conflict_clause}
    """
    params = (
        wellness_date,
        cleaned["resting_hr"],
        cleaned["hrv_rmssd"],
        cleaned["weight_kg"],
        cleaned["body_fat_pct"],
        cleaned["steps"],
        cleaned["active_calories"],
        cleaned["sleep_hours"],
        cleaned["sleep_score"],
        source,
        notes,
        now,
        now,
    )

    with contextlib.closing(get_connection(db_path)) as conn:
        conn.execute(sql, params)
        conn.commit()
        row = conn.execute(
            "SELECT * FROM daily_wellness WHERE wellness_date = ?",
            (wellness_date,),
        ).fetchone()

    return {
        "saved": True,
        "skipped": False,
        "wellness_date": wellness_date,
        "record": _compact_wellness_row(dict(row), include_timestamps=True),
    }


def get_daily_wellness(
    days: int = 30,
    as_of_date: str | None = None,
    compact: bool = True,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return daily wellness rows within the last `days` up to `as_of_date`, newest first."""
    init_db(db_path)
    clamped_days = max(1, min(int(days), 365))
    end_dt = date.fromisoformat(as_of_date) if as_of_date else date.today()
    start_iso = (end_dt - timedelta(days=clamped_days - 1)).isoformat()
    end_iso = end_dt.isoformat()

    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM daily_wellness
            WHERE wellness_date >= ? AND wellness_date <= ?
            ORDER BY wellness_date DESC
            """,
            (start_iso, end_iso),
        ).fetchall()

    if compact:
        return [_compact_wellness_row(dict(r)) for r in rows]
    return [dict(r) for r in rows]


def compute_wellness_summary(
    db_path: Path | None = None,
    as_of_date: str | None = None,
    recent_days: int = 10,
) -> dict[str, Any]:
    """
    Compute rolling 7d/30d wellness baselines, deltas, recovery flags, and compact recent rows.
    Returns `{"has_data": False}` cleanly when no wellness data has been recorded.
    """
    init_db(db_path)
    end_dt = date.fromisoformat(as_of_date) if as_of_date else date.today()
    end_iso = end_dt.isoformat()
    start_30_iso = (end_dt - timedelta(days=29)).isoformat()
    start_7_iso = (end_dt - timedelta(days=6)).isoformat()
    clamped_recent = max(1, min(int(recent_days), 60))
    start_recent_iso = (end_dt - timedelta(days=clamped_recent - 1)).isoformat()

    with contextlib.closing(get_connection(db_path)) as conn:
        total_rows = conn.execute("SELECT COUNT(*) FROM daily_wellness").fetchone()[0]
        if total_rows == 0:
            return {"has_data": False}

        rows_30d = [
            dict(r)
            for r in conn.execute(
                """
                SELECT *
                FROM daily_wellness
                WHERE wellness_date >= ? AND wellness_date <= ?
                ORDER BY wellness_date DESC
                """,
                (start_30_iso, end_iso),
            ).fetchall()
        ]

        # Also fetch latest known weight even if older than 30 days (useful for W/kg)
        latest_weight_row = conn.execute(
            """
            SELECT wellness_date, weight_kg
            FROM daily_wellness
            WHERE weight_kg IS NOT NULL AND wellness_date <= ?
            ORDER BY wellness_date DESC
            LIMIT 1
            """,
            (end_iso,),
        ).fetchone()

    def _metric_stats(field: str, decimals: int = 1) -> dict[str, Any] | None:
        pts_30 = [
            (r["wellness_date"], float(r[field]))
            for r in rows_30d
            if r.get(field) is not None
        ]
        if not pts_30:
            return None
        latest_d_str, latest_val = pts_30[0]
        age_days = (end_dt - date.fromisoformat(latest_d_str)).days
        vals_30 = [v for _, v in pts_30]
        vals_7 = [v for d_str, v in pts_30 if d_str >= start_7_iso]

        def _fmt(v: float) -> float | int:
            return int(round(v)) if decimals == 0 else round(v, decimals)

        stat: dict[str, Any] = {
            "latest": _fmt(latest_val),
            "latest_date": latest_d_str,
            "age_days": age_days,
        }
        if vals_7:
            stat["avg_7d"] = _fmt(sum(vals_7) / len(vals_7))
        if len(vals_30) >= 2:
            stat["avg_30d"] = _fmt(sum(vals_30) / len(vals_30))
            stat["samples_30d"] = len(vals_30)
        return stat

    metrics: dict[str, dict[str, Any]] = {}
    for field, dec in (
        ("resting_hr", 1),
        ("hrv_rmssd", 1),
        ("weight_kg", 2),
        ("body_fat_pct", 1),
        ("steps", 0),
        ("active_calories", 0),
        ("sleep_hours", 2),
        ("sleep_score", 0),
    ):
        stat = _metric_stats(field, decimals=dec)
        if stat is not None:
            metrics[field] = stat

    # Fallback latest weight if older than 30d
    if "weight_kg" not in metrics and latest_weight_row is not None:
        w_date = str(latest_weight_row["wellness_date"])
        metrics["weight_kg"] = {
            "latest": round(float(latest_weight_row["weight_kg"]), 2),
            "latest_date": w_date,
            "age_days": (end_dt - date.fromisoformat(w_date)).days,
        }

    if not metrics:
        return {"has_data": False, "total_days_logged": total_rows}

    # Compute deltas & recovery flags
    flags: list[str] = []
    strain_detected = False
    has_recent_autonomic = False

    if "resting_hr" in metrics:
        rhr = metrics["resting_hr"]
        if rhr.get("samples_30d", 0) >= 3 and "avg_30d" in rhr:
            delta_bpm = round(float(rhr["latest"]) - float(rhr["avg_30d"]), 1)
            rhr["delta_vs_30d_bpm"] = delta_bpm
            if rhr["age_days"] <= 2:
                has_recent_autonomic = True
                if delta_bpm >= 3.0:
                    strain_detected = True
                    flags.append(
                        f"Elevated resting HR ({rhr['latest']} bpm, +{delta_bpm} bpm vs 30d avg {rhr['avg_30d']})"
                    )
        elif rhr["age_days"] <= 2:
            has_recent_autonomic = True

    if "hrv_rmssd" in metrics:
        hrv = metrics["hrv_rmssd"]
        if hrv.get("samples_30d", 0) >= 3 and hrv.get("avg_30d"):
            delta_pct = round(
                (float(hrv["latest"]) - float(hrv["avg_30d"])) / float(hrv["avg_30d"]) * 100.0,
                1,
            )
            hrv["delta_vs_30d_pct"] = delta_pct
            if hrv["age_days"] <= 2:
                has_recent_autonomic = True
                if delta_pct <= -15.0:
                    strain_detected = True
                    flags.append(
                        f"Suppressed HRV ({hrv['latest']} ms, {delta_pct}% vs 30d avg {hrv['avg_30d']} ms)"
                    )
                elif delta_pct >= 12.0 and not strain_detected:
                    flags.append(
                        f"Strong HRV recovery ({hrv['latest']} ms, +{delta_pct}% vs 30d avg {hrv['avg_30d']} ms)"
                    )
        elif hrv["age_days"] <= 2:
            has_recent_autonomic = True

    if "weight_kg" in metrics:
        w_pts = [
            (r["wellness_date"], float(r["weight_kg"]))
            for r in rows_30d
            if r.get("weight_kg") is not None
        ]
        if len(w_pts) >= 2:
            newest_d = date.fromisoformat(w_pts[0][0])
            oldest_d = date.fromisoformat(w_pts[-1][0])
            if (newest_d - oldest_d).days >= 7:
                metrics["weight_kg"]["change_30d_kg"] = round(w_pts[0][1] - w_pts[-1][1], 2)

    if "steps" in metrics:
        st = metrics["steps"]
        if st["age_days"] <= 1 and int(st["latest"]) >= 12_000:
            flags.append(
                f"High daily step count ({int(st['latest']):,} steps on {st['latest_date']}) — factor in off-bike leg fatigue"
            )

    if "sleep_hours" in metrics:
        sl = metrics["sleep_hours"]
        if sl["age_days"] <= 1 and float(sl["latest"]) < 6.0:
            flags.append(f"Short sleep ({sl['latest']} hrs on {sl['latest_date']})")

    if strain_detected:
        recovery_status = "Caution — Recovery Strain Detected"
    elif has_recent_autonomic:
        recovery_status = "Normal / Recovered"
    else:
        recovery_status = "No Recent Autonomic Data"

    recent_daily = [
        _compact_wellness_row(r)
        for r in rows_30d
        if r["wellness_date"] >= start_recent_iso
    ]

    return {
        "has_data": True,
        "as_of_date": end_iso,
        "recovery_status": recovery_status,
        "flags": flags,
        "metrics": metrics,
        "recent_daily": recent_daily,
        "total_days_logged": total_rows,
    }
