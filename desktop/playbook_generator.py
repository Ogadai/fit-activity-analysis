"""Personal Playbook Generator: longitudinal correlation analysis + Gemini synthesis.

Analyses an athlete's historical cycling archive in ``cycling.db`` to identify empirical
correlations between training blocks (volume, frequency, zone distribution, HIIT surges,
climbing, CTL ramp rate, TSB/freshness) and subsequent improvements in performance
(rolling eFTP, 5-min and 20-min peak power, aerobic Efficiency Factor, and durability),
then uses Gemini (Interactions API via ``google-genai``) to produce a deeply personalized,
engaging, readable ``playbook.md`` reference.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from desktop import settings as desktop_settings
from src import config as app_config
from src import db as app_db

PLAYBOOK_SYSTEM_INSTRUCTION = """You are an elite cycling sports scientist, data analyst, and personal cycling coach.
Your job is to analyse an athlete's historical training archive statistics and correlation data to write
their **Personal Cycling Playbook** (`playbook.md`).

This document serves TWO purposes:
1. **Fascinating personal reading for the athlete** — clear, engaging, insightful, grounded in their real
   numbers, dates, and historical breakthrough/plateau blocks so they genuinely understand how THEIR body
   responds to training.
2. **Actionable coaching reference for the AI Coach** — concrete, evidence-based responder rules that will
   guide daily workout prescriptions, training plans, and tapering.

Strict rules for your analysis:
- Base EVERY claim strictly on the supplied statistical digest. Never invent rides, dates, watts, or correlations.
- Distinguish clearly between strong/moderate empirical signals (high sample size `n` and clear correlation `r` /
  `rho` or large Gain-vs-Plateau block differences) and tentative observations (small sample size).
- Always express key power benchmarks in both Watts AND W/kg (using the athlete's configured weight).
- Explain correlations in plain, motivating cyclist language (e.g., instead of just saying "r=0.42", explain
  what it means for how they should train).
- Use clean, readable Markdown with tables, bullet points, callout blockquotes, and clear section headers.
"""


def _safe_corr(x: pd.Series, y: pd.Series, min_n: int = 6) -> dict[str, Any] | None:
    """Compute Pearson r and Spearman rho without external scipy dependency."""
    paired = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    n = len(paired)
    if n < min_n:
        return None
    if paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
        return None
    pearson = float(paired["x"].corr(paired["y"], method="pearson"))
    spearman = float(paired["x"].rank().corr(paired["y"].rank(), method="pearson"))
    if math.isnan(pearson) or math.isnan(spearman):
        return None
    return {"n": n, "pearson_r": round(pearson, 3), "spearman_rho": round(spearman, 3)}


def _round_opt(val: Any, digits: int = 1) -> float | None:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def compute_archive_analytics(
    athlete_name: str = "",
    weight_kg: float = 75.0,
) -> dict[str, Any]:
    """
    Run a comprehensive longitudinal training-vs-performance correlation analysis on ``cycling.db``.
    Returns a structured JSON-serializable dossier ready for Gemini synthesis and UI preview.
    """
    app_db.init_db()
    with closing(app_db.get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM activities
            WHERE activity_date_iso IS NOT NULL
            ORDER BY activity_date_iso ASC, "Activity ID" ASC
            """
        ).fetchall()

    activities = [dict(r) for r in rows]
    load = app_db.compute_training_load()
    weight = max(35.0, float(weight_kg or 75.0))

    if not activities:
        return {
            "has_data": False,
            "athlete_name": athlete_name or "Athlete",
            "weight_kg": weight,
            "total_activities": 0,
            "readiness": load,
        }

    df = pd.DataFrame(activities)
    df["date"] = pd.to_datetime(df["activity_date_iso"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Filter primarily to cycling activities if cycling makes up a meaningful portion
    act_types = df["Activity Type"].fillna("").astype(str).str.lower()
    cycling_mask = act_types.str.contains("ride|cycl|bike|bik", regex=True) | (act_types == "")
    if cycling_mask.sum() >= 5:
        df = df[cycling_mask].copy().reset_index(drop=True)

    # Coerce numeric columns
    num_cols = [
        "Moving Time",
        "Elapsed Time",
        "Distance",
        "Elevation Gain",
        "Average Heart Rate",
        "Max Heart Rate",
        "Average Watts",
        "Weighted Average Power",
        "effective_ftp",
        "effective_max_hr",
        "normalized_power",
        "intensity_factor",
        "variability_index",
        "tss",
        "pwr_z1_pct",
        "pwr_z2_pct",
        "pwr_z3_pct",
        "pwr_z4_pct",
        "pwr_z5_plus_pct",
        "hr_z1_pct",
        "hr_z2_pct",
        "hr_z3_pct",
        "hr_z4_pct",
        "hr_z5_pct",
        "peak_1m_w",
        "peak_5m_w",
        "peak_20m_w",
        "hiit_surges_count",
        "aerobic_decoupling_pct",
        "climbing_time_pct",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    df["duration_min"] = df["Moving Time"].fillna(df["Elapsed Time"]).fillna(0.0) / 60.0
    df["duration_hr"] = df["duration_min"] / 60.0
    df["tss"] = df["tss"].fillna(0.0)
    df["np_or_avg"] = df["normalized_power"].fillna(df["Weighted Average Power"]).fillna(df["Average Watts"])

    # Aerobic Efficiency Factor (EF = NP / Avg HR) on steady endurance/tempo rides >= 35 min
    valid_ef = (
        df["np_or_avg"].notna()
        & df["Average Heart Rate"].notna()
        & (df["Average Heart Rate"] >= 95)
        & (df["duration_min"] >= 35)
        & (df["intensity_factor"].isna() | ((df["intensity_factor"] >= 0.50) & (df["intensity_factor"] <= 0.85)))
    )
    df["ef"] = np.where(valid_ef, df["np_or_avg"] / df["Average Heart Rate"], np.nan)

    # Map daily CTL/ATL/TSB onto each activity
    load_hist = pd.DataFrame(load.get("history") or [])
    if not load_hist.empty and "date" in load_hist.columns:
        load_hist["date_dt"] = pd.to_datetime(load_hist["date"], errors="coerce")
        load_by_date = load_hist.set_index("date")[["ctl", "atl", "tsb"]].to_dict(orient="index")
        df["ctl"] = df["activity_date_iso"].map(lambda d: load_by_date.get(d, {}).get("ctl", np.nan))
        df["atl"] = df["activity_date_iso"].map(lambda d: load_by_date.get(d, {}).get("atl", np.nan))
        df["tsb"] = df["activity_date_iso"].map(lambda d: load_by_date.get(d, {}).get("tsb", np.nan))
    else:
        df["ctl"] = np.nan
        df["atl"] = np.nan
        df["tsb"] = np.nan

    first_date = df["date"].min()
    last_date = df["date"].max()
    span_days = max(1, int((last_date - first_date).days) + 1)

    # Career overview & benchmarks
    eftp_series = df["effective_ftp"].dropna()
    peak_eftp = float(eftp_series.max()) if not eftp_series.empty else float(load["effective_ftp"])
    peak_eftp_date = (
        str(df.loc[eftp_series.idxmax(), "activity_date_iso"]) if not eftp_series.empty else ""
    )
    min_eftp = float(eftp_series.min()) if not eftp_series.empty else float(load["effective_ftp"])
    cur_eftp = float(load["effective_ftp"])

    def _peak_stat(col: str, subset: pd.DataFrame) -> dict[str, Any] | None:
        s = subset[col].dropna()
        if s.empty:
            return None
        idx_max = s.idxmax()
        w = float(s.loc[idx_max])
        return {
            "watts": round(w, 1),
            "w_per_kg": round(w / weight, 2),
            "date": str(subset.loc[idx_max, "activity_date_iso"]),
            "activity_name": str(subset.loc[idx_max, "Activity Name"] or ""),
        }

    recent_90_df = df[df["date"] >= (last_date - pd.Timedelta(days=90))]

    overview = {
        "athlete_name": athlete_name or "Athlete",
        "weight_kg": round(weight, 1),
        "total_rides": int(len(df)),
        "rides_with_power": int(df["np_or_avg"].notna().sum()),
        "rides_with_hr": int(df["Average Heart Rate"].notna().sum()),
        "first_ride_date": first_date.strftime("%Y-%m-%d"),
        "last_ride_date": last_date.strftime("%Y-%m-%d"),
        "history_span_days": span_days,
        "total_hours": round(float(df["duration_hr"].sum()), 1),
        "total_distance_km": round(float(df["Distance"].fillna(0).sum()), 0),
        "total_elevation_m": round(float(df["Elevation Gain"].fillna(0).sum()), 0),
        "current_eftp_w": round(cur_eftp, 1),
        "current_eftp_wkg": round(cur_eftp / weight, 2),
        "all_time_peak_eftp_w": round(peak_eftp, 1),
        "all_time_peak_eftp_wkg": round(peak_eftp / weight, 2),
        "all_time_peak_eftp_date": peak_eftp_date,
        "lowest_eftp_w": round(min_eftp, 1),
        "effective_max_hr": int(load["effective_max_hr"]),
        "current_ctl": load["ctl"],
        "current_atl": load["atl"],
        "current_tsb": load["tsb"],
        "all_time_peaks": {
            "peak_1m": _peak_stat("peak_1m_w", df),
            "peak_5m": _peak_stat("peak_5m_w", df),
            "peak_20m": _peak_stat("peak_20m_w", df),
        },
        "recent_90d_peaks": {
            "peak_1m": _peak_stat("peak_1m_w", recent_90_df),
            "peak_5m": _peak_stat("peak_5m_w", recent_90_df),
            "peak_20m": _peak_stat("peak_20m_w", recent_90_df),
        },
    }

    # Weekly calendar grid (Monday-start ISO weeks) across the full history
    week_start = first_date - pd.Timedelta(days=first_date.weekday())
    week_end = last_date - pd.Timedelta(days=last_date.weekday())
    all_weeks = pd.date_range(week_start, week_end, freq="7D")
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")

    weekly_rows: list[dict[str, Any]] = []
    for ws in all_weeks:
        wdf = df[df["week_start"] == ws]
        rides = len(wdf)
        hrs = float(wdf["duration_hr"].sum()) if rides else 0.0
        tss = float(wdf["tss"].sum()) if rides else 0.0
        ride_days = int(wdf["activity_date_iso"].nunique()) if rides else 0

        # Duration-weighted zone averages when duration > 0
        def _wavg(col: str) -> float | None:
            if not rides:
                return None
            sub = wdf[[col, "duration_min"]].dropna()
            if sub.empty or sub["duration_min"].sum() <= 0:
                return None
            return float(np.average(sub[col], weights=sub["duration_min"]))

        weekly_rows.append(
            {
                "week_start": ws,
                "week_iso": ws.strftime("%Y-%m-%d"),
                "rides": rides,
                "ride_days": ride_days,
                "rest_days": max(0, 7 - ride_days),
                "hours": hrs,
                "tss": tss,
                "avg_ride_min": float(wdf["duration_min"].mean()) if rides else np.nan,
                "longest_ride_min": float(wdf["duration_min"].max()) if rides else 0.0,
                "avg_if": _wavg("intensity_factor"),
                "avg_vi": _wavg("variability_index"),
                "pwr_z1": _wavg("pwr_z1_pct"),
                "pwr_z2": _wavg("pwr_z2_pct"),
                "pwr_z3": _wavg("pwr_z3_pct"),
                "pwr_z4": _wavg("pwr_z4_pct"),
                "pwr_z5": _wavg("pwr_z5_plus_pct"),
                "hr_z2": _wavg("hr_z2_pct"),
                "hr_z4_plus": (
                    ((_wavg("hr_z4_pct") or 0.0) + (_wavg("hr_z5_pct") or 0.0))
                    if (_wavg("hr_z4_pct") is not None or _wavg("hr_z5_pct") is not None)
                    else None
                ),
                "hiit_surges": float(wdf["hiit_surges_count"].fillna(0).sum()) if rides else 0.0,
                "climbing_pct": _wavg("climbing_time_pct"),
                "decoupling_pct": _wavg("aerobic_decoupling_pct"),
                "ef": float(wdf["ef"].mean()) if wdf["ef"].notna().any() else np.nan,
                "eftp_end": float(wdf["effective_ftp"].dropna().iloc[-1]) if wdf["effective_ftp"].notna().any() else np.nan,
                "peak_5m": float(wdf["peak_5m_w"].max()) if wdf["peak_5m_w"].notna().any() else np.nan,
                "peak_20m": float(wdf["peak_20m_w"].max()) if wdf["peak_20m_w"].notna().any() else np.nan,
                "ctl_end": float(wdf["ctl"].dropna().iloc[-1]) if wdf["ctl"].notna().any() else np.nan,
                "tsb_mean": float(wdf["tsb"].mean()) if wdf["tsb"].notna().any() else np.nan,
                "tsb_min": float(wdf["tsb"].min()) if wdf["tsb"].notna().any() else np.nan,
                "sample_rides": [str(x) for x in wdf["Activity Name"].dropna().head(4).tolist()],
            }
        )

    w_df = pd.DataFrame(weekly_rows)
    w_df["eftp_ffill"] = w_df["eftp_end"].ffill()

    # Build rolling 4-week training blocks paired with subsequent 2-to-6-week performance outcomes
    blocks: list[dict[str, Any]] = []
    n_weeks = len(w_df)
    for i in range(3, n_weeks - 2):
        win = w_df.iloc[i - 3 : i + 1]
        fut = w_df.iloc[i + 1 : min(n_weeks, i + 7)]  # next 1..6 weeks
        if win["rides"].sum() < 4 or win["hours"].sum() < 2.0:
            continue

        base_eftp = win["eftp_ffill"].iloc[-1]
        fut_eftp_vals = fut["eftp_end"].dropna()
        delta_eftp_w = (
            float(fut_eftp_vals.max() - base_eftp)
            if pd.notna(base_eftp) and not fut_eftp_vals.empty
            else np.nan
        )
        delta_eftp_pct = (
            (delta_eftp_w / float(base_eftp) * 100.0)
            if pd.notna(delta_eftp_w) and base_eftp > 0
            else np.nan
        )

        # Peak 5m and 20m progression (future 6w max vs prior 6w max)
        prior_6 = w_df.iloc[max(0, i - 5) : i + 1]
        p5_base = prior_6["peak_5m"].max()
        p5_fut = fut["peak_5m"].max()
        delta_p5 = float(p5_fut - p5_base) if pd.notna(p5_base) and pd.notna(p5_fut) else np.nan

        p20_base = prior_6["peak_20m"].max()
        p20_fut = fut["peak_20m"].max()
        delta_p20 = float(p20_fut - p20_base) if pd.notna(p20_base) and pd.notna(p20_fut) else np.nan

        # Aerobic Efficiency Factor delta (future 4w mean vs block mean)
        ef_base = win["ef"].mean()
        ef_fut = fut.iloc[:4]["ef"].mean()
        delta_ef = float(ef_fut - ef_base) if pd.notna(ef_base) and pd.notna(ef_fut) else np.nan

        # Intensity polarization metrics
        z1 = float(win["pwr_z1"].mean()) if win["pwr_z1"].notna().any() else np.nan
        z2 = float(win["pwr_z2"].mean()) if win["pwr_z2"].notna().any() else np.nan
        z3 = float(win["pwr_z3"].mean()) if win["pwr_z3"].notna().any() else np.nan
        z4 = float(win["pwr_z4"].mean()) if win["pwr_z4"].notna().any() else np.nan
        z5 = float(win["pwr_z5"].mean()) if win["pwr_z5"].notna().any() else np.nan
        z_low = (z1 if pd.notna(z1) else 0.0) + (z2 if pd.notna(z2) else 0.0)
        z_mid = z3 if pd.notna(z3) else 0.0
        z_high = (z4 if pd.notna(z4) else 0.0) + (z5 if pd.notna(z5) else 0.0)
        has_zones = pd.notna(z2) or pd.notna(z4)
        easy_ratio = (z_low / max(1.0, z_mid + z_high)) if has_zones else np.nan

        ctl_vals = win["ctl_end"].dropna()
        ctl_ramp = (float(ctl_vals.iloc[-1] - ctl_vals.iloc[0]) / 3.0) if len(ctl_vals) >= 2 else np.nan

        # Composite standardized improvement indicator (prefers eFTP %, falls back to EF)
        blocks.append(
            {
                "week_idx": i,
                "block_start": win["week_iso"].iloc[0],
                "block_end": (win["week_start"].iloc[-1] + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                "weekly_hours": float(win["hours"].mean()),
                "weekly_rides": float(win["rides"].mean()),
                "weekly_tss": float(win["tss"].mean()),
                "rest_days_per_week": float(win["rest_days"].mean()),
                "avg_ride_min": float(win["avg_ride_min"].mean()),
                "longest_ride_min": float(win["longest_ride_min"].max()),
                "avg_if": float(win["avg_if"].mean()) if win["avg_if"].notna().any() else np.nan,
                "pwr_z2_pct": z2,
                "pwr_z3_pct": z3,
                "pwr_z4_pct": z4,
                "pwr_z5_plus_pct": z5,
                "easy_vs_hard_ratio": easy_ratio,
                "hiit_surges_per_week": float(win["hiit_surges"].mean()),
                "climbing_pct": float(win["climbing_pct"].mean()) if win["climbing_pct"].notna().any() else np.nan,
                "ctl_end": float(ctl_vals.iloc[-1]) if not ctl_vals.empty else np.nan,
                "ctl_ramp_per_week": ctl_ramp,
                "mean_tsb": float(win["tsb_mean"].mean()) if win["tsb_mean"].notna().any() else np.nan,
                "min_tsb": float(win["tsb_min"].min()) if win["tsb_min"].notna().any() else np.nan,
                "base_eftp_w": float(base_eftp) if pd.notna(base_eftp) else np.nan,
                "future_peak_eftp_w": float(fut_eftp_vals.max()) if not fut_eftp_vals.empty else np.nan,
                "delta_eftp_w": delta_eftp_w,
                "delta_eftp_pct": delta_eftp_pct,
                "delta_peak_5m_w": delta_p5,
                "delta_peak_20m_w": delta_p20,
                "delta_ef": delta_ef,
                "sample_rides": [r for sub in win["sample_rides"].tolist() for r in sub][:8],
            }
        )

    b_df = pd.DataFrame(blocks)

    # Correlation matrix: Training Block Inputs -> Subsequent Performance Outcomes
    input_features = [
        ("weekly_hours", "Weekly Hours"),
        ("weekly_rides", "Rides per Week"),
        ("weekly_tss", "Weekly TSS"),
        ("rest_days_per_week", "Rest Days per Week"),
        ("avg_ride_min", "Average Ride Duration (min)"),
        ("longest_ride_min", "Longest Ride in Block (min)"),
        ("avg_if", "Average Intensity Factor (IF)"),
        ("pwr_z2_pct", "Power Zone 2 Endurance (%)"),
        ("pwr_z3_pct", "Power Zone 3 Tempo/Sweet Spot (%)"),
        ("pwr_z4_pct", "Power Zone 4 Threshold (%)"),
        ("pwr_z5_plus_pct", "Power Zone 5+ VO2/Anaerobic (%)"),
        ("easy_vs_hard_ratio", "Easy (Z1-Z2) to Moderate/Hard (Z3-Z5+) Ratio"),
        ("hiit_surges_per_week", "HIIT Surges per Week"),
        ("climbing_pct", "Climbing Time (%)"),
        ("ctl_ramp_per_week", "CTL Ramp Rate (pts/week)"),
        ("mean_tsb", "Average Block TSB (Freshness)"),
    ]
    outcomes = [
        ("delta_eftp_w", "Subsequent eFTP Change (W, next 2-6 wks)"),
        ("delta_peak_20m_w", "Subsequent 20-min Peak Change (W)"),
        ("delta_peak_5m_w", "Subsequent 5-min Peak Change (W)"),
        ("delta_ef", "Subsequent Aerobic Efficiency (NP/HR) Change"),
    ]

    correlations: dict[str, list[dict[str, Any]]] = {}
    if not b_df.empty:
        # Step every 2 weeks when computing correlations to reduce rolling overlap autocorrelation
        sampled_blocks = b_df.iloc[::2].copy() if len(b_df) >= 16 else b_df.copy()
        for out_col, out_label in outcomes:
            entries = []
            for in_col, in_label in input_features:
                stat = _safe_corr(sampled_blocks[in_col], sampled_blocks[out_col], min_n=6)
                if stat is not None:
                    entries.append({"feature": in_label, "key": in_col, **stat})
            entries.sort(key=lambda e: abs(e["spearman_rho"]), reverse=True)
            correlations[out_label] = entries

    # Top Gain Blocks vs Plateau/Decline Blocks comparison
    block_comparison: dict[str, Any] = {}
    breakthrough_blocks: list[dict[str, Any]] = []
    plateau_blocks: list[dict[str, Any]] = []

    if not b_df.empty:
        metric_col = "delta_eftp_w" if b_df["delta_eftp_w"].notna().sum() >= 8 else "delta_ef"
        valid_b = b_df.dropna(subset=[metric_col]).copy()
        if len(valid_b) >= 6:
            q75 = float(valid_b[metric_col].quantile(0.75))
            q25 = float(valid_b[metric_col].quantile(0.25))
            top_grp = valid_b[valid_b[metric_col] >= q75]
            mid_grp = valid_b[(valid_b[metric_col] < q75) & (valid_b[metric_col] > q25)]
            low_grp = valid_b[valid_b[metric_col] <= q25]

            def _summarize_group(g: pd.DataFrame) -> dict[str, Any]:
                return {
                    "block_count": int(len(g)),
                    "avg_delta_eftp_w": _round_opt(g["delta_eftp_w"].mean(), 1),
                    "avg_delta_ef": _round_opt(g["delta_ef"].mean(), 3),
                    "weekly_hours": _round_opt(g["weekly_hours"].mean(), 2),
                    "weekly_rides": _round_opt(g["weekly_rides"].mean(), 1),
                    "weekly_tss": _round_opt(g["weekly_tss"].mean(), 0),
                    "rest_days_per_week": _round_opt(g["rest_days_per_week"].mean(), 1),
                    "avg_ride_min": _round_opt(g["avg_ride_min"].mean(), 0),
                    "longest_ride_min": _round_opt(g["longest_ride_min"].mean(), 0),
                    "avg_if": _round_opt(g["avg_if"].mean(), 2),
                    "pwr_z2_pct": _round_opt(g["pwr_z2_pct"].mean(), 1),
                    "pwr_z3_pct": _round_opt(g["pwr_z3_pct"].mean(), 1),
                    "pwr_z4_pct": _round_opt(g["pwr_z4_pct"].mean(), 1),
                    "pwr_z5_plus_pct": _round_opt(g["pwr_z5_plus_pct"].mean(), 1),
                    "hiit_surges_per_week": _round_opt(g["hiit_surges_per_week"].mean(), 1),
                    "ctl_ramp_per_week": _round_opt(g["ctl_ramp_per_week"].mean(), 1),
                    "mean_tsb": _round_opt(g["mean_tsb"].mean(), 1),
                }

            block_comparison = {
                "ranked_by": metric_col,
                "top_gain_blocks_q75": _summarize_group(top_grp),
                "maintenance_blocks_mid50": _summarize_group(mid_grp) if not mid_grp.empty else None,
                "plateau_or_decline_blocks_q25": _summarize_group(low_grp),
            }

            # Pick non-overlapping concrete case studies (separated by >= 4 weeks)
            def _pick_distinct(sorted_df: pd.DataFrame, max_items: int) -> list[dict[str, Any]]:
                picked: list[dict[str, Any]] = []
                used_weeks: list[int] = []
                for _, row in sorted_df.iterrows():
                    wk = int(row["week_idx"])
                    if any(abs(wk - u) < 4 for u in used_weeks):
                        continue
                    used_weeks.append(wk)
                    picked.append(
                        {
                            "period": f"{row['block_start']} to {row['block_end']}",
                            "base_eftp_w": _round_opt(row["base_eftp_w"], 0),
                            "subsequent_peak_eftp_w": _round_opt(row["future_peak_eftp_w"], 0),
                            "delta_eftp_w": _round_opt(row["delta_eftp_w"], 1),
                            "delta_ef": _round_opt(row["delta_ef"], 3),
                            "weekly_hours": _round_opt(row["weekly_hours"], 1),
                            "weekly_rides": _round_opt(row["weekly_rides"], 1),
                            "weekly_tss": _round_opt(row["weekly_tss"], 0),
                            "pwr_z2_pct": _round_opt(row["pwr_z2_pct"], 1),
                            "pwr_z3_pct": _round_opt(row["pwr_z3_pct"], 1),
                            "pwr_z4_pct": _round_opt(row["pwr_z4_pct"], 1),
                            "pwr_z5_plus_pct": _round_opt(row["pwr_z5_plus_pct"], 1),
                            "hiit_surges_per_week": _round_opt(row["hiit_surges_per_week"], 1),
                            "ctl_end": _round_opt(row["ctl_end"], 1),
                            "mean_tsb": _round_opt(row["mean_tsb"], 1),
                            "sample_rides": row["sample_rides"][:5],
                        }
                    )
                    if len(picked) >= max_items:
                        break
                return picked

            breakthrough_blocks = _pick_distinct(valid_b.sort_values(metric_col, ascending=False), 4)
            plateau_blocks = _pick_distinct(valid_b.sort_values(metric_col, ascending=True), 3)

    # Peak Performance Readiness (TSB & CTL on the athlete's best 20-min and 5-min power efforts)
    pr_readiness: dict[str, Any] = {}
    for col, label in [("peak_20m_w", "top_20m_efforts"), ("peak_5m_w", "top_5m_efforts")]:
        sub = df.dropna(subset=[col]).sort_values(col, ascending=False).head(8)
        if not sub.empty:
            pr_readiness[label] = {
                "count": int(len(sub)),
                "median_tsb": _round_opt(sub["tsb"].median(), 1),
                "tsb_range": [_round_opt(sub["tsb"].min(), 1), _round_opt(sub["tsb"].max(), 1)],
                "median_ctl": _round_opt(sub["ctl"].median(), 1),
                "top_efforts": [
                    {
                        "date": str(r["activity_date_iso"]),
                        "name": str(r["Activity Name"] or ""),
                        "watts": _round_opt(r[col], 1),
                        "w_per_kg": _round_opt(float(r[col]) / weight, 2),
                        "ctl": _round_opt(r["ctl"], 1),
                        "tsb": _round_opt(r["tsb"], 1),
                    }
                    for _, r in sub.head(5).iterrows()
                ],
            }

    # Durability: aerobic decoupling by ride duration bucket
    decoupling_by_duration: list[dict[str, Any]] = []
    dec_df = df.dropna(subset=["aerobic_decoupling_pct"])
    if not dec_df.empty:
        buckets = [
            ("<45 min", 0, 45),
            ("45-75 min", 45, 75),
            ("75-120 min", 75, 120),
            ("120+ min", 120, 9999),
        ]
        for label, lo, hi in buckets:
            sub = dec_df[(dec_df["duration_min"] >= lo) & (dec_df["duration_min"] < hi)]
            if len(sub) >= 3:
                decoupling_by_duration.append(
                    {
                        "duration_bucket": label,
                        "rides": int(len(sub)),
                        "median_decoupling_pct": _round_opt(sub["aerobic_decoupling_pct"].median(), 1),
                        "pct_rides_under_5pct_drift": _round_opt((sub["aerobic_decoupling_pct"] <= 5.0).mean() * 100.0, 0),
                    }
                )

    # Schedule habits: day-of-week distribution
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df["dow"] = df["date"].dt.weekday
    day_of_week: list[dict[str, Any]] = []
    for idx_d, name in enumerate(dow_names):
        sub = df[df["dow"] == idx_d]
        day_of_week.append(
            {
                "day": name,
                "rides": int(len(sub)),
                "pct_of_rides": round(len(sub) / max(1, len(df)) * 100.0, 1),
                "avg_duration_min": _round_opt(sub["duration_min"].mean(), 0),
                "avg_tss": _round_opt(sub["tss"].mean(), 0),
            }
        )

    # Career vs last 90 days zone distribution
    def _zone_profile(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {}
        return {
            "rides": int(len(sub)),
            "avg_rides_per_week": _round_opt(
                len(sub) / max(1.0, ((sub["date"].max() - sub["date"].min()).days + 1) / 7.0), 1
            ),
            "avg_hours_per_week": _round_opt(
                sub["duration_hr"].sum() / max(1.0, ((sub["date"].max() - sub["date"].min()).days + 1) / 7.0), 1
            ),
            "avg_ride_min": _round_opt(sub["duration_min"].mean(), 0),
            "pwr_z1_pct": _round_opt(sub["pwr_z1_pct"].mean(), 1),
            "pwr_z2_pct": _round_opt(sub["pwr_z2_pct"].mean(), 1),
            "pwr_z3_pct": _round_opt(sub["pwr_z3_pct"].mean(), 1),
            "pwr_z4_pct": _round_opt(sub["pwr_z4_pct"].mean(), 1),
            "pwr_z5_plus_pct": _round_opt(sub["pwr_z5_plus_pct"].mean(), 1),
            "avg_hiit_surges_per_ride": _round_opt(sub["hiit_surges_count"].mean(), 1),
            "avg_ef": _round_opt(sub["ef"].mean(), 2),
        }

    # Monthly trajectory (last 24 active months)
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    monthly = []
    for ym, mdf in df.groupby("ym", sort=True):
        monthly.append(
            {
                "month": str(ym),
                "rides": int(len(mdf)),
                "hours": _round_opt(mdf["duration_hr"].sum(), 1),
                "tss": _round_opt(mdf["tss"].sum(), 0),
                "end_eftp_w": _round_opt(mdf["effective_ftp"].dropna().iloc[-1], 0)
                if mdf["effective_ftp"].notna().any()
                else None,
                "best_5m_w": _round_opt(mdf["peak_5m_w"].max(), 0),
                "best_20m_w": _round_opt(mdf["peak_20m_w"].max(), 0),
                "avg_ef": _round_opt(mdf["ef"].mean(), 2),
            }
        )

    return {
        "has_data": True,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overview": overview,
        "training_blocks_analyzed": int(len(b_df)),
        "lag_correlations_training_vs_subsequent_gains": correlations,
        "gain_vs_plateau_block_comparison": block_comparison,
        "breakthrough_blocks": breakthrough_blocks,
        "plateau_or_decline_blocks": plateau_blocks,
        "peak_performance_tsb_profile": pr_readiness,
        "durability_decoupling_by_duration": decoupling_by_duration,
        "day_of_week_habits": day_of_week,
        "career_vs_recent_90d": {
            "career": _zone_profile(df),
            "recent_90d": _zone_profile(recent_90_df),
        },
        "monthly_trajectory_last_24m": monthly[-24:],
    }


def export_compact_rides_csv(max_rows: int = 1200) -> str:
    """
    Export a clean, compact ride-by-ride CSV from ``cycling.db`` enriched with daily
    CTL/ATL/TSB — ideal for attaching to Gemini ``code_execution`` or Free Web Chat
    (ChatGPT / Gemini / Claude Code Interpreter).
    """
    app_db.init_db()
    with closing(app_db.get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM activities
            WHERE activity_date_iso IS NOT NULL
            ORDER BY activity_date_iso ASC, "Activity ID" ASC
            """
        ).fetchall()

    if not rows:
        return ""

    df = pd.DataFrame([dict(r) for r in rows])
    if len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)

    load = app_db.compute_training_load()
    load_by_date = {
        str(item["date"]): item for item in (load.get("history") or []) if item.get("date")
    }

    moving = pd.to_numeric(df.get("Moving Time"), errors="coerce")
    elapsed = pd.to_numeric(df.get("Elapsed Time"), errors="coerce")
    dur_min = (moving.fillna(elapsed) / 60.0).round(1)

    def _neutralize_csv_formula(val: str) -> str:
        s = val.strip()
        if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
            return "'" + val
        return val

    out = pd.DataFrame(
        {
            "date": df["activity_date_iso"].astype(str),
            "name": (
                df["Activity Name"]
                .fillna("")
                .astype(str)
                .str.replace(",", " ", regex=False)
                .str.slice(0, 48)
                .map(_neutralize_csv_formula)
            ),
            "type": df["Activity Type"].fillna("").astype(str).map(_neutralize_csv_formula),
            "dur_min": dur_min,
            "dist_km": pd.to_numeric(df.get("Distance"), errors="coerce").round(1),
            "elev_m": pd.to_numeric(df.get("Elevation Gain"), errors="coerce").round(0),
            "avg_w": pd.to_numeric(df.get("Average Watts"), errors="coerce").round(0),
            "np_w": pd.to_numeric(df.get("normalized_power"), errors="coerce").round(0),
            "if": pd.to_numeric(df.get("intensity_factor"), errors="coerce").round(2),
            "vi": pd.to_numeric(df.get("variability_index"), errors="coerce").round(2),
            "tss": pd.to_numeric(df.get("tss"), errors="coerce").round(0),
            "avg_hr": pd.to_numeric(df.get("Average Heart Rate"), errors="coerce").round(0),
            "max_hr": pd.to_numeric(df.get("Max Heart Rate"), errors="coerce").round(0),
            "z1_pct": pd.to_numeric(df.get("pwr_z1_pct"), errors="coerce").round(1),
            "z2_pct": pd.to_numeric(df.get("pwr_z2_pct"), errors="coerce").round(1),
            "z3_pct": pd.to_numeric(df.get("pwr_z3_pct"), errors="coerce").round(1),
            "z4_pct": pd.to_numeric(df.get("pwr_z4_pct"), errors="coerce").round(1),
            "z5p_pct": pd.to_numeric(df.get("pwr_z5_plus_pct"), errors="coerce").round(1),
            "p1m_w": pd.to_numeric(df.get("peak_1m_w"), errors="coerce").round(0),
            "p5m_w": pd.to_numeric(df.get("peak_5m_w"), errors="coerce").round(0),
            "p20m_w": pd.to_numeric(df.get("peak_20m_w"), errors="coerce").round(0),
            "hiit_surges": pd.to_numeric(df.get("hiit_surges_count"), errors="coerce").round(0),
            "decoupling_pct": pd.to_numeric(df.get("aerobic_decoupling_pct"), errors="coerce").round(1),
            "climb_pct": pd.to_numeric(df.get("climbing_time_pct"), errors="coerce").round(1),
            "eftp_w": pd.to_numeric(df.get("effective_ftp"), errors="coerce").round(0),
            "ctl": df["activity_date_iso"].map(lambda d: load_by_date.get(str(d), {}).get("ctl")),
            "atl": df["activity_date_iso"].map(lambda d: load_by_date.get(str(d), {}).get("atl")),
            "tsb": df["activity_date_iso"].map(lambda d: load_by_date.get(str(d), {}).get("tsb")),
        }
    )
    return out.to_csv(index=False)


def _format_compact_markdown_dossier(analytics: dict[str, Any]) -> str:
    """
    Render the statistical correlation dossier as ultra-compact Markdown tables (~3-4x fewer
    tokens than JSON) so Playbook generation fits comfortably inside strict free-tier TPM
    limits (e.g. Groq's 8,000 TPM limit) without losing any analytical findings.
    """
    ov = analytics.get("overview") or {}
    lines: list[str] = [
        "### Athlete & Archive Overview",
        (
            f"- Athlete: {ov.get('athlete_name')} ({ov.get('weight_kg')} kg) | "
            f"Span: {ov.get('first_ride_date')} to {ov.get('last_ride_date')} "
            f"({ov.get('total_rides')} rides, {ov.get('rides_with_power')} w/ power, {ov.get('total_hours')} h, "
            f"{ov.get('total_distance_km')} km, {ov.get('total_elevation_m')} m elev)"
        ),
        (
            f"- Current eFTP: {ov.get('current_eftp_w')} W ({ov.get('current_eftp_wkg')} W/kg) | "
            f"All-Time Peak eFTP: {ov.get('all_time_peak_eftp_w')} W ({ov.get('all_time_peak_eftp_wkg')} W/kg on {ov.get('all_time_peak_eftp_date')}) | "
            f"Lowest eFTP: {ov.get('lowest_eftp_w')} W | Max HR (365d): {ov.get('effective_max_hr')} bpm | "
            f"Current CTL/ATL/TSB: {ov.get('current_ctl')}/{ov.get('current_atl')}/{ov.get('current_tsb')} | "
            f"4-week blocks analysed: {analytics.get('training_blocks_analyzed', 0)}"
        ),
    ]

    def _fmt_peaks(label: str, peaks: dict[str, Any]) -> str:
        parts = []
        for dur, key in (("1m", "peak_1m"), ("5m", "peak_5m"), ("20m", "peak_20m")):
            p = (peaks or {}).get(key)
            if p:
                parts.append(f"{dur}: {p['watts']}W ({p['w_per_kg']} W/kg, {p['date']})")
        return f"- {label}: " + (" | ".join(parts) if parts else "n/a")

    lines.append(_fmt_peaks("All-Time Peaks", ov.get("all_time_peaks") or {}))
    lines.append(_fmt_peaks("Recent 90d Peaks", ov.get("recent_90d_peaks") or {}))

    # Lag-adjusted correlations
    corrs = analytics.get("lag_correlations_training_vs_subsequent_gains") or {}
    if corrs:
        lines.append("\n### Lag-Adjusted Correlations (4-Week Training Inputs -> Subsequent 2-6 Week Performance)")
        for out_label, items in corrs.items():
            top = items[:6]
            if not top:
                continue
            lines.append(f"**{out_label}:**")
            lines.append("| Training Lever | n | Pearson r | Spearman rho |")
            lines.append("|---|---:|---:|---:|")
            for it in top:
                lines.append(f"| {it['feature']} | {it['n']} | {it['pearson_r']:+.3f} | {it['spearman_rho']:+.3f} |")

    # Gain vs Plateau comparison
    comp = analytics.get("gain_vs_plateau_block_comparison") or {}
    if comp.get("top_gain_blocks_q75") and comp.get("plateau_or_decline_blocks_q25"):
        tg = comp["top_gain_blocks_q75"]
        mg = comp.get("maintenance_blocks_mid50") or {}
        lg = comp["plateau_or_decline_blocks_q25"]
        lines.append(f"\n### Gain vs. Plateau 4-Week Blocks (ranked by {comp.get('ranked_by')})")
        lines.append("| Metric | Top 25% Gains | Middle 50% | Bottom 25% Plateau/Drop |")
        lines.append("|---|---:|---:|---:|")
        fields = [
            ("Blocks (n)", "block_count"),
            ("Subseq d_eFTP (W)", "avg_delta_eftp_w"),
            ("Subseq d_EF", "avg_delta_ef"),
            ("Hrs/wk", "weekly_hours"),
            ("Rides/wk", "weekly_rides"),
            ("TSS/wk", "weekly_tss"),
            ("Rest days/wk", "rest_days_per_week"),
            ("Avg/Longest ride (m)", None),
            ("Avg IF", "avg_if"),
            ("Z2 / Z3 / Z4 / Z5+ %", None),
            ("HIIT surges/wk", "hiit_surges_per_week"),
            ("CTL ramp/wk", "ctl_ramp_per_week"),
            ("Mean TSB", "mean_tsb"),
        ]
        for lbl, key in fields:
            if key is not None:
                lines.append(f"| {lbl} | {tg.get(key)} | {mg.get(key, '-')} | {lg.get(key)} |")
            elif lbl.startswith("Avg/Longest"):
                lines.append(
                    f"| {lbl} | {tg.get('avg_ride_min')}/{tg.get('longest_ride_min')} "
                    f"| {mg.get('avg_ride_min', '-')}/{mg.get('longest_ride_min', '-')} "
                    f"| {lg.get('avg_ride_min')}/{lg.get('longest_ride_min')} |"
                )
            else:
                def _z(g: dict[str, Any]) -> str:
                    if not g:
                        return "-"
                    return f"{g.get('pwr_z2_pct')}/{g.get('pwr_z3_pct')}/{g.get('pwr_z4_pct')}/{g.get('pwr_z5_plus_pct')}"
                lines.append(f"| {lbl} | {_z(tg)} | {_z(mg)} | {_z(lg)} |")

    # Named Breakthrough & Plateau Case Studies
    def _add_cases(title: str, items: list[dict[str, Any]], limit: int) -> None:
        if not items:
            return
        lines.append(f"\n### {title}")
        for b in items[:limit]:
            rides = ", ".join((b.get("sample_rides") or [])[:3])
            lines.append(
                f"- **{b['period']}**: eFTP {b.get('base_eftp_w')}->{b.get('subsequent_peak_eftp_w')}W "
                f"(d={b.get('delta_eftp_w')}W, dEF={b.get('delta_ef')}) | {b.get('weekly_hours')}h/wk, "
                f"{b.get('weekly_rides')} rides/wk, {b.get('weekly_tss')} TSS/wk | "
                f"Z2/3/4/5+={b.get('pwr_z2_pct')}/{b.get('pwr_z3_pct')}/{b.get('pwr_z4_pct')}/{b.get('pwr_z5_plus_pct')}% | "
                f"Surges {b.get('hiit_surges_per_week')}/wk, CTL {b.get('ctl_end')}, TSB {b.get('mean_tsb')} | Rides: {rides}"
            )

    _add_cases("Top Historical Breakthrough Blocks", analytics.get("breakthrough_blocks") or [], 3)
    _add_cases("Notable Plateau / Regression Blocks", analytics.get("plateau_or_decline_blocks") or [], 2)

    # Peak Performance TSB Readiness
    pr = analytics.get("peak_performance_tsb_profile") or {}
    if pr:
        lines.append("\n### Peak Performance Freshness (TSB at All-Time PRs)")
        for key, lbl in (("top_20m_efforts", "Top 20m PRs"), ("top_5m_efforts", "Top 5m PRs")):
            info = pr.get(key)
            if not info:
                continue
            top_e = "; ".join(
                f"{e['date']} {e['watts']}W ({e['w_per_kg']}W/kg, CTL {e['ctl']}, TSB {e['tsb']})"
                for e in (info.get("top_efforts") or [])[:3]
            )
            lines.append(
                f"- {lbl} (n={info['count']}): median TSB {info['median_tsb']} "
                f"(range {info['tsb_range']}), median CTL {info['median_ctl']} | Best: {top_e}"
            )

    # Durability & Day-of-Week Habits
    dec = analytics.get("durability_decoupling_by_duration") or []
    if dec:
        lines.append("\n### Aerobic Durability (Decoupling by Ride Duration)")
        lines.append(
            " | ".join(
                f"{d['duration_bucket']}: med {d['median_decoupling_pct']}% ({d['pct_rides_under_5pct_drift']}% <=5%, n={d['rides']})"
                for d in dec
            )
        )

    dow = analytics.get("day_of_week_habits") or []
    if dow:
        lines.append("\n### Day-of-Week Habits")
        lines.append(
            " | ".join(
                f"{d['day']}: {d['pct_of_rides']}% ({d['avg_duration_min']}m, {d['avg_tss']} TSS)"
                for d in dow
            )
        )

    cvr = analytics.get("career_vs_recent_90d") or {}
    if cvr.get("career") and cvr.get("recent_90d"):
        c, r90 = cvr["career"], cvr["recent_90d"]
        lines.append("\n### Career vs. Last 90 Days")
        lines.append(
            f"- Career: {c.get('avg_hours_per_week')}h/wk, {c.get('avg_rides_per_week')} rides/wk, "
            f"Z2/3/4/5+={c.get('pwr_z2_pct')}/{c.get('pwr_z3_pct')}/{c.get('pwr_z4_pct')}/{c.get('pwr_z5_plus_pct')}%, "
            f"surges {c.get('avg_hiit_surges_per_ride')}/ride, EF {c.get('avg_ef')}"
        )
        lines.append(
            f"- Last 90d: {r90.get('avg_hours_per_week')}h/wk, {r90.get('avg_rides_per_week')} rides/wk, "
            f"Z2/3/4/5+={r90.get('pwr_z2_pct')}/{r90.get('pwr_z3_pct')}/{r90.get('pwr_z4_pct')}/{r90.get('pwr_z5_plus_pct')}%, "
            f"surges {r90.get('avg_hiit_surges_per_ride')}/ride, EF {r90.get('avg_ef')}"
        )

    monthly = (analytics.get("monthly_trajectory_last_24m") or [])[-12:]
    if monthly:
        lines.append("\n### Last 12 Active Months")
        lines.append("| Month | Rides | Hrs | TSS | eFTP | 5m | 20m | EF |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in monthly:
            lines.append(
                f"| {m['month']} | {m['rides']} | {m['hours']} | {m['tss']} | "
                f"{m['end_eftp_w']} | {m['best_5m_w']} | {m['best_20m_w']} | {m['avg_ef']} |"
            )

    return "\n".join(lines)


def build_playbook_prompt(
    analytics: dict[str, Any],
    *,
    compact: bool = False,
    rides_csv: str | None = None,
    code_execution_hint: bool = False,
) -> str:
    """Build the dedicated correlation-analysis prompt from the computed archive dossier."""
    ov = analytics.get("overview", {})
    name = ov.get("athlete_name") or "this athlete"

    if compact:
        dossier_block = _format_compact_markdown_dossier(analytics)
    else:
        dossier_json = json.dumps(analytics, indent=2, default=str)
        dossier_block = f"### Historical Archive Statistical Dossier (JSON)\n```json\n{dossier_json}\n```"

    code_exec_block = ""
    if code_execution_hint:
        code_exec_block = (
            "\n**Code Execution Instructions:** You have Python code execution available! "
            "In addition to the pre-computed correlation dossier below, use Python (`pandas` / `numpy`) "
            "to inspect the ride-by-ride CSV data and test deeper athlete-specific hypotheses — such as:\n"
            "- Comparing ride styles (e.g., Zwift races / high-VI group rides vs. structured ERG intervals vs. steady Z2 endurance)\n"
            "- Checking consistency streaks (consecutive active weeks vs. gaps) and multi-variable effects on eFTP and Efficiency Factor (NP / Avg HR)\n"
            "- Identifying seasonal patterns or diminishing-return thresholds in weekly TSS / hours\n"
            "Verify every statistic with Python before citing it in the final Playbook.\n"
        )

    csv_section = ""
    if rides_csv:
        csv_section = f"\n---\n### Ride-by-Ride Historical CSV (For Python Code Execution Analysis)\n```csv\n{rides_csv.strip()}\n```\n"

    return f"""Please analyse the complete historical cycling dataset below for **{name}** and write their
**Personal Cycling Playbook** (`playbook.md`).

Your core mission is to uncover **what specific training patterns historically preceded subsequent
improvements in performance** (higher rolling eFTP, stronger 5-min and 20-min power peaks, and better
aerobic Efficiency Factor / lower decoupling) versus what led to plateaus, stagnation, or fatigue for
**this specific athlete**.{code_exec_block}

Write the playbook in clean, engaging Markdown with these exact sections:

# Personal Cycling Playbook — {name}

## 1. Athlete Profile & Physiology Snapshot
- Summarize their archive span, ride volume, current vs all-time peak eFTP (Watts and W/kg), Max HR, and power curve shape (1m / 5m / 20m strengths and limiters — e.g. punchy/anaerobic vs aerobic diesel vs all-rounder).
- Include a compact Markdown benchmark table.

## 2. What Actually Makes You Faster (Correlation Findings)
- Analyse the lag-adjusted correlations and the **Top Gain Blocks vs. Plateau/Decline Blocks** table.
- Clearly explain which training levers show the strongest positive link to subsequent fitness gains for {name} (e.g., weekly hours, ride frequency, Z2 volume, sweet-spot/Z3, threshold/Z4, VO2/HIIT surges, climbing, CTL ramp rate, rest days).
- Highlight any training traps or diminishing returns visible in their plateau/decline blocks (e.g., too much grey-zone intensity, excessive CTL ramp, insufficient recovery, or consistency drops).
- Note confidence levels honestly based on sample size (`training_blocks_analyzed` and `n`).

## 3. Case Studies From Your Own Archive (Breakthroughs vs. Plateaus)
- Walk through 2–3 of their real historical **Breakthrough Blocks** (exact dates, eFTP jump, weekly hours, zone mix, and key ride types) and explain *why* they worked.
- Contrast with 1–2 **Plateau / Dip Blocks** and what lesson to take forward.

## 4. Optimal Intensity Distribution & Workout Design
- Translate their data into a recommended weekly intensity split (e.g., polarized vs pyramidal vs sweet-spot emphasis) and preferred session types (including Zwift workout styles that fit their responder profile).

## 5. Volume Ceiling, Schedule & Peak Readiness (Your Sweet-Spot TSB Window)
- Highlight their natural day-of-week riding rhythm and typical session length.
- Summarize their **Peak Performance TSB Profile** (what freshness/TSB window they hit their all-time 5m/20m PRs at) and recommended pre-event taper strategy.

## 6. Aerobic Durability & Efficiency Insights
- Interpret their aerobic decoupling across ride durations and EF trends — where does durability hold up, and where does it start to drift?

## 7. Actionable Coaching Rules (AI Coach Directives)
- Provide 6–10 crisp, numbered, personalized rules that the AI Cycling Coach should follow whenever prescribing daily workouts, building multi-week plans, or designing Zwift `.zwo` sessions for {name}.

---
{dossier_block}
{csv_section}"""


def build_clipboard_playbook_prompt() -> dict[str, Any]:
    """Build a standalone copy-paste Playbook prompt for zero-API-key Free Web Chat users."""
    cfg = desktop_settings.apply_settings_to_runtime()
    analytics = compute_archive_analytics(
        athlete_name=str(cfg.get("athlete_name") or "Athlete"),
        weight_kg=float(cfg.get("weight_kg") or 75.0),
    )
    if not analytics.get("has_data"):
        raise ValueError(
            "No cycling activities found in your local database yet. "
            "Import your unzipped Zwift archive or sync from Intervals.icu first."
        )
    body = build_playbook_prompt(analytics, compact=False, code_execution_hint=True)
    full_prompt = (
        f"{PLAYBOOK_SYSTEM_INSTRUCTION.strip()}\n\n"
        "*(Tip: If I attached `cycling_archive.csv` alongside this prompt, load it with Python / "
        "Code Interpreter to perform deeper exploratory analysis on top of the pre-computed dossier below.)*\n\n"
        f"---\n\n{body}"
    )
    ov = analytics["overview"]
    return {
        "prompt": full_prompt,
        "rides_analyzed": ov["total_rides"],
        "blocks_analyzed": analytics["training_blocks_analyzed"],
    }


def generate_playbook(
    api_key: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """
    Compute the athlete's historical correlation dossier, call the configured AI provider
    (Gemini with ``code_execution`` + ride CSV, Groq with ultra-compact Markdown dossier
    sized for 8,000 TPM free tier, OpenRouter, or Custom/Ollama) with retry/fallback to
    synthesize ``playbook.md``, save it to ``PLAYBOOK_PATH``, and return metadata + text.
    """
    from desktop import gemini_coach

    cfg = desktop_settings.apply_settings_to_runtime()
    resolved_provider = (provider or cfg.get("ai_provider") or desktop_settings.DEFAULT_PROVIDER_ID).strip().lower()
    if resolved_provider == "web_only":
        raise ValueError(
            "You are in Free Web Chat Mode. Click 'Export CSV' + 'Copy Prompt', paste into "
            "free Gemini/ChatGPT/Claude, then click 'Edit / Paste' to save the Playbook here!"
        )

    analytics = compute_archive_analytics(
        athlete_name=str(cfg.get("athlete_name") or "Athlete"),
        weight_kg=float(cfg.get("weight_kg") or 75.0),
    )
    if not analytics.get("has_data"):
        raise ValueError(
            "No cycling activities found in your local database yet. "
            "Import your unzipped Zwift archive or sync from Intervals.icu first."
        )

    active_model = (model or cfg.get("playbook_model") or cfg.get("ai_model") or "").strip()
    # Enable server-side code execution only on Gemini (1M context); Groq's 8,000 TPM free
    # tier performs best using our pre-computed Python correlation dossier directly.
    use_code_exec = resolved_provider == "gemini"
    use_compact = resolved_provider in ("groq", "openrouter", "custom")
    rides_csv = export_compact_rides_csv(max_rows=600) if use_code_exec else None
    prompt = build_playbook_prompt(
        analytics,
        compact=use_compact,
        rides_csv=rides_csv,
        code_execution_hint=use_code_exec,
    )

    playbook_text, used_provider, used_model = gemini_coach.generate_text_once(
        PLAYBOOK_SYSTEM_INSTRUCTION,
        prompt,
        provider=resolved_provider,
        model=active_model or None,
        api_key=api_key,
        enable_code_execution=use_code_exec,
    )

    ov = analytics["overview"]
    code_note = " with Python code execution" if (use_code_exec and used_provider == "gemini") else ""
    footer = (
        f"\n\n---\n"
        f"*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')} using {used_provider}/{used_model}{code_note} "
        f"from {ov['total_rides']} rides ({ov['first_ride_date']} to {ov['last_ride_date']}, "
        f"{analytics['training_blocks_analyzed']} rolling 4-week blocks analysed; weight {ov['weight_kg']} kg).*\n"
    )
    if "Generated on " not in playbook_text[-300:]:
        playbook_text = playbook_text + footer

    playbook_path: Path = app_config.PLAYBOOK_PATH
    playbook_path.parent.mkdir(parents=True, exist_ok=True)
    playbook_path.write_text(playbook_text, encoding="utf-8")

    return {
        "saved": True,
        "path": str(playbook_path),
        "provider": used_provider,
        "model": used_model,
        "code_execution_used": bool(use_code_exec and used_provider == "gemini"),
        "rides_analyzed": ov["total_rides"],
        "blocks_analyzed": analytics["training_blocks_analyzed"],
        "playbook_markdown": playbook_text,
        "analytics_summary": {
            "overview": ov,
            "training_blocks_analyzed": analytics["training_blocks_analyzed"],
            "gain_vs_plateau_block_comparison": analytics["gain_vs_plateau_block_comparison"],
        },
    }
