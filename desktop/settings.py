"""User profile & configuration persistence for the standalone Windows desktop app.

Stores all user settings, SQLite DB, playbook, and staged workouts under
``%APPDATA%\\CyclingCoach`` (or ``CYCLING_COACH_DATA_DIR`` when overridden) and
synchronizes runtime values into ``src.config`` and ``analyse-activities.py``
without modifying any files used by the Docker deployment.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Available Gemini models (current generation only — never legacy 2.5/2.0/1.5)
AVAILABLE_MODELS: list[dict[str, str]] = [
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon (Recommended)",
        "description": "Frontier-level coaching intelligence with fast responses",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen (Fast & Balanced)",
        "description": "Fast, cost-effective daily coaching and tool calling",
    },
    {
        "id": "gemini-4-carbon",
        "label": "Gemini 4 Carbon (Deepest Reasoning)",
        "description": "Maximum analytical depth for complex plans and playbook analysis",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite (Lowest Cost)",
        "description": "Ultra-fast, lowest-cost option for quick questions",
    },
]

DEFAULT_MODEL_ID = "gemini-4-neon"

DEFAULT_SETTINGS: dict[str, Any] = {
    "setup_complete": False,
    "athlete_name": "",
    "weight_kg": 75.0,
    "ftp": 200,
    "max_hr": 185,
    "gemini_api_key": "",
    "gemini_model": DEFAULT_MODEL_ID,
    "playbook_model": DEFAULT_MODEL_ID,
    "intervals_api_key": "",
    "intervals_athlete_id": "0",
    "zwift_id": "",
    "zwift_workouts_dir": "",
    "last_archive_dir": "",
    "auto_sync_on_startup": True,
}

_ANALYSE_MODULE: Any | None = None


def get_bundle_root() -> Path:
    """Return the root directory containing ``src/``, ``analyse-activities.py``, and ``desktop/``."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def get_static_dir() -> Path:
    """Return the path to the desktop static web UI assets."""
    return get_bundle_root() / "desktop" / "static"


def get_data_dir() -> Path:
    """Resolve the persistent per-user data directory on Windows (or override via env var)."""
    override = os.getenv("CYCLING_COACH_DATA_DIR", "").strip()
    if override:
        base = Path(override).expanduser()
    elif os.name == "nt":
        appdata = os.getenv("APPDATA", "").strip()
        base = (Path(appdata) / "CyclingCoach") if appdata else (Path.home() / "AppData" / "Roaming" / "CyclingCoach")
    else:
        base = Path.home() / ".cycling_coach"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_config_path() -> Path:
    """Return path to ``config.json`` inside the user data directory."""
    return get_data_dir() / "config.json"


def _slugify_rider(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", (name or "").strip().lower()).strip("_")
    return cleaned or "athlete"


def load_settings() -> dict[str, Any]:
    """Load persisted settings merged with defaults."""
    cfg_path = get_config_path()
    settings = dict(DEFAULT_SETTINGS)
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                settings.update(loaded)
        except Exception:
            pass

    # Sanitize numeric and model fields
    try:
        settings["weight_kg"] = max(30.0, min(250.0, float(settings.get("weight_kg") or 75.0)))
    except (TypeError, ValueError):
        settings["weight_kg"] = 75.0
    try:
        settings["ftp"] = max(50, min(600, int(round(float(settings.get("ftp") or 200)))))
    except (TypeError, ValueError):
        settings["ftp"] = 200
    try:
        settings["max_hr"] = max(120, min(230, int(round(float(settings.get("max_hr") or 185)))))
    except (TypeError, ValueError):
        settings["max_hr"] = 185

    valid_ids = {m["id"] for m in AVAILABLE_MODELS}
    if settings.get("gemini_model") not in valid_ids:
        settings["gemini_model"] = DEFAULT_MODEL_ID
    if settings.get("playbook_model") not in valid_ids:
        settings["playbook_model"] = DEFAULT_MODEL_ID

    settings["intervals_athlete_id"] = str(settings.get("intervals_athlete_id") or "0").strip() or "0"
    settings["zwift_id"] = re.sub(r"\D+", "", str(settings.get("zwift_id") or "").strip())
    settings["auto_sync_on_startup"] = bool(settings.get("auto_sync_on_startup", True))
    return settings


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge ``updates`` into ``config.json``, save atomically, and apply to runtime."""
    current = load_settings()
    for key, val in updates.items():
        if key in DEFAULT_SETTINGS:
            current[key] = val

    # Re-run sanitization via round-trip
    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    tmp_path.replace(cfg_path)

    cleaned = load_settings()
    apply_settings_to_runtime(cleaned)
    return cleaned


def apply_settings_to_runtime(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Push user settings into env vars, ``src.config``, and ``analyse-activities.py``."""
    cfg = settings if settings is not None else load_settings()
    data_dir = get_data_dir()
    db_path = data_dir / "cycling.db"
    csv_path = data_dir / "enriched_activities.csv"
    playbook_path = data_dir / "playbook.md"
    token_file = data_dir / ".strava_tokens.json"
    workouts_dir = data_dir / "zwift_workouts"
    workouts_dir.mkdir(parents=True, exist_ok=True)
    rider_slug = _slugify_rider(str(cfg.get("athlete_name") or "athlete"))

    os.environ["DATA_DIR"] = str(data_dir)
    os.environ["DB_PATH"] = str(db_path)
    os.environ["CSV_PATH"] = str(csv_path)
    os.environ["PLAYBOOK_PATH"] = str(playbook_path)
    os.environ["TOKEN_FILE"] = str(token_file)
    os.environ["ZWIFT_WORKOUTS_DIR"] = str(workouts_dir)
    os.environ["RIDER_NAME"] = rider_slug
    os.environ["FTP"] = str(cfg["ftp"])
    os.environ["MAX_HR"] = str(cfg["max_hr"])
    os.environ["INTERVALS_API_KEY"] = str(cfg.get("intervals_api_key") or "")
    os.environ["INTERVALS_ATHLETE_ID"] = str(cfg.get("intervals_athlete_id") or "0")
    os.environ["GEMINI_API_KEY"] = str(cfg.get("gemini_api_key") or "")
    os.environ["SYNC_SOURCE"] = "intervals" if cfg.get("intervals_api_key") else "none"

    # Update already-imported src.config attributes dynamically
    if "src.config" in sys.modules:
        src_config = sys.modules["src.config"]
        src_config.DATA_DIR = data_dir
        src_config.STRAVA_DIR = data_dir / "strava_export"
        src_config.DB_PATH = db_path
        src_config.CSV_PATH = csv_path
        src_config.PLAYBOOK_PATH = playbook_path
        src_config.TOKEN_FILE = token_file
        src_config.ZWIFT_WORKOUTS_DIR = workouts_dir
        src_config.RIDER_NAME = rider_slug
        src_config.DEFAULT_FTP = int(cfg["ftp"])
        src_config.FTP = int(cfg["ftp"])
        src_config.DEFAULT_MAX_HR = int(cfg["max_hr"])
        src_config.MAX_HR = int(cfg["max_hr"])
        src_config.INTERVALS_API_KEY = str(cfg.get("intervals_api_key") or "")
        src_config.INTERVALS_ATHLETE_ID = str(cfg.get("intervals_athlete_id") or "0")
        src_config.GEMINI_API_KEY = str(cfg.get("gemini_api_key") or "")
        src_config.SYNC_SOURCE = "intervals" if cfg.get("intervals_api_key") else "none"

    # Update cached module globals in analyse-activities.py if loaded
    if _ANALYSE_MODULE is not None:
        _sync_analyse_module_globals(_ANALYSE_MODULE, cfg, data_dir)

    return cfg


def _sync_analyse_module_globals(mod: Any, cfg: dict[str, Any], data_dir: Path) -> None:
    mod.DEFAULT_FTP = int(cfg["ftp"])
    mod.DEFAULT_MAX_HR = int(cfg["max_hr"])
    mod.STRAVA_DIR = data_dir / "strava_export"
    mod.OUTPUT_CSV = data_dir / "enriched_activities.csv"
    mod.TOKEN_FILE = data_dir / ".strava_tokens.json"
    mod.INTERVALS_API_KEY = str(cfg.get("intervals_api_key") or "")
    mod.INTERVALS_ATHLETE_ID = str(cfg.get("intervals_athlete_id") or "0")


def load_analyse_module() -> Any:
    """Dynamically load ``analyse-activities.py`` with current desktop runtime settings applied."""
    global _ANALYSE_MODULE
    cfg = apply_settings_to_runtime()

    if _ANALYSE_MODULE is not None:
        _sync_analyse_module_globals(_ANALYSE_MODULE, cfg, get_data_dir())
        return _ANALYSE_MODULE

    bundle_root = get_bundle_root()
    if str(bundle_root) not in sys.path:
        sys.path.insert(0, str(bundle_root))

    script_path = bundle_root / "analyse-activities.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Could not find analyse-activities.py at {script_path}")

    spec = importlib.util.spec_from_file_location("analyse_activities_desktop", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {script_path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _sync_analyse_module_globals(mod, cfg, get_data_dir())
    _ANALYSE_MODULE = mod
    return mod


def public_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a frontend-safe view of settings (including masked API key hints)."""
    cfg = dict(settings if settings is not None else load_settings())
    g_key = str(cfg.get("gemini_api_key") or "")
    i_key = str(cfg.get("intervals_api_key") or "")
    cfg["has_gemini_api_key"] = bool(g_key)
    cfg["has_intervals_api_key"] = bool(i_key)
    cfg["gemini_api_key_masked"] = f"{g_key[:6]}...{g_key[-4:]}" if len(g_key) >= 12 else ("••••" if g_key else "")
    cfg["intervals_api_key_masked"] = f"{i_key[:4]}...{i_key[-4:]}" if len(i_key) >= 10 else ("••••" if i_key else "")
    cfg["data_dir"] = str(get_data_dir())
    cfg["available_models"] = AVAILABLE_MODELS
    return cfg
