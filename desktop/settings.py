"""User profile & configuration persistence for the standalone Windows desktop app.

Stores all user settings, SQLite DB, playbook, and staged workouts under
``%APPDATA%\\CyclingCoach`` (or ``CYCLING_COACH_DATA_DIR`` when overridden) and
synchronizes runtime values into ``src.config`` and ``analyse-activities.py``
without modifying any files used by the Docker deployment.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

from desktop import zwift_detect

logger = logging.getLogger(__name__)

_SECRET_FIELDS: tuple[str, ...] = (
    "groq_api_key",
    "gemini_api_key",
    "openrouter_api_key",
    "custom_api_key",
    "intervals_api_key",
)
_DPAPI_PREFIX = "dpapi:"

# Multi-provider AI catalog (tailored for non-technical friends: free options + zero-key web mode)
AI_PROVIDERS: list[dict[str, Any]] = [
    {
        "id": "groq",
        "name": "Groq (Free, No Credit Card — Recommended to Start)",
        "short_name": "Groq",
        "requires_key": True,
        "key_field": "groq_api_key",
        "key_placeholder": "Paste your Groq API key (starts with gsk_...)",
        "signup_url": "https://console.groq.com/keys",
        "signup_label": "Get Free Groq Key ↗",
        "base_url": "https://api.groq.com/openai/v1",
        "help": (
            "Best completely free built-in chat option — quick signup with no credit card and very fast replies. "
            "Pick GPT-OSS 120B for smartest coaching, Qwen 3.8 27B for balanced speed, or GPT-OSS 20B for the lightest free quota usage."
        ),
        "models": [
            {
                "id": "openai/gpt-oss-120b",
                "label": "GPT-OSS 120B (Recommended — Smartest Free Coach)",
                "description": "Best reasoning for training plans, ride analysis, and Zwift workouts on Groq's free tier.",
            },
            {
                "id": "qwen/qwen3.8-27b",
                "label": "Qwen 3.8 27B (Fast & Balanced — Free)",
                "description": "Strong, reliable all-rounder with fast responses and good tool use.",
            },
            {
                "id": "openai/gpt-oss-20b",
                "label": "GPT-OSS 20B (Ultra-Fast — Lightest Quota)",
                "description": "Fastest replies and lowest token usage if you chat frequently on the free tier.",
            },
        ],
    },
    {
        "id": "gemini",
        "name": "Google Gemini (Free Tier or Pay-As-You-Go)",
        "short_name": "Gemini",
        "requires_key": True,
        "key_field": "gemini_api_key",
        "key_placeholder": "Paste your Gemini API key (starts with AIza...)",
        "signup_url": "https://aistudio.google.com/apikey",
        "signup_label": "Get Gemini Key ↗",
        "base_url": "",
        "help": (
            "Huge memory window (1M tokens) and runs live Python code when analysing your Playbook. "
            "Hydrogen & Flash-Lite work on the free tier (can occasionally be busy); adding Pay-As-You-Go billing (~£1/month for personal use) unlocks Neon/Carbon with no busy limits."
        ),
        "models": [
            {
                "id": "gemini-4-hydrogen",
                "label": "Gemini 4 Hydrogen (Recommended — Works on Free Tier)",
                "description": "Best free-tier Gemini model: huge 1M memory, accurate Zwift XML, and Python code execution for your Playbook.",
            },
            {
                "id": "gemini-3.5-flash-lite",
                "label": "Gemini 3.5 Flash-Lite (Free Tier — Highest Quota)",
                "description": "Fastest and highest free-tier allowance — great if Hydrogen feels busy.",
            },
            {
                "id": "gemini-4-neon",
                "label": "Gemini 4 Neon (Paid / Pay-As-You-Go — Top All-Rounder)",
                "description": "Frontier coaching quality with fast replies (requires Google AI Studio Pay-As-You-Go billing).",
            },
            {
                "id": "gemini-4-carbon",
                "label": "Gemini 4 Carbon (Paid / Pay-As-You-Go — Deepest Reasoning)",
                "description": "Maximum analytical depth for complex plans and deep Playbook correlation analysis (Pay-As-You-Go).",
            },
        ],
    },
    {
        "id": "openrouter",
        "name": "OpenRouter (Free Models — 50 req/day)",
        "short_name": "OpenRouter",
        "requires_key": True,
        "key_field": "openrouter_api_key",
        "key_placeholder": "Paste your OpenRouter API key (starts with sk-or-...)",
        "signup_url": "https://openrouter.ai/keys",
        "signup_label": "Get Free OpenRouter Key ↗",
        "base_url": "https://openrouter.ai/api/v1",
        "help": (
            "Good backup giving access to many rotating free models with one key (50 free requests/day, no card). "
            "Choose the Free Auto-Router so it automatically switches if a free model gets busy."
        ),
        "models": [
            {
                "id": "openrouter/free",
                "label": "OpenRouter Free Auto-Router (Recommended)",
                "description": "Automatically routes your chat to whichever free tool-capable model is available right now.",
            },
            {
                "id": "nvidia/nemotron-3.5-lightning:free",
                "label": "NVIDIA Nemotron 3.5 Lightning (Free, 1M Context)",
                "description": "Large context window with fast tool calling when available.",
            },
            {
                "id": "google/gemma-4-31b-it:free",
                "label": "Gemma 4 31B Instruct (Free)",
                "description": "Capable open-weight model for clear coaching explanations.",
            },
        ],
    },
    {
        "id": "web_only",
        "name": "Free Web Chat Mode (Zero API Keys — Copy & Paste)",
        "short_name": "Web Chat",
        "requires_key": False,
        "key_field": "",
        "key_placeholder": "",
        "signup_url": "",
        "signup_label": "",
        "base_url": "",
        "help": (
            "No API keys needed at all! The app still syncs your rides, tracks fitness/eFTP, builds one-click coaching "
            "briefs to paste into free ChatGPT, Gemini, or Claude in your browser, and imports Zwift workouts."
        ),
        "models": [],
    },
]

PROVIDER_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in AI_PROVIDERS}

# Backwards-compatible list of Gemini models
AVAILABLE_MODELS: list[dict[str, str]] = list(PROVIDER_MAP["gemini"]["models"])
DEFAULT_PROVIDER_ID = "groq"
DEFAULT_MODEL_ID = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODEL_ID = "gemini-4-hydrogen"

_RETIRED_GROQ_MODELS = frozenset(
    {
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "deepseek-r1-distill-llama-70b",
        "qwen/qwen3.6-27b",
    }
)

DEFAULT_SETTINGS: dict[str, Any] = {
    "setup_complete": False,
    "athlete_name": "",
    "weight_kg": 75.0,
    "ftp": 200,
    "max_hr": 185,
    "ai_provider": DEFAULT_PROVIDER_ID,
    "ai_model": DEFAULT_MODEL_ID,
    "groq_api_key": "",
    "gemini_api_key": "",
    "gemini_model": DEFAULT_GEMINI_MODEL_ID,
    "playbook_model": "",
    "openrouter_api_key": "",
    "custom_base_url": "http://localhost:11434/v1",
    "custom_api_key": "",
    "custom_model": "qwen3:14b",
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
        base = (
            (Path(appdata) / "CyclingCoach")
            if appdata
            else (Path.home() / "AppData" / "Roaming" / "CyclingCoach")
        )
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


def _default_model_for_provider(provider_id: str) -> str:
    prov = PROVIDER_MAP.get(provider_id)
    if prov and prov.get("models"):
        return str(prov["models"][0]["id"])
    return ""


def _mask_key(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    if len(val) >= 12:
        return f"{val[:6]}...{val[-4:]}"
    return "••••"


def _dpapi_protect(plaintext: str) -> str:
    """Encrypt a secret string using Windows DPAPI (current-user scope), returning ``dpapi:<b64>``."""
    if not plaintext or os.name != "nt":
        return plaintext
    if plaintext.startswith(_DPAPI_PREFIX):
        return plaintext
    try:
        import ctypes
        from ctypes import wintypes

        class _DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        crypt32.CryptProtectData.argtypes = [
            ctypes.POINTER(_DATA_BLOB),
            wintypes.LPCWSTR,
            ctypes.POINTER(_DATA_BLOB),
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(_DATA_BLOB),
        ]
        crypt32.CryptProtectData.restype = wintypes.BOOL
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p

        raw = plaintext.encode("utf-8")
        buf = ctypes.create_string_buffer(raw, len(raw))
        in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        out_blob = _DATA_BLOB()

        # CRYPTPROTECT_UI_FORBIDDEN = 0x01
        ok = crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            "CyclingCoach",
            None,
            None,
            None,
            0x01,
            ctypes.byref(out_blob),
        )
        if not ok:
            logger.warning("DPAPI CryptProtectData failed (error %s); storing plaintext.", ctypes.GetLastError())
            return plaintext
        try:
            protected = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return _DPAPI_PREFIX + base64.b64encode(protected).decode("ascii")
        finally:
            kernel32.LocalFree(out_blob.pbData)
    except Exception as exc:
        logger.warning("DPAPI encryption unavailable (%s); storing plaintext.", exc)
        return plaintext


def _dpapi_unprotect(stored: str) -> str:
    """Decrypt a ``dpapi:<b64>`` secret string on Windows; passes legacy plaintext through unchanged."""
    val = str(stored or "")
    if not val.startswith(_DPAPI_PREFIX):
        return val
    if os.name != "nt":
        logger.warning("Encrypted DPAPI secret cannot be decrypted on non-Windows OS.")
        return ""
    try:
        import ctypes
        from ctypes import wintypes

        class _DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        crypt32.CryptUnprotectData.argtypes = [
            ctypes.POINTER(_DATA_BLOB),
            ctypes.POINTER(wintypes.LPWSTR),
            ctypes.POINTER(_DATA_BLOB),
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(_DATA_BLOB),
        ]
        crypt32.CryptUnprotectData.restype = wintypes.BOOL
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p

        raw = base64.b64decode(val[len(_DPAPI_PREFIX):])
        buf = ctypes.create_string_buffer(raw, len(raw))
        in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        out_blob = _DATA_BLOB()

        ok = crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            None,
            None,
            None,
            0x01,
            ctypes.byref(out_blob),
        )
        if not ok:
            logger.warning("DPAPI CryptUnprotectData failed (error %s).", ctypes.GetLastError())
            return ""
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData).decode("utf-8")
        finally:
            kernel32.LocalFree(out_blob.pbData)
    except Exception as exc:
        logger.warning("DPAPI decryption failed (%s).", exc)
        return ""


def load_settings() -> dict[str, Any]:
    """Load persisted settings merged with defaults."""
    cfg_path = get_config_path()
    settings = dict(DEFAULT_SETTINGS)
    raw_loaded: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_loaded = loaded
                settings.update(loaded)
        except Exception:
            pass

    # Decrypt DPAPI-protected API keys (legacy plaintext values pass through transparently)
    for secret_key in _SECRET_FIELDS:
        if settings.get(secret_key):
            settings[secret_key] = _dpapi_unprotect(str(settings.get(secret_key) or ""))

    # Reject any unsafe/UNC paths persisted in config.json before anything touches the filesystem
    for path_key in ("zwift_workouts_dir", "last_archive_dir"):
        raw_p = str(settings.get(path_key) or "").strip()
        if raw_p and zwift_detect.is_unsafe_local_path(raw_p):
            logger.warning("Ignoring unsafe persisted path in %s.", path_key)
            settings[path_key] = ""

    # Upgrade legacy config files that only had gemini_api_key without ai_provider
    if "ai_provider" not in raw_loaded and raw_loaded.get("gemini_api_key"):
        settings["ai_provider"] = "gemini"
        settings["ai_model"] = raw_loaded.get("gemini_model") or DEFAULT_GEMINI_MODEL_ID

    provider = str(settings.get("ai_provider") or DEFAULT_PROVIDER_ID).strip().lower()
    if provider not in PROVIDER_MAP:
        provider = DEFAULT_PROVIDER_ID
    settings["ai_provider"] = provider

    # Sanitize numeric fields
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

    # Validate active provider model
    gemini_valid = {m["id"] for m in PROVIDER_MAP["gemini"]["models"]}
    if settings.get("gemini_model") not in gemini_valid:
        settings["gemini_model"] = DEFAULT_GEMINI_MODEL_ID

    active_model = str(settings.get("ai_model") or "").strip()
    if provider == "gemini":
        if active_model not in gemini_valid:
            active_model = str(settings["gemini_model"])
        settings["gemini_model"] = active_model
    elif provider == "custom":
        active_model = str(settings.get("custom_model") or active_model or "qwen3:14b").strip()
        settings["custom_model"] = active_model
    elif provider == "web_only":
        active_model = ""
    else:
        if provider == "groq" and active_model in _RETIRED_GROQ_MODELS:
            active_model = _default_model_for_provider("groq")
        if not active_model:
            active_model = _default_model_for_provider(provider)
    settings["ai_model"] = active_model

    settings["custom_base_url"] = (
        str(settings.get("custom_base_url") or "http://localhost:11434/v1").strip().rstrip("/")
    )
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

    # Keep gemini_model and custom_model in sync with ai_model when provider matches
    prov = str(current.get("ai_provider") or DEFAULT_PROVIDER_ID)
    if prov == "gemini" and current.get("ai_model"):
        current["gemini_model"] = current["ai_model"]
    elif prov == "custom" and current.get("ai_model"):
        current["custom_model"] = current["ai_model"]

    # Reject unsafe/UNC directory paths before persisting
    for path_key in ("zwift_workouts_dir", "last_archive_dir"):
        raw_p = str(current.get(path_key) or "").strip()
        if raw_p and zwift_detect.is_unsafe_local_path(raw_p):
            current[path_key] = ""

    # Encrypt secrets at rest using Windows DPAPI before writing config.json
    to_write = dict(current)
    for secret_key in _SECRET_FIELDS:
        raw_secret = str(to_write.get(secret_key) or "").strip()
        to_write[secret_key] = _dpapi_protect(raw_secret) if raw_secret else ""

    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(to_write, indent=2), encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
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


def has_active_ai_configured(cfg: dict[str, Any] | None = None) -> bool:
    """Return True if the selected AI provider is ready to make live API calls."""
    s = cfg if cfg is not None else load_settings()
    prov = s.get("ai_provider")
    if prov == "web_only":
        return False
    if prov == "custom":
        return bool(str(s.get("custom_base_url") or "").strip())
    info = PROVIDER_MAP.get(str(prov))
    if not info:
        return False
    key_field = info.get("key_field") or ""
    return bool(str(s.get(key_field) or "").strip())


def public_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a frontend-safe view of settings (keys masked, never exposed raw)."""
    cfg = dict(settings if settings is not None else load_settings())
    for key_field in ("groq_api_key", "gemini_api_key", "openrouter_api_key", "custom_api_key", "intervals_api_key"):
        raw = str(cfg.pop(key_field, "") or "")
        cfg[f"has_{key_field}"] = bool(raw)
        cfg[f"{key_field}_masked"] = _mask_key(raw)

    cfg["has_active_ai"] = has_active_ai_configured(settings if settings is not None else load_settings())
    cfg["data_dir"] = str(get_data_dir())
    cfg["available_models"] = AVAILABLE_MODELS
    cfg["ai_providers"] = AI_PROVIDERS
    return cfg
