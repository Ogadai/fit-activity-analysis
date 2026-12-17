"""Localhost Starlette web API & static UI server for the Cycling Coach Desktop App."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from desktop import (
    archive_importer,
    chat_db,
    coach_tools,
    gemini_coach,
    playbook_generator,
    zwift_detect,
)
from desktop import settings as desktop_settings
from src import config as app_config
from src import db as app_db
from src import zwift_workout

logger = logging.getLogger(__name__)

# Optional native pywebview dialog callbacks registered by desktop/main.py
_NATIVE_FOLDER_PICKER: Any | None = None
_NATIVE_SAVE_PICKER: Any | None = None

_SESSION_COOKIE_NAME = "coach_session"
_TOKEN_HEADER_NAME = "x-coach-token"
_LOCALHOST_HOST_RE = re.compile(r"^127\.0\.0\.1(?::\d{1,5})?$")

_ALLOWED_EXTERNAL_HOSTS = frozenset(
    {
        "aistudio.google.com",
        "console.groq.com",
        "openrouter.ai",
        "intervals.icu",
        "www.zwift.com",
        "www.strava.com",
        "chatgpt.com",
        "gemini.google.com",
        "claude.ai",
    }
)

# Directories explicitly approved via native folder picker, local Zwift auto-detection,
# or pre-existing valid entries in config.json. Prevents arbitrary path injection.
_approved_dirs_lock = threading.Lock()
_approved_local_dirs: set[str] = set()


def _normalize_dir_key(raw: str) -> str | None:
    """Return a normalized path key for a safe local directory, or None if unsafe."""
    if zwift_detect.is_unsafe_local_path(raw):
        return None
    norm = os.path.normpath(os.path.abspath(os.path.expanduser(raw.strip())))
    return os.path.normcase(norm)


def _register_approved_dir(raw: str | None) -> str | None:
    if not raw or not str(raw).strip():
        return None
    key = _normalize_dir_key(str(raw))
    if key is None:
        return None
    with _approved_dirs_lock:
        _approved_local_dirs.add(key)
    return key


def _register_detected_zwift_dirs(env: dict[str, Any]) -> None:
    for prof in env.get("profiles") or []:
        _register_approved_dir(prof.get("workouts_dir"))
    for root in env.get("workouts_roots") or []:
        _register_approved_dir(root)
    _register_approved_dir(env.get("default_workouts_root"))
    for act in env.get("activities_dirs") or []:
        _register_approved_dir(act.get("path"))


def _is_approved_local_dir(raw: str) -> bool:
    key = _normalize_dir_key(raw)
    if key is None:
        return False
    with _approved_dirs_lock:
        if key in _approved_local_dirs:
            return True
        # Also allow a numeric Zwift ID subdirectory directly inside an approved Workouts root
        parent_key = os.path.normcase(os.path.dirname(key))
        leaf = os.path.basename(key)
        if leaf.isdigit() and parent_key in _approved_local_dirs:
            return True
    return False


class _DesktopSecurityMiddleware(BaseHTTPMiddleware):
    """Enforce Host, Origin, per-launch token, and Content-Type checks on the local desktop server."""

    def __init__(self, app: Any, auth_token: str, allowed_hosts: set[str] | None = None) -> None:
        super().__init__(app)
        self._auth_token = auth_token
        self._allowed_hosts = {h.lower() for h in allowed_hosts} if allowed_hosts else None

    def _is_host_allowed(self, host_header: str) -> bool:
        host = (host_header or "").strip().lower()
        if not host:
            return False
        if self._allowed_hosts is not None:
            return host in self._allowed_hosts
        return bool(_LOCALHOST_HOST_RE.match(host))

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        host = (request.headers.get("host") or "").strip().lower()
        if not self._is_host_allowed(host):
            return PlainTextResponse("Forbidden host", status_code=403)

        path = request.url.path
        if path.startswith("/api/"):
            origin = (request.headers.get("origin") or "").strip().lower()
            if origin and origin != f"http://{host}":
                return JSONResponse({"error": "Forbidden origin"}, status_code=403)

            sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
            if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
                return JSONResponse({"error": "Cross-site requests are forbidden"}, status_code=403)

            provided_token = (request.headers.get(_TOKEN_HEADER_NAME) or "").strip()
            if not provided_token or not secrets.compare_digest(provided_token, self._auth_token):
                return JSONResponse({"error": "Unauthorized"}, status_code=401)

            if request.method.upper() in {"POST", "PUT", "PATCH"}:
                content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if content_type != "application/json":
                    return JSONResponse(
                        {"error": "Content-Type must be application/json"},
                        status_code=415,
                    )

        response = await call_next(request)
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response


def set_native_folder_picker(picker_fn: Any) -> None:
    """Register a native folder picker (e.g. pywebview window dialog)."""
    global _NATIVE_FOLDER_PICKER
    _NATIVE_FOLDER_PICKER = picker_fn


def set_native_save_file_picker(picker_fn: Any) -> None:
    """Register a native Save File As dialog (e.g. pywebview FileDialog.SAVE)."""
    global _NATIVE_SAVE_PICKER
    _NATIVE_SAVE_PICKER = picker_fn


def _pick_save_file_sync(
    default_name: str,
    file_types: tuple[str, ...],
    tk_filetypes: list[tuple[str, str]],
) -> tuple[str, bool]:
    """Open a native Save As dialog. Returns ``(chosen_path, cancelled)``."""
    downloads_dir = Path.home() / "Downloads"
    initial_dir = str(downloads_dir if downloads_dir.is_dir() else Path.home())

    if _NATIVE_SAVE_PICKER is not None:
        try:
            chosen = _NATIVE_SAVE_PICKER(default_name, initial_dir, file_types)
            return (str(chosen), not bool(chosen))
        except Exception as exc:
            logger.warning("Native pywebview Save dialog failed (%s); falling back.", exc)

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.asksaveasfilename(
            title=f"Save {default_name}",
            initialdir=initial_dir,
            initialfile=default_name,
            filetypes=tk_filetypes,
        )
        root.destroy()
        return (str(selected or ""), not bool(selected))
    except Exception:
        # Headless fallback: save directly into Downloads
        downloads_dir.mkdir(parents=True, exist_ok=True)
        return (str(downloads_dir / default_name), False)


def _copy_to_system_clipboard(text: str) -> tuple[bool, str | None]:
    """Copy UTF-8 text directly to the native Windows clipboard (no WebView2 user-gesture limits)."""
    if os.name == "nt":
        import ctypes
        import time as _time
        from ctypes import wintypes

        cf_unicodetext = 13
        gmem_moveable = 0x0002

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32

        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.restype = ctypes.c_void_p

        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL

        buf = ctypes.create_unicode_buffer(text)
        byte_len = ctypes.sizeof(buf)

        h_mem = kernel32.GlobalAlloc(gmem_moveable, byte_len)
        if not h_mem:
            return False, "GlobalAlloc failed"
        locked = kernel32.GlobalLock(h_mem)
        if not locked:
            kernel32.GlobalFree(h_mem)
            return False, "GlobalLock failed"
        ctypes.memmove(locked, ctypes.addressof(buf), byte_len)
        kernel32.GlobalUnlock(h_mem)

        opened = False
        for _ in range(6):
            if user32.OpenClipboard(None):
                opened = True
                break
            _time.sleep(0.03)
        if not opened:
            kernel32.GlobalFree(h_mem)
            return False, "Windows clipboard is busy"

        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(cf_unicodetext, h_mem):
                kernel32.GlobalFree(h_mem)
                return False, "SetClipboardData failed"
            # Clipboard now owns h_mem — do not free it
            return True, None
        finally:
            user32.CloseClipboard()

    return False, "Native clipboard helper only implemented on Windows"


def _copy_to_system_clipboard_with_fallback(text: str) -> tuple[bool, str | None]:
    """Copy to Windows clipboard via Win32 API, falling back to hidden clip.exe if needed."""
    ok, err = _copy_to_system_clipboard(text)
    if ok:
        return True, None
    if os.name == "nt":
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["clip.exe"],
                input=text.encode("utf-16le"),
                capture_output=True,
                timeout=5,
                creationflags=flags,
            )
            if proc.returncode == 0:
                return True, None
        except Exception as exc:
            err = f"{err}; clip.exe fallback failed: {exc}"
    return False, err


async def _api_copy_clipboard(request: Request) -> JSONResponse:
    """Write text to the OS clipboard natively so large async prompts always copy reliably."""
    body = await request.json()
    text = str(body.get("text") or "")
    if not text:
        return JSONResponse({"copied": False, "error": "Nothing to copy"}, status_code=400)
    ok, err = await asyncio.to_thread(_copy_to_system_clipboard_with_fallback, text)
    if ok:
        return JSONResponse({"copied": True, "chars": len(text)})
    return JSONResponse({"copied": False, "error": err or "Clipboard error"}, status_code=500)


def _reveal_in_explorer(file_path: Path) -> None:
    """Reveal the saved file highlighted in Windows Explorer so it's ready to drag-and-drop."""
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(file_path.resolve())])
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Background Job State (Import, Intervals Sync, Playbook Generation)
# ---------------------------------------------------------------------------
_job_lock = threading.Lock()
_import_state: dict[str, Any] = {
    "running": False,
    "current": 0,
    "total": 0,
    "stage": "idle",
    "message": "",
    "result": None,
    "error": None,
}
_sync_state: dict[str, Any] = {
    "running": False,
    "status": "idle",
    "message": "",
    "last_synced_at": None,
    "result": None,
    "error": None,
}
_playbook_state: dict[str, Any] = {
    "running": False,
    "stage": "idle",
    "message": "",
    "result": None,
    "error": None,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _trigger_intervals_sync_background(limit: int = 30, after_days: int | None = None) -> dict[str, Any]:
    """Start a background Intervals.icu sync if one isn't already running."""
    cfg = desktop_settings.apply_settings_to_runtime()
    if not str(cfg.get("intervals_api_key") or "").strip():
        with _job_lock:
            _sync_state.update(
                {
                    "running": False,
                    "status": "unconfigured",
                    "message": "Intervals.icu not connected",
                    "error": None,
                }
            )
            return dict(_sync_state)

    with _job_lock:
        if _sync_state["running"]:
            return dict(_sync_state)
        _sync_state.update(
            {
                "running": True,
                "status": "syncing",
                "message": "Syncing recent rides from Intervals.icu...",
                "error": None,
            }
        )

    def _worker() -> None:
        try:
            res = coach_tools.sync_intervals_now(limit=limit, after_days=after_days)
            fetched = int(res.get("fetched") or 0)
            msg = (
                f"Synced {fetched} new ride{'s' if fetched != 1 else ''}"
                if fetched > 0
                else "Up to date with Intervals.icu"
            )
            if res.get("skipped_strava_stubs"):
                msg += f" ({res['skipped_strava_stubs']} Strava-only stub skipped)"
            with _job_lock:
                _sync_state.update(
                    {
                        "running": False,
                        "status": "ok",
                        "message": msg,
                        "last_synced_at": _utc_now(),
                        "result": res,
                        "error": None,
                    }
                )
        except Exception as exc:
            logger.exception("Intervals.icu sync failed")
            with _job_lock:
                _sync_state.update(
                    {
                        "running": False,
                        "status": "error",
                        "message": f"Sync error: {exc}",
                        "error": str(exc),
                    }
                )

    threading.Thread(target=_worker, daemon=True, name="intervals-sync").start()
    with _job_lock:
        return dict(_sync_state)


@asynccontextmanager
async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
    """Initialize local DB tables and trigger automatic Intervals.icu startup sync."""
    cfg = desktop_settings.apply_settings_to_runtime()
    _register_approved_dir(cfg.get("zwift_workouts_dir"))
    _register_approved_dir(cfg.get("last_archive_dir"))
    app_db.init_db()
    chat_db.init_chat_tables()
    if app_config.CSV_PATH.is_file():
        try:
            app_db.seed_from_csv()
        except Exception:
            logger.exception("Initial CSV seed check failed")

    if (
        cfg.get("setup_complete")
        and cfg.get("auto_sync_on_startup", True)
        and str(cfg.get("intervals_api_key") or "").strip()
    ):
        _trigger_intervals_sync_background(limit=30)
    yield


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
async def _api_bootstrap(_request: Request) -> JSONResponse:
    cfg = desktop_settings.apply_settings_to_runtime()
    _register_approved_dir(cfg.get("zwift_workouts_dir"))
    _register_approved_dir(cfg.get("last_archive_dir"))
    readiness = coach_tools.get_current_readiness()
    zwift_env = zwift_detect.detect_zwift_environment()
    _register_detected_zwift_dirs(zwift_env)
    plan = app_db.get_active_training_plan()
    workouts = coach_tools.list_zwift_workouts(include_preview=False)
    sessions = chat_db.list_sessions(limit=40)
    playbook_exists = app_config.PLAYBOOK_PATH.is_file() and bool(
        app_config.PLAYBOOK_PATH.read_text(encoding="utf-8", errors="ignore").strip()
    )
    with _job_lock:
        sync_snapshot = dict(_sync_state)
        import_snapshot = dict(_import_state)
        playbook_snapshot = dict(_playbook_state)

    return JSONResponse(
        {
            "settings": desktop_settings.public_settings(cfg),
            "zwift_env": zwift_env,
            "readiness": readiness,
            "has_playbook": playbook_exists,
            "has_active_plan": plan is not None,
            "active_plan_title": plan["title"] if plan else None,
            "workout_count": workouts.get("count", 0),
            "sessions": sessions,
            "sync_status": sync_snapshot,
            "import_status": import_snapshot,
            "playbook_status": playbook_snapshot,
        }
    )


async def _api_get_settings(_request: Request) -> JSONResponse:
    return JSONResponse(desktop_settings.public_settings())


async def _api_save_settings(request: Request) -> JSONResponse:
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    # Preserve existing secrets if frontend sent the __KEEP__ sentinel
    updates = dict(body)
    for secret_key in ("groq_api_key", "gemini_api_key", "openrouter_api_key", "custom_api_key", "intervals_api_key"):
        if updates.get(secret_key) == "__KEEP__":
            updates.pop(secret_key, None)

    # Do not allow arbitrary direct updates to last_archive_dir via settings API
    updates.pop("last_archive_dir", None)

    # Validate zwift_workouts_dir against UNC/device paths and require picker/auto-detected approval
    if "zwift_workouts_dir" in updates:
        raw_zdir = str(updates.get("zwift_workouts_dir") or "").strip()
        if raw_zdir:
            if zwift_detect.is_unsafe_local_path(raw_zdir):
                return JSONResponse(
                    {
                        "error": (
                            "Network (UNC) or device paths are not permitted for Zwift Workouts. "
                            "Please select a local folder using Browse."
                        )
                    },
                    status_code=400,
                )
            existing_zdir = str(desktop_settings.load_settings().get("zwift_workouts_dir") or "").strip()
            existing_key = _normalize_dir_key(existing_zdir) if existing_zdir else None
            new_key = _normalize_dir_key(raw_zdir)
            if new_key != existing_key and not _is_approved_local_dir(raw_zdir):
                return JSONResponse(
                    {
                        "error": (
                            "Please choose your Zwift Workouts folder using the Browse button "
                            "or the auto-detected profile selector."
                        )
                    },
                    status_code=400,
                )
            updates["zwift_workouts_dir"] = str(zwift_detect.validate_safe_local_dir(raw_zdir))
        else:
            updates["zwift_workouts_dir"] = ""

    saved = desktop_settings.save_settings(updates)
    _register_approved_dir(saved.get("zwift_workouts_dir"))
    return JSONResponse({"saved": True, "settings": desktop_settings.public_settings(saved)})


async def _api_test_provider(request: Request) -> JSONResponse:
    body = await request.json()
    cfg = desktop_settings.load_settings()
    provider = str(body.get("provider") or cfg.get("ai_provider") or "groq").strip().lower()
    info = desktop_settings.PROVIDER_MAP.get(provider)
    if info is None:
        return JSONResponse({"ok": False, "error": f"Unknown provider: {provider}"}, status_code=400)

    key_field = str(info.get("key_field") or "")
    raw_key = str(body.get("api_key") or "").strip()
    model = str(body.get("model") or "").strip()

    base_url = ""
    use_stored_key = (not raw_key or raw_key == "__KEEP__") and bool(key_field)
    if provider == "custom":
        saved_base_url = str(cfg.get("custom_base_url") or "").strip().rstrip("/")
        req_base_url = str(body.get("base_url") or "").strip().rstrip("/")
        base_url = req_base_url or saved_base_url
        # Never send a stored API key to a caller-supplied base_url that differs from the saved one
        if req_base_url and req_base_url != saved_base_url and use_stored_key:
            return JSONResponse(
                {
                    "ok": False,
                    "error": "Provide the API key explicitly when testing a different custom base URL.",
                },
                status_code=400,
            )

    if use_stored_key:
        raw_key = str(cfg.get(key_field) or "")

    result = await asyncio.to_thread(
        gemini_coach.test_provider_connection,
        provider,
        raw_key,
        model,
        base_url,
    )
    return JSONResponse(result)


async def _api_test_gemini(request: Request) -> JSONResponse:
    body = await request.json()
    key = str(body.get("api_key") or "").strip()
    if not key or key == "__KEEP__":
        key = str(desktop_settings.load_settings().get("gemini_api_key") or "")
    model = str(body.get("model") or desktop_settings.DEFAULT_GEMINI_MODEL_ID).strip()
    result = await asyncio.to_thread(gemini_coach.test_gemini_api_key, key, model)
    return JSONResponse(result)


async def _api_test_intervals(request: Request) -> JSONResponse:
    body = await request.json()
    key = str(body.get("api_key") or "").strip()
    if not key or key == "__KEEP__":
        key = str(desktop_settings.load_settings().get("intervals_api_key") or "")
    aid = str(body.get("athlete_id") or "0").strip() or "0"
    result = await asyncio.to_thread(gemini_coach.test_intervals_api_key, key, aid)
    return JSONResponse(result)


async def _api_zwift_detect(_request: Request) -> JSONResponse:
    env = await asyncio.to_thread(zwift_detect.detect_zwift_environment)
    _register_detected_zwift_dirs(env)
    return JSONResponse(env)


async def _api_pick_folder(request: Request) -> JSONResponse:
    """Open a native Windows folder selection dialog and return the chosen local path."""
    title = "Select Folder"
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("title"):
            title = str(body["title"])
    except Exception:
        pass

    chosen = ""
    used_native = False
    if _NATIVE_FOLDER_PICKER is not None:
        try:
            chosen = str(await asyncio.to_thread(_NATIVE_FOLDER_PICKER, title) or "")
            used_native = True
        except Exception as exc:
            logger.warning("Native pywebview folder picker failed (%s); falling back to tkinter.", exc)
            chosen = ""
    if not used_native:
        def _tk_pick() -> str:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            selected = filedialog.askdirectory(title=title)
            root.destroy()
            return selected or ""

        try:
            chosen = await asyncio.to_thread(_tk_pick)
        except Exception as exc:
            return JSONResponse({"path": "", "cancelled": True, "error": str(exc)})

    if not chosen:
        return JSONResponse({"path": "", "cancelled": True})

    if zwift_detect.is_unsafe_local_path(chosen):
        return JSONResponse(
            {
                "path": "",
                "cancelled": True,
                "error": "Network (UNC) folders are not supported. Please choose a local folder on this PC.",
            },
            status_code=400,
        )

    safe_path = str(zwift_detect.validate_safe_local_dir(chosen))
    _register_approved_dir(safe_path)
    return JSONResponse({"path": safe_path, "cancelled": False})


async def _api_open_folder(request: Request) -> JSONResponse:
    """Open a local folder in Windows Explorer (restricted to data dir or Zwift workouts dir)."""
    body = await request.json()
    target_kind = str(body.get("target") or "data")
    cfg = desktop_settings.load_settings()

    if target_kind == "zwift":
        dest = zwift_detect.resolve_zwift_workouts_destination(
            zwift_id=str(cfg.get("zwift_id") or ""),
            custom_dir=str(cfg.get("zwift_workouts_dir") or ""),
        )
        folder = dest if dest is not None else zwift_workout.get_rider_workouts_dir(None)
    elif target_kind == "staged_workouts":
        folder = zwift_workout.get_rider_workouts_dir(None)
    else:
        folder = desktop_settings.get_data_dir()

    if zwift_detect.is_unsafe_local_path(str(folder)):
        return JSONResponse({"opened": False, "error": "Unsafe folder path"}, status_code=400)

    folder.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
        return JSONResponse({"opened": True, "path": str(folder)})
    except Exception as exc:
        return JSONResponse({"opened": False, "path": str(folder), "error": str(exc)})


def _is_allowed_external_url(url: str) -> bool:
    """Strictly validate an external URL against the HTTPS hostname allowlist."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.port is not None:
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in _ALLOWED_EXTERNAL_HOSTS


async def _api_open_external_url(request: Request) -> JSONResponse:
    """Open trusted documentation/API-key/web-chat links in the user's default browser."""
    body = await request.json()
    url = str(body.get("url") or "").strip()
    if not _is_allowed_external_url(url):
        return JSONResponse({"error": "Unsupported external URL"}, status_code=400)
    webbrowser.open(url)
    return JSONResponse({"opened": True})


# --- Archive Importer ---
async def _api_import_start(request: Request) -> JSONResponse:
    body = await request.json()
    folder_path = str(body.get("path") or "").strip()
    if not folder_path:
        return JSONResponse({"error": "Please select your unzipped Zwift archive folder first."}, status_code=400)

    if zwift_detect.is_unsafe_local_path(folder_path):
        return JSONResponse(
            {
                "error": (
                    "Network (UNC) or device paths are not permitted. "
                    "Please choose a local folder on this PC using Browse."
                )
            },
            status_code=400,
        )

    if not _is_approved_local_dir(folder_path):
        return JSONResponse(
            {
                "error": (
                    "Please select your archive folder using the Browse button "
                    "(or pick a detected local Zwift folder) before importing."
                )
            },
            status_code=400,
        )

    target = zwift_detect.validate_safe_local_dir(folder_path)
    if not target.exists():
        return JSONResponse({"error": f"Folder not found: {target}"}, status_code=400)

    with _job_lock:
        if _import_state["running"]:
            return JSONResponse(dict(_import_state))
        _import_state.update(
            {
                "running": True,
                "current": 0,
                "total": 1,
                "stage": "starting",
                "message": "Starting archive scan...",
                "result": None,
                "error": None,
            }
        )

    def _on_progress(cur: int, tot: int, stage: str, msg: str) -> None:
        with _job_lock:
            _import_state.update(
                {
                    "current": cur,
                    "total": max(1, tot),
                    "stage": stage,
                    "message": msg,
                }
            )

    def _worker() -> None:
        try:
            res = archive_importer.import_archive(target, progress_callback=_on_progress)
            with _job_lock:
                _import_state.update(
                    {
                        "running": False,
                        "stage": "done",
                        "message": res.get("message", "Import complete."),
                        "result": res,
                        "error": None,
                    }
                )
        except Exception as exc:
            logger.exception("Archive import failed")
            with _job_lock:
                _import_state.update(
                    {
                        "running": False,
                        "stage": "error",
                        "message": f"Import failed: {exc}",
                        "result": None,
                        "error": str(exc),
                    }
                )

    threading.Thread(target=_worker, daemon=True, name="archive-import").start()
    with _job_lock:
        return JSONResponse(dict(_import_state))


async def _api_import_status(_request: Request) -> JSONResponse:
    with _job_lock:
        return JSONResponse(dict(_import_state))


# --- Intervals.icu Sync ---
async def _api_sync_start(request: Request) -> JSONResponse:
    limit = 30
    after_days = None
    try:
        body = await request.json()
        if isinstance(body, dict):
            limit = max(1, min(int(body.get("limit") or 30), 200))
            if body.get("after_days") is not None:
                after_days = max(1, min(int(body["after_days"]), 365))
    except Exception:
        pass
    state = _trigger_intervals_sync_background(limit=limit, after_days=after_days)
    return JSONResponse(state)


async def _api_sync_status(_request: Request) -> JSONResponse:
    with _job_lock:
        return JSONResponse(dict(_sync_state))


# --- Readiness & Recent Rides ---
async def _api_readiness(request: Request) -> JSONResponse:
    days = int(request.query_params.get("days", "30"))
    readiness = await asyncio.to_thread(coach_tools.get_current_readiness)
    recent = await asyncio.to_thread(coach_tools.get_recent_activities, days, False)
    return JSONResponse({"readiness": readiness, "recent": recent})


# --- Personal Playbook ---
async def _api_get_playbook(_request: Request) -> JSONResponse:
    path = app_config.PLAYBOOK_PATH
    exists = path.is_file()
    content = path.read_text(encoding="utf-8") if exists else ""
    updated_at = (
        datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if exists
        else None
    )
    cfg = desktop_settings.load_settings()
    analytics = await asyncio.to_thread(
        playbook_generator.compute_archive_analytics,
        str(cfg.get("athlete_name") or "Athlete"),
        float(cfg.get("weight_kg") or 75.0),
    )
    with _job_lock:
        gen_state = dict(_playbook_state)

    return JSONResponse(
        {
            "exists": bool(content.strip()),
            "markdown": content,
            "updated_at": updated_at,
            "path": str(path),
            "generation_status": gen_state,
            "analytics_summary": {
                "has_data": analytics.get("has_data", False),
                "overview": analytics.get("overview"),
                "training_blocks_analyzed": analytics.get("training_blocks_analyzed", 0),
                "gain_vs_plateau_block_comparison": analytics.get("gain_vs_plateau_block_comparison"),
            },
        }
    )


async def _api_save_playbook(request: Request) -> JSONResponse:
    body = await request.json()
    content = str(body.get("markdown") or "")
    path = app_config.PLAYBOOK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return JSONResponse({"saved": True, "path": str(path)})


async def _api_generate_playbook(request: Request) -> JSONResponse:
    model = None
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("model"):
            model = str(body["model"]).strip()
    except Exception:
        pass

    with _job_lock:
        if _playbook_state["running"]:
            return JSONResponse(dict(_playbook_state))
        _playbook_state.update(
            {
                "running": True,
                "stage": "analyzing",
                "message": "Analysing your historical archive for training-vs-performance correlations...",
                "result": None,
                "error": None,
            }
        )

    def _worker() -> None:
        try:
            with _job_lock:
                _playbook_state["message"] = (
                    "Computing rolling 4-week blocks, lag correlations & breakthrough comparisons, "
                    "then synthesizing your Personal Playbook with Gemini..."
                )
            res = playbook_generator.generate_playbook(model=model)
            with _job_lock:
                _playbook_state.update(
                    {
                        "running": False,
                        "stage": "done",
                        "message": f"Playbook generated from {res['rides_analyzed']} rides!",
                        "result": res,
                        "error": None,
                    }
                )
        except Exception as exc:
            logger.exception("Playbook generation failed")
            with _job_lock:
                _playbook_state.update(
                    {
                        "running": False,
                        "stage": "error",
                        "message": f"Could not generate playbook: {exc}",
                        "result": None,
                        "error": str(exc),
                    }
                )

    threading.Thread(target=_worker, daemon=True, name="playbook-gen").start()
    with _job_lock:
        return JSONResponse(dict(_playbook_state))


async def _api_playbook_status(_request: Request) -> JSONResponse:
    with _job_lock:
        return JSONResponse(dict(_playbook_state))


# --- Training Plan & Athlete Notes ---
async def _api_get_plan(_request: Request) -> JSONResponse:
    plan_data = coach_tools.get_training_plan(include_archived=True)
    notes_data = coach_tools.get_athlete_notes(active_only=True, include_expired=False)
    return JSONResponse({**plan_data, "notes": notes_data["notes"]})


async def _api_delete_note(request: Request) -> JSONResponse:
    note_id = int(request.path_params["note_id"])
    res = coach_tools.update_athlete_note(note_id=note_id, is_active=False)
    return JSONResponse(res)


# --- Zwift Workouts ---
async def _api_list_workouts(_request: Request) -> JSONResponse:
    data = await asyncio.to_thread(coach_tools.list_zwift_workouts, True)
    return JSONResponse(data)


async def _api_download_workout(request: Request) -> Response:
    filename = request.path_params.get("filename", "")
    try:
        rider_dir = zwift_workout.get_rider_workouts_dir(None)
        safe_name = zwift_workout.sanitize_workout_filename(filename)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    target = (rider_dir / safe_name).resolve()
    if rider_dir not in target.parents or not target.is_file():
        return JSONResponse({"error": "Workout not found"}, status_code=404)
    return PlainTextResponse(
        target.read_text(encoding="utf-8"),
        media_type="application/xml; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


async def _api_sync_workouts_zwift(_request: Request) -> JSONResponse:
    res = await asyncio.to_thread(coach_tools.sync_all_workouts_to_zwift)
    return JSONResponse(res)


async def _api_paste_workout(request: Request) -> JSONResponse:
    """Validate & save a pasted Zwift .zwo XML workout (great for Zero-Key Web Chat Mode!)."""
    body = await request.json()
    filename = str(body.get("filename") or "").strip()
    zwo_xml = str(body.get("zwo_xml") or "").strip()
    if not zwo_xml:
        return JSONResponse({"saved": False, "errors": ["Please paste the Zwift .zwo XML content first."]}, status_code=400)
    if not filename:
        filename = f"{datetime.now().strftime('%Y-%m-%d')}_custom_workout.zwo"
    res = await asyncio.to_thread(coach_tools.save_zwift_workout, filename, zwo_xml, True)
    return JSONResponse(res)


async def _api_export_workout_dialog(request: Request) -> JSONResponse:
    """Export a saved .zwo workout via a native Windows Save As dialog (works in pywebview)."""
    body = await request.json()
    filename = str(body.get("filename") or "").strip()
    try:
        rider_dir = zwift_workout.get_rider_workouts_dir(None)
        safe_name = zwift_workout.sanitize_workout_filename(filename)
    except ValueError as exc:
        return JSONResponse({"saved": False, "error": str(exc)}, status_code=400)

    src_path = (rider_dir / safe_name).resolve()
    if rider_dir not in src_path.parents or not src_path.is_file():
        return JSONResponse({"saved": False, "error": "Workout file not found."}, status_code=404)

    chosen, cancelled = await asyncio.to_thread(
        _pick_save_file_sync,
        safe_name,
        ("Zwift Workout (*.zwo)", "All files (*.*)"),
        [("Zwift Workout", "*.zwo"), ("All files", "*.*")],
    )
    if cancelled or not chosen:
        return JSONResponse({"saved": False, "cancelled": True})

    dest = Path(chosen)
    if dest.suffix.lower() != ".zwo":
        dest = dest.with_suffix(".zwo")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src_path.read_text(encoding="utf-8"), encoding="utf-8")
    _reveal_in_explorer(dest)
    return JSONResponse({"saved": True, "path": str(dest), "filename": dest.name})


# --- Zero-Key Free Web Chat Bridge ---
async def _api_web_bridge_coaching_brief(request: Request) -> JSONResponse:
    question = ""
    include_zwift_guide = False
    try:
        body = await request.json()
        if isinstance(body, dict):
            question = str(body.get("question") or "")
            include_zwift_guide = bool(body.get("include_zwift_guide", False))
    except Exception:
        pass
    prompt = await asyncio.to_thread(
        coach_tools.build_web_chat_coaching_brief,
        question,
        include_zwift_guide,
    )
    return JSONResponse({"prompt": prompt})


async def _api_web_bridge_playbook_prompt(_request: Request) -> JSONResponse:
    try:
        res = await asyncio.to_thread(playbook_generator.build_clipboard_playbook_prompt)
        return JSONResponse(res)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        logger.exception("Failed building clipboard Playbook prompt")
        return JSONResponse({"error": f"Could not build Playbook prompt: {exc}"}, status_code=500)


async def _api_web_bridge_archive_csv(_request: Request) -> Response:
    csv_text = await asyncio.to_thread(playbook_generator.export_compact_rides_csv)
    if not csv_text:
        return JSONResponse(
            {"error": "No rides in your local database yet. Import your Strava/Zwift archive or sync first."},
            status_code=404,
        )
    return PlainTextResponse(
        csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="cycling_archive.csv"'},
    )


async def _api_web_bridge_export_csv(_request: Request) -> JSONResponse:
    """Save ``cycling_archive.csv`` via a native Windows Save As dialog & reveal it in Explorer."""
    csv_text = await asyncio.to_thread(playbook_generator.export_compact_rides_csv)
    if not csv_text:
        return JSONResponse(
            {"saved": False, "error": "No rides in your local database yet. Import your archive or sync first."},
            status_code=400,
        )

    chosen, cancelled = await asyncio.to_thread(
        _pick_save_file_sync,
        "cycling_archive.csv",
        ("CSV Files (*.csv)", "All files (*.*)"),
        [("CSV Files", "*.csv"), ("All files", "*.*")],
    )
    if cancelled or not chosen:
        return JSONResponse({"saved": False, "cancelled": True})

    dest = Path(chosen)
    if dest.suffix.lower() != ".csv":
        dest = dest.with_suffix(".csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(csv_text, encoding="utf-8")
    _reveal_in_explorer(dest)
    row_count = max(0, len(csv_text.strip().splitlines()) - 1)
    return JSONResponse(
        {
            "saved": True,
            "path": str(dest),
            "filename": dest.name,
            "rows": row_count,
            "message": f"Saved {dest.name} ({row_count} rides) to {dest.parent}",
        }
    )


# --- Coach Chat ---
async def _api_list_chats(_request: Request) -> JSONResponse:
    return JSONResponse({"sessions": chat_db.list_sessions(limit=50)})


async def _api_create_chat(request: Request) -> JSONResponse:
    title = "New Coaching Chat"
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("title"):
            title = str(body["title"])
    except Exception:
        pass
    session = chat_db.create_session(title=title)
    return JSONResponse({"session": session})


async def _api_get_chat(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    session = chat_db.get_session(sid)
    if session is None:
        return JSONResponse({"error": "Chat session not found"}, status_code=404)
    messages = chat_db.get_messages(sid)
    return JSONResponse({"session": session, "messages": messages})


async def _api_delete_chat(request: Request) -> JSONResponse:
    sid = request.path_params["session_id"]
    deleted = chat_db.delete_session(sid)
    return JSONResponse({"deleted": deleted})


async def _api_stream_chat(request: Request) -> Response:
    sid = request.path_params["session_id"]
    body = await request.json()
    message = str(body.get("message") or "").strip()
    if not message:
        return JSONResponse({"error": "Message cannot be empty"}, status_code=400)

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _producer() -> None:
        try:
            for event in gemini_coach.stream_coach_turn(sid, message):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "error": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_producer, daemon=True, name=f"chat-{sid}").start()

    async def _sse_gen() -> AsyncIterator[bytes]:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, default=str)}\n\n".encode("utf-8")

    return StreamingResponse(
        _sse_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _index(request: Request) -> Response:
    expected_token: str = str(getattr(request.app.state, "auth_token", "") or "")
    query_token = (request.query_params.get("token") or "").strip()
    cookie_token = (request.cookies.get(_SESSION_COOKIE_NAME) or "").strip()

    authed_via_query = bool(expected_token and query_token and secrets.compare_digest(query_token, expected_token))
    authed_via_cookie = bool(expected_token and cookie_token and secrets.compare_digest(cookie_token, expected_token))
    if not (authed_via_query or authed_via_cookie):
        return PlainTextResponse(
            "Access denied. Please launch AI Cycling Coach from the desktop app.",
            status_code=403,
        )

    index_file = desktop_settings.get_static_dir() / "index.html"
    raw_html = index_file.read_text(encoding="utf-8")
    meta_tag = f'  <meta name="coach-api-token" content="{html.escape(expected_token, quote=True)}" />\n</head>'
    injected_html = raw_html.replace("</head>", meta_tag, 1)

    resp = HTMLResponse(
        injected_html,
        headers={"Cache-Control": "no-store"},
    )
    if authed_via_query:
        resp.set_cookie(
            key=_SESSION_COOKIE_NAME,
            value=expected_token,
            httponly=True,
            samesite="strict",
            path="/",
        )
    return resp


def create_desktop_app(
    auth_token: str | None = None,
    allowed_hosts: set[str] | None = None,
) -> Starlette:
    """Construct the Starlette ASGI app serving the desktop UI and local REST/SSE APIs."""
    static_dir = desktop_settings.get_static_dir()
    token = (auth_token or "").strip() or secrets.token_urlsafe(32)
    routes = [
        Route("/", _index, methods=["GET"]),
        Route("/api/bootstrap", _api_bootstrap, methods=["GET"]),
        Route("/api/settings", _api_get_settings, methods=["GET"]),
        Route("/api/settings", _api_save_settings, methods=["POST"]),
        Route("/api/test/provider", _api_test_provider, methods=["POST"]),
        Route("/api/test/gemini", _api_test_gemini, methods=["POST"]),
        Route("/api/test/intervals", _api_test_intervals, methods=["POST"]),
        Route("/api/web-bridge/coaching-brief", _api_web_bridge_coaching_brief, methods=["POST"]),
        Route("/api/web-bridge/playbook-prompt", _api_web_bridge_playbook_prompt, methods=["GET"]),
        Route("/api/web-bridge/archive-csv", _api_web_bridge_archive_csv, methods=["GET"]),
        Route("/api/web-bridge/export-csv", _api_web_bridge_export_csv, methods=["POST"]),
        Route("/api/zwift/detect", _api_zwift_detect, methods=["GET"]),
        Route("/api/system/pick-folder", _api_pick_folder, methods=["POST"]),
        Route("/api/system/open-folder", _api_open_folder, methods=["POST"]),
        Route("/api/system/open-url", _api_open_external_url, methods=["POST"]),
        Route("/api/system/copy-clipboard", _api_copy_clipboard, methods=["POST"]),
        Route("/api/import/start", _api_import_start, methods=["POST"]),
        Route("/api/import/status", _api_import_status, methods=["GET"]),
        Route("/api/sync/start", _api_sync_start, methods=["POST"]),
        Route("/api/sync/status", _api_sync_status, methods=["GET"]),
        Route("/api/readiness", _api_readiness, methods=["GET"]),
        Route("/api/playbook", _api_get_playbook, methods=["GET"]),
        Route("/api/playbook", _api_save_playbook, methods=["PUT"]),
        Route("/api/playbook/generate", _api_generate_playbook, methods=["POST"]),
        Route("/api/playbook/status", _api_playbook_status, methods=["GET"]),
        Route("/api/plan", _api_get_plan, methods=["GET"]),
        Route("/api/notes/{note_id:int}", _api_delete_note, methods=["DELETE"]),
        Route("/api/workouts", _api_list_workouts, methods=["GET"]),
        Route("/api/workouts/sync-zwift", _api_sync_workouts_zwift, methods=["POST"]),
        Route("/api/workouts/paste", _api_paste_workout, methods=["POST"]),
        Route("/api/workouts/export", _api_export_workout_dialog, methods=["POST"]),
        Route("/api/workouts/{filename}", _api_download_workout, methods=["GET"]),
        Route("/api/chats", _api_list_chats, methods=["GET"]),
        Route("/api/chats", _api_create_chat, methods=["POST"]),
        Route("/api/chats/{session_id}", _api_get_chat, methods=["GET"]),
        Route("/api/chats/{session_id}", _api_delete_chat, methods=["DELETE"]),
        Route("/api/chats/{session_id}/stream", _api_stream_chat, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(static_dir)), name="static"),
    ]
    app = Starlette(
        routes=routes,
        lifespan=_lifespan,
        middleware=[
            Middleware(
                _DesktopSecurityMiddleware,
                auth_token=token,
                allowed_hosts=allowed_hosts,
            )
        ],
    )
    app.state.auth_token = token
    return app
