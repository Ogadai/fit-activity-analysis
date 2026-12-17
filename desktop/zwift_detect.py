"""Auto-detect local Windows Zwift user IDs, Workouts folders, and Activities folders."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_NUMERIC_ID_RE = re.compile(r"^\d{3,12}$")
_WIN_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_LOG_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Workouts[/\\](\d{4,12})", re.IGNORECASE),
    re.compile(r"(?:player_id|playerId|user_id|userId|User\s*ID)\s*[:=]\s*['\"]?(\d{4,12})", re.IGNORECASE),
)


def is_unsafe_local_path(raw: str) -> bool:
    """
    Return True if ``raw`` is a UNC/network path, Windows extended/device path
    (``\\\\?\\...``, ``\\\\.\\...``), or otherwise unsafe local directory path.

    Checked purely via string inspection BEFORE any filesystem syscall so Windows
    never attempts an outbound SMB/WebDAV NTLM authentication.
    """
    val = (raw or "").strip()
    if not val:
        return True
    if "\x00" in val or "\r" in val or "\n" in val:
        return True
    # Reject UNC paths (\\host\share, //host/share) and Windows extended/device paths (\\?\, \\.\)
    if val.startswith(("\\\\", "//", "\\/", "/\\")):
        return True
    if val.lower().startswith("file:"):
        return True

    expanded = os.path.expanduser(val)
    if expanded.startswith(("\\\\", "//", "\\/", "/\\")):
        return True

    if os.name == "nt":
        # Require an explicit local drive root (e.g. C:\...) — rejects drive-relative C:foo and relative paths
        if not _WIN_DRIVE_ABS_RE.match(expanded):
            return True
        # Reject reserved DOS device names in any path component
        for part in re.split(r"[/\\]+", expanded[2:]):
            stem = part.split(".", 1)[0].upper()
            if stem in _WIN_RESERVED_NAMES:
                return True
    else:
        if not os.path.isabs(expanded):
            return True

    return False


def validate_safe_local_dir(raw: str) -> Path:
    """Validate and return a safe local directory ``Path``, raising ``ValueError`` if unsafe."""
    val = (raw or "").strip()
    if is_unsafe_local_path(val):
        raise ValueError(
            "Network (UNC) and device paths are not permitted. Please choose a local folder on this PC."
        )
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(val))))


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def get_windows_documents_dir() -> Path:
    """Resolve the user's real Windows Documents folder (handles OneDrive redirection)."""
    if os.name == "nt":
        try:
            import ctypes

            buf = ctypes.create_unicode_buffer(260)
            # CSIDL_PERSONAL = 5 (My Documents)
            res = ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf)
            if res == 0 and buf.value:
                p = Path(buf.value)
                if _safe_is_dir(p):
                    return p
        except Exception:
            pass
    return Path.home() / "Documents"


def _candidate_zwift_roots() -> list[tuple[str, Path]]:
    """Return deduplicated candidate Zwift base folders in priority order."""
    candidates: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def _add(label: str, path: Path | None) -> None:
        if path is None:
            return
        try:
            key = str(path.resolve()).lower()
        except Exception:
            key = str(path).lower()
        if key not in seen:
            seen.add(key)
            candidates.append((label, path))

    if os.name == "nt":
        local_appdata = os.getenv("LOCALAPPDATA", "").strip()
        if local_appdata:
            _add("LocalAppData", Path(local_appdata) / "Zwift")

    docs = get_windows_documents_dir()
    _add("Documents", docs / "Zwift")
    _add("UserDocuments", Path.home() / "Documents" / "Zwift")
    return candidates


def _extract_ids_from_logs(roots: list[tuple[str, Path]]) -> set[str]:
    """Scan the tail of local Zwift Log.txt files for numeric user IDs."""
    found: set[str] = set()
    for _, root in roots:
        log_dir = root / "Logs"
        if not _safe_is_dir(log_dir):
            continue
        for name in ("Log.txt", "Log (old 1).txt"):
            log_file = log_dir / name
            if not _safe_is_file(log_file):
                continue
            try:
                size = log_file.stat().st_size
                with log_file.open("rb") as fh:
                    if size > 256_000:
                        fh.seek(size - 256_000)
                    chunk = fh.read().decode("utf-8", errors="ignore")
                for pattern in _LOG_ID_PATTERNS:
                    for match in pattern.findall(chunk):
                        if match != "0" and _NUMERIC_ID_RE.match(match):
                            found.add(match)
            except Exception:
                continue
    return found


def detect_zwift_environment() -> dict[str, Any]:
    """
    Detect installed Zwift Workouts roots, numeric Zwift user IDs, and local Activities folders.

    Returns a dictionary safe for direct JSON serialization to the Setup Wizard / Settings UI.
    """
    roots = _candidate_zwift_roots()
    log_ids = _extract_ids_from_logs(roots)

    profiles: list[dict[str, Any]] = []
    workouts_roots: list[str] = []
    activities_dirs: list[dict[str, Any]] = []
    seen_profile_keys: set[tuple[str, str]] = set()

    for source_label, root in roots:
        workouts_root = root / "Workouts"
        if _safe_is_dir(workouts_root):
            workouts_roots.append(str(workouts_root))
            try:
                for child in workouts_root.iterdir():
                    if not _safe_is_dir(child):
                        continue
                    name = child.name.strip()
                    if not _NUMERIC_ID_RE.match(name):
                        continue
                    key = (name, str(child).lower())
                    if key in seen_profile_keys:
                        continue
                    seen_profile_keys.add(key)

                    zwo_files = list(child.glob("*.zwo"))
                    try:
                        mtimes = [child.stat().st_mtime] + [f.stat().st_mtime for f in zwo_files]
                        latest_mtime = max(mtimes)
                        last_mod_iso = datetime.fromtimestamp(latest_mtime, tz=timezone.utc).strftime(
                            "%Y-%m-%d"
                        )
                    except Exception:
                        latest_mtime = 0.0
                        last_mod_iso = ""

                    profiles.append(
                        {
                            "zwift_id": name,
                            "workouts_dir": str(child),
                            "source": source_label,
                            "zwo_count": len(zwo_files),
                            "in_logs": name in log_ids,
                            "last_modified": last_mod_iso,
                            "_score": (
                                (100 if source_label == "LocalAppData" else 50)
                                + (40 if name in log_ids else 0)
                                + (20 if len(zwo_files) > 0 else 0)
                                + (10 if name != "0" else -50)
                            ),
                            "_mtime": latest_mtime,
                        }
                    )
            except Exception:
                pass

        act_dir = root / "Activities"
        if _safe_is_dir(act_dir):
            try:
                fit_count = sum(
                    1
                    for p in act_dir.iterdir()
                    if _safe_is_file(p) and p.name.lower().endswith((".fit", ".fit.gz"))
                )
            except Exception:
                fit_count = 0
            if fit_count > 0:
                activities_dirs.append(
                    {
                        "path": str(act_dir),
                        "source": source_label,
                        "fit_count": fit_count,
                    }
                )

    # If Log.txt revealed an ID whose Workouts subfolder doesn't exist yet, suggest it
    known_ids = {p["zwift_id"] for p in profiles}
    default_workouts_root = (
        Path(workouts_roots[0])
        if workouts_roots
        else (get_windows_documents_dir() / "Zwift" / "Workouts")
    )
    for lid in sorted(log_ids):
        if lid not in known_ids:
            profiles.append(
                {
                    "zwift_id": lid,
                    "workouts_dir": str(default_workouts_root / lid),
                    "source": "Zwift Log",
                    "zwo_count": 0,
                    "in_logs": True,
                    "last_modified": "",
                    "_score": 70,
                    "_mtime": 0.0,
                }
            )

    profiles.sort(key=lambda item: (item["_score"], item["_mtime"]), reverse=True)
    cleaned_profiles = [
        {k: v for k, v in p.items() if not k.startswith("_")}
        for p in profiles
    ]

    recommended = cleaned_profiles[0] if cleaned_profiles else None
    return {
        "detected": bool(cleaned_profiles or workouts_roots or activities_dirs),
        "recommended_zwift_id": recommended["zwift_id"] if recommended else "",
        "recommended_workouts_dir": recommended["workouts_dir"] if recommended else "",
        "profiles": cleaned_profiles,
        "workouts_roots": workouts_roots,
        "default_workouts_root": str(default_workouts_root),
        "activities_dirs": activities_dirs,
    }


def resolve_zwift_workouts_destination(
    zwift_id: str = "",
    custom_dir: str = "",
) -> Path | None:
    """
    Determine the local Zwift custom workouts destination directory for syncing ``.zwo`` files.

    - If ``custom_dir`` is provided, use it directly (if it points to the ``Workouts`` root
      and ``zwift_id`` is set, append ``zwift_id``).
    - Otherwise, if ``zwift_id`` is provided, place files under the detected Zwift Workouts root
      (``%LOCALAPPDATA%\\Zwift\\Workouts\\<id>`` if it exists, else ``Documents\\Zwift\\Workouts\\<id>``).
    """
    clean_id = re.sub(r"\D+", "", (zwift_id or "").strip())
    raw_dir = (custom_dir or "").strip()

    if raw_dir:
        if is_unsafe_local_path(raw_dir):
            return None
        p = Path(os.path.normpath(os.path.abspath(os.path.expanduser(raw_dir))))
        if clean_id and p.name.lower() == "workouts":
            return p / clean_id
        return p

    if clean_id:
        env = detect_zwift_environment()
        for prof in env["profiles"]:
            if prof["zwift_id"] == clean_id:
                return Path(prof["workouts_dir"])
        return Path(env["default_workouts_root"]) / clean_id

    return None
