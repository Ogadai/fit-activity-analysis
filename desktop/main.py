"""Entrypoint for the standalone Windows Cycling Coach Desktop App.

Starts the local Starlette server on ``127.0.0.1:<free_port>`` and opens it inside a
native Windows desktop window via ``pywebview`` (Edge WebView2) — no Python install,
Docker, or browser setup required when packaged with PyInstaller.

Pass ``--browser`` to open in the default web browser instead of a native window
(helpful during local development).
"""

from __future__ import annotations

import argparse
import logging
import os
import secrets
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

# Ensure repository root is importable before loading desktop/src modules
_BUNDLE_ROOT = (
    Path(sys._MEIPASS)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")
    else Path(__file__).resolve().parent.parent
)
if str(_BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_ROOT))

# Apply persisted user settings BEFORE importing src.config / src.db
from desktop import settings as desktop_settings  # noqa: E402

desktop_settings.apply_settings_to_runtime()

import uvicorn  # noqa: E402
from desktop import web_app  # noqa: E402

logger = logging.getLogger("cycling_coach.desktop")


def _find_free_port(preferred: int = 8765) -> int:
    """Bind to a free localhost port (preferring 8765 for clean URLs, else OS-assigned)."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Could not allocate a free localhost port.")


def _wait_for_server(url: str, auth_token: str, timeout_sec: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(
                f"{url}/api/settings",
                headers={"X-Coach-Token": auth_token},
            )
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _configure_logging() -> None:
    log_dir = desktop_settings.get_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "cycling_coach.log"

    # In PyInstaller windowed mode (console=False), sys.stdout and sys.stderr are None.
    # Redirect them to a safe file stream so print() and libraries calling .isatty() never crash.
    had_console = sys.stdout is not None
    if sys.stdout is None or sys.stderr is None:
        try:
            stdio_fh = open(log_dir / "stdio.log", "a", encoding="utf-8", buffering=1)
        except OSError:
            stdio_fh = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = stdio_fh
        if sys.stderr is None:
            sys.stderr = stdio_fh

    handlers: list[logging.Handler] = [logging.FileHandler(log_file, encoding="utf-8")]
    if had_console and sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Cycling Coach Desktop App")
    parser.add_argument("--browser", action="store_true", help="Open in default web browser instead of native window")
    parser.add_argument("--port", type=int, default=8765, help="Preferred localhost port")
    parser.add_argument("--no-open", action="store_true", help="Run local server without opening window/browser")
    args = parser.parse_args()

    _configure_logging()
    port = _find_free_port(preferred=args.port)
    url = f"http://127.0.0.1:{port}"
    auth_token = secrets.token_urlsafe(32)
    launch_url = f"{url}/?token={auth_token}"
    logger.info("Starting AI Cycling Coach desktop server at %s (data dir: %s)", url, desktop_settings.get_data_dir())

    app = web_app.create_desktop_app(
        auth_token=auth_token,
        allowed_hosts={f"127.0.0.1:{port}"},
    )
    uv_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        log_config=None,
        use_colors=False,
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    server_thread = threading.Thread(target=server.run, daemon=True, name="coach-uvicorn")
    server_thread.start()

    if not _wait_for_server(url, auth_token):
        logger.error("Local server did not start within 15 seconds.")
        sys.exit(1)

    if args.no_open:
        if sys.stdout is not None and sys.stdout.isatty():
            print(f"Open in browser: {launch_url}")
        try:
            server_thread.join()
        except KeyboardInterrupt:
            server.should_exit = True
        return

    use_native = not args.browser
    if use_native:
        try:
            import webview

            window_ref: dict[str, object] = {}

            def _native_pick_folder(title: str = "Select Folder") -> str:
                win = window_ref.get("win")
                if win is None:
                    return ""
                dialog_type = getattr(webview, "FileDialog", None)
                folder_mode = (
                    dialog_type.FOLDER if dialog_type is not None else getattr(webview, "FOLDER_DIALOG", 20)
                )
                result = win.create_file_dialog(folder_mode)  # type: ignore[attr-defined]
                if result and len(result) > 0:
                    return str(result[0])
                return ""

            def _native_save_file(
                default_name: str = "cycling_archive.csv",
                directory: str = "",
                file_types: tuple[str, ...] = ("All files (*.*)",),
            ) -> str:
                win = window_ref.get("win")
                if win is None:
                    return ""
                dialog_type = getattr(webview, "FileDialog", None)
                save_mode = (
                    dialog_type.SAVE if dialog_type is not None else getattr(webview, "SAVE_DIALOG", 30)
                )
                result = win.create_file_dialog(  # type: ignore[attr-defined]
                    save_mode,
                    directory=directory or str(Path.home() / "Downloads"),
                    save_filename=default_name,
                    file_types=file_types,
                )
                if isinstance(result, (list, tuple)):
                    return str(result[0]) if result else ""
                return str(result) if result else ""

            web_app.set_native_folder_picker(_native_pick_folder)
            web_app.set_native_save_file_picker(_native_save_file)
            try:
                webview.settings["ALLOW_DOWNLOADS"] = True
            except Exception:
                pass

            win = webview.create_window(
                title="AI Cycling Coach",
                url=launch_url,
                width=1280,
                height=840,
                min_size=(960, 640),
                background_color="#0f172a",
                text_select=True,
            )
            window_ref["win"] = win
            app_icon = _BUNDLE_ROOT / "desktop" / "static" / "app_icon.ico"
            webview.start(
                gui="edgechromium" if sys.platform == "win32" else None,
                icon=str(app_icon) if app_icon.is_file() else None,
            )
            server.should_exit = True
            return
        except Exception as exc:
            logger.warning("Could not open native desktop window (%s); falling back to browser.", exc)

    # Browser fallback
    webbrowser.open(launch_url)
    try:
        while server_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.should_exit = True


if __name__ == "__main__":
    main()
