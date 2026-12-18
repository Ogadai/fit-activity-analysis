# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Windows AI Cycling Coach desktop app.

Builds an isolated, zero-Python-required Windows distribution under
``desktop/dist/CyclingCoach/`` containing ``CyclingCoach.exe`` and all
bundled runtime files.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent
APP_ICON = SPEC_DIR / "static" / "app_icon.ico"

datas = [
    (str(REPO_ROOT / "analyse-activities.py"), "."),
    (str(REPO_ROOT / "desktop" / "static"), "desktop/static"),
]
datas += collect_data_files("certifi")
datas += collect_data_files("webview")
datas += collect_data_files("fitdecode")

hiddenimports = [
    "src",
    "src.config",
    "src.db",
    "src.zwift_workout",
    "desktop",
    "desktop.settings",
    "desktop.zwift_detect",
    "desktop.archive_importer",
    "desktop.playbook_generator",
    "desktop.coach_tools",
    "desktop.chat_db",
    "desktop.gemini_coach",
    "desktop.web_app",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "starlette.staticfiles",
    "google.genai",
    "webview.platforms.winforms",
    "webview.platforms.edgechromium",
]
hiddenimports += collect_submodules("google.genai")

# Explicitly exclude heavy unrelated packages if ever present in the build env
excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "diffusers",
    "scipy",
    "matplotlib",
    "sklearn",
    "cv2",
    "IPython",
    "jupyter",
    "pytest",
]

a = Analysis(
    [str(SPEC_DIR / "main.py")],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CyclingCoach",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(APP_ICON) if APP_ICON.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="CyclingCoach",
)
