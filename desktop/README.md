# AI Cycling Coach — Standalone Windows Desktop App

A self-contained Windows desktop app packaged so non-technical friends can install and run their own personal AI Cycling Coach with **no Python installation, no Docker, no home server, and no command line**.

Everything in `desktop/` is completely isolated from the Docker / FastMCP server setup in the repository root (`Dockerfile`, `docker-compose.yml`, `requirements.txt`, `src/`, and `analyse-activities.py` are untouched).

---

## What Your Friends Get

1. **One-Click Windows Installer (`CyclingCoach-Setup.exe`)**
   - Installs into `%LOCALAPPDATA%\CyclingCoach` (no administrator password required) and adds a Start Menu / Desktop shortcut.
   - Python and every library are bundled inside the app.
2. **Guided 4-Step Setup Wizard**
   - **Profile & Zwift Auto-Detection:** Enter Name, Weight (kg), Max HR, and optional starting FTP. Automatically scans `%LOCALAPPDATA%\Zwift\Workouts`, `Documents\Zwift\Workouts`, and Zwift logs to find their numeric **Zwift User ID** and Custom Workouts folder.
   - **AI Provider (Free, No-Card Options):** Choose from **Groq** (free, no credit card, blazing fast — recommended), **Google Gemini** (`gemini-4-hydrogen` / `gemini-3.5-flash-lite` on Free Tier, or `gemini-4-neon` / `carbon` on Pay-As-You-Go), **OpenRouter** (`openrouter/free`), **Custom/Ollama** (local & offline), or **Free Web Chat Mode** (zero API keys — one-click Copy Coaching Brief + Copy Playbook Prompt + Paste `.zwo` into Zwift). Includes automatic retry on rate limits and automatic failover if you save both a Groq and Gemini key!
   - **Intervals.icu Sync:** Paste their Intervals.icu API key (with "Test Connection" + optional auto-fill of profile stats).
   - **Import Historical Zwift Archive:** Click **Browse Folder...** and point to their unzipped Zwift data export folder (or local `Documents\Zwift\Activities`). Parses every `.fit` / `.fit.gz` chronologically to compute rolling 90-day Morton 3P eFTP, 365-day Max HR, power/HR zones, HIIT surges, peak powers, and aerobic decoupling into a local SQLite database (`%APPDATA%\CyclingCoach\cycling.db`).
   - **Auto-Generated Personal Playbook:** Analyses their historical archive for empirical lag-adjusted correlations between 4-week training blocks and subsequent gains in eFTP, peak power, and aerobic efficiency — then synthesizes a deeply personalized, readable `playbook.md` right inside the app.
3. **Every-Day Launch**
   - Opens as a native Windows desktop window (using Windows Edge WebView2 via `pywebview`).
   - Automatically runs a quick background sync from **Intervals.icu** on startup.
   - Drops straight into a pre-configured **Coach Chat** UI wired directly to their local database, readiness, Personal Playbook, active training plan, athlete notes, and **Zwift `.zwo` workout creator** (which validates XML and copies `.zwo` files straight into their Zwift Custom Workouts folder).

---

## Building the Windows Installer (For You)

From the repository root in PowerShell:

```powershell
# Optional (one-time) if you want a single CyclingCoach-Setup.exe installer:
winget install JRSoftware.InnoSetup

# Build standalone app + portable ZIP + CyclingCoach-Setup.exe:
.\desktop\build_windows.ps1
```

Outputs are placed in `desktop\output\`:
- `CyclingCoach-Setup.exe` — Single double-clickable Windows installer (recommended to share with friends).
- `CyclingCoach-Windows-Portable.zip` — Unzip-and-run portable alternative (`CyclingCoach.exe`).

---

## Running Locally During Development

```powershell
python -m venv desktop\.venv
.\desktop\.venv\Scripts\pip.exe install -r desktop\requirements.txt

# Launch native desktop window:
.\desktop\.venv\Scripts\python.exe desktop\main.py

# Or launch in your default browser with a temporary test data directory:
$env:CYCLING_COACH_DATA_DIR = ".\desktop\test_data"
.\desktop\.venv\Scripts\python.exe desktop\main.py --browser
```

---

## Quick Start Message to Send Your Friends

> **How to set up your AI Cycling Coach (Windows):**
> 1. Download and run **`CyclingCoach-Setup.exe`** (if Windows SmartScreen asks, click *More info → Run anyway*).
> 2. Before opening, pick **one** free AI option (no credit card needed):
>    - **Groq (Recommended Free API):** Visit `https://console.groq.com/keys` → **Create API Key** (free, fast, reliable).
>    - **Or Google Gemini Free Tier:** Visit `https://aistudio.google.com/apikey` → **Create API key** (works with `gemini-4-hydrogen` / `gemini-3.5-flash-lite` with automatic retry).
>    - **Or Zero-Key Web Chat Mode:** Skip API keys altogether and use the app's one-click **Copy Web Brief** button with free ChatGPT, Gemini, or Claude in your browser!
>    - **Intervals.icu API key (recommended for auto-sync):** Visit `https://intervals.icu/settings` → **Developer Settings** → **API Key** (connect Zwift/Garmin/Wahoo directly to Intervals.icu so rides sync cleanly).
>    - **Zwift Ride History (optional but awesome):** Request your data export on `zwift.com`, download the ZIP when ready, and unzip it to a folder on your PC.
> 3. Launch **AI Cycling Coach** from your Desktop/Start Menu and follow the 4-step wizard!
> 4. Check out the **My Playbook** tab after setup — it analyses your ride history to show what training actually makes *you* faster.
> 5. Every time you open the app after that, it automatically syncs your latest rides from Intervals.icu and opens your Coach ready to chat, build plans, and drop custom workouts straight into Zwift.
