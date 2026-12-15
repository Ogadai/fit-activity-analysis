# Strava AI Cycling Coach & MCP Server

Ingests Strava cycling activities (from historical `.fit` / `.fit.gz` bulk exports and live Strava v3 API streams), computes power/heart-rate training metrics, stores them in SQLite (`server/cycling.db`) and CSV (`server/enriched_activities.csv`), and exposes your dataset alongside `server/playbook.md` over a **FastMCP** server (Streamable HTTP `/mcp` and SSE `/sse`).

---

## Data Directory Layout (`./server/`)

When running locally, `DATA_DIR` defaults to `./server` (in Docker it is mounted at `/app/server`):

- `server/strava_export/` — Unzipped Strava bulk archive (`activities.csv` + FIT files) for initial historical ingestion
- `server/enriched_activities.csv` — Master enriched activity dataset
- `server/cycling.db` — Auto-generated SQLite database (seeded from `enriched_activities.csv` and updated by API syncs)
- `server/playbook.md` — Your personal training analysis and responder rules
- `server/.strava_tokens.json` — Strava OAuth2 credentials and cached tokens (`client_id`, `client_secret`, `refresh_token`)

---

## Initial Ingestion of Exported Strava History

1. Request and download your **Strava account archive** (Bulk Export), then extract it so that `activities.csv` and the activity files sit under `server/strava_export/`:
   ```text
   server/strava_export/
   ├── activities.csv
   └── activities/
       ├── 1234567890.fit.gz
       └── ...
   ```
   *(If your export is in a different folder, set the `STRAVA_DIR` environment variable to that path.)*

2. Run the bulk parser to enrich all historical activities:
   ```powershell
   python analyse-activities.py --mode bulk
   ```
   This sorts `activities.csv` chronologically, parses `.fit` / `.fit.gz` streams, computes rolling 90-day `effective_ftp`, 365-day `effective_max_hr`, Normalized Power, IF, VI, zones, peak powers, HIIT surges, aerobic decoupling, and climbing percentage, and writes `server/enriched_activities.csv`.

3. Seed the SQLite database from the generated CSV (or start the MCP server, which seeds automatically on startup):
   ```powershell
   python -c "from src import db; print('Inserted rows:', db.seed_from_csv())"
   ```

---

## Running Locally on Windows (Without Docker)

### 1. Create a Virtual Environment & Install Dependencies
From the repository root in PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)
`src/config.py` reads standard OS environment variables (it does not auto-load `.env` files). Defaults work out of the box (`DATA_DIR=./server`, `MCP_PORT=8050`, `FTP=250`, `MAX_HR=185`, `SYNC_CRON_HOUR=2`).

To override any setting in PowerShell for the current session:
```powershell
$env:FTP = "250"
$env:MAX_HR = "185"
$env:MCP_PORT = "8050"
```

### 3. Ingest from History Export (Bulk)
If you haven't generated `server/enriched_activities.csv` yet:
```powershell
python analyse-activities.py --mode bulk
```

### 4. Ingest from Intervals.icu (Recommended — Free Official API)
1. In Intervals.icu, go to **Settings → Developer Settings** and generate an **API Key**.
   *(Make sure your Garmin, Zwift, Wahoo, or other sources are connected directly to Intervals.icu rather than only via Strava, as Strava-sourced activities cannot be exported through the Intervals.icu API.)*
2. Set `INTERVALS_API_KEY` in `.env` (or PowerShell):
   ```powershell
   $env:INTERVALS_API_KEY = "YOUR_INTERVALS_API_KEY"
   ```
   *(Optional: `INTERVALS_ATHLETE_ID` defaults to `0`, which automatically resolves to the API key owner.)*
3. Fetch and enrich recent activities:
   ```powershell
   python analyse-activities.py --mode intervals --limit 30
   ```
   Intervals.icu mode downloads each activity's `.fit.gz` file (falling back to 1Hz JSON streams if needed), deduplicates against both Activity ID and start timestamp (±90s, so historical Strava rides are never duplicated), appends new rows to `server/enriched_activities.csv`, and inserts them into `server/cycling.db`.

   When `SYNC_SOURCE=auto` (the default), the background scheduler automatically uses **Intervals.icu** whenever `INTERVALS_API_KEY` is set, falling back to Strava otherwise. Set `SYNC_SOURCE=intervals`, `strava`, or `none` in `.env` to pin a specific provider.

### 4b. Ingest from the Strava API (Alternative)
Provide Strava OAuth2 credentials either in `server/.strava_tokens.json`:
```json
{
  "client_id": "YOUR_CLIENT_ID",
  "client_secret": "YOUR_CLIENT_SECRET",
  "refresh_token": "YOUR_REFRESH_TOKEN"
}
```
or via PowerShell environment variables:
```powershell
$env:STRAVA_CLIENT_ID = "YOUR_CLIENT_ID"
$env:STRAVA_CLIENT_SECRET = "YOUR_CLIENT_SECRET"
$env:STRAVA_REFRESH_TOKEN = "YOUR_REFRESH_TOKEN"
```

Then fetch and enrich recent activities:
```powershell
python analyse-activities.py --mode api --limit 30
```
Optional flags:
- `--limit N` — Max recent activities to inspect (default: `30`)
- `--after-days N` — Only check activities from the last `N` days

API mode appends new activities to `server/enriched_activities.csv` and inserts them directly into `server/cycling.db`.

### 5. Updating the SQLite Database (`server/cycling.db`)
- **Incremental CSV seed:** If you ran `--mode bulk` or updated `server/enriched_activities.csv`, import any missing `Activity ID` rows into `server/cycling.db`:
  ```powershell
  python -c "from src import db; print('Inserted rows:', db.seed_from_csv())"
  ```
- **Full rebuild:** To rebuild `server/cycling.db` from scratch from `server/enriched_activities.csv`, delete `server/cycling.db` and re-run the command above.

### 6. Start the MCP Server Locally
Optionally place your `playbook.md` in `server/playbook.md`, then start the server:
```powershell
python -m src.mcp_server
```
On startup, the server:
1. Seeds `server/cycling.db` from `server/enriched_activities.csv`.
2. Starts the APScheduler background worker (runs an immediate Strava API sync and schedules daily syncs at `SYNC_CRON_HOUR`, default `02:00`).
3. Serves the FastMCP endpoints at `http://localhost:8050/mcp` (Streamable HTTP) and `http://localhost:8050/sse` (SSE).

### 7. Connect Your MCP Client (Antigravity)
Add the local SSE URL to your Antigravity MCP settings:
```text
http://localhost:8050/sse
```

Available MCP tools and resources:
- **Tools:** `get_coaching_brief`, `get_training_playbook`, `get_current_readiness`, `get_recent_activities`, `get_activity_timeline`, `sync_activities_now`, `sync_intervals_now`, `sync_strava_now`, `query_training_database`, `save_training_plan`, `get_training_plan`, `update_training_plan`, `save_athlete_note`, `get_athlete_notes`, `update_athlete_note`, `get_zwift_workout_guide`, `save_zwift_workout`, `list_zwift_workouts`
- **Resources:** `coach://playbook`, `coach://status-summary`, `coach://training-plan`, `coach://athlete-notes`, `coach://zwift-zwo-guide`
- **Prompts:** `daily_coaching_check`, `create_zwift_workout`

---

## Docker Deployment (Debian Server)

1. Copy your files into `./server/` on the Debian host:
   - `server/enriched_activities.csv` *(or place your unzipped Strava export in `server/strava_export/` to generate it inside Docker — see step 3a)*
   - `server/playbook.md`
   - `server/.strava_tokens.json`
2. Optionally create a `.env` file from `.env.example` to configure `FTP`, `MAX_HR`, `MCP_PORT`, `SYNC_CRON_HOUR`, or Strava credentials.
3. Build and start the container:
   ```bash
   docker compose up -d --build
   ```
   **3a. Optional — Run initial bulk history ingestion inside Docker:**  
   If you placed your unzipped Strava bulk export at `./server/strava_export/` instead of copying a pre-built `enriched_activities.csv`, run the bulk ingestion in a one-off container before starting the service (or `exec` into the running container):
   ```bash
   # Before `docker compose up -d`:
   docker compose run --rm cycling-mcp python analyse-activities.py --mode bulk
   docker compose up -d --build
   ```
   If the container is already running, run bulk ingestion and then seed/restart so `cycling.db` picks up the new CSV:
   ```bash
   docker compose exec cycling-mcp python analyse-activities.py --mode bulk
   docker compose exec cycling-mcp python -c "from src import db; print('Inserted rows:', db.seed_from_csv())"
   ```
4. Add the MCP server URL (`http://<debian-server-ip>:8050/sse`) to your Antigravity MCP settings.

---

## Mobile Setup (Tailscale + Open WebUI)

`docker-compose.yml` includes a dedicated Tailscale sidecar (`ts-cycling-coach`) and Open WebUI (`open-webui`) listening on port `80` inside the sidecar's network namespace. This gives the chat UI its own Tailscale hostname (`http://cycling-coach`) without conflicting with port `80` on the Debian host.

1. **Configure `.env`:**
   Copy `.env.example` to `.env` and set:
   - `TS_AUTHKEY` — A Tailscale auth key (reusable or one-off, from the Tailscale Admin Console)
   - `TS_HOSTNAME` — Tailscale node name (defaults to `cycling-coach`)
   - `GEMINI_API_KEY` — Your Google Gemini API key
   - `WEBUI_SECRET_KEY` — A long random string (required so Open WebUI persists MCP tool connections across restarts)

2. **Start the stack and open the UI:**
   ```bash
   docker compose up -d --build
   ```
   From any phone or desktop on your Tailscale tailnet, open `http://cycling-coach` and create your admin account.

3. **Connect the Strava Cycling Coach MCP server:**
   In Open WebUI, go to **Admin Panel → Settings → External Tools → Add Server** (`+`):
   - **Type:** `MCP (Streamable HTTP)`
   - **URL:** `http://cycling-mcp:8050/mcp`
   - **Auth:** `None`
   Save and verify the connection discovers the tools (`get_training_playbook`, `get_current_readiness`, `get_recent_activities`, `get_activity_timeline`, `save_training_plan`, `get_training_plan`, `update_training_plan`, `save_athlete_note`, `get_athlete_notes`, `update_athlete_note`, `sync_activities_now`, `sync_intervals_now`, `sync_strava_now`, `query_training_database`).

   > **Note on existing Open WebUI databases:** `docker-compose.yml` points Open WebUI's `OPENAI_API_BASE_URL` at `http://cycling-mcp:8050/gemini/v1`, a built-in compatibility proxy that fixes Gemini's missing SSE `tool_calls[].index`, preserves `thought_signature` across multi-turn tool calls, and flattens MCP `anyOf` parameter schemas so **Native** function calling works reliably. If you already initialized Open WebUI before this change, also update the OpenAI API URL under **Admin Panel → Settings → Connections** to `http://cycling-mcp:8050/gemini/v1` and save.

4. **Create a "Cycling Coach" custom model preset:**
   Go to **Workspace → Models → Create a Model**:
   - **Name:** `Cycling Coach`
   - **Base Model:** `gemini-2.5-pro`
   - **Tools:** Enable the Strava Cycling Coach MCP server added in step 3
   - **Advanced Params → Function Calling:** `Native` *(required for multi-step tool chains like reading readiness and then calling `save_training_plan()`)*
   - **System Prompt:**
     ```text
     You are my personal AI cycling coach. Whenever I ask for cycling or Zwift training advice, session recommendations, training plans, or recovery guidance, ALWAYS call get_coaching_brief(days=10) first (it loads my playbook, readiness/CTL/ATL/TSB/FTP, recent rides, active training plan, and athlete notes in a single call). Base all target wattages on my rolling effective_ftp and heart rate caps on effective_max_hr. Whenever you create or revise a training plan, call save_training_plan() (or update_training_plan()) to store it in the database. Whenever I share schedule constraints, injuries, or preferences, save them with save_athlete_note(). Whenever I ask you to create or save a Zwift workout file (.zwo), call get_zwift_workout_guide() first, design a fun and engaging workout with well-timed <textevent> in-ride messages that explain the purpose/benefits and entertain and motivate the rider, and save it with save_zwift_workout(filename, zwo_xml). If save_zwift_workout() reports validation errors, fix them and retry until saved.
     ```
   Save the model and select **Cycling Coach** for mobile and desktop coaching chats.

---

## Household Multi-User Setup (Isolated Containers)

`docker-compose.yml` supports additional household members via isolated MCP containers sharing the same Docker image, each mounted to its own folder under `./server/users/<name>/`:

| User | Container | MCP Entrypoint | Internal MCP URL | Data Folder | Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary (existing)** | `cycling-mcp` | `src.mcp_server` | `http://cycling-mcp:8050/mcp` | `./server/` | Existing config |
| **Chris (Cycling)** | `cycling-mcp-chris` | `src.mcp_server` | `http://cycling-mcp-chris:8050/mcp` | `./server/users/chris/` | FTP `105` W, Max HR `205` bpm |
| **Alex (Fitness — gym, kickboxing, etc.)** | `fitness-mcp-alex` | `src.mcp_server_fitness` | `http://fitness-mcp-alex:8050/mcp` | `./server/users/alex/` | Max HR `202` bpm |

Each user folder holds its own `cycling.db`, `enriched_activities.csv`, `playbook.md`, and (once connected) `.strava_tokens.json`, giving complete data and SQL isolation without affecting the primary user.

### 1. Prepare Folders & `.env`
1. Copy or create starter playbooks in `./server/users/chris/playbook.md` and `./server/users/alex/playbook.md` on the server host.
2. Add the optional `CHRIS_*` and `ALEX_*` settings from `.env.example` to your `.env` file. Both default to `SYNC_SOURCE=none` so they start cleanly without Strava/Intervals.icu credentials.
3. Rebuild and start the stack:
   ```bash
   docker compose up -d --build
   ```

### 2. Configure Open WebUI Access Control & Models
Open WebUI continues routing all Gemini requests through `http://cycling-mcp:8050/gemini/v1`. To isolate each household member's coach:

1. **Create User Groups:** In **Admin Panel → Users → Groups**, create a group for each user (e.g. `Chris`, `Alex`, and optionally one for yourself).
2. **Add External MCP Tool Servers:** In **Admin Panel → Settings → External Tools → Add Server (`+`)** (Type: `MCP (Streamable HTTP)`, Auth: `None`):
   - **Chris's Cycling Coach:** `http://cycling-mcp-chris:8050/mcp` — restrict access to group `Chris`.
   - **Alex's Fitness Coach:** `http://fitness-mcp-alex:8050/mcp` — restrict access to group `Alex`.
3. **Create Workspace Model Presets** (Base Model: `gemini-2.5-pro`, **Advanced Params → Function Calling:** `Native`):
   - **Chris's Model (`Cycling Coach — Chris`):** Attach Chris's MCP server, restrict access to group `Chris`, and use the Cycling Coach system prompt above.
   - **Alex's Model (`Fitness Coach`):** Attach Alex's MCP server, restrict access to group `Alex`, and use:
     ```text
     You are my personal AI fitness and strength/conditioning coach (gym, kickboxing, conditioning, and mobility — not cycling). Whenever I ask for workout advice, session recommendations, training plans, or recovery guidance, ALWAYS call get_training_playbook(), get_current_readiness(), get_recent_workouts(days=14), get_training_plan(), and get_athlete_notes() first. Base heart rate zone guidance on effective_max_hr and never mention cycling FTP or watts unless I specifically ask. Whenever I tell you about a workout I completed, call log_workout() with workout_type, duration_min, rpe (1-10), muscle_groups, exercise/round details, and any soreness. Whenever you create or revise a training plan, call save_training_plan() (or update_training_plan()). Whenever I share schedule constraints, injuries, equipment, or preferences, save them with save_athlete_note().
     ```

### 3. Enabling Device Tracking Later (Intervals.icu or Strava)
When Chris or Alex connects a watch, heart-rate strap, or smart trainer via Intervals.icu (or Strava):
1. Set their credentials and sync source in `.env`, e.g. for Alex:
   ```env
   ALEX_SYNC_SOURCE=intervals
   ALEX_INTERVALS_API_KEY=their_intervals_api_key
   ```
   *(Or place `.strava_tokens.json` in `./server/users/alex/` and set `ALEX_SYNC_SOURCE=strava`.)*
2. Recreate their container:
   ```bash
   docker compose up -d fitness-mcp-alex
   ```
   Device-tracked activities will sync automatically on startup and daily at `SYNC_CRON_HOUR`, combine with any manually logged workouts in `get_recent_workouts()` and `get_current_readiness()` (using HR/Relative Effort load fallbacks when no power meter is present), and support `linked_activity_id` so lifting notes can enrich a watch-tracked session without double-counting training load.

---

## Zwift Custom Workouts (`.zwo`) & Auto-Sync to Zwift PC

Both `cycling-mcp` (`RIDER_NAME=andy`) and `cycling-mcp-chris` (`RIDER_NAME=chris`) mount `./server/zwift_workouts:/app/workouts` and expose:
- **MCP Tool `get_zwift_workout_guide()`** (and resource `coach://zwift-zwo-guide`): Condensed `.zwo` XML reference.
- **MCP Tool `save_zwift_workout(filename, zwo_xml)`**: Strictly validates the XML against the Zwift schema (returning detailed errors for the AI to fix and retry if invalid), computes estimated IF/TSS/NP, and saves the file to `./server/zwift_workouts/<rider>/<filename>.zwo`.
- **MCP Tool `list_zwift_workouts()`**: Lists staged `.zwo` files for the rider.
- **MCP Prompt `create_zwift_workout`**: Encourages varied, engaging sessions with educational and motivating `<textevent>` cues.
- **HTTP Sync Endpoints on `cycling-mcp` (port `8050`)**:
  - `GET /workouts/{rider}` — JSON manifest with `filename`, `sha256`, `size_bytes`, `modified_at`
  - `GET /workouts/{rider}/{filename}` — Raw `.zwo` XML download
  - Optional auth: set `WORKOUT_SYNC_TOKEN` in `.env` to require `Authorization: Bearer <token>`.

### Syncing to the Windows Zwift PC (Handles Sleep/Wake)
Because the Zwift PC may be asleep when a workout is generated, workouts are staged on the always-on Debian server and pulled by the Windows Zwift PC using `scripts/sync-zwift-workouts.ps1`.

1. Copy `scripts/sync-zwift-workouts.ps1` and `scripts/install-zwift-sync-task.ps1` onto the Zwift PC (e.g. `C:\ZwiftSync\`).
2. Run the Task Scheduler installer in PowerShell on the Zwift PC:
   ```powershell
   # Recommended: Pull over HTTP from cycling-mcp (no Samba/NAS required, works over LAN or Tailscale)
   .\install-zwift-sync-task.ps1 -ServerUrl "http://<debian-server-ip>:8050"

   # Alternative: Pull from a Samba share or NAS folder (set ZWIFT_WORKOUTS_HOST_DIR in .env to that mount)
   .\install-zwift-sync-task.ps1 -SourceDir "\\debian-server\zwift_workouts"
   ```
3. The scheduled task (`SyncZwiftWorkouts`) runs automatically on:
   - **Wake from sleep** (Event ID 1 from `Microsoft-Windows-Power-Troubleshooter`, with a 15-second delay for Wi-Fi/Ethernet reconnect + built-in retries)
   - **User logon** (+15s delay)
   - **Every 15 minutes** while awake
4. It compares SHA-256 hashes and copies new/updated `.zwo` files into your local Zwift workouts folder (auto-detecting `%LOCALAPPDATA%\Zwift\Workouts\` on modern Zwift, falling back to `Documents\Zwift\Workouts\`):
   - `<ZwiftWorkouts>\140254\` (`andy`)
   - `<ZwiftWorkouts>\6189916\` (`chris`)
   Logs are written to `%LOCALAPPDATA%\ZwiftWorkoutSync\sync.log`.
