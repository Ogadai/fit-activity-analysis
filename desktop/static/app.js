/* AI Cycling Coach — Standalone Desktop App Frontend (Zero External Dependencies) */
(() => {
  "use strict";

  const state = {
    settings: null,
    zwiftEnv: null,
    readiness: null,
    sessions: [],
    activeSessionId: null,
    activeView: "chat",
    streaming: false,
    wizardStep: 1,
    intervalsProfile: null,
    syncPollTimer: null,
    importPollTimer: null,
    playbookPollTimer: null,
    playbookMarkdown: "",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // -------------------------------------------------------------------------
  // Safe HTML Escaping & Zero-Dependency Markdown Renderer (with GFM Tables)
  // -------------------------------------------------------------------------
  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInline(text) {
    let out = escHtml(text);
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    out = out.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
    return out;
  }

  function renderMarkdown(md) {
    const raw = String(md ?? "").replace(/\r\n/g, "\n");
    if (!raw.trim()) return "";

    // Extract fenced code blocks first so their contents aren't parsed as markdown
    const codeBlocks = [];
    const withPlaceholders = raw.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, _lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${escHtml(code.replace(/\n$/, ""))}</code></pre>`);
      return `\n@@CODEBLOCK_${idx}@@\n`;
    });

    const lines = withPlaceholders.split("\n");
    const html = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i++;
        continue;
      }

      const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        html.push(codeBlocks[Number(codeMatch[1])]);
        i++;
        continue;
      }

      if (/^---+$/.test(trimmed) || /^\*\*\*+$/.test(trimmed)) {
        html.push("<hr />");
        i++;
        continue;
      }

      const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        const level = heading[1].length;
        html.push(`<h${level}>${renderInline(heading[2])}</h${level}>`);
        i++;
        continue;
      }

      // Blockquote
      if (trimmed.startsWith(">")) {
        const quoteLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        html.push(`<blockquote>${quoteLines.map(renderInline).join("<br />")}</blockquote>`);
        continue;
      }

      // GFM Table
      if (
        trimmed.includes("|") &&
        i + 1 < lines.length &&
        /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
      ) {
        const parseRow = (r) =>
          r
            .trim()
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map((c) => c.trim());
        const headers = parseRow(line);
        i += 2; // skip header & separator
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
          bodyRows.push(parseRow(lines[i]));
          i++;
        }
        const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join("")}</tr></thead>`;
        const tbody = `<tbody>${bodyRows
          .map((r) => `<tr>${r.map((c) => `<td>${renderInline(c)}</td>`).join("")}</tr>`)
          .join("")}</tbody>`;
        html.push(`<table>${thead}${tbody}</table>`);
        continue;
      }

      // Unordered list
      if (/^[-*+]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
          items.push(`<li>${renderInline(lines[i].trim().replace(/^[-*+]\s+/, ""))}</li>`);
          i++;
        }
        html.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
          i++;
        }
        html.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      // Paragraph
      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !/^(#{1,4}\s|[-*+]\s|\d+\.\s|>|---|\*\*\*|@@CODEBLOCK_)/.test(lines[i].trim())
      ) {
        para.push(renderInline(lines[i].trim()));
        i++;
      }
      html.push(`<p>${para.join(" ")}</p>`);
    }

    return html.join("\n");
  }

  // -------------------------------------------------------------------------
  // API Helpers (Per-Launch Auth Token + JSON Enforcement)
  // -------------------------------------------------------------------------
  const API_TOKEN = document.querySelector('meta[name="coach-api-token"]')?.getAttribute("content") || "";

  // Remove the bootstrap ?token=... query parameter from the address bar immediately
  if (window.location.search && window.location.search.includes("token=")) {
    try {
      window.history.replaceState({}, "", window.location.pathname || "/");
    } catch {
      // Ignore if running in a restricted history context
    }
  }

  function authHeaders(extra = {}) {
    return API_TOKEN ? { "X-Coach-Token": API_TOKEN, ...extra } : { ...extra };
  }

  async function apiGet(url) {
    const resp = await fetch(url, { headers: authHeaders() });
    return resp.json();
  }

  async function apiJson(url, method, body) {
    const resp = await fetch(url, {
      method,
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(body ?? {}),
    });
    return resp.json();
  }

  async function apiDelete(url) {
    const resp = await fetch(url, {
      method: "DELETE",
      headers: authHeaders(),
    });
    return resp.json();
  }

  function setStatus(el, msg, kind = "") {
    if (!el) return;
    el.textContent = msg || "";
    el.className = `status-msg${kind ? " " + kind : ""}`;
  }

  function populateModelSelect(selectEl, models, selectedId) {
    if (!selectEl || !Array.isArray(models)) return;
    selectEl.innerHTML = models
      .map((m) => `<option value="${escHtml(m.id)}">${escHtml(m.label)}</option>`)
      .join("");
    if (selectedId && models.some((m) => m.id === selectedId)) {
      selectEl.value = selectedId;
    } else if (models.length) {
      selectEl.value = models[0].id;
    }
  }

  function getProviderDef(providerId) {
    const list = state.settings?.ai_providers || [];
    return list.find((p) => p.id === providerId) || list[0] || null;
  }

  function populateProviderSelect(selectEl, selectedId) {
    const list = state.settings?.ai_providers || [];
    if (!selectEl || !list.length) return;
    selectEl.innerHTML = list
      .map((p) => `<option value="${escHtml(p.id)}">${escHtml(p.name)}</option>`)
      .join("");
    if (selectedId && list.some((p) => p.id === selectedId)) {
      selectEl.value = selectedId;
    }
  }

  function activeProviderBadgeText() {
    const s = state.settings || {};
    const p = getProviderDef(s.ai_provider);
    if (!p) return "AI Coach";
    if (p.id === "web_only") return "Free Web Chat Mode";
    const model = s.ai_model || "";
    const shortModel = model.replace(/^openai\//, "").replace(/:free$/, "");
    return `${p.short_name}${shortModel ? " · " + shortModel : ""}`;
  }

  async function copyToClipboard(text, toastMsg = "Copied to clipboard!") {
    let copied = false;
    // 1. Prefer native Windows clipboard via backend (never blocked by WebView2 async gesture expiry)
    try {
      const res = await apiJson("/api/system/copy-clipboard", "POST", { text });
      copied = Boolean(res && res.copied);
    } catch {
      copied = false;
    }
    // 2. Browser fallback (non-Windows or if backend clipboard is unavailable)
    if (!copied) {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand("copy");
        ta.remove();
      }
    }
    showToast(copied ? toastMsg : "Could not copy automatically — please try again.");
    return copied;
  }

  function showToast(msg) {
    const existing = document.querySelector(".toast-banner");
    if (existing) existing.remove();
    const div = document.createElement("div");
    div.className = "toast-banner";
    div.textContent = msg;
    document.body.appendChild(div);
    setTimeout(() => div.remove(), 3200);
  }

  // -------------------------------------------------------------------------
  // Theme Toggle
  // -------------------------------------------------------------------------
  function initTheme() {
    const saved = localStorage.getItem("coach-theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("coach-theme", next);
  }

  // -------------------------------------------------------------------------
  // Bootstrap & Screen Switching
  // -------------------------------------------------------------------------
  async function bootstrap() {
    initTheme();
    const data = await apiGet("/api/bootstrap");
    state.settings = data.settings;
    state.zwiftEnv = data.zwift_env;
    state.readiness = data.readiness;
    state.sessions = data.sessions || [];

    updateSidebarReadiness(data.readiness);
    updateSyncPill(data.sync_status);
    updateWorkoutBadge(data.workout_count);
    $("#nav-playbook-dot").classList.toggle("hidden", Boolean(data.has_playbook));

    if (data.sync_status?.running) {
      startSyncPolling();
    }

    if (!state.settings.setup_complete) {
      showWizard();
    } else {
      showMainApp();
    }
  }

  function showWizard() {
    $("#app-screen").classList.add("hidden");
    $("#wizard-screen").classList.remove("hidden");
    hydrateWizardFields();
    setWizardStep(1);
  }

  async function showMainApp() {
    $("#wizard-screen").classList.add("hidden");
    $("#app-screen").classList.remove("hidden");
    $("#sidebar-athlete-name").textContent = state.settings?.athlete_name
      ? `${state.settings.athlete_name}'s Coach`
      : "Personal AI Coach";
    $("#topbar-model").textContent = activeProviderBadgeText();

    renderSessionList();
    if (!state.activeSessionId) {
      if (state.sessions.length > 0) {
        await openChatSession(state.sessions[0].id);
      } else {
        await createNewChat();
      }
    }
    switchView(state.activeView || "chat");
  }

  // -------------------------------------------------------------------------
  // Setup Wizard
  // -------------------------------------------------------------------------
  function highlightCta(btnEl) {
    if (!btnEl || btnEl.classList.contains("hidden")) return;
    btnEl.classList.remove("attention");
    void btnEl.offsetWidth; // restart CSS animation cleanly
    btnEl.classList.add("attention");
    setTimeout(() => btnEl.classList.remove("attention"), 3600);
  }

  function updateWizardModelDesc() {
    const provId = $("#wiz-provider").value;
    const p = getProviderDef(provId);
    const modelId = $("#wiz-model").value;
    const descEl = $("#wiz-model-desc");
    if (!p || p.id === "web_only") {
      descEl.textContent = "";
      return;
    }
    const m = (p.models || []).find((item) => item.id === modelId);
    descEl.textContent = m?.description || "";
  }

  function updateWizardProviderUI(providerId) {
    const s = state.settings || {};
    const p = getProviderDef(providerId);
    if (!p) return;

    $("#wiz-provider-help").textContent = p.help || "";
    const signupBtn = $("#btn-wiz-provider-signup");
    signupBtn.classList.remove("attention");
    if (p.signup_url) {
      signupBtn.textContent = p.signup_label || "Get Key ↗";
      signupBtn.dataset.signupUrl = p.signup_url;
      signupBtn.classList.remove("hidden");
    } else {
      signupBtn.classList.add("hidden");
    }

    const isWebOnly = p.id === "web_only";
    $("#wiz-model-wrap").classList.toggle("hidden", isWebOnly);
    $("#wiz-key-row").classList.toggle("hidden", isWebOnly);
    $("#wiz-webonly-note").classList.toggle("hidden", !isWebOnly);

    if (!isWebOnly) {
      const preselect = s.ai_provider === p.id ? s.ai_model : "";
      populateModelSelect($("#wiz-model"), p.models || [], preselect);
    }
    updateWizardModelDesc();

    const keyInput = $("#wiz-ai-key");
    keyInput.value = "";
    const hasSaved = p.key_field ? Boolean(s[`has_${p.key_field}`]) : false;
    const masked = p.key_field ? s[`${p.key_field}_masked`] : "";
    keyInput.placeholder = hasSaved
      ? `Saved (${masked}) — leave blank to keep`
      : (p.key_placeholder || "Paste API key...");
    setStatus($("#wiz-ai-status"), "");
  }

  function hydrateWizardFields() {
    const s = state.settings || {};
    const z = state.zwiftEnv || {};
    $("#wiz-name").value = s.athlete_name || "";
    $("#wiz-weight").value = s.weight_kg || 75;
    $("#wiz-max-hr").value = s.max_hr || 185;
    $("#wiz-ftp").value = s.ftp || 200;

    populateProviderSelect($("#wiz-provider"), s.ai_provider || "groq");
    updateWizardProviderUI($("#wiz-provider").value);

    if (s.has_intervals_api_key) {
      $("#wiz-intervals-key").placeholder = `Saved (${s.intervals_api_key_masked}) — leave blank to keep`;
    }

    renderWizardZwiftDetection(z, s);

    if (s.last_archive_dir) {
      $("#wiz-archive-path").value = s.last_archive_dir;
    }

    // Alternative: Local Zwift Activities quick pills
    const pills = $("#wiz-local-activities-pills");
    const zwiftWrap = $("#wiz-local-zwift-wrap");
    const actDirs = z.activities_dirs || [];
    if (actDirs.length > 0) {
      zwiftWrap.classList.remove("hidden");
      pills.innerHTML = actDirs
        .map((d) => {
          const parts = String(d.path || "").split(/[\\/]/).filter(Boolean);
          const shortPath = parts.slice(-3).join("\\") || d.source;
          return (
            `<button type="button" class="pill-btn" data-archive-pick="${escHtml(d.path)}" title="${escHtml(d.path)}">` +
            `Import ${escHtml(shortPath)} (${d.fit_count} .fit files)` +
            `</button>`
          );
        })
        .join("");
      pills.querySelectorAll("[data-archive-pick]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const picked = btn.getAttribute("data-archive-pick");
          $("#wiz-archive-path").value = picked;
          startArchiveImport(
            picked,
            $("#wiz-import-bar"),
            $("#wiz-import-text"),
            $("#wiz-import-progress"),
            $("#wiz-import-status")
          );
        });
      });
    } else {
      zwiftWrap.classList.add("hidden");
      pills.innerHTML = "";
    }

    updateStep3AltVisibility();
    updateWizardPlaybookHint();
  }

  function updateStep3AltVisibility() {
    const hasIcu = Boolean($("#wiz-intervals-key")?.value.trim() || state.settings?.has_intervals_api_key);
    const hasZwift = Boolean((state.zwiftEnv?.activities_dirs || []).length > 0);
    $("#wiz-intervals-alt-wrap").classList.toggle("hidden", !hasIcu);
    $("#wiz-no-alt-note").classList.toggle("hidden", hasIcu || hasZwift);
  }

  function renderWizardZwiftDetection(z, s) {
    const profiles = z?.profiles || [];
    const sel = $("#wiz-zwift-profile-select");
    sel.innerHTML = `<option value="">-- Enter manually or skip --</option>`;
    for (const p of profiles) {
      const label = `ID ${p.zwift_id} (${p.source}${p.zwo_count ? `, ${p.zwo_count} workouts` : ""})`;
      sel.innerHTML += `<option value="${escHtml(p.zwift_id)}" data-dir="${escHtml(p.workouts_dir)}">${escHtml(label)}</option>`;
    }

    const chosenId = s.zwift_id || z.recommended_zwift_id || "";
    const chosenDir = s.zwift_workouts_dir || z.recommended_workouts_dir || "";
    $("#wiz-zwift-id").value = chosenId;
    $("#wiz-zwift-dir").value = chosenDir;
    if (chosenId) sel.value = chosenId;

    if (profiles.length > 0) {
      $("#wiz-zwift-status").innerHTML =
        `Found <strong>${profiles.length}</strong> Zwift profile${profiles.length > 1 ? "s" : ""} on this PC ` +
        `(auto-selected ID <code>${escHtml(chosenId)}</code>).`;
    } else {
      $("#wiz-zwift-status").textContent =
        "No local Zwift Workouts folder detected yet — you can enter your Zwift ID manually or configure it later in Settings.";
    }
  }

  function setWizardStep(step) {
    state.wizardStep = step;
    for (let s = 1; s <= 4; s++) {
      $(`#wiz-step-${s}`).classList.toggle("hidden", s !== step);
      const li = $(`#wizard-stepper li[data-step="${s}"]`);
      li.classList.toggle("active", s === step);
      li.classList.toggle("done", s < step);
    }
    if (step === 3) {
      updateStep3AltVisibility();
      updateWizardPlaybookHint();
    }
    if (step === 4) {
      updateWizardPlaybookHint();
    }
  }

  function updateWizardPlaybookHint() {
    const count = state.readiness?.total_activities || 0;
    const s3Hint = $("#wiz-step3-count-hint");
    if (s3Hint) {
      s3Hint.textContent = count > 0 ? `✓ ${count} rides ready` : "Import rides before continuing";
    }
    $("#wiz-playbook-rides-hint").textContent =
      count > 0
        ? `${count} rides ready in your local database (rolling eFTP: ${state.readiness.effective_ftp} W).`
        : "No rides imported yet — go back to Step 3 to import your Strava archive, Zwift files, or Intervals.icu first.";
  }

  async function saveWizardStep1() {
    const name = $("#wiz-name").value.trim();
    const weight = parseFloat($("#wiz-weight").value) || 75;
    const maxHr = parseInt($("#wiz-max-hr").value, 10) || 185;
    const ftp = parseInt($("#wiz-ftp").value, 10) || 200;
    const zwiftId = $("#wiz-zwift-id").value.trim();
    const zwiftDir = $("#wiz-zwift-dir").value.trim();

    if (!name) {
      setStatus($("#wiz-step1-msg"), "Please enter your name.", "err");
      return;
    }
    setStatus($("#wiz-step1-msg"), "");
    const res = await apiJson("/api/settings", "POST", {
      athlete_name: name,
      weight_kg: weight,
      max_hr: maxHr,
      ftp,
      zwift_id: zwiftId,
      zwift_workouts_dir: zwiftDir,
    });
    if (res.error) {
      setStatus($("#wiz-step1-msg"), res.error, "err");
      return;
    }
    state.settings = res.settings;
    setWizardStep(2);
  }

  async function saveWizardStep2() {
    const provId = $("#wiz-provider").value;
    const p = getProviderDef(provId);
    const keyVal = $("#wiz-ai-key").value.trim();
    const iKey = $("#wiz-intervals-key").value.trim();
    const hasSaved = p?.key_field ? Boolean(state.settings?.[`has_${p.key_field}`]) : false;

    if (p?.requires_key && !keyVal && !hasSaved) {
      highlightCta($("#btn-wiz-provider-signup"));
      setStatus(
        $("#wiz-ai-status"),
        `No ${p.short_name} API key entered yet — click "${p.signup_label}" above to create one in 30 seconds, or switch to "Free Web Chat Mode".`,
        "err"
      );
      return;
    }

    const modelVal = provId === "web_only" ? "" : $("#wiz-model").value;
    const payload = {
      ai_provider: provId,
      ai_model: modelVal,
      intervals_api_key: iKey || "__KEEP__",
    };
    if (p?.key_field) {
      payload[p.key_field] = keyVal || "__KEEP__";
    }

    const res = await apiJson("/api/settings", "POST", payload);
    state.settings = res.settings;
    setWizardStep(3);
  }

  async function pickFolderInto(inputEl, title) {
    const res = await apiJson("/api/system/pick-folder", "POST", { title });
    if (res.error) {
      showToast(res.error);
      return;
    }
    if (res.path) {
      inputEl.value = res.path;
    }
  }

  async function startArchiveImport(pathVal, barEl, textEl, wrapEl, statusEl) {
    if (!pathVal.trim()) {
      setStatus(statusEl, "Please browse to your unzipped Zwift archive folder first.", "err");
      return;
    }
    setStatus(statusEl, "");
    wrapEl.classList.remove("hidden");
    barEl.style.width = "5%";
    textEl.textContent = "Starting archive scan...";

    const res = await apiJson("/api/import/start", "POST", { path: pathVal.trim() });
    if (res.error) {
      wrapEl.classList.add("hidden");
      setStatus(statusEl, res.error, "err");
      return;
    }

    clearInterval(state.importPollTimer);
    state.importPollTimer = setInterval(async () => {
      const st = await apiGet("/api/import/status");
      const pct = st.total > 0 ? Math.min(100, Math.round((st.current / st.total) * 100)) : 10;
      barEl.style.width = `${Math.max(6, pct)}%`;
      textEl.textContent = st.message || "Importing...";

      if (!st.running) {
        clearInterval(state.importPollTimer);
        if (st.error) {
          setStatus(statusEl, st.error, "err");
        } else if (st.result) {
          barEl.style.width = "100%";
          setStatus(statusEl, st.result.message || "Import complete!", "ok");
          const rd = await apiGet("/api/readiness");
          state.readiness = rd.readiness;
          updateSidebarReadiness(rd.readiness);
          updateWizardPlaybookHint();
        }
      }
    }, 500);
  }

  async function triggerPlaybookGeneration(source) {
    const isWiz = source === "wizard";
    const spinner = isWiz ? $("#wiz-playbook-spinner") : $("#playbook-gen-banner");
    const statusEl = isWiz ? $("#wiz-playbook-status") : null;
    const btn = isWiz ? $("#btn-wiz-gen-playbook") : $("#btn-playbook-regen");

    if (btn) btn.disabled = true;
    spinner.classList.remove("hidden");
    if (statusEl) setStatus(statusEl, "");

    const res = await apiJson("/api/playbook/generate", "POST", {
      model: state.settings?.playbook_model || state.settings?.gemini_model,
    });
    if (res.error) {
      spinner.classList.add("hidden");
      if (btn) btn.disabled = false;
      if (statusEl) setStatus(statusEl, res.error, "err");
      return;
    }

    clearInterval(state.playbookPollTimer);
    state.playbookPollTimer = setInterval(async () => {
      const st = await apiGet("/api/playbook/status");
      if (isWiz) {
        $("#wiz-playbook-spinner-text").textContent = st.message || "Generating Playbook...";
      } else {
        $("#playbook-gen-text").textContent = st.message || "Generating Playbook...";
      }

      if (!st.running) {
        clearInterval(state.playbookPollTimer);
        spinner.classList.add("hidden");
        if (btn) btn.disabled = false;

        if (st.error) {
          if (statusEl) setStatus(statusEl, st.error, "err");
          else alert(`Playbook generation error: ${st.error}`);
        } else if (st.result) {
          $("#nav-playbook-dot").classList.add("hidden");
          if (isWiz) {
            setStatus(statusEl, `Playbook built from ${st.result.rides_analyzed} rides!`, "ok");
            const prev = $("#wiz-playbook-preview");
            prev.innerHTML = renderMarkdown(st.result.playbook_markdown);
            prev.classList.remove("hidden");
          } else {
            await loadPlaybookView();
          }
        }
      }
    }, 900);
  }

  // -------------------------------------------------------------------------
  // Readiness, Sync Pill, & Navigation
  // -------------------------------------------------------------------------
  function updateSidebarReadiness(r) {
    if (!r) return;
    $("#rm-eftp").textContent = `${r.effective_ftp ?? "--"} W`;
    $("#rm-wkg").textContent = r.effective_ftp_w_per_kg ? `${r.effective_ftp_w_per_kg} W/kg` : "";
    const tsb = Number(r.tsb);
    const tsbEl = $("#rm-tsb");
    tsbEl.textContent = Number.isFinite(tsb) ? (tsb > 0 ? `+${tsb.toFixed(1)}` : tsb.toFixed(1)) : "--";
    tsbEl.className = "rm-tsb";
    if (tsb > 5) tsbEl.classList.add("fresh");
    else if (tsb >= -10) tsbEl.classList.add("optimal");
    else if (tsb >= -25) tsbEl.classList.add("fatigued");
    else tsbEl.classList.add("overreach");

    $("#rm-status").textContent = r.readiness_status || "";
    $("#rm-ctl").textContent = r.ctl ?? "--";
    $("#rm-atl").textContent = r.atl ?? "--";
    $("#rm-maxhr").textContent = r.effective_max_hr ?? "--";
  }

  function updateWorkoutBadge(count) {
    const pill = $("#nav-workout-count");
    if (count > 0) {
      pill.textContent = String(count);
      pill.classList.remove("hidden");
    } else {
      pill.classList.add("hidden");
    }
  }

  function updateSyncPill(st) {
    if (!st) return;
    const dot = $("#sync-dot");
    const lbl = $("#sync-label");
    dot.className = "sync-dot";
    if (st.running || st.status === "syncing") {
      dot.classList.add("syncing");
      lbl.textContent = st.message || "Syncing Intervals.icu...";
    } else if (st.status === "ok") {
      dot.classList.add("ok");
      lbl.textContent = st.message || "Up to date";
    } else if (st.status === "error") {
      dot.classList.add("error");
      lbl.textContent = "Sync error (click to retry)";
    } else if (st.status === "unconfigured") {
      lbl.textContent = "Intervals.icu not linked";
    } else {
      lbl.textContent = "Sync Intervals.icu";
    }
  }

  async function triggerManualSync() {
    const st = await apiJson("/api/sync/start", "POST", { limit: 30 });
    updateSyncPill(st);
    if (st.running) {
      startSyncPolling();
    }
  }

  function startSyncPolling() {
    clearInterval(state.syncPollTimer);
    state.syncPollTimer = setInterval(async () => {
      const st = await apiGet("/api/sync/status");
      updateSyncPill(st);
      if (!st.running) {
        clearInterval(state.syncPollTimer);
        const rd = await apiGet("/api/readiness");
        state.readiness = rd.readiness;
        updateSidebarReadiness(rd.readiness);
        if (state.activeView === "rides") {
          renderRidesView(rd);
        }
      }
    }, 900);
  }

  const VIEW_TITLES = {
    chat: "Coach Chat",
    playbook: "My Personal Playbook",
    plan: "Training Plan & Notes",
    workouts: "Zwift Workouts (.zwo)",
    rides: "Recent Rides",
    settings: "Settings & Data",
  };

  async function switchView(view) {
    state.activeView = view;
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view-pane").forEach((p) => p.classList.toggle("active", p.id === `view-${view}`));
    $("#topbar-title").textContent = VIEW_TITLES[view] || "Cycling Coach";

    if (view === "playbook") await loadPlaybookView();
    else if (view === "plan") await loadPlanView();
    else if (view === "workouts") await loadWorkoutsView();
    else if (view === "rides") await loadRidesView();
    else if (view === "settings") loadSettingsView();
  }

  // -------------------------------------------------------------------------
  // Coach Chat & Streaming SSE
  // -------------------------------------------------------------------------
  function renderSessionList() {
    const container = $("#chat-session-list");
    container.innerHTML = state.sessions
      .map(
        (s) => `
      <div class="chat-session-item${s.id === state.activeSessionId ? " active" : ""}" data-sid="${escHtml(s.id)}">
        <span class="chat-session-title" title="${escHtml(s.title)}">${escHtml(s.title)}</span>
        <button type="button" class="chat-session-del" data-del-sid="${escHtml(s.id)}" title="Delete chat">×</button>
      </div>`
      )
      .join("");

    container.querySelectorAll(".chat-session-item").forEach((el) => {
      el.addEventListener("click", (ev) => {
        if (ev.target.closest(".chat-session-del")) return;
        openChatSession(el.dataset.sid);
        switchView("chat");
      });
    });
    container.querySelectorAll(".chat-session-del").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const sid = btn.dataset.delSid;
        await apiDelete(`/api/chats/${encodeURIComponent(sid)}`);
        state.sessions = state.sessions.filter((s) => s.id !== sid);
        if (state.activeSessionId === sid) {
          state.activeSessionId = null;
          if (state.sessions.length > 0) await openChatSession(state.sessions[0].id);
          else await createNewChat();
        } else {
          renderSessionList();
        }
      });
    });
  }

  async function createNewChat() {
    const res = await apiJson("/api/chats", "POST", { title: "New Coaching Chat" });
    state.sessions.unshift(res.session);
    state.activeSessionId = res.session.id;
    renderSessionList();
    renderChatMessages([]);
    switchView("chat");
    $("#chat-input").focus();
  }

  async function openChatSession(sid) {
    const res = await apiGet(`/api/chats/${encodeURIComponent(sid)}`);
    if (res.error) return;
    state.activeSessionId = sid;
    renderSessionList();
    renderChatMessages(res.messages || []);
  }

  function renderChatWelcome() {
    const name = state.settings?.athlete_name ? `, ${escHtml(state.settings.athlete_name)}` : "";
    if (state.settings?.ai_provider === "web_only") {
      return `
        <div class="web-bridge-card">
          <h2>Free Web Chat Mode${name} 📋</h2>
          <p class="muted">
            You're running in <strong>Zero-API-Key Mode</strong> ($0 forever). Type your question below,
            click <strong>Copy Coaching Brief</strong>, and paste it straight into free ChatGPT, Gemini, or Claude!
          </p>
          <label class="field" style="margin-top:12px;">
            <span>What do you want to ask your coach?</span>
            <input type="text" id="web-bridge-q" value="What cycling session should I do today? Give exact target watts, HR caps, and expected TSS." />
          </label>
          <label class="field checkbox-field" style="margin-top:10px;">
            <input type="checkbox" id="web-bridge-zwo" />
            <span>Include Zwift <code>.zwo</code> XML instructions (so you can paste the workout into the Zwift Workouts tab)</span>
          </label>
          <div class="action-row">
            <button type="button" class="btn btn-primary" id="btn-web-bridge-copy">📋 Copy Coaching Brief</button>
            <button type="button" class="btn btn-secondary" data-webchat-url="https://gemini.google.com">Open Gemini Web ↗</button>
            <button type="button" class="btn btn-secondary" data-webchat-url="https://chatgpt.com">Open ChatGPT ↗</button>
            <button type="button" class="btn btn-secondary" data-webchat-url="https://claude.ai">Open Claude ↗</button>
          </div>
          <p class="hint" style="margin-top:14px;">Want built-in live chat instead? Add a free no-card <strong>Groq</strong> or <strong>Gemini</strong> key anytime in Settings.</p>
        </div>`;
    }

    return `
      <div class="chat-welcome">
        <h2>Ready to ride${name}?</h2>
        <p class="muted">
          Your coach has live access to your rolling eFTP, readiness (CTL/ATL/TSB), recent rides,
          Personal Playbook, training plan, and local Zwift workouts folder.
        </p>
        <div class="starter-grid">
          <button type="button" class="starter-card" data-prompt="What training should I do today? I have 60 minutes and my legs feel normal.">
            <strong>🚴 What should I ride today?</strong>
            <span>Tailored to your current TSB, recent load, and Playbook</span>
          </button>
          <button type="button" class="starter-card" data-prompt="Build me a personalized 4-week cycling training plan based on my Playbook findings and current fitness, and save it.">
            <strong>📅 Build a 4-week training plan</strong>
            <span>Grounded in what actually makes you faster</span>
          </button>
          <button type="button" class="starter-card" data-prompt="Design a fun, engaging 50-minute Zwift workout matched to my current readiness, with motivating in-ride text messages, and save the .zwo file.">
            <strong>⚡ Create a custom Zwift workout</strong>
            <span>Validates &amp; copies the .zwo straight into Zwift</span>
          </button>
          <button type="button" class="starter-card" data-prompt="Analyse my recent rides from the last 14 days and tell me how my fitness, fatigue, and aerobic efficiency are trending.">
            <strong>📈 Review my recent rides</strong>
            <span>Check decoupling, power peaks, and fatigue trends</span>
          </button>
        </div>
      </div>`;
  }

  function renderChatMessages(messages) {
    const box = $("#chat-messages");
    if (!messages || messages.length === 0 || state.settings?.ai_provider === "web_only") {
      box.innerHTML = renderChatWelcome();
      box.querySelectorAll("[data-prompt]").forEach((btn) => {
        btn.addEventListener("click", () => sendChatPrompt(btn.dataset.prompt));
      });
      box.querySelectorAll("[data-webchat-url]").forEach((btn) => {
        btn.addEventListener("click", () =>
          apiJson("/api/system/open-url", "POST", { url: btn.dataset.webchatUrl })
        );
      });
      const copyBtn = $("#btn-web-bridge-copy");
      if (copyBtn) {
        copyBtn.addEventListener("click", async () => {
          const res = await apiJson("/api/web-bridge/coaching-brief", "POST", {
            question: $("#web-bridge-q")?.value || "",
            include_zwift_guide: Boolean($("#web-bridge-zwo")?.checked),
          });
          if (res.prompt) {
            await copyToClipboard(res.prompt, "Coaching Brief copied — paste it into your free web chat!");
          }
        });
      }
      return;
    }

    box.innerHTML = "";
    for (const m of messages) {
      appendMessageElement(m.role, m.content, m.tool_calls || []);
    }
    box.scrollTop = box.scrollHeight;
  }

  function appendMessageElement(role, content, toolCalls = []) {
    const box = $("#chat-messages");
    const welcome = box.querySelector(".chat-welcome");
    if (welcome) welcome.remove();

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;
    row.dataset.rawText = content || "";

    const bubble = document.createElement("div");
    bubble.className = role === "assistant" ? "msg-bubble markdown-body" : "msg-bubble";

    let toolsDiv = null;
    let bodyDiv = null;

    if (role === "assistant") {
      toolsDiv = document.createElement("div");
      toolsDiv.className = "tool-chips";
      for (const tc of toolCalls) {
        const chip = document.createElement("span");
        chip.className = `tool-chip ${tc.ok === false ? "err" : "ok"}`;
        chip.textContent = `${tc.ok === false ? "!" : "✓"} ${tc.summary || tc.label || tc.name}`;
        toolsDiv.appendChild(chip);
      }
      if (!toolCalls.length) toolsDiv.classList.add("hidden");
      bubble.appendChild(toolsDiv);

      bodyDiv = document.createElement("div");
      bodyDiv.innerHTML = content ? renderMarkdown(content) : "";
      bubble.appendChild(bodyDiv);
    } else {
      bubble.textContent = content;
    }

    const actions = document.createElement("div");
    actions.className = "msg-actions";
    if (!content) actions.classList.add("hidden");

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-copy-btn";
    copyBtn.textContent = "Copy";
    copyBtn.title = "Copy message text";
    copyBtn.addEventListener("click", async () => {
      const textToCopy = row.dataset.rawText || (bodyDiv ? bodyDiv.innerText : bubble.textContent) || "";
      if (!textToCopy.trim()) return;
      await copyToClipboard(textToCopy, "Message copied to clipboard!");
      copyBtn.textContent = "✓ Copied";
      copyBtn.classList.add("copied");
      actions.classList.add("copied");
      setTimeout(() => {
        copyBtn.textContent = "Copy";
        copyBtn.classList.remove("copied");
        actions.classList.remove("copied");
      }, 1600);
    });
    actions.appendChild(copyBtn);

    row.appendChild(bubble);
    row.appendChild(actions);
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;
    return { row, bubble, toolsDiv, bodyDiv, actions };
  }

  let activeChatContextMenu = null;

  function closeChatContextMenu() {
    if (activeChatContextMenu) {
      activeChatContextMenu.remove();
      activeChatContextMenu = null;
    }
  }

  function showChatContextMenu(ev) {
    const selectionText = window.getSelection ? window.getSelection().toString() : "";
    const msgRow = ev.target.closest(".msg-row");
    const msgText = msgRow
      ? msgRow.dataset.rawText || msgRow.querySelector(".msg-bubble")?.innerText || ""
      : "";

    if (!selectionText && !msgText.trim()) {
      closeChatContextMenu();
      return;
    }

    ev.preventDefault();
    closeChatContextMenu();

    const menu = document.createElement("div");
    menu.className = "chat-context-menu";
    menu.setAttribute("role", "menu");

    if (selectionText) {
      const copySelBtn = document.createElement("button");
      copySelBtn.type = "button";
      copySelBtn.setAttribute("role", "menuitem");
      copySelBtn.innerHTML = `<span>Copy</span><span class="ctx-shortcut">Ctrl+C</span>`;
      copySelBtn.addEventListener("click", async () => {
        closeChatContextMenu();
        await copyToClipboard(selectionText, "Selection copied to clipboard!");
      });
      menu.appendChild(copySelBtn);
    }

    if (msgText.trim()) {
      const copyMsgBtn = document.createElement("button");
      copyMsgBtn.type = "button";
      copyMsgBtn.setAttribute("role", "menuitem");
      copyMsgBtn.innerHTML = `<span>Copy message</span>`;
      copyMsgBtn.addEventListener("click", async () => {
        closeChatContextMenu();
        await copyToClipboard(msgText, "Message copied to clipboard!");
      });
      menu.appendChild(copyMsgBtn);
    }

    document.body.appendChild(menu);
    const rect = menu.getBoundingClientRect();
    const x = Math.min(ev.clientX, window.innerWidth - rect.width - 8);
    const y = Math.min(ev.clientY, window.innerHeight - rect.height - 8);
    menu.style.left = `${Math.max(8, x)}px`;
    menu.style.top = `${Math.max(8, y)}px`;
    activeChatContextMenu = menu;
  }

  async function sendChatPrompt(text) {
    if (state.streaming) return;
    const clean = (text || "").trim();
    if (!clean) return;

    if (!state.activeSessionId) {
      await createNewChat();
    }

    state.streaming = true;
    $("#btn-send-chat").disabled = true;
    $("#chat-input").value = "";
    autoSizeComposer();

    appendMessageElement("user", clean);
    const assistantUi = appendMessageElement("assistant", "", []);
    assistantUi.bodyDiv.innerHTML = `<span class="muted">Coach is thinking...</span>`;

    const activeChips = new Map();
    let fullText = "";
    const box = $("#chat-messages");

    try {
      const resp = await fetch(`/api/chats/${encodeURIComponent(state.activeSessionId)}/stream`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ message: clean }),
      });

      if (!resp.ok || !resp.body) {
        const errText = await resp.text();
        assistantUi.bodyDiv.innerHTML = `<p class="status-msg err">Error: ${escHtml(errText)}</p>`;
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const payloadStr = line.slice(5).trim();
            if (!payloadStr) continue;
            let ev;
            try {
              ev = JSON.parse(payloadStr);
            } catch {
              continue;
            }

            if (ev.type === "status") {
              assistantUi.toolsDiv.classList.remove("hidden");
              const chip = document.createElement("span");
              chip.className = "tool-chip running";
              chip.textContent = `🔄 ${ev.message || "Retrying..."}`;
              assistantUi.toolsDiv.appendChild(chip);
              box.scrollTop = box.scrollHeight;
            } else if (ev.type === "tool_start") {
              assistantUi.toolsDiv.classList.remove("hidden");
              const chip = document.createElement("span");
              chip.className = "tool-chip running";
              chip.textContent = `⏳ ${ev.label || ev.name}...`;
              assistantUi.toolsDiv.appendChild(chip);
              activeChips.set(ev.name, chip);
              box.scrollTop = box.scrollHeight;
            } else if (ev.type === "tool_end") {
              const chip = activeChips.get(ev.name) || document.createElement("span");
              chip.className = `tool-chip ${ev.ok ? "ok" : "err"}`;
              chip.textContent = `${ev.ok ? "✓" : "!"} ${ev.summary || ev.label || ev.name}`;
              if (!chip.parentNode) assistantUi.toolsDiv.appendChild(chip);
              activeChips.delete(ev.name);
              box.scrollTop = box.scrollHeight;
            } else if (ev.type === "text_delta") {
              fullText += ev.text || "";
              assistantUi.row.dataset.rawText = fullText;
              assistantUi.bodyDiv.innerHTML = renderMarkdown(fullText);
              assistantUi.actions.classList.remove("hidden");
              box.scrollTop = box.scrollHeight;
            } else if (ev.type === "done") {
              if (ev.title) {
                const sObj = state.sessions.find((s) => s.id === state.activeSessionId);
                if (sObj) sObj.title = ev.title;
                renderSessionList();
              }
              // Refresh readiness/workouts badge silently in case coach saved a workout or synced
              refreshLightState();
            } else if (ev.type === "error") {
              assistantUi.bodyDiv.innerHTML =
                `<p class="status-msg err">Error: ${escHtml(ev.error)}</p>` +
                `<div class="action-row" style="margin-top:8px"><button type="button" class="btn btn-sm btn-secondary js-retry-prompt">↻ Retry Question</button></div>`;
              assistantUi.bodyDiv.querySelector(".js-retry-prompt")?.addEventListener("click", () => {
                assistantUi.row.remove();
                sendChatPrompt(clean);
              });
            }
          }
        }
      }
    } catch (err) {
      assistantUi.bodyDiv.innerHTML = `<p class="status-msg err">Connection error: ${escHtml(err.message)}</p>`;
    } finally {
      state.streaming = false;
      $("#btn-send-chat").disabled = false;
      $("#chat-input").focus();
    }
  }

  async function refreshLightState() {
    try {
      const [rd, wk] = await Promise.all([apiGet("/api/readiness"), apiGet("/api/workouts")]);
      state.readiness = rd.readiness;
      updateSidebarReadiness(rd.readiness);
      updateWorkoutBadge(wk.count || 0);
    } catch {
      /* ignore background refresh failure */
    }
  }

  function autoSizeComposer() {
    const ta = $("#chat-input");
    ta.style.height = "auto";
    ta.style.height = `${Math.min(150, Math.max(42, ta.scrollHeight))}px`;
  }

  // -------------------------------------------------------------------------
  // Playbook View
  // -------------------------------------------------------------------------
  async function loadPlaybookView() {
    const data = await apiGet("/api/playbook");
    state.playbookMarkdown = data.markdown || "";

    const strip = $("#playbook-stats-strip");
    const ov = data.analytics_summary?.overview;
    if (ov) {
      strip.innerHTML = `
        <div class="stat-card">
          <div class="sc-label">Archive Span</div>
          <div class="sc-val">${ov.total_rides} rides</div>
          <div class="sc-sub">${escHtml(ov.first_ride_date)} → ${escHtml(ov.last_ride_date)}</div>
        </div>
        <div class="stat-card">
          <div class="sc-label">Current Rolling eFTP</div>
          <div class="sc-val">${ov.current_eftp_w} W</div>
          <div class="sc-sub">${ov.current_eftp_wkg} W/kg (${ov.weight_kg} kg)</div>
        </div>
        <div class="stat-card">
          <div class="sc-label">All-Time Peak eFTP</div>
          <div class="sc-val">${ov.all_time_peak_eftp_w} W</div>
          <div class="sc-sub">${ov.all_time_peak_eftp_wkg} W/kg · ${escHtml(ov.all_time_peak_eftp_date || "")}</div>
        </div>
        <div class="stat-card">
          <div class="sc-label">4-Week Blocks Analysed</div>
          <div class="sc-val">${data.analytics_summary.training_blocks_analyzed}</div>
          <div class="sc-sub">${ov.total_hours} total hours</div>
        </div>`;
      strip.classList.remove("hidden");
    } else {
      strip.classList.add("hidden");
    }

    $("#playbook-meta").textContent = data.exists
      ? `Last updated ${data.updated_at || "recently"} · Used automatically by your AI Coach in every conversation.`
      : "Empirical correlation analysis of what training actually makes you faster.";

    $("#playbook-editor-wrap").classList.add("hidden");
    if (data.exists) {
      $("#playbook-empty").classList.add("hidden");
      $("#playbook-reader").innerHTML = renderMarkdown(data.markdown);
      $("#playbook-reader").classList.remove("hidden");
      $("#nav-playbook-dot").classList.add("hidden");
    } else {
      $("#playbook-reader").classList.add("hidden");
      $("#playbook-empty").classList.remove("hidden");
    }
  }

  // -------------------------------------------------------------------------
  // Training Plan & Notes View
  // -------------------------------------------------------------------------
  async function loadPlanView() {
    const data = await apiGet("/api/plan");
    const planBox = $("#plan-container");
    const plan = data.active_plan;

    if (plan) {
      const dates =
        plan.start_date || plan.end_date
          ? `${plan.start_date || "Now"} → ${plan.end_date || "Ongoing"}`
          : "Ongoing";
      planBox.innerHTML = `
        <div class="page-header-row" style="margin-bottom:12px">
          <div>
            <h3 style="margin:0">${escHtml(plan.title)}</h3>
            <p class="muted" style="margin:2px 0 0">${escHtml(plan.goal || "")} · ${escHtml(dates)}</p>
          </div>
          <span class="badge badge-ok">${escHtml(plan.status)}</span>
        </div>
        <div class="markdown-body">${renderMarkdown(plan.plan_content)}</div>`;
    } else {
      planBox.innerHTML = `
        <div class="empty-card" style="margin:0; border:none;">
          <h3>No active training plan yet</h3>
          <p class="muted">Ask your coach in Chat to create a customized plan based on your Playbook and weekly schedule.</p>
        </div>`;
    }

    const notesBox = $("#notes-container");
    const notes = data.notes || [];
    if (!notes.length) {
      notesBox.innerHTML = `<p class="muted">No saved notes yet. Tell your coach things like "I can only ride Tue/Thu/Sun" or "I have a sportive on June 14" and they will be saved here automatically.</p>`;
    } else {
      notesBox.innerHTML = notes
        .map(
          (n) => `
        <div class="note-card">
          <div>
            <span class="badge">${escHtml(n.category)}</span>
            <span style="margin-left:8px">${escHtml(n.content)}</span>
          </div>
          <button type="button" class="btn btn-xs btn-ghost" data-del-note="${n.id}">Remove</button>
        </div>`
        )
        .join("");
      notesBox.querySelectorAll("[data-del-note]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await apiDelete(`/api/notes/${btn.dataset.delNote}`);
          await loadPlanView();
        });
      });
    }
  }

  // -------------------------------------------------------------------------
  // Zwift Workouts View (with SVG Power Profile Chart)
  // -------------------------------------------------------------------------
  function zoneColor(ftpFrac) {
    if (ftpFrac < 0.60) return "#94a3b8"; // Z1 Grey
    if (ftpFrac < 0.76) return "#38bdf8"; // Z2 Blue
    if (ftpFrac < 0.90) return "#22c55e"; // Z3 Green
    if (ftpFrac < 1.05) return "#facc15"; // Z4 Yellow
    if (ftpFrac < 1.19) return "#f97316"; // Z5 Orange
    return "#ef4444";                     // Z6 Red
  }

  function buildWorkoutSvg(blocks) {
    if (!blocks || !blocks.length) {
      return `<svg class="zwo-chart" viewBox="0 0 300 76" preserveAspectRatio="none"></svg>`;
    }
    const totalDur = blocks.reduce((acc, b) => acc + (b.duration || 0), 0) || 1;
    const maxP = Math.max(1.25, ...blocks.map((b) => Math.max(b.p_start || 0, b.p_end || 0)));
    const W = 300;
    const H = 76;
    const padY = 6;
    const usableH = H - padY;

    let x = 0;
    const shapes = [];
    // FTP reference line (1.0)
    const ftpY = H - (1.0 / maxP) * usableH;
    shapes.push(`<line x1="0" y1="${ftpY.toFixed(1)}" x2="${W}" y2="${ftpY.toFixed(1)}" stroke="rgba(255,255,255,0.22)" stroke-dasharray="3,3" stroke-width="1"/>`);

    for (const b of blocks) {
      const w = ((b.duration || 0) / totalDur) * W;
      const y1 = H - (Math.min(maxP, b.p_start || 0.5) / maxP) * usableH;
      const y2 = H - (Math.min(maxP, b.p_end || 0.5) / maxP) * usableH;
      const avgP = ((b.p_start || 0.5) + (b.p_end || 0.5)) / 2;
      const col = zoneColor(avgP);
      const pts = `${x.toFixed(1)},${H} ${x.toFixed(1)},${y1.toFixed(1)} ${(x + w).toFixed(1)},${y2.toFixed(1)} ${(x + w).toFixed(1)},${H}`;
      shapes.push(`<polygon points="${pts}" fill="${col}" fill-opacity="0.88"/>`);
      x += w;
    }
    return `<svg class="zwo-chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="Workout power profile">${shapes.join("")}</svg>`;
  }

  async function loadWorkoutsView() {
    const data = await apiGet("/api/workouts");
    updateWorkoutBadge(data.count || 0);
    $("#workouts-dest-info").textContent = data.zwift_dest_dir
      ? `Auto-syncing workouts directly to: ${data.zwift_dest_dir}`
      : "Set your Zwift User ID in Settings to auto-copy workouts directly into Zwift.";

    const grid = $("#workouts-grid");
    const items = data.workouts || [];
    if (!items.length) {
      grid.innerHTML = `
        <div class="empty-card" style="grid-column: 1 / -1;">
          <h3>No custom Zwift workouts yet</h3>
          <p class="muted">Ask your coach in Chat to design a Zwift workout — it will generate a validated <code>.zwo</code> file with fun in-ride coaching messages and copy it directly to Zwift.</p>
        </div>`;
      return;
    }

    grid.innerHTML = items
      .map(
        (w) => `
      <div class="workout-card">
        <div class="panel-head">
          <h3>${escHtml(w.name || w.filename)}</h3>
          ${w.synced_to_zwift ? `<span class="badge badge-ok">In Zwift ✓</span>` : `<span class="badge">Staged</span>`}
        </div>
        ${buildWorkoutSvg(w.blocks)}
        <div class="workout-meta">
          <span>⏱ ${w.duration_min ?? "?"} min</span>
          <span>🔥 ~${w.estimated_tss ?? "?"} TSS</span>
          <span>💬 ${w.textevent_count ?? 0} cues</span>
        </div>
        <p class="muted" style="margin:0; font-size:12.5px">${escHtml(w.description || "")}</p>
        <div class="action-row" style="margin-top:auto">
          <button type="button" class="btn btn-sm btn-secondary js-export-zwo" data-filename="${escHtml(w.filename)}">Save .zwo Copy</button>
          <span class="muted" style="font-size:11px; margin-left:auto">${escHtml(w.filename)}</span>
        </div>
      </div>`
      )
      .join("");

    grid.querySelectorAll(".js-export-zwo").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await apiJson("/api/workouts/export", "POST", { filename: btn.dataset.filename });
        if (res.saved) {
          showToast(`Saved ${res.filename}!`);
        } else if (res.error) {
          setStatus($("#workouts-status"), res.error, "err");
        }
      });
    });
  }

  // -------------------------------------------------------------------------
  // Recent Rides View
  // -------------------------------------------------------------------------
  async function loadRidesView() {
    const data = await apiGet("/api/readiness?days=90");
    state.readiness = data.readiness;
    updateSidebarReadiness(data.readiness);
    renderRidesView(data);
  }

  function renderRidesView(data) {
    const r = data.readiness || {};
    const acts = data.recent?.activities || [];
    $("#rides-summary-meta").textContent =
      `${r.total_activities || 0} total rides stored locally · Showing last 90 days (${acts.length} rides).`;

    $("#rides-stats-strip").innerHTML = `
      <div class="stat-card">
        <div class="sc-label">Rolling 90d eFTP</div>
        <div class="sc-val">${r.effective_ftp ?? "--"} W</div>
        <div class="sc-sub">${r.effective_ftp_w_per_kg ?? "--"} W/kg</div>
      </div>
      <div class="stat-card">
        <div class="sc-label">Fitness (CTL)</div>
        <div class="sc-val">${r.ctl ?? "--"}</div>
        <div class="sc-sub">42-day chronic load</div>
      </div>
      <div class="stat-card">
        <div class="sc-label">Fatigue (ATL)</div>
        <div class="sc-val">${r.atl ?? "--"}</div>
        <div class="sc-sub">7-day acute load</div>
      </div>
      <div class="stat-card">
        <div class="sc-label">Form (TSB)</div>
        <div class="sc-val">${r.tsb ?? "--"}</div>
        <div class="sc-sub">${escHtml(r.readiness_status || "")}</div>
      </div>`;

    const tbody = $("#rides-table-body");
    if (!acts.length) {
      tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center; padding:24px">No rides recorded in the last 90 days yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = acts
      .map((a) => {
        const durMin = Math.round(((a["Moving Time"] || a["Elapsed Time"] || 0) / 60));
        const dist = a["Distance"] != null ? `${Number(a["Distance"]).toFixed(1)} km` : "--";
        const np = a.normalized_power != null ? `${Math.round(a.normalized_power)} W` : (a["Average Watts"] != null ? `${Math.round(a["Average Watts"])} W` : "--");
        const inf = a.intensity_factor != null ? Number(a.intensity_factor).toFixed(2) : "--";
        const tss = a.tss != null ? Math.round(a.tss) : "--";
        const hr = a["Average Heart Rate"] != null ? `${Math.round(a["Average Heart Rate"])} bpm` : "--";
        const dec = a.aerobic_decoupling_pct != null ? `${Number(a.aerobic_decoupling_pct).toFixed(1)}%` : "--";
        const eftp = a.effective_ftp != null ? `${Math.round(a.effective_ftp)} W` : "--";
        return `
          <tr>
            <td>${escHtml(a.activity_date_iso || "")}</td>
            <td><strong>${escHtml(a["Activity Name"] || "Ride")}</strong></td>
            <td>${durMin} min</td>
            <td>${dist}</td>
            <td>${np}</td>
            <td>${inf}</td>
            <td>${tss}</td>
            <td>${hr}</td>
            <td>${dec}</td>
            <td>${eftp}</td>
          </tr>`;
      })
      .join("");
  }

  // -------------------------------------------------------------------------
  // Settings View
  // -------------------------------------------------------------------------
  function updateSettingsProviderModels(providerId) {
    const s = state.settings || {};
    const p = getProviderDef(providerId);
    const isWebOnly = p?.id === "web_only";
    $("#set-model-wrap").classList.toggle("hidden", isWebOnly);
    if (p && !isWebOnly) {
      const preselect = s.ai_provider === p.id ? s.ai_model : "";
      populateModelSelect($("#set-model"), p.models || [], preselect);
    }
  }

  function loadSettingsView() {
    const s = state.settings || {};
    $("#settings-data-dir").textContent = `Local data folder: ${s.data_dir || ""}`;
    $("#set-name").value = s.athlete_name || "";
    $("#set-weight").value = s.weight_kg || 75;
    $("#set-max-hr").value = s.max_hr || 185;
    $("#set-ftp").value = s.ftp || 200;

    populateProviderSelect($("#set-provider"), s.ai_provider || "groq");
    updateSettingsProviderModels($("#set-provider").value);

    $("#set-groq-key").value = "";
    $("#set-gemini-key").value = "";
    $("#set-openrouter-key").value = "";
    $("#set-intervals-key").value = "";
    $("#set-groq-masked").textContent = s.has_groq_api_key ? `Saved: ${s.groq_api_key_masked}` : "Not set";
    $("#set-gemini-masked").textContent = s.has_gemini_api_key ? `Saved: ${s.gemini_api_key_masked}` : "Not set";
    $("#set-openrouter-masked").textContent = s.has_openrouter_api_key ? `Saved: ${s.openrouter_api_key_masked}` : "Not set";
    $("#set-intervals-masked").textContent = s.has_intervals_api_key ? `Saved: ${s.intervals_api_key_masked}` : "Not set";

    $("#set-auto-sync").checked = Boolean(s.auto_sync_on_startup);
    $("#set-zwift-id").value = s.zwift_id || "";
    $("#set-zwift-dir").value = s.zwift_workouts_dir || "";
    $("#set-archive-path").value = s.last_archive_dir || "";
    setStatus($("#settings-save-status"), "");
  }

  // -------------------------------------------------------------------------
  // Event Listeners
  // -------------------------------------------------------------------------
  function wireEvents() {
    // External links via backend browser launcher (works cleanly inside pywebview)
    $$("[data-open-url]").forEach((btn) => {
      btn.addEventListener("click", () => apiJson("/api/system/open-url", "POST", { url: btn.dataset.openUrl }));
    });

    // Wizard navigation & actions
    $("#wiz-zwift-profile-select").addEventListener("change", (ev) => {
      const opt = ev.target.selectedOptions[0];
      if (opt && opt.value) {
        $("#wiz-zwift-id").value = opt.value;
        $("#wiz-zwift-dir").value = opt.getAttribute("data-dir") || "";
      }
    });
    $("#btn-wiz-redetect-zwift").addEventListener("click", async () => {
      state.zwiftEnv = await apiGet("/api/zwift/detect");
      renderWizardZwiftDetection(state.zwiftEnv, state.settings || {});
    });
    $("#btn-wiz-browse-zwift").addEventListener("click", () =>
      pickFolderInto($("#wiz-zwift-dir"), "Select your Zwift Workouts Folder")
    );
    $("#wiz-zwift-dir").addEventListener("click", () =>
      pickFolderInto($("#wiz-zwift-dir"), "Select your Zwift Workouts Folder")
    );
    $("#btn-wiz-next-1").addEventListener("click", saveWizardStep1);
    $("#btn-wiz-back-2").addEventListener("click", () => setWizardStep(1));
    $("#btn-wiz-next-2").addEventListener("click", saveWizardStep2);

    $("#wiz-provider").addEventListener("change", (ev) => updateWizardProviderUI(ev.target.value));
    $("#wiz-model").addEventListener("change", updateWizardModelDesc);
    $("#btn-wiz-provider-signup").addEventListener("click", (ev) => {
      const url = ev.currentTarget.dataset.signupUrl;
      if (url) apiJson("/api/system/open-url", "POST", { url });
    });

    $("#btn-wiz-test-ai").addEventListener("click", async () => {
      const status = $("#wiz-ai-status");
      const provId = $("#wiz-provider").value;
      const p = getProviderDef(provId);
      const rawKey = $("#wiz-ai-key").value.trim();
      const hasSaved = p?.key_field ? Boolean(state.settings?.[`has_${p.key_field}`]) : false;

      if (p?.requires_key && !rawKey && !hasSaved) {
        highlightCta($("#btn-wiz-provider-signup"));
        setStatus(
          status,
          `Paste your ${p.short_name} API key first — click "${p.signup_label}" above to get one free!`,
          "err"
        );
        return;
      }

      const modelVal = $("#wiz-model").value;
      setStatus(status, "Testing connection & checking live models...");
      const res = await apiJson("/api/test/provider", "POST", {
        provider: provId,
        api_key: rawKey || "__KEEP__",
        model: modelVal,
      });
      if (Array.isArray(res.available_models) && res.available_models.length > 0) {
        populateModelSelect($("#wiz-model"), res.available_models, res.model || modelVal);
        updateWizardModelDesc();
      }
      setStatus(status, res.ok ? res.message : res.error, res.ok ? "ok" : "err");
    });

    $("#btn-wiz-test-intervals").addEventListener("click", async () => {
      const status = $("#wiz-intervals-status");
      const af = $("#wiz-intervals-autofill");
      af.classList.add("hidden");
      const rawIKey = $("#wiz-intervals-key").value.trim();
      if (!rawIKey && !state.settings?.has_intervals_api_key) {
        highlightCta($("#btn-wiz-intervals-signup"));
        setStatus(
          status,
          'No Intervals.icu key pasted yet — click "Get Intervals.icu Key ↗" above (Settings → Developer Settings).',
          "err"
        );
        return;
      }
      setStatus(status, "Testing Intervals.icu connection...");
      const res = await apiJson("/api/test/intervals", "POST", {
        api_key: rawIKey || "__KEEP__",
      });
      setStatus(status, res.ok ? res.message : res.error, res.ok ? "ok" : "err");
      if (res.ok && (res.weight_kg || res.ftp || res.max_hr)) {
        state.intervalsProfile = res;
        const parts = [];
        if (res.weight_kg) parts.push(`${res.weight_kg} kg`);
        if (res.ftp) parts.push(`FTP ${res.ftp} W`);
        if (res.max_hr) parts.push(`Max HR ${res.max_hr} bpm`);
        af.innerHTML = `<span>Intervals.icu has your profile (${escHtml(parts.join(" · "))})</span>
          <button type="button" class="btn btn-xs btn-primary" id="btn-apply-icu-profile">Apply to my profile</button>`;
        af.classList.remove("hidden");
        $("#btn-apply-icu-profile").addEventListener("click", async () => {
          const upd = {};
          if (res.weight_kg) upd.weight_kg = res.weight_kg;
          if (res.ftp) upd.ftp = res.ftp;
          if (res.max_hr) upd.max_hr = res.max_hr;
          if (res.name && !$("#wiz-name").value.trim()) upd.athlete_name = res.name;
          const saved = await apiJson("/api/settings", "POST", upd);
          state.settings = saved.settings;
          af.innerHTML = `<span class="ok">✓ Applied your Intervals.icu profile stats!</span>`;
        });
      }
    });

    $("#btn-wiz-browse-archive").addEventListener("click", () =>
      pickFolderInto($("#wiz-archive-path"), "Select your unzipped Strava Archive Folder")
    );
    $("#wiz-archive-path").addEventListener("click", () =>
      pickFolderInto($("#wiz-archive-path"), "Select your unzipped Strava Archive Folder")
    );
    $("#btn-wiz-start-import").addEventListener("click", () =>
      startArchiveImport(
        $("#wiz-archive-path").value,
        $("#wiz-import-bar"),
        $("#wiz-import-text"),
        $("#wiz-import-progress"),
        $("#wiz-import-status")
      )
    );
    $("#btn-wiz-sync-intervals-init").addEventListener("click", async () => {
      const stEl = $("#wiz-import-status");
      setStatus(stEl, "Syncing recent activities from Intervals.icu (last 365 days)...");
      await apiJson("/api/sync/start", "POST", { limit: 150, after_days: 365 });
      const t = setInterval(async () => {
        const st = await apiGet("/api/sync/status");
        if (!st.running) {
          clearInterval(t);
          setStatus(stEl, st.error || st.message, st.error ? "err" : "ok");
          const rd = await apiGet("/api/readiness");
          state.readiness = rd.readiness;
          updateSidebarReadiness(rd.readiness);
          updateWizardPlaybookHint();
        }
      }, 800);
    });

    $("#btn-wiz-back-3").addEventListener("click", () => setWizardStep(2));
    $("#btn-wiz-skip-3").addEventListener("click", () => setWizardStep(4));
    $("#btn-wiz-next-3").addEventListener("click", () => {
      const count = state.readiness?.total_activities || 0;
      if (count === 0) {
        setStatus(
          $("#wiz-import-status"),
          'Import rides using one of the options above first so Step 4 can build your Playbook (or click "Skip for now" to do this later).',
          "err"
        );
        return;
      }
      setWizardStep(4);
    });
    $("#btn-wiz-back-4").addEventListener("click", () => setWizardStep(3));
    async function handleExportArchiveCsv(statusEl = null) {
      if (statusEl) setStatus(statusEl, "Opening Save As dialog...");
      const res = await apiJson("/api/web-bridge/export-csv", "POST", {});
      if (res.cancelled) {
        if (statusEl) setStatus(statusEl, "");
        return;
      }
      if (res.saved) {
        const msg = res.message || `Saved ${res.filename} to ${res.path}`;
        if (statusEl) setStatus(statusEl, msg, "ok");
        showToast(msg);
      } else {
        const err = res.error || "Could not export CSV.";
        if (statusEl) setStatus(statusEl, err, "err");
        else alert(err);
      }
    }

    $("#btn-wiz-export-csv").addEventListener("click", () => handleExportArchiveCsv($("#wiz-playbook-status")));
    $("#btn-wiz-gen-playbook").addEventListener("click", () => triggerPlaybookGeneration("wizard"));
    $("#btn-wiz-copy-playbook-prompt").addEventListener("click", async () => {
      const btn = $("#btn-wiz-copy-playbook-prompt");
      const st = $("#wiz-playbook-status");
      btn.disabled = true;
      setStatus(st, "Building Playbook correlation prompt from your archive...");
      try {
        const res = await apiGet("/api/web-bridge/playbook-prompt");
        if (res.error) {
          setStatus(st, res.error, "err");
          return;
        }
        await copyToClipboard(
          res.prompt,
          `Playbook prompt copied (${res.rides_analyzed} rides)! Attach cycling_archive.csv in your chatbot, paste, then paste the reply below.`
        );
        setStatus(
          st,
          `Copied correlation prompt (${res.rides_analyzed} rides, ${res.blocks_analyzed} blocks). Attach cycling_archive.csv in your chatbot, then paste the reply below.`,
          "ok"
        );
      } catch (err) {
        setStatus(st, `Error copying prompt: ${err.message}`, "err");
      } finally {
        btn.disabled = false;
      }
    });
    $("#btn-wiz-toggle-paste-pb").addEventListener("click", () => {
      $("#wiz-paste-pb-wrap").classList.toggle("hidden");
      setStatus($("#wiz-paste-pb-status"), "");
    });
    $("#btn-wiz-save-pasted-pb").addEventListener("click", async () => {
      const text = $("#wiz-paste-pb-text").value.trim();
      const st = $("#wiz-paste-pb-status");
      if (!text) {
        setStatus(st, "Please paste the Playbook Markdown generated by your chatbot first.", "err");
        return;
      }
      await apiJson("/api/playbook", "PUT", { markdown: text });
      setStatus(st, "Saved your Personal Playbook!", "ok");
      $("#nav-playbook-dot").classList.add("hidden");
      const prev = $("#wiz-playbook-preview");
      prev.innerHTML = renderMarkdown(text);
      prev.classList.remove("hidden");
      $("#wiz-paste-pb-wrap").classList.add("hidden");
      showToast("Personal Playbook saved!");
    });
    $("#btn-wiz-finish").addEventListener("click", async () => {
      const res = await apiJson("/api/settings", "POST", { setup_complete: true });
      state.settings = res.settings;
      if (state.settings.has_intervals_api_key && state.settings.auto_sync_on_startup) {
        triggerManualSync();
      }
      await showMainApp();
    });

    // Main App Navigation & Topbar
    $$(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    $("#btn-new-chat").addEventListener("click", createNewChat);
    $("#btn-theme-toggle").addEventListener("click", toggleTheme);
    $("#btn-copy-web-brief").addEventListener("click", async () => {
      const res = await apiJson("/api/web-bridge/coaching-brief", "POST", {
        question: $("#chat-input")?.value.trim() || "",
        include_zwift_guide: false,
      });
      if (res.prompt) {
        await copyToClipboard(res.prompt, "Live Coaching Brief copied — paste into ChatGPT, Gemini, or Claude!");
      }
    });
    $("#btn-sync-now").addEventListener("click", triggerManualSync);
    $("#btn-rides-sync").addEventListener("click", triggerManualSync);

    // Chat Composer & Selection Context Menu
    const chatMessages = $("#chat-messages");
    chatMessages.addEventListener("contextmenu", showChatContextMenu);
    chatMessages.addEventListener("scroll", closeChatContextMenu);
    document.addEventListener("click", (ev) => {
      if (activeChatContextMenu && !activeChatContextMenu.contains(ev.target)) {
        closeChatContextMenu();
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeChatContextMenu();
    });
    window.addEventListener("blur", closeChatContextMenu);

    const chatInput = $("#chat-input");
    chatInput.addEventListener("input", autoSizeComposer);
    chatInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendChatPrompt(chatInput.value);
      }
    });
    $("#chat-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      sendChatPrompt(chatInput.value);
    });

    // Playbook Actions
    $("#btn-playbook-export-csv").addEventListener("click", () => handleExportArchiveCsv(null));
    $("#btn-playbook-regen").addEventListener("click", () => triggerPlaybookGeneration("main"));
    $("#btn-playbook-empty-gen").addEventListener("click", () => triggerPlaybookGeneration("main"));
    $("#btn-playbook-copy-prompt").addEventListener("click", async () => {
      const btn = $("#btn-playbook-copy-prompt");
      btn.disabled = true;
      showToast("Building Playbook correlation prompt...");
      try {
        const res = await apiGet("/api/web-bridge/playbook-prompt");
        if (res.error) {
          alert(res.error);
          return;
        }
        await copyToClipboard(
          res.prompt,
          `Playbook prompt copied (${res.rides_analyzed} rides)! Paste into your web chatbot, then click Edit / Paste here.`
        );
      } catch (err) {
        alert(`Could not build prompt: ${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
    $("#btn-playbook-edit").addEventListener("click", () => {
      $("#playbook-editor").value = state.playbookMarkdown;
      $("#playbook-reader").classList.add("hidden");
      $("#playbook-empty").classList.add("hidden");
      $("#playbook-editor-wrap").classList.remove("hidden");
    });
    $("#btn-playbook-cancel").addEventListener("click", loadPlaybookView);
    $("#btn-playbook-save").addEventListener("click", async () => {
      await apiJson("/api/playbook", "PUT", { markdown: $("#playbook-editor").value });
      await loadPlaybookView();
    });

    // Plan & Workouts Quick Actions
    $("#btn-ask-plan").addEventListener("click", async () => {
      await createNewChat();
      sendChatPrompt("Build me a personalized 4-week cycling training plan based on my Personal Playbook, current fitness, and recent rides, and save it.");
    });
    $("#btn-ask-workout").addEventListener("click", async () => {
      await createNewChat();
      sendChatPrompt("Design a fun, engaging 55-minute Zwift workout tailored to my current form and Playbook, with motivating in-ride messages, and save the .zwo file.");
    });
    $("#btn-toggle-paste-zwo").addEventListener("click", () => {
      $("#paste-zwo-panel").classList.toggle("hidden");
      setStatus($("#paste-zwo-status"), "");
    });
    $("#btn-cancel-paste-zwo").addEventListener("click", () => {
      $("#paste-zwo-panel").classList.add("hidden");
    });
    $("#btn-save-pasted-zwo").addEventListener("click", async () => {
      const st = $("#paste-zwo-status");
      setStatus(st, "Validating & saving .zwo...");
      const res = await apiJson("/api/workouts/paste", "POST", {
        filename: $("#paste-zwo-filename").value.trim(),
        zwo_xml: $("#paste-zwo-xml").value,
      });
      if (res.saved) {
        const extra = res.synced_to_zwift ? ` and copied straight to Zwift!` : "!";
        setStatus(st, `Saved ${res.filename}${extra}`, "ok");
        $("#paste-zwo-xml").value = "";
        $("#paste-zwo-filename").value = "";
        await loadWorkoutsView();
      } else {
        const errs = (res.errors || [res.error || "Invalid .zwo XML"]).join(" · ");
        setStatus(st, `Validation error: ${errs}`, "err");
      }
    });
    $("#btn-open-zwift-folder").addEventListener("click", () =>
      apiJson("/api/system/open-folder", "POST", { target: "zwift" })
    );
    $("#btn-sync-all-zwift").addEventListener("click", async () => {
      const res = await apiJson("/api/workouts/sync-zwift", "POST", {});
      setStatus(
        $("#workouts-status"),
        res.error ? res.error : `Copied ${res.synced} workout(s) into ${res.zwift_dest_dir}`,
        res.error ? "err" : "ok"
      );
      await loadWorkoutsView();
    });

    // Settings Form & Data Actions
    $("#btn-open-data-folder").addEventListener("click", () =>
      apiJson("/api/system/open-folder", "POST", { target: "data" })
    );
    $("#btn-rerun-wizard").addEventListener("click", showWizard);
    $("#btn-set-browse-zwift").addEventListener("click", () =>
      pickFolderInto($("#set-zwift-dir"), "Select your Zwift Workouts Folder")
    );
    $("#set-zwift-dir").addEventListener("click", () =>
      pickFolderInto($("#set-zwift-dir"), "Select your Zwift Workouts Folder")
    );
    $("#btn-set-clear-zwift").addEventListener("click", () => {
      $("#set-zwift-dir").value = "";
    });
    $("#btn-set-browse-archive").addEventListener("click", () =>
      pickFolderInto($("#set-archive-path"), "Select your unzipped Strava Archive or Zwift Folder")
    );
    $("#set-archive-path").addEventListener("click", () =>
      pickFolderInto($("#set-archive-path"), "Select your unzipped Strava Archive or Zwift Folder")
    );
    $("#btn-set-import").addEventListener("click", () =>
      startArchiveImport(
        $("#set-archive-path").value,
        $("#set-import-bar"),
        $("#set-import-text"),
        $("#set-import-progress"),
        $("#set-import-status")
      )
    );
    $("#set-provider").addEventListener("change", (ev) => updateSettingsProviderModels(ev.target.value));
    $("#settings-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const provId = $("#set-provider").value;
      const activeModel = provId === "web_only" ? "" : $("#set-model").value;

      const res = await apiJson("/api/settings", "POST", {
        athlete_name: $("#set-name").value.trim(),
        weight_kg: parseFloat($("#set-weight").value) || 75,
        max_hr: parseInt($("#set-max-hr").value, 10) || 185,
        ftp: parseInt($("#set-ftp").value, 10) || 200,
        ai_provider: provId,
        ai_model: activeModel,
        groq_api_key: $("#set-groq-key").value.trim() || "__KEEP__",
        gemini_api_key: $("#set-gemini-key").value.trim() || "__KEEP__",
        openrouter_api_key: $("#set-openrouter-key").value.trim() || "__KEEP__",
        intervals_api_key: $("#set-intervals-key").value.trim() || "__KEEP__",
        auto_sync_on_startup: $("#set-auto-sync").checked,
        zwift_id: $("#set-zwift-id").value.trim(),
        zwift_workouts_dir: $("#set-zwift-dir").value.trim(),
      });
      if (res.error) {
        setStatus($("#settings-save-status"), res.error, "err");
        return;
      }
      state.settings = res.settings;
      $("#sidebar-athlete-name").textContent = state.settings.athlete_name
        ? `${state.settings.athlete_name}'s Coach`
        : "Personal AI Coach";
      $("#topbar-model").textContent = activeProviderBadgeText();
      loadSettingsView();
      setStatus($("#settings-save-status"), "Settings saved!", "ok");
      refreshLightState();
    });
  }

  wireEvents();
  bootstrap();
})();
