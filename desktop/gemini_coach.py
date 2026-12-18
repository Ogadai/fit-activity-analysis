"""Multi-provider AI coaching client with streaming, tool calling, retry & fallback.

Supports:
- **Groq** (free, no credit card, OpenAI-compatible Chat Completions + tool calling)
- **Google Gemini** (`google-genai` Interactions API, free tier + PAYG, with automatic
  backoff retry and fallback to `gemini-3.5-flash-lite`)
- **OpenRouter** (`:free` models with automatic fallback to `openrouter/free`)
- **Custom OpenAI-Compatible** (Ollama, LM Studio, or any local/remote OpenAI API)
- Automatic cross-provider failover when a backup provider key (e.g. Groq + Gemini) is saved.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from typing import Any

import httpx
import requests

from desktop import chat_db, coach_tools
from desktop import settings as desktop_settings

logger = logging.getLogger(__name__)

_MAX_TOOL_ROUNDS = 10
_RETRY_BACKOFFS_SEC = (1.5, 3.5)


_TRY_AGAIN_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def _extract_retry_wait_sec(exc_or_msg: Any, default_wait: float) -> float:
    """Parse provider 'Please try again in X.Xs' hints (capped at 7s so UI stays responsive)."""
    m = _TRY_AGAIN_RE.search(str(exc_or_msg))
    if m:
        try:
            suggested = float(m.group(1)) + 0.4
            if 0.5 <= suggested <= 7.5:
                return suggested
        except ValueError:
            pass
    return default_wait


def _is_payload_too_large(exc_or_msg: Any) -> bool:
    msg = str(exc_or_msg).lower()
    return "413" in msg or "request too large" in msg or "tokens per minute" in msg


def _is_transient_rate_error(exc_or_msg: Any, status_code: int | None = None) -> bool:
    if status_code in (429, 502, 503, 504, 529):
        return True
    msg = str(exc_or_msg).lower()
    if _is_payload_too_large(msg):
        return False
    return any(
        needle in msg
        for needle in (
            "429",
            "503",
            "502",
            "529",
            "resource_exhausted",
            "rate limit",
            "rate_limit",
            "too many requests",
            "too busy",
            "overloaded",
            "unavailable",
            "try again",
            "quota",
        )
    )


def _resolve_provider_runtime(
    cfg: dict[str, Any],
    provider_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, str]:
    """Return resolved ``{provider, model, api_key, base_url}`` for an AI call."""
    prov = (provider_override or cfg.get("ai_provider") or desktop_settings.DEFAULT_PROVIDER_ID).strip().lower()
    info = desktop_settings.PROVIDER_MAP.get(prov)
    if info is None:
        raise ValueError(f"Unsupported AI provider: {prov}")
    if prov == "web_only":
        raise ValueError(
            "You are in Free Web Chat Mode (zero API keys). Use the 'Copy Coaching Brief' button "
            "to paste into free ChatGPT/Gemini/Claude, or add a free Groq/Gemini key in Settings."
        )

    if prov == "custom":
        base_url = str(cfg.get("custom_base_url") or "http://localhost:11434/v1").strip().rstrip("/")
        api_key = str(cfg.get("custom_api_key") or "").strip()
        model = (model_override or cfg.get("custom_model") or cfg.get("ai_model") or "qwen3:14b").strip()
        return {"provider": prov, "model": model, "api_key": api_key, "base_url": base_url}

    key_field = str(info.get("key_field") or "")
    api_key = str(cfg.get(key_field) or "").strip()
    if not api_key:
        raise ValueError(f"Missing API key for {info['short_name']}. Add it in Settings or switch provider.")

    default_model = str((info.get("models") or [{}])[0].get("id") or "")
    if provider_override and provider_override != cfg.get("ai_provider"):
        model = (model_override or default_model).strip()
    else:
        model = (model_override or cfg.get("ai_model") or default_model).strip()
    return {
        "provider": prov,
        "model": model,
        "api_key": api_key,
        "base_url": str(info.get("base_url") or "").rstrip("/"),
    }


_LIVE_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}
_LIVE_MODELS_TTL_SEC = 600.0


def _get_cached_live_model_ids(provider: str, api_key: str, base_url: str) -> list[str]:
    """Fetch and cache live chat-capable model IDs for a provider (10-min TTL)."""
    cache_key = f"{provider}:{base_url}:{api_key[:8]}"
    now = time.monotonic()
    cached = _LIVE_MODELS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _LIVE_MODELS_TTL_SEC:
        return list(cached[1])
    live = fetch_live_provider_models(provider, api_key, base_url)
    ids = [m["id"] for m in live if m.get("id")]
    if ids:
        _LIVE_MODELS_CACHE[cache_key] = (now, ids)
    return ids


def _build_fallback_targets(primary: dict[str, str], cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Build ordered list of fallback ``(provider, model)`` targets when primary is throttled/busy."""
    targets: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = {(primary["provider"], primary["model"])}
    p = primary["provider"]
    m = primary["model"]

    def _add(target: dict[str, str]) -> None:
        key = (target["provider"], target["model"])
        if key not in seen:
            seen.add(key)
            targets.append(target)

    # Within-provider fallbacks (each Groq model has its own independent 8,000 TPM bucket!)
    if p == "gemini" and m != "gemini-3.5-flash-lite":
        _add({**primary, "model": "gemini-3.5-flash-lite"})
    elif p == "groq":
        # Prefer actual live models on the user's Groq account so we never bounce off a 404 model
        live_ids = _get_cached_live_model_ids("groq", primary["api_key"], primary["base_url"])
        preferred = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
        if live_ids:
            live_set = set(live_ids)
            ordered = [mid for mid in preferred if mid in live_set] + [
                mid for mid in live_ids if mid not in preferred
            ]
        else:
            ordered = preferred
        for alt_model in ordered[:4]:
            _add({**primary, "model": alt_model})
    elif p == "openrouter" and m != "openrouter/free":
        _add({**primary, "model": "openrouter/free"})

    # Cross-provider fallbacks if the user saved another provider's key
    for backup_prov, backup_model in (
        ("groq", "openai/gpt-oss-120b"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("openrouter", "openrouter/free"),
    ):
        if backup_prov == p:
            continue
        info = desktop_settings.PROVIDER_MAP[backup_prov]
        bkey = str(cfg.get(info["key_field"]) or "").strip()
        if bkey:
            _add(
                {
                    "provider": backup_prov,
                    "model": backup_model,
                    "api_key": bkey,
                    "base_url": str(info.get("base_url") or "").rstrip("/"),
                }
            )
    return targets


_NON_CHAT_MODEL_HINTS = (
    "whisper",
    "tts",
    "orpheus",
    "guard",
    "embed",
    "moderation",
    "audio",
    "transcribe",
    "image",
    "vision-only",
)


def fetch_live_provider_models(
    provider: str,
    api_key: str = "",
    base_url: str = "",
) -> list[dict[str, str]]:
    """
    Query an OpenAI-compatible provider's ``/models`` endpoint to discover chat-capable
    models currently active on the user's API key (prevents stale/retired model IDs).
    """
    prov = (provider or "groq").strip().lower()
    info = desktop_settings.PROVIDER_MAP.get(prov)
    if not info or prov in ("gemini", "web_only"):
        return list((info or {}).get("models") or [])

    resolved_url = (
        (base_url or info.get("base_url") or "")
        if prov == "custom"
        else (info.get("base_url") or base_url or "")
    ).strip().rstrip("/")
    if not resolved_url:
        return []

    headers = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    if prov == "openrouter":
        headers["HTTP-Referer"] = "https://localhost/ai-cycling-coach"
        headers["X-Title"] = "AI Cycling Coach"

    try:
        resp = httpx.get(f"{resolved_url}/models", headers=headers, timeout=15.0)
        if not resp.is_success:
            return []
        raw_items = resp.json().get("data") or []
    except Exception:
        return []

    live: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_items:
        mid = str((item or {}).get("id") or "").strip()
        if not mid or mid in seen:
            continue
        low = mid.lower()
        if any(h in low for h in _NON_CHAT_MODEL_HINTS):
            continue
        if prov == "openrouter" and not (mid == "openrouter/free" or mid.endswith(":free")):
            continue
        seen.add(mid)
        live.append({"id": mid, "label": mid, "description": ""})

    # Rank known recommended models first so the dropdown stays friendly
    preferred_order = [m["id"] for m in (info.get("models") or [])]
    pref_rank = {mid: idx for idx, mid in enumerate(preferred_order)}
    live.sort(key=lambda m: (pref_rank.get(m["id"], 999), m["id"]))

    if prov == "openrouter" and "openrouter/free" not in seen:
        live.insert(
            0,
            {
                "id": "openrouter/free",
                "label": "openrouter/free (Auto-Router — Recommended)",
                "description": "",
            },
        )
    return live[:35]


# ---------------------------------------------------------------------------
# Provider Connection Testers (Wizard & Settings)
# ---------------------------------------------------------------------------
def test_provider_connection(
    provider: str,
    api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> dict[str, Any]:
    """Verify an API key / endpoint and auto-discover live models if the selected model is retired."""
    prov = (provider or "groq").strip().lower()
    if prov == "web_only":
        return {"ok": True, "message": "Free Web Chat Mode requires no API key!"}

    if prov == "gemini":
        return test_gemini_api_key(api_key, model or desktop_settings.DEFAULT_GEMINI_MODEL_ID)

    info = desktop_settings.PROVIDER_MAP.get(prov)
    if info is None:
        return {"ok": False, "error": f"Unknown provider: {prov}"}

    key = (api_key or "").strip()
    if info.get("requires_key") and not key:
        return {"ok": False, "error": f"Please paste your {info['short_name']} API key first."}

    resolved_url = (
        (base_url or info.get("base_url") or "")
        if prov == "custom"
        else (info.get("base_url") or base_url or "")
    ).strip().rstrip("/")
    if not resolved_url:
        return {"ok": False, "error": "Please enter a valid Base URL (e.g. http://localhost:11434/v1)."}

    chosen_model = (model or (info.get("models") or [{}])[0].get("id") or "openai/gpt-oss-120b").strip()
    live_models = fetch_live_provider_models(prov, key, resolved_url)
    live_ids = [m["id"] for m in live_models]
    switched_note = ""
    if live_ids and chosen_model not in live_ids and prov != "openrouter":
        chosen_model = live_ids[0]
        switched_note = f" (auto-selected live model {chosen_model})"

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if prov == "openrouter":
        headers["HTTP-Referer"] = "https://localhost/ai-cycling-coach"
        headers["X-Title"] = "AI Cycling Coach"

    try:
        resp = httpx.post(
            f"{resolved_url}/chat/completions",
            headers=headers,
            json={
                "model": chosen_model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16,
            },
            timeout=25.0,
        )
        if resp.status_code == 401:
            return {"ok": False, "error": f"Invalid {info['short_name']} API key (401 Unauthorized)."}
        if not resp.is_success:
            return {
                "ok": False,
                "error": f"{info['short_name']} HTTP {resp.status_code}: {resp.text[:240]}",
                "available_models": live_models,
            }
        data = resp.json()
        text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "OK").strip()
        return {
            "ok": True,
            "provider": prov,
            "model": chosen_model,
            "reply": text[:40],
            "available_models": live_models,
            "message": f"Connected to {info['short_name']} ({chosen_model}){switched_note}!",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def test_gemini_api_key(api_key: str, model: str | None = None) -> dict[str, Any]:
    """Verify a Gemini API key by running a tiny Interactions API call."""
    key = (api_key or "").strip()
    if not key:
        return {"ok": False, "error": "Please paste your Gemini API key first."}
    chosen_model = (model or desktop_settings.DEFAULT_GEMINI_MODEL_ID).strip()
    try:
        from google import genai

        client = genai.Client(api_key=key)
        resp = client.interactions.create(
            model=chosen_model,
            input="Reply with OK.",
            store=False,
        )
        text = (resp.output_text or "").strip()
        return {
            "ok": True,
            "provider": "gemini",
            "model": chosen_model,
            "reply": text[:40] or "OK",
            "message": f"Connected to Google Gemini ({chosen_model})!",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def test_intervals_api_key(api_key: str, athlete_id: str = "0") -> dict[str, Any]:
    """Verify an Intervals.icu API key and fetch basic athlete profile info for auto-fill."""
    key = (api_key or "").strip()
    aid = (athlete_id or "0").strip() or "0"
    if not key:
        return {"ok": False, "error": "Please paste your Intervals.icu API key first."}
    try:
        resp = requests.get(
            f"https://intervals.icu/api/v1/athlete/{aid}",
            auth=("API_KEY", key),
            timeout=15,
        )
        if resp.status_code == 401:
            return {"ok": False, "error": "Invalid Intervals.icu API key (401 Unauthorized)."}
        if not resp.ok:
            return {"ok": False, "error": f"Intervals.icu returned HTTP {resp.status_code}: {resp.text[:200]}"}
        data = resp.json() if resp.content else {}
        ftp = None
        max_hr = None
        for sp in data.get("sportSettings") or []:
            types = [str(t).lower() for t in (sp.get("types") or [])]
            if any("ride" in t or "cycl" in t for t in types):
                ftp = sp.get("ftp") or sp.get("indoor_ftp") or ftp
                max_hr = sp.get("max_hr") or max_hr
                break
        return {
            "ok": True,
            "athlete_id": str(data.get("id") or aid),
            "name": data.get("name") or "",
            "weight_kg": data.get("icu_weight") or data.get("weight"),
            "ftp": int(round(ftp)) if ftp else None,
            "max_hr": int(round(max_hr)) if max_hr else None,
            "message": f"Connected to Intervals.icu as {data.get('name') or 'athlete ' + str(data.get('id') or aid)}!",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# One-Shot Text Generation (Used by Playbook Generator Across All Providers)
# ---------------------------------------------------------------------------
def generate_text_once(
    system_instruction: str,
    prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    enable_code_execution: bool = False,
) -> tuple[str, str, str]:
    """
    Generate a single non-streaming text completion using the active provider with
    automatic retry on transient rate-limit errors and model/provider fallback.

    When ``enable_code_execution=True``, enables server-side Python code execution on
    supported providers (Gemini ``code_execution`` tool; Groq ``gpt-oss`` ``code_interpreter``),
    gracefully retrying without it if a specific endpoint rejects the tool.

    Returns ``(text, used_provider, used_model)``.
    """
    cfg = desktop_settings.apply_settings_to_runtime()
    primary = _resolve_provider_runtime(cfg, provider_override=provider, model_override=model)
    if api_key:
        primary["api_key"] = api_key.strip()

    candidates = [primary, *_build_fallback_targets(primary, cfg)]
    last_exc: Exception | None = None

    for target in candidates:
        for attempt in range(len(_RETRY_BACKOFFS_SEC) + 1):
            try:
                text = _call_single_text(
                    target,
                    system_instruction,
                    prompt,
                    enable_code_execution=enable_code_execution,
                )
                if text.strip():
                    return text.strip(), target["provider"], target["model"]
                raise RuntimeError(f"{target['provider']} returned an empty response.")
            except Exception as exc:
                last_exc = exc
                if _is_transient_rate_error(exc) and attempt < len(_RETRY_BACKOFFS_SEC):
                    time.sleep(_RETRY_BACKOFFS_SEC[attempt])
                    continue
                if _is_transient_rate_error(exc) or _is_payload_too_large(exc) or "404" in str(exc):
                    logger.warning(
                        "Provider %s (%s) unavailable (%s); trying fallback...",
                        target["provider"],
                        target["model"],
                        exc,
                    )
                    break
                raise

    raise RuntimeError(f"All AI providers failed: {last_exc}")


def _call_single_text(
    target: dict[str, str],
    system_instruction: str,
    prompt: str,
    *,
    enable_code_execution: bool = False,
) -> str:
    if target["provider"] == "gemini":
        from google import genai

        client = genai.Client(api_key=target["api_key"])
        kwargs: dict[str, Any] = {
            "model": target["model"],
            "system_instruction": system_instruction,
            "input": prompt,
            "store": False,
        }
        if enable_code_execution:
            kwargs["tools"] = [{"type": "code_execution"}]
        try:
            interaction = client.interactions.create(**kwargs)
        except Exception as exc:
            if enable_code_execution and not _is_transient_rate_error(exc):
                logger.warning("Gemini code_execution failed (%s); retrying without code_execution.", exc)
                kwargs.pop("tools", None)
                interaction = client.interactions.create(**kwargs)
            else:
                raise
        return (interaction.output_text or "").strip()

    headers = {"Content-Type": "application/json"}
    if target["api_key"]:
        headers["Authorization"] = f"Bearer {target['api_key']}"
    if target["provider"] == "openrouter":
        headers["HTTP-Referer"] = "https://localhost/ai-cycling-coach"
        headers["X-Title"] = "AI Cycling Coach"

    use_groq_ci = (
        enable_code_execution
        and target["provider"] == "groq"
        and "gpt-oss" in target["model"].lower()
    )
    payload: dict[str, Any] = {
        "model": target["model"],
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
    }
    if use_groq_ci:
        payload["tools"] = [{"type": "code_interpreter"}]

    resp = httpx.post(
        f"{target['base_url']}/chat/completions",
        headers=headers,
        json=payload,
        timeout=httpx.Timeout(connect=25.0, read=180.0, write=60.0, pool=25.0),
    )
    if not resp.is_success and use_groq_ci and resp.status_code == 400:
        logger.warning("Groq code_interpreter rejected (%s); retrying without tool.", resp.text[:200])
        payload.pop("tools", None)
        resp = httpx.post(
            f"{target['base_url']}/chat/completions",
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(connect=25.0, read=180.0, write=60.0, pool=25.0),
        )
    if not resp.is_success:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()


# ---------------------------------------------------------------------------
# Streaming Multi-Turn Tool Calling: Gemini Interactions API
# ---------------------------------------------------------------------------
def _build_gemini_replay_history(messages: list[dict[str, Any]], new_user_text: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for msg in messages[-24:]:
        role = msg.get("role")
        text = str(msg.get("content") or "").strip()
        if not text:
            continue
        if role == "user":
            steps.append({"type": "user_input", "content": [{"type": "text", "text": text}]})
        elif role == "assistant":
            steps.append({"type": "model_output", "content": [{"type": "text", "text": text}]})
    steps.append({"type": "user_input", "content": [{"type": "text", "text": new_user_text}]})
    return steps


def _run_gemini_streaming_round(
    client: Any,
    *,
    model: str,
    system_instruction: str,
    payload_input: Any,
    previous_interaction_id: str | None,
) -> Iterator[tuple[str, Any]]:
    kwargs: dict[str, Any] = {
        "model": model,
        "system_instruction": system_instruction,
        "tools": coach_tools.TOOL_DECLARATIONS,
        "input": payload_input,
        "stream": True,
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    stream = client.interactions.create(**kwargs)

    interaction_id: str | None = None
    calls_by_index: dict[int, dict[str, Any]] = {}
    ordered_indices: list[int] = []
    text_parts: list[str] = []
    completed_steps: list[Any] = []

    for event in stream:
        ev_type = getattr(event, "event_type", None)
        if ev_type == "interaction.created":
            inter = getattr(event, "interaction", None)
            if inter is not None:
                interaction_id = getattr(inter, "id", None) or interaction_id
        elif ev_type == "step.start":
            step = getattr(event, "step", None)
            idx = getattr(event, "index", len(ordered_indices))
            if step is not None and getattr(step, "type", None) == "function_call":
                calls_by_index[idx] = {
                    "id": getattr(step, "id", None),
                    "name": getattr(step, "name", None),
                    "args_str": "",
                    "args_dict": getattr(step, "arguments", None),
                }
                if idx not in ordered_indices:
                    ordered_indices.append(idx)
        elif ev_type == "step.delta":
            delta = getattr(event, "delta", None)
            if delta is None:
                continue
            d_type = getattr(delta, "type", None)
            if d_type == "text":
                chunk = getattr(delta, "text", None) or ""
                if chunk:
                    text_parts.append(chunk)
                    yield ("text", chunk)
            elif d_type == "arguments_delta":
                idx = getattr(event, "index", ordered_indices[-1] if ordered_indices else 0)
                if idx in calls_by_index:
                    calls_by_index[idx]["args_str"] += getattr(delta, "arguments", None) or ""
        elif ev_type == "interaction.completed":
            inter = getattr(event, "interaction", None)
            if inter is not None:
                interaction_id = getattr(inter, "id", None) or interaction_id
                completed_steps = list(getattr(inter, "steps", None) or [])

    function_calls: list[dict[str, Any]] = []
    if completed_steps:
        for step in completed_steps:
            if getattr(step, "type", None) == "function_call":
                args = getattr(step, "arguments", None)
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {}
                function_calls.append(
                    {
                        "id": getattr(step, "id", None),
                        "name": getattr(step, "name", None),
                        "arguments": args if isinstance(args, dict) else {},
                    }
                )
    if not function_calls and ordered_indices:
        for idx in ordered_indices:
            raw = calls_by_index[idx]
            parsed_args: dict[str, Any] = {}
            if isinstance(raw.get("args_dict"), dict) and raw["args_dict"]:
                parsed_args = raw["args_dict"]
            elif raw.get("args_str"):
                try:
                    loaded = json.loads(raw["args_str"])
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except json.JSONDecodeError:
                    parsed_args = {}
            if raw.get("id") and raw.get("name"):
                function_calls.append(
                    {"id": raw["id"], "name": raw["name"], "arguments": parsed_args}
                )

    yield (
        "round_done",
        {"interaction_id": interaction_id, "function_calls": function_calls, "text": "".join(text_parts)},
    )


def _stream_gemini_session(
    target: dict[str, str],
    *,
    system_instruction: str,
    prior_messages: list[dict[str, Any]],
    user_message: str,
    previous_interaction_id: str | None,
) -> Iterator[dict[str, Any]]:
    """Run multi-round tool-calling chat turn on Gemini Interactions API with retries."""
    from google import genai

    client = genai.Client(api_key=target["api_key"])
    prev_id = previous_interaction_id
    next_input: Any = user_message
    all_text_parts: list[str] = []
    tool_call_log: list[dict[str, Any]] = []
    did_replay = False

    for rnd in range(_MAX_TOOL_ROUNDS):
        round_result: dict[str, Any] | None = None
        for attempt in range(len(_RETRY_BACKOFFS_SEC) + 1):
            emitted_any_text = False
            try:
                for ev_kind, payload in _run_gemini_streaming_round(
                    client,
                    model=target["model"],
                    system_instruction=system_instruction,
                    payload_input=next_input,
                    previous_interaction_id=prev_id,
                ):
                    if ev_kind == "text":
                        emitted_any_text = True
                        all_text_parts.append(payload)
                        yield {"type": "text_delta", "text": payload}
                    elif ev_kind == "round_done":
                        round_result = payload
                break
            except Exception as exc:
                if prev_id and not did_replay and rnd == 0 and not emitted_any_text and not _is_transient_rate_error(exc):
                    did_replay = True
                    prev_id = None
                    next_input = _build_gemini_replay_history(prior_messages, user_message)
                    continue
                if _is_transient_rate_error(exc) and not emitted_any_text and attempt < len(_RETRY_BACKOFFS_SEC):
                    wait_s = _RETRY_BACKOFFS_SEC[attempt]
                    yield {"type": "status", "message": f"Gemini busy — retrying in {wait_s:.1f}s..."}
                    time.sleep(wait_s)
                    continue
                raise

        if round_result is None:
            break
        if round_result.get("interaction_id"):
            prev_id = round_result["interaction_id"]

        fcalls = round_result.get("function_calls") or []
        if not fcalls:
            break

        result_blocks: list[dict[str, Any]] = []
        for fc in fcalls:
            fname = str(fc.get("name") or "")
            fcall_id = str(fc.get("id") or "")
            fargs = fc.get("arguments") or {}
            label = coach_tools.TOOL_FRIENDLY_LABELS.get(fname, f"Running {fname}")
            yield {"type": "tool_start", "name": fname, "label": label}
            raw_res, res_text = coach_tools.execute_tool(fname, fargs)
            ok = not (isinstance(raw_res, dict) and raw_res.get("error"))
            summary = _summarize_tool_result(fname, raw_res)
            entry = {"name": fname, "label": label, "ok": ok, "summary": summary}
            tool_call_log.append(entry)
            yield {"type": "tool_end", **entry}
            result_blocks.append(
                {
                    "type": "function_result",
                    "name": fname,
                    "call_id": fcall_id,
                    "result": [{"type": "text", "text": res_text}],
                }
            )
        next_input = result_blocks

    yield {
        "type": "_turn_complete",
        "text": "".join(all_text_parts).strip(),
        "tool_calls": tool_call_log,
        "last_interaction_id": prev_id,
    }


# ---------------------------------------------------------------------------
# Streaming Multi-Turn Tool Calling: OpenAI-Compatible (Groq / OpenRouter / Custom)
# ---------------------------------------------------------------------------
def _run_openai_streaming_round(
    target: dict[str, str],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    allow_reasoning_effort: bool = True,
) -> Iterator[tuple[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if target["api_key"]:
        headers["Authorization"] = f"Bearer {target['api_key']}"
    if target["provider"] == "openrouter":
        headers["HTTP-Referer"] = "https://localhost/ai-cycling-coach"
        headers["X-Title"] = "AI Cycling Coach"

    payload: dict[str, Any] = {
        "model": target["model"],
        "messages": messages,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    # Keep Groq free-tier reasoning models (gpt-oss-120b/20b) from burning 3,000+ hidden
    # reasoning tokens against the strict 8,000 TPM ceiling.
    if target["provider"] == "groq":
        payload["max_tokens"] = 1800
        if allow_reasoning_effort and "gpt-oss" in target["model"].lower():
            payload["reasoning_effort"] = "low"

    text_parts: list[str] = []
    calls_by_idx: dict[int, dict[str, Any]] = {}

    with httpx.Client(timeout=httpx.Timeout(connect=25.0, read=180.0, write=60.0, pool=25.0)) as client:
        with client.stream("POST", f"{target['base_url']}/chat/completions", headers=headers, json=payload) as resp:
            if not resp.is_success:
                err_body = resp.read().decode("utf-8", errors="ignore")[:300]
                raise RuntimeError(f"HTTP {resp.status_code}: {err_body}")

            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    text_parts.append(content)
                    yield ("text", content)
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = calls_by_idx.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])

    function_calls: list[dict[str, Any]] = []
    for idx in sorted(calls_by_idx.keys()):
        raw = calls_by_idx[idx]
        if not raw["name"]:
            continue
        parsed_args: dict[str, Any] = {}
        if raw["arguments"].strip():
            try:
                loaded = json.loads(raw["arguments"])
                if isinstance(loaded, dict):
                    parsed_args = loaded
            except json.JSONDecodeError:
                parsed_args = {}
        function_calls.append(
            {
                "id": raw["id"] or f"call_{idx}",
                "name": raw["name"],
                "arguments": parsed_args,
                "raw_arguments": raw["arguments"] or "{}",
            }
        )

    yield ("round_done", {"function_calls": function_calls, "text": "".join(text_parts)})


def _synthesize_saved_action_fallback(saved_artifacts: list[dict[str, Any]]) -> str | None:
    """
    If a mutating tool (like save_training_plan or save_zwift_workout) ALREADY succeeded on Round 1
    and every model is rate-limited on Round 2, present the saved result cleanly instead of an error.
    """
    if not saved_artifacts:
        return None
    parts: list[str] = []
    for item in saved_artifacts:
        kind = item.get("kind")
        if kind == "training_plan":
            title = item.get("title") or "Training Plan"
            content = item.get("plan_content") or ""
            parts.append(
                f"I've created and saved your training plan (**{title}**) — you can view it anytime in the **Training Plan** tab.\n\n{content}"
            )
        elif kind == "zwift_workout":
            fname = item.get("filename") or "workout.zwo"
            synced = item.get("synced_to_zwift")
            extra = " and copied straight into your **Zwift Custom Workouts** folder!" if synced else " in the **Zwift Workouts** tab!"
            parts.append(f"I've validated and saved your Zwift workout (`{fname}`){extra}")
        elif kind == "athlete_note":
            parts.append(f"I've saved your note: *{item.get('content', '')}*.")
    return "\n\n".join(parts) if parts else None


def _stream_openai_session(
    target: dict[str, str],
    *,
    system_instruction: str,
    prior_messages: list[dict[str, Any]],
    user_message: str,
    same_provider_fallbacks: list[dict[str, str]] | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Run multi-round tool-calling chat turn on Groq / OpenRouter / Custom OpenAI API.

    Supports **in-flight model handoff** on Round 2+ so that if Round 1 executed a tool
    (like ``save_training_plan``) and Round 2 hits an 8,000 TPM rate limit, the follow-up
    round hands off directly to a fresh same-provider model bucket WITHOUT restarting from
    Round 0 or duplicating the tool call.
    """
    active_target = dict(target)
    fallback_queue = [dict(t) for t in (same_provider_fallbacks or [])]
    is_groq = active_target["provider"] == "groq"
    history_limit = 6 if is_groq else 20
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}]
    for msg in prior_messages[-history_limit:]:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            if is_groq and len(content) > 1500:
                content = content[:1500] + "..."
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})

    tools: list[dict[str, Any]] | None = coach_tools.openai_tool_declarations(compact=is_groq)
    all_text_parts: list[str] = []
    tool_call_log: list[dict[str, Any]] = []
    saved_artifacts: list[dict[str, Any]] = []
    prov_label = desktop_settings.PROVIDER_MAP.get(active_target["provider"], {}).get("short_name", active_target["provider"])
    allow_reasoning_effort = True

    for rnd in range(_MAX_TOOL_ROUNDS):
        round_result: dict[str, Any] | None = None
        last_exc: Exception | None = None
        # Allow retrying with in-flight model handoff on Round 2+ (after tools already ran!)
        while True:
            succeeded = False
            for attempt in range(len(_RETRY_BACKOFFS_SEC) + 1):
                emitted_any_text = False
                try:
                    for ev_kind, payload in _run_openai_streaming_round(
                        active_target,
                        messages,
                        tools,
                        allow_reasoning_effort=allow_reasoning_effort,
                    ):
                        if ev_kind == "text":
                            emitted_any_text = True
                            all_text_parts.append(payload)
                            yield {"type": "text_delta", "text": payload}
                        elif ev_kind == "round_done":
                            round_result = payload
                    succeeded = True
                    break
                except Exception as exc:
                    last_exc = exc
                    err_low = str(exc).lower()
                    if not emitted_any_text and allow_reasoning_effort and "reasoning_effort" in err_low:
                        allow_reasoning_effort = False
                        continue
                    if not emitted_any_text and tools and ("tool_use_failed" in err_low or "failed to call a function" in err_low):
                        logger.warning(
                            "%s (%s) returned tool_use_failed; retrying cleanly without tools.",
                            prov_label,
                            active_target["model"],
                        )
                        tools = None
                        continue
                    if _is_transient_rate_error(exc) and not emitted_any_text and attempt < len(_RETRY_BACKOFFS_SEC):
                        # If we have a fresh model bucket on Round 2+, hand off immediately instead of waiting!
                        if rnd > 0 and fallback_queue:
                            break
                        wait_s = _extract_retry_wait_sec(exc, _RETRY_BACKOFFS_SEC[attempt])
                        yield {"type": "status", "message": f"{prov_label} rate-limited — retrying in {wait_s:.1f}s..."}
                        time.sleep(wait_s)
                        continue
                    break

            if succeeded:
                break

            # On Round 2+ (tools already ran!), hand off to next model bucket WITHOUT restarting Round 0!
            if rnd > 0 and fallback_queue and last_exc is not None and (
                _is_transient_rate_error(last_exc) or _is_payload_too_large(last_exc) or "404" in str(last_exc)
            ):
                active_target = fallback_queue.pop(0)
                allow_reasoning_effort = True
                # After a save tool succeeded, we don't need tool schemas to write the summary reply
                if saved_artifacts and is_groq:
                    tools = None
                yield {
                    "type": "status",
                    "message": f"Continuing summary on {prov_label} ({active_target['model']})...",
                }
                continue

            # If a save action already succeeded and all models are throttled on Round 2, show the saved result!
            if rnd > 0 and saved_artifacts:
                synth = _synthesize_saved_action_fallback(saved_artifacts)
                if synth:
                    all_text_parts.append(synth)
                    yield {"type": "text_delta", "text": synth}
                    round_result = {"function_calls": [], "text": synth}
                    break

            assert last_exc is not None
            raise last_exc

        if round_result is None:
            break
        fcalls = round_result.get("function_calls") or []
        if not fcalls:
            if not "".join(all_text_parts).strip():
                if saved_artifacts:
                    synth = _synthesize_saved_action_fallback(saved_artifacts)
                    if synth:
                        all_text_parts.append(synth)
                        yield {"type": "text_delta", "text": synth}
                        break
                raise RuntimeError(f"Empty response from {active_target['model']} (retryable)")
            break

        # Append assistant tool_calls message (compacting huge plan_content/zwo_xml on Groq Round 2!)
        recorded_calls = []
        for fc in fcalls:
            raw_args = fc["raw_arguments"]
            if is_groq and fc["name"] in ("save_training_plan", "update_training_plan", "save_zwift_workout") and len(raw_args) > 900:
                slim = {k: (f"[{len(str(v))} chars saved]" if k in ("plan_content", "zwo_xml") else v) for k, v in (fc.get("arguments") or {}).items()}
                raw_args = json.dumps(slim)
            recorded_calls.append(
                {
                    "id": fc["id"],
                    "type": "function",
                    "function": {"name": fc["name"], "arguments": raw_args},
                }
            )
        messages.append(
            {
                "role": "assistant",
                "content": round_result.get("text") or None,
                "tool_calls": recorded_calls,
            }
        )

        # Execute each tool locally and append tool result messages
        for fc in fcalls:
            fname = str(fc["name"])
            fargs = fc.get("arguments") or {}
            label = coach_tools.TOOL_FRIENDLY_LABELS.get(fname, f"Running {fname}")
            yield {"type": "tool_start", "name": fname, "label": label}
            raw_res, res_text = coach_tools.execute_tool(fname, fargs)
            ok = not (isinstance(raw_res, dict) and raw_res.get("error"))
            summary = _summarize_tool_result(fname, raw_res)
            entry = {"name": fname, "label": label, "ok": ok, "summary": summary}
            tool_call_log.append(entry)
            yield {"type": "tool_end", **entry}

            if ok and fname in ("save_training_plan", "update_training_plan"):
                saved_artifacts.append(
                    {
                        "kind": "training_plan",
                        "title": fargs.get("title") or (raw_res.get("plan", {}) if isinstance(raw_res, dict) else {}).get("title"),
                        "plan_content": fargs.get("plan_content") or "",
                    }
                )
            elif ok and fname == "save_zwift_workout" and isinstance(raw_res, dict) and raw_res.get("saved"):
                saved_artifacts.append(
                    {
                        "kind": "zwift_workout",
                        "filename": raw_res.get("filename"),
                        "synced_to_zwift": raw_res.get("synced_to_zwift"),
                    }
                )
            elif ok and fname == "save_athlete_note":
                saved_artifacts.append({"kind": "athlete_note", "content": fargs.get("content", "")})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": fc["id"],
                    "name": fname,
                    "content": res_text,
                }
            )

    yield {
        "type": "_turn_complete",
        "text": "".join(all_text_parts).strip(),
        "tool_calls": tool_call_log,
        "last_interaction_id": None,
    }


# ---------------------------------------------------------------------------
# Public Chat Turn Orchestrator (with Provider/Model Automatic Failover)
# ---------------------------------------------------------------------------
def stream_coach_turn(session_id: str, user_message: str) -> Iterator[dict[str, Any]]:
    """
    Run a complete multi-step coaching chat turn with streaming SSE events,
    automatic retry on transient rate limits, and automatic model/provider fallback.
    """
    cfg = desktop_settings.apply_settings_to_runtime()
    try:
        primary = _resolve_provider_runtime(cfg)
    except ValueError as exc:
        yield {"type": "error", "error": str(exc)}
        return

    session = chat_db.get_session(session_id)
    if session is None:
        session = chat_db.create_session(title=user_message[:60] or "Coaching Chat")
        session_id = session["id"]

    prior_messages = chat_db.get_messages(session_id)

    new_title = session["title"]
    if len(prior_messages) == 0:
        clean_title = " ".join(user_message.strip().split())
        if len(clean_title) > 56:
            clean_title = clean_title[:53].rstrip() + "..."
        new_title = clean_title or "Coaching Chat"

    candidates = [primary, *_build_fallback_targets(primary, cfg)]
    last_error: str = ""

    for idx, target in enumerate(candidates):
        if idx > 0:
            prov_name = desktop_settings.PROVIDER_MAP.get(target["provider"], {}).get("short_name", target["provider"])
            yield {
                "type": "status",
                "message": f"Primary model busy — falling back to {prov_name} ({target['model']})...",
            }

        is_compact_target = target["provider"] == "groq"
        system_instruction = coach_tools.build_coach_system_instruction(cfg, compact=is_compact_target)

        streamed_any_text = False
        same_prov_remaining = [
            c for c in candidates[idx + 1 :] if c["provider"] == target["provider"]
        ]
        try:
            gen = (
                _stream_gemini_session(
                    target,
                    system_instruction=system_instruction,
                    prior_messages=prior_messages,
                    user_message=user_message,
                    previous_interaction_id=session.get("last_interaction_id") if idx == 0 else None,
                )
                if target["provider"] == "gemini"
                else _stream_openai_session(
                    target,
                    system_instruction=system_instruction,
                    prior_messages=prior_messages,
                    user_message=user_message,
                    same_provider_fallbacks=same_prov_remaining,
                )
            )

            turn_done: dict[str, Any] | None = None
            for ev in gen:
                if ev["type"] == "_turn_complete":
                    turn_done = ev
                else:
                    if ev["type"] == "text_delta":
                        streamed_any_text = True
                    yield ev

            if turn_done is not None:
                final_text = turn_done["text"] or (
                    "I checked your training data, but didn't produce a text reply. Please try asking again."
                )
                # Persist user + assistant messages only after a successful turn so failed
                # rate-limit attempts don't pollute conversation history with orphan 'retry' turns.
                chat_db.add_message(session_id, "user", user_message)
                saved_msg = chat_db.add_message(
                    session_id,
                    "assistant",
                    final_text,
                    tool_calls=turn_done["tool_calls"],
                )
                if len(prior_messages) == 0:
                    chat_db.update_session(
                        session_id,
                        title=new_title,
                        last_interaction_id=turn_done.get("last_interaction_id"),
                    )
                else:
                    chat_db.update_session(session_id, last_interaction_id=turn_done.get("last_interaction_id"))
                yield {
                    "type": "done",
                    "session_id": session_id,
                    "title": new_title,
                    "message": saved_msg,
                    "tool_calls": turn_done["tool_calls"],
                    "provider": target["provider"],
                    "model": target["model"],
                }
                return
        except Exception as exc:
            last_error = str(exc)
            logger.warning("Chat failed on %s (%s): %s", target["provider"], target["model"], exc)
            if not streamed_any_text and (
                _is_transient_rate_error(exc)
                or _is_payload_too_large(exc)
                or "empty response" in last_error.lower()
                or "404" in last_error
            ):
                continue
            yield {"type": "error", "error": last_error}
            return

    yield {
        "type": "error",
        "error": (
            f"The AI provider is currently rate-limited or busy ({last_error}). "
            "Wait a moment and retry, switch to a free Groq/OpenRouter key in Settings, "
            "or use the 'Copy Coaching Brief' button to paste into free web chat."
        ),
    }


def _summarize_tool_result(name: str, res: Any) -> str:
    """Create a short, human-readable pill summary for a completed tool call."""
    if isinstance(res, dict) and res.get("error"):
        return f"Error: {str(res['error'])[:80]}"
    if name == "get_coaching_brief" and isinstance(res, dict):
        r = res.get("readiness") or {}
        return (
            f"Loaded brief: eFTP {r.get('effective_ftp')} W ({r.get('effective_ftp_w_per_kg')} W/kg) · "
            f"TSB {r.get('tsb')} · {res.get('recent_activities_count', 0)} recent ride(s)"
        )
    if name == "get_current_readiness" and isinstance(res, dict):
        return f"eFTP {res.get('effective_ftp')} W ({res.get('effective_ftp_w_per_kg')} W/kg) · TSB {res.get('tsb')}"
    if name == "get_recent_activities" and isinstance(res, dict):
        return f"{res.get('count', 0)} ride(s) in last {res.get('days', 14)} days"
    if name == "get_training_playbook":
        return "Loaded personal responder playbook"
    if name == "get_training_plan" and isinstance(res, dict):
        plan = res.get("active_plan") or res.get("plan")
        return f"Plan: {plan['title']}" if isinstance(plan, dict) and plan.get("title") else "No active plan yet"
    if name == "save_training_plan" and isinstance(res, dict) and res.get("saved"):
        return f"Saved plan: {res.get('plan', {}).get('title', 'Training Plan')}"
    if name == "save_athlete_note" and isinstance(res, dict) and res.get("saved"):
        return "Saved athlete note"
    if name == "get_athlete_notes" and isinstance(res, dict):
        return f"{res.get('count', 0)} active note(s)"
    if name == "save_zwift_workout" and isinstance(res, dict):
        if res.get("saved"):
            extra = " (copied to Zwift!)" if res.get("synced_to_zwift") else ""
            return f"Saved {res.get('filename', '.zwo')}{extra}"
        return f"Validation needs fix ({len(res.get('errors') or [])} issue(s))"
    if name == "sync_intervals_now" and isinstance(res, dict):
        return f"{res.get('fetched', 0)} new ride(s) synced"
    return "Done"
