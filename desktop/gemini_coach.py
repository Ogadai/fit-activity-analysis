"""Gemini Interactions API coaching client with streaming & multi-step tool calling.

Uses the current ``google-genai`` SDK (Interactions API, ``client.interactions.create``)
with current Gemini 4 models (``gemini-4-neon``, ``gemini-4-hydrogen``, ``gemini-4-carbon``,
``gemini-3.5-flash-lite``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import requests

from desktop import chat_db, coach_tools
from desktop import settings as desktop_settings

logger = logging.getLogger(__name__)

_MAX_TOOL_ROUNDS = 10


def test_gemini_api_key(api_key: str, model: str | None = None) -> dict[str, Any]:
    """Verify a Gemini API key by running a tiny Interactions API call."""
    key = (api_key or "").strip()
    if not key:
        return {"ok": False, "error": "Please paste your Gemini API key first."}
    chosen_model = (model or desktop_settings.DEFAULT_MODEL_ID).strip()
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
        # Extract cycling sport settings if present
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


def _build_replay_history_steps(messages: list[dict[str, Any]], new_user_text: str) -> list[dict[str, Any]]:
    """Convert stored SQLite chat messages into Interactions API step history for stateless fallback."""
    steps: list[dict[str, Any]] = []
    # Keep the most recent 24 messages to avoid unnecessary token bloat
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


def _run_one_streaming_round(
    client: Any,
    *,
    model: str,
    system_instruction: str,
    payload_input: Any,
    previous_interaction_id: str | None,
) -> Iterator[tuple[str, Any]]:
    """
    Execute one streaming ``client.interactions.create`` turn.

    Yields:
      - ``("text", str)`` for incremental text deltas
      - ``("thought", str)`` for incremental thought summaries (if any)
      - ``("round_done", {"interaction_id": ..., "function_calls": [...], "text": ...})``
    """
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
            elif d_type == "thought_summary":
                content = getattr(delta, "content", None)
                t_chunk = getattr(content, "text", None) if content is not None else getattr(delta, "text", None)
                if t_chunk:
                    yield ("thought", str(t_chunk))
            elif d_type == "arguments_delta":
                idx = getattr(event, "index", ordered_indices[-1] if ordered_indices else 0)
                if idx in calls_by_index:
                    calls_by_index[idx]["args_str"] += getattr(delta, "arguments", None) or ""
        elif ev_type == "interaction.completed":
            inter = getattr(event, "interaction", None)
            if inter is not None:
                interaction_id = getattr(inter, "id", None) or interaction_id
                completed_steps = list(getattr(inter, "steps", None) or [])

    # Assemble parsed function calls cleanly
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
                    {
                        "id": raw["id"],
                        "name": raw["name"],
                        "arguments": parsed_args,
                    }
                )

    yield (
        "round_done",
        {
            "interaction_id": interaction_id,
            "function_calls": function_calls,
            "text": "".join(text_parts),
        },
    )


def stream_coach_turn(session_id: str, user_message: str) -> Iterator[dict[str, Any]]:
    """
    Run a complete multi-step coaching chat turn with streaming SSE events.

    Yields dictionaries suitable for JSON SSE serialization:
      - ``{"type": "tool_start", "name": ..., "label": ...}``
      - ``{"type": "tool_end", "name": ..., "label": ..., "ok": bool, "summary": ...}``
      - ``{"type": "text_delta", "text": ...}``
      - ``{"type": "done", "session_id": ..., "title": ..., "message": ..., "tool_calls": [...]}``
      - ``{"type": "error", "error": ...}``
    """
    cfg = desktop_settings.apply_settings_to_runtime()
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        yield {"type": "error", "error": "Gemini API key is missing. Add your key in Settings first."}
        return

    model = str(cfg.get("gemini_model") or desktop_settings.DEFAULT_MODEL_ID).strip()
    session = chat_db.get_session(session_id)
    if session is None:
        session = chat_db.create_session(title=user_message[:60] or "Coaching Chat")
        session_id = session["id"]

    prior_messages = chat_db.get_messages(session_id)
    chat_db.add_message(session_id, "user", user_message)

    # Auto-title new conversations from the first user prompt
    new_title = session["title"]
    if len(prior_messages) == 0:
        clean_title = " ".join(user_message.strip().split())
        if len(clean_title) > 56:
            clean_title = clean_title[:53].rstrip() + "..."
        new_title = clean_title or "Coaching Chat"
        chat_db.update_session(session_id, title=new_title)

    from google import genai

    client = genai.Client(api_key=api_key)
    system_instruction = coach_tools.build_coach_system_instruction(cfg)

    prev_id: str | None = session.get("last_interaction_id")
    next_input: Any = user_message
    all_text_parts: list[str] = []
    tool_call_log: list[dict[str, Any]] = []
    did_fallback_replay = False

    try:
        for _round in range(_MAX_TOOL_ROUNDS):
            round_result: dict[str, Any] | None = None
            try:
                for ev_kind, payload in _run_one_streaming_round(
                    client,
                    model=model,
                    system_instruction=system_instruction,
                    payload_input=next_input,
                    previous_interaction_id=prev_id,
                ):
                    if ev_kind == "text":
                        all_text_parts.append(payload)
                        yield {"type": "text_delta", "text": payload}
                    elif ev_kind == "round_done":
                        round_result = payload
            except Exception as exc:
                # If a stored previous_interaction_id expired (>1 day on free tier),
                # transparently replay local SQLite chat history in a fresh chain!
                if prev_id and not did_fallback_replay and _round == 0:
                    logger.info("Previous interaction ID expired (%s); replaying local history.", exc)
                    did_fallback_replay = True
                    prev_id = None
                    next_input = _build_replay_history_steps(prior_messages, user_message)
                    for ev_kind, payload in _run_one_streaming_round(
                        client,
                        model=model,
                        system_instruction=system_instruction,
                        payload_input=next_input,
                        previous_interaction_id=None,
                    ):
                        if ev_kind == "text":
                            all_text_parts.append(payload)
                            yield {"type": "text_delta", "text": payload}
                        elif ev_kind == "round_done":
                            round_result = payload
                else:
                    raise

            if round_result is None:
                break

            if round_result.get("interaction_id"):
                prev_id = round_result["interaction_id"]

            fcalls = round_result.get("function_calls") or []
            if not fcalls:
                break

            # Execute every requested tool and build function_result blocks for the next turn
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
                tool_entry = {"name": fname, "label": label, "ok": ok, "summary": summary}
                tool_call_log.append(tool_entry)
                yield {"type": "tool_end", **tool_entry}

                result_blocks.append(
                    {
                        "type": "function_result",
                        "name": fname,
                        "call_id": fcall_id,
                        "result": [{"type": "text", "text": res_text}],
                    }
                )

            next_input = result_blocks

        final_text = "".join(all_text_parts).strip()
        if not final_text:
            final_text = "I checked your data, but didn't produce a text reply. Please try asking again."

        saved_msg = chat_db.add_message(
            session_id,
            "assistant",
            final_text,
            tool_calls=tool_call_log,
        )
        chat_db.update_session(session_id, last_interaction_id=prev_id)

        yield {
            "type": "done",
            "session_id": session_id,
            "title": new_title,
            "message": saved_msg,
            "tool_calls": tool_call_log,
        }
    except Exception as exc:
        logger.exception("Coach chat turn failed")
        yield {"type": "error", "error": str(exc)}


def _summarize_tool_result(name: str, res: Any) -> str:
    """Create a short, human-readable pill summary for a completed tool call."""
    if isinstance(res, dict) and res.get("error"):
        return f"Error: {str(res['error'])[:80]}"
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
