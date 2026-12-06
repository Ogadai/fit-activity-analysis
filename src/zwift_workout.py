"""Zwift Workout (.zwo) condensed reference, XML schema validator, and file storage."""

from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import config

# Condensed, LLM-friendly reference distilled from zwift_workout_file_tag_reference.md
ZWIFT_ZWO_GUIDE = """# Zwift Workout File (.zwo) Quick Reference

A Zwift workout file is UTF-8 XML with root `<workout_file>` and `.zwo` extension.
**All power values are decimal fractions of FTP** (e.g. `0.55` = 55% FTP, `0.90` = 90% FTP, `1.20` = 120% FTP) — NEVER raw watts!
**All durations and timeoffsets are in seconds** (integers).

## Minimal Structure
```xml
<?xml version="1.0" encoding="UTF-8"?>
<workout_file>
  <author>AI Cycling Coach</author>
  <name>Sweet Spot Ignition</name>
  <description>A fun 50-minute sweet spot progression with cadence drills to build aerobic threshold.</description>
  <sportType>bike</sportType>
  <tags>
    <tag name="SweetSpot"/>
    <tag name="AI Coach"/>
  </tags>
  <workout>
    <Warmup Duration="600" PowerLow="0.45" PowerHigh="0.75" Cadence="85">
      <textevent timeoffset="10" message="Welcome! Easy spin to wake up the legs and get blood flowing." duration="10"/>
      <textevent timeoffset="300" message="Halfway through warmup — let cadence settle around 85-90 rpm." duration="10"/>
    </Warmup>
    <IntervalsT Repeat="3" OnDuration="480" OffDuration="180" OnPower="0.88" OffPower="0.55" Cadence="90" CadenceResting="85">
      <textevent timeoffset="0" message="Block 1! Smooth 88% FTP sweet spot — builds mitochondrial density without blowing up fatigue." duration="12"/>
      <textevent timeoffset="480" message="Nice work! Easy spin recovery — grab a sip of water and shake out your shoulders." duration="10"/>
    </IntervalsT>
    <SteadyState Duration="300" Power="0.70" Cadence="90">
      <textevent timeoffset="15" message="Steady endurance flush to clear lactate before cooldown." duration="10"/>
    </SteadyState>
    <Cooldown Duration="300" PowerLow="0.65" PowerHigh="0.40">
      <textevent timeoffset="10" message="Awesome session! Let the heart rate drift down and spin it out." duration="10"/>
    </Cooldown>
  </workout>
</workout_file>
```

## Metadata Elements (direct children of `<workout_file>`)
- `<name>` *(required)*: Workout title shown in Zwift.
- `<description>` *(required)*: Summary shown in the Zwift workout picker (explain purpose, feel, and target zones).
- `<sportType>` *(required)*: Always `bike`.
- `<author>` *(recommended)*: e.g. `AI Cycling Coach`.
- `<category>` *(optional)*: Custom folder name inside Zwift's workout menu (e.g. `AI Coach`). Omit to appear in Custom Workouts.
- `<tags>` *(optional)*: Contains `<tag name="..."/>` elements.

## Workout Segment Elements (direct children of `<workout>`)
1. `<Warmup Duration="sec" PowerLow="0.45" PowerHigh="0.75" [Cadence="rpm"]>`
   - Linear ramp UP from `PowerLow` to `PowerHigh` (`PowerLow <= PowerHigh`).
2. `<Cooldown Duration="sec" PowerLow="0.65" PowerHigh="0.40" [Cadence="rpm"]>`
   - Linear ramp DOWN from `PowerLow` (start, higher) to `PowerHigh` (end, lower).
3. `<SteadyState Duration="sec" Power="0.85" [Cadence="rpm"] [CadenceLow="rpm"] [CadenceHigh="rpm"] [show_avg="1"]>`
   - Constant power block.
4. `<Ramp Duration="sec" PowerLow="0.75" PowerHigh="0.95" [Cadence="rpm"] [show_avg="1"]>`
   - Linear ramp from `PowerLow` (start) to `PowerHigh` (end) — can ramp up or down.
5. `<IntervalsT Repeat="N" OnDuration="sec" OffDuration="sec" OnPower="1.15" OffPower="0.55" [Cadence="rpm"] [CadenceResting="rpm"] [OverUnder="1"]>`
   - Repeats `N` cycles of (`OnDuration` at `OnPower`, then `OffDuration` at `OffPower`).
   - Total segment duration = `Repeat * (OnDuration + OffDuration)`.
   - Set `OverUnder="1"` for over-under threshold intervals.
6. `<FreeRide Duration="sec" [FlatRoad="1"] [Cadence="rpm"] [show_avg="1"]>`
   - ERG mode turns OFF so the rider self-selects power. `FlatRoad="1"` flattens terrain resistance; `FlatRoad="0"` follows Zwift road gradient.
7. `<MaxEffort Duration="sec"/>`
   - Short all-out sprint without ERG mode.

## In-Ride Coaching Messages (`<textevent>`)
- **Nest `<textevent>` inside the segment** it belongs to (NEVER directly under `<workout>`).
- Attributes (all lowercase):
  - `timeoffset` *(required)*: Seconds from the **start of that parent segment** (`0 <= timeoffset < segment_duration`).
    - For `<IntervalsT>`, `timeoffset` is relative to the start of the whole `IntervalsT` block (0 to `Repeat * (OnDuration + OffDuration) - 1`), so you can place cues on specific reps!
  - `message` *(required)*: Plain text shown on screen (keep under ~160 chars so it's easy to read while riding; escape XML special chars: `&amp;`, `&lt;`, `&gt;`, `&quot;`, or simply avoid `&` and `<`).
  - `duration` *(optional, default 10)*: Display time in seconds (`5`–`20`).

## Common Pitfalls to Avoid
- Do NOT put watts (e.g. `Power="220"`) — always use FTP fractions (`Power="0.88"`).
- Do NOT use unescaped `&` in text (write `and` or `&amp;`).
- Ensure every `<textevent timeoffset="...">` is strictly less than its parent segment's duration.
- Use exact tag casing: `Warmup`, `Cooldown`, `SteadyState`, `Ramp`, `IntervalsT`, `FreeRide`, `MaxEffort`, and lowercase `textevent`.
"""

_ALLOWED_ROOT_CHILDREN = frozenset(
    {
        "author",
        "name",
        "description",
        "sportType",
        "category",
        "subcategory",
        "activitySaveName",
        "tags",
        "workout",
        "visibleOutsidePlan",
        "Skippable",
    }
)

_SEGMENT_SPECS: dict[str, dict[str, Any]] = {
    "Warmup": {
        "required": {"Duration", "PowerLow", "PowerHigh"},
        "optional": {"Cadence", "CadenceLow", "CadenceHigh", "CadenceResting", "pace", "Zone"},
        "allows_textevent": True,
    },
    "Cooldown": {
        "required": {"Duration", "PowerLow", "PowerHigh"},
        "optional": {"Cadence", "CadenceLow", "CadenceHigh", "CadenceResting", "pace", "Zone"},
        "allows_textevent": True,
    },
    "SteadyState": {
        "required": {"Duration", "Power"},
        "optional": {
            "Cadence",
            "CadenceLow",
            "CadenceHigh",
            "CadenceResting",
            "show_avg",
            "pace",
            "Zone",
            "NeverFails",
        },
        "allows_textevent": True,
    },
    "Ramp": {
        "required": {"Duration", "PowerLow", "PowerHigh"},
        "optional": {"Cadence", "CadenceResting", "show_avg", "pace"},
        "allows_textevent": True,
    },
    "IntervalsT": {
        "required": {"Repeat", "OnDuration", "OffDuration", "OnPower", "OffPower"},
        "optional": {
            "Cadence",
            "CadenceLow",
            "CadenceHigh",
            "CadenceResting",
            "OverUnder",
            "FlatRoad",
            "pace",
        },
        "allows_textevent": True,
    },
    "FreeRide": {
        "required": {"Duration"},
        "optional": {"FlatRoad", "Cadence", "CadenceLow", "CadenceHigh", "show_avg", "ftptest"},
        "allows_textevent": True,
    },
    "MaxEffort": {
        "required": {"Duration"},
        "optional": set(),
        "allows_textevent": False,
    },
}

_TEXTEVENT_ATTRS = frozenset({"timeoffset", "message", "duration", "y", "textscale"})

_POWER_MIN = 0.20
_POWER_MAX = 3.00
_CADENCE_MIN = 30
_CADENCE_MAX = 160
_MAX_TEXTEVENT_LEN = 240

_SAFE_RIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._ -]+")


def _parse_float(value: str | None, attr: str, ctx: str, errors: list[str]) -> float | None:
    if value is None or not str(value).strip():
        errors.append(f"{ctx}: missing required attribute '{attr}'.")
        return None
    try:
        num = float(value)
    except ValueError:
        errors.append(f"{ctx}: attribute '{attr}' must be a number, got {value!r}.")
        return None
    if math.isnan(num) or math.isinf(num):
        errors.append(f"{ctx}: attribute '{attr}' must be a finite number.")
        return None
    return num


def _parse_int(value: str | None, attr: str, ctx: str, errors: list[str]) -> int | None:
    num = _parse_float(value, attr, ctx, errors)
    if num is None:
        return None
    if not num.is_integer():
        errors.append(f"{ctx}: attribute '{attr}' must be an integer, got {value!r}.")
        return None
    return int(num)


def _validate_power(value: str | None, attr: str, ctx: str, errors: list[str]) -> float | None:
    p = _parse_float(value, attr, ctx, errors)
    if p is None:
        return None
    if p > _POWER_MAX:
        errors.append(
            f"{ctx}: '{attr}={p}' looks like watts or is too high; Zwift requires a decimal "
            f"fraction of FTP between {_POWER_MIN} and {_POWER_MAX} (e.g. 0.85 for 85% FTP)."
        )
        return None
    if p < _POWER_MIN:
        errors.append(
            f"{ctx}: '{attr}={p}' is below minimum {_POWER_MIN} (20% FTP)."
        )
        return None
    return p


def _validate_duration(value: str | None, attr: str, ctx: str, errors: list[str]) -> float | None:
    d = _parse_float(value, attr, ctx, errors)
    if d is None:
        return None
    if d <= 0:
        errors.append(f"{ctx}: '{attr}' must be > 0 seconds, got {d}.")
        return None
    if d > 21600:
        errors.append(f"{ctx}: '{attr}={d}' exceeds 6 hours for a single segment.")
        return None
    return d


def _validate_optional_cadence(elem: ET.Element, ctx: str, errors: list[str]) -> None:
    for attr in ("Cadence", "CadenceLow", "CadenceHigh", "CadenceResting"):
        if attr in elem.attrib:
            val = _parse_float(elem.attrib[attr], attr, ctx, errors)
            if val is not None and not (_CADENCE_MIN <= val <= _CADENCE_MAX):
                errors.append(
                    f"{ctx}: '{attr}={val}' should be between {_CADENCE_MIN} and {_CADENCE_MAX} rpm."
                )


def _validate_optional_flags(elem: ET.Element, ctx: str, errors: list[str]) -> None:
    for attr in ("FlatRoad", "OverUnder", "show_avg", "ftptest", "NeverFails"):
        if attr in elem.attrib and elem.attrib[attr].strip() not in {"0", "1"}:
            errors.append(f"{ctx}: '{attr}' must be '0' or '1', got {elem.attrib[attr]!r}.")


def _strip_code_fences(xml_text: str) -> str:
    """Remove accidental markdown ```xml ... ``` fences if an LLM wraps the XML."""
    stripped = xml_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def validate_zwo_xml(zwo_xml: str, effective_ftp: float | None = None) -> dict[str, Any]:
    """
    Validate a Zwift .zwo XML string against the Zwift workout schema.

    Returns a dict with:
      - valid (bool)
      - errors (list[str])
      - warnings (list[str])
      - summary (dict | None): name, description, duration_sec, duration_min,
        estimated_tss, estimated_if, segment_count, textevent_count
      - normalized_xml (str | None): clean XML string ready to write
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not zwo_xml or not zwo_xml.strip():
        return {
            "valid": False,
            "errors": ["zwo_xml is empty. Provide a complete <workout_file> XML document."],
            "warnings": [],
            "summary": None,
            "normalized_xml": None,
        }

    cleaned_xml = _strip_code_fences(zwo_xml)

    try:
        root = ET.fromstring(cleaned_xml)
    except ET.ParseError as exc:
        return {
            "valid": False,
            "errors": [
                f"XML syntax error: {exc}. "
                "Ensure all tags are properly closed and special characters like '&' are escaped as '&amp;'."
            ],
            "warnings": [],
            "summary": None,
            "normalized_xml": None,
        }

    if root.tag != "workout_file":
        errors.append(f"Root element must be <workout_file>, got <{root.tag}>.")
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "summary": None,
            "normalized_xml": None,
        }

    # Check top-level elements
    for child in root:
        if child.tag not in _ALLOWED_ROOT_CHILDREN:
            warnings.append(f"Uncommon top-level element <{child.tag}> under <workout_file>.")

    name_el = root.find("name")
    name = (name_el.text or "").strip() if name_el is not None else ""
    if not name:
        errors.append("Missing or empty <name> element under <workout_file>.")

    desc_el = root.find("description")
    description = (desc_el.text or "").strip() if desc_el is not None else ""
    if not description:
        errors.append("Missing or empty <description> element under <workout_file>.")

    sport_el = root.find("sportType")
    sport_type = (sport_el.text or "").strip() if sport_el is not None else ""
    if sport_type != "bike":
        errors.append(
            f"<sportType> must be 'bike' for cycling workouts, got {sport_type!r}."
        )

    tags_el = root.find("tags")
    if tags_el is not None:
        for tag_child in tags_el:
            if tag_child.tag != "tag" or not (tag_child.attrib.get("name") or "").strip():
                errors.append("Children of <tags> must be <tag name=\"...\"/> with a non-empty name.")

    workout_el = root.find("workout")
    if workout_el is None:
        errors.append("Missing <workout> element under <workout_file>.")
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "summary": None,
            "normalized_xml": None,
        }

    segments = list(workout_el)
    if not segments:
        errors.append("<workout> must contain at least one workout segment.")

    total_duration_sec = 0.0
    total_textevents = 0
    # Approximate weighted 4th-power sum of (power / FTP) for estimated IF & TSS
    weighted_if4_sec = 0.0

    for idx, seg in enumerate(segments, start=1):
        tag = seg.tag
        ctx = f"Segment #{idx} <{tag}>"

        if tag in ("textevent", "TextEvent"):
            errors.append(
                f"{ctx}: Do not place <{tag}> directly under <workout>. "
                "Nest lowercase <textevent timeoffset=\"...\" message=\"...\"/> inside the parent segment."
            )
            continue

        if tag not in _SEGMENT_SPECS:
            errors.append(
                f"{ctx}: Unknown or unsupported segment tag <{tag}>. "
                f"Allowed tags: {', '.join(sorted(_SEGMENT_SPECS))}."
            )
            continue

        spec = _SEGMENT_SPECS[tag]
        allowed_attrs = spec["required"] | spec["optional"]

        for attr_name in seg.attrib:
            if attr_name not in allowed_attrs:
                errors.append(
                    f"{ctx}: Unsupported attribute '{attr_name}'. "
                    f"Allowed attributes: {', '.join(sorted(allowed_attrs))}."
                )

        seg_duration = 0.0
        _validate_optional_cadence(seg, ctx, errors)
        _validate_optional_flags(seg, ctx, errors)

        if tag in ("Warmup", "Cooldown", "Ramp"):
            dur = _validate_duration(seg.attrib.get("Duration"), "Duration", ctx, errors)
            p_low = _validate_power(seg.attrib.get("PowerLow"), "PowerLow", ctx, errors)
            p_high = _validate_power(seg.attrib.get("PowerHigh"), "PowerHigh", ctx, errors)
            if dur is not None:
                seg_duration = dur
            if p_low is not None and p_high is not None:
                if tag == "Warmup" and p_low > p_high:
                    errors.append(
                        f"{ctx}: Warmup should ramp UP (PowerLow <= PowerHigh), "
                        f"got PowerLow={p_low}, PowerHigh={p_high}."
                    )
                if tag == "Cooldown" and p_low < p_high:
                    warnings.append(
                        f"{ctx}: Zwift Cooldown convention puts starting (higher) power in PowerLow "
                        f"and ending (lower) power in PowerHigh (got PowerLow={p_low}, PowerHigh={p_high})."
                    )
                if dur is not None:
                    # Integral of linear ramp p(t)^4 over [0, dur]
                    if abs(p_high - p_low) < 1e-6:
                        weighted_if4_sec += dur * (p_low ** 4)
                    else:
                        weighted_if4_sec += dur * (p_high ** 5 - p_low ** 5) / (5.0 * (p_high - p_low))

        elif tag == "SteadyState":
            dur = _validate_duration(seg.attrib.get("Duration"), "Duration", ctx, errors)
            pwr = _validate_power(seg.attrib.get("Power"), "Power", ctx, errors)
            if dur is not None:
                seg_duration = dur
                if pwr is not None:
                    weighted_if4_sec += dur * (pwr ** 4)

        elif tag == "IntervalsT":
            repeat = _parse_int(seg.attrib.get("Repeat"), "Repeat", ctx, errors)
            on_dur = _validate_duration(seg.attrib.get("OnDuration"), "OnDuration", ctx, errors)
            off_dur = _validate_duration(seg.attrib.get("OffDuration"), "OffDuration", ctx, errors)
            on_pwr = _validate_power(seg.attrib.get("OnPower"), "OnPower", ctx, errors)
            off_pwr = _validate_power(seg.attrib.get("OffPower"), "OffPower", ctx, errors)
            if repeat is not None and repeat < 1:
                errors.append(f"{ctx}: 'Repeat' must be >= 1, got {repeat}.")
            if repeat is not None and repeat > 100:
                errors.append(f"{ctx}: 'Repeat={repeat}' is unreasonably large (max 100).")
            if repeat is not None and repeat >= 1 and on_dur is not None and off_dur is not None:
                seg_duration = repeat * (on_dur + off_dur)
                if on_pwr is not None and off_pwr is not None:
                    weighted_if4_sec += repeat * (on_dur * (on_pwr ** 4) + off_dur * (off_pwr ** 4))

        elif tag in ("FreeRide", "MaxEffort"):
            dur = _validate_duration(seg.attrib.get("Duration"), "Duration", ctx, errors)
            if dur is not None:
                seg_duration = dur
                est_p = 0.65 if tag == "FreeRide" else 1.50
                weighted_if4_sec += dur * (est_p ** 4)

        total_duration_sec += seg_duration

        # Validate nested <textevent> elements
        for t_idx, child in enumerate(seg, start=1):
            t_ctx = f"{ctx} child #{t_idx} <{child.tag}>"
            if not spec["allows_textevent"]:
                errors.append(f"{t_ctx}: <{tag}> does not support nested <textevent> elements.")
                continue
            if child.tag == "TextEvent":
                errors.append(
                    f"{t_ctx}: Use lowercase <textevent timeoffset=\"...\" message=\"...\"/> "
                    "instead of <TextEvent>."
                )
                continue
            if child.tag != "textevent":
                errors.append(f"{t_ctx}: Only <textevent> is allowed inside <{tag}>.")
                continue

            for attr_name in child.attrib:
                if attr_name not in _TEXTEVENT_ATTRS:
                    errors.append(
                        f"{t_ctx}: Unsupported attribute '{attr_name}' on <textevent>. "
                        "Use lowercase: timeoffset, message, duration."
                    )

            offset = _parse_float(child.attrib.get("timeoffset"), "timeoffset", t_ctx, errors)
            if offset is not None:
                if offset < 0:
                    errors.append(f"{t_ctx}: 'timeoffset' must be >= 0, got {offset}.")
                elif seg_duration > 0 and offset >= seg_duration:
                    errors.append(
                        f"{t_ctx}: 'timeoffset={offset}' must be strictly less than parent "
                        f"segment duration ({int(seg_duration)}s)."
                    )

            msg = (child.attrib.get("message") or "").strip()
            if not msg:
                errors.append(f"{t_ctx}: 'message' attribute is required and cannot be empty.")
            elif len(msg) > _MAX_TEXTEVENT_LEN:
                errors.append(
                    f"{t_ctx}: 'message' is {len(msg)} chars (max {_MAX_TEXTEVENT_LEN}). "
                    "Keep in-ride messages concise and easy to read on screen."
                )

            if "duration" in child.attrib:
                t_dur = _parse_int(child.attrib.get("duration"), "duration", t_ctx, errors)
                if t_dur is not None and not (3 <= t_dur <= 30):
                    warnings.append(
                        f"{t_ctx}: 'duration={t_dur}' is outside the recommended 5-20s display window."
                    )

            total_textevents += 1

    if total_textevents == 0 and not errors:
        warnings.append(
            "Workout has no <textevent> coaching messages. Consider adding engaging in-ride cues "
            "explaining the purpose of each block and motivating the rider."
        )

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "summary": None,
            "normalized_xml": None,
        }

    est_if = (weighted_if4_sec / total_duration_sec) ** 0.25 if total_duration_sec > 0 else 0.0
    est_tss = (total_duration_sec / 3600.0) * (est_if ** 2) * 100.0
    est_np_w = round(est_if * effective_ftp, 1) if effective_ftp else None

    # Pretty-print / normalize XML with declaration
    ET.indent(root, space="  ")
    normalized_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
        root, encoding="unicode"
    ) + "\n"

    return {
        "valid": True,
        "errors": [],
        "warnings": warnings,
        "summary": {
            "name": name,
            "description": description,
            "duration_sec": int(round(total_duration_sec)),
            "duration_min": round(total_duration_sec / 60.0, 1),
            "estimated_if": round(est_if, 2),
            "estimated_tss": round(est_tss, 1),
            "estimated_np_watts": est_np_w,
            "segment_count": len(segments),
            "textevent_count": total_textevents,
        },
        "normalized_xml": normalized_xml,
    }


def sanitize_rider_name(rider: str | None) -> str:
    """Resolve and validate the rider folder name (e.g. 'andy' or 'chris')."""
    raw = (rider if rider is not None and rider.strip() else config.RIDER_NAME).strip().lower()
    if not raw or not _SAFE_RIDER_RE.match(raw):
        raise ValueError(
            f"Invalid rider name {raw!r}. Must be lowercase alphanumeric (e.g. 'andy', 'chris')."
        )
    return raw


def sanitize_workout_filename(filename: str) -> str:
    """Sanitize a workout filename and ensure it ends with '.zwo'."""
    cleaned = filename.strip()
    if not cleaned:
        raise ValueError("Filename cannot be empty.")
    # Prevent path traversal by taking only the basename
    cleaned = Path(cleaned).name
    if cleaned.lower().endswith(".zwo"):
        stem = cleaned[:-4]
    else:
        stem = cleaned
    stem = _SAFE_FILENAME_RE.sub("_", stem).strip(" ._")
    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"_+", "_", stem)
    if not stem:
        raise ValueError(f"Filename {filename!r} contains no valid characters.")
    if len(stem) > 80:
        stem = stem[:80].rstrip("_")
    return f"{stem}.zwo"


def get_rider_workouts_dir(rider: str | None = None) -> Path:
    """Return the staging directory for a rider's .zwo files (creating it if needed)."""
    rider_slug = sanitize_rider_name(rider)
    base_dir = config.ZWIFT_WORKOUTS_DIR.resolve()
    rider_dir = (base_dir / rider_slug).resolve()
    if base_dir not in rider_dir.parents:
        raise ValueError("Invalid rider directory path.")
    rider_dir.mkdir(parents=True, exist_ok=True)
    return rider_dir


def save_workout_file(
    filename: str,
    zwo_xml: str,
    rider: str | None = None,
    effective_ftp: float | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Validate and save a Zwift .zwo workout file to the rider's staging directory."""
    validation = validate_zwo_xml(zwo_xml, effective_ftp=effective_ftp)
    if not validation["valid"]:
        return {
            "saved": False,
            "valid": False,
            "errors": validation["errors"],
            "warnings": validation["warnings"],
            "hint": (
                "Fix all validation errors above and call save_zwift_workout() again. "
                "Call get_zwift_workout_guide() if you need the .zwo tag/attribute reference."
            ),
        }

    try:
        rider_slug = sanitize_rider_name(rider)
        safe_name = sanitize_workout_filename(filename)
        rider_dir = get_rider_workouts_dir(rider_slug)
    except ValueError as exc:
        return {
            "saved": False,
            "valid": False,
            "errors": [str(exc)],
            "warnings": validation["warnings"],
        }

    target_path = rider_dir / safe_name
    if target_path.exists() and not overwrite:
        return {
            "saved": False,
            "valid": True,
            "errors": [
                f"Workout file '{safe_name}' already exists for rider '{rider_slug}'. "
                "Choose a different filename or set overwrite=True."
            ],
            "warnings": validation["warnings"],
        }

    normalized_xml = validation["normalized_xml"]
    target_path.write_text(normalized_xml, encoding="utf-8")

    return {
        "saved": True,
        "valid": True,
        "rider": rider_slug,
        "filename": safe_name,
        "path": str(target_path),
        "warnings": validation["warnings"],
        "summary": validation["summary"],
    }


def list_workout_files(rider: str | None = None) -> dict[str, Any]:
    """List staged .zwo workout files for a rider with metadata for sync/inspection."""
    rider_slug = sanitize_rider_name(rider)
    rider_dir = get_rider_workouts_dir(rider_slug)

    workouts: list[dict[str, Any]] = []
    for path in sorted(rider_dir.glob("*.zwo"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file():
            continue
        raw_bytes = path.read_bytes()
        stat = path.stat()
        title = path.stem
        try:
            root = ET.fromstring(raw_bytes.decode("utf-8", errors="replace"))
            name_el = root.find("name")
            if name_el is not None and (name_el.text or "").strip():
                title = name_el.text.strip()
        except ET.ParseError:
            pass

        workouts.append(
            {
                "filename": path.name,
                "name": title,
                "size_bytes": stat.st_size,
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )

    return {
        "rider": rider_slug,
        "directory": str(rider_dir),
        "count": len(workouts),
        "workouts": workouts,
    }
