#!/usr/bin/env python3
"""
scene_mix.py — Conservative scene-level role rules, optional adaptive per-line
gain helper for `stage_mix`, evidence-gated original wordless reaction checks
with lexical bleed review, explicit whisper-vs-quiet classification, and smooth
voiced-protected whisper DSP.

Design guarantees:
  - Pure functions ready for drop-in integration into `dub.py` `stage_mix`
    (never mutates input lines, historical jobs, or audio buffers).
  - NEVER auto-mutes from `cinema_far`, `offscreen`, or role rules.
  - Only lowers confidently labeled `incidental_crowd` / background chatter
    (especially underneath active lead lines), never lowering twice when
    the source is already quiet.
  - Original wordless reactions require explicit nonverbal evidence and clean
    ASR word verification; suspected lexical bleed is flagged for review.
  - Whisper vs quiet spoken relies on explicit audio evidence/flags, NEVER
    low volume alone.
  - Smooth whisper DSP preserves exact sample length, active RMS level, and
    voiced speech intelligibility, and NEVER touches music/background beds.
  - Explicit `mix_override` (and legacy manual fields) always take precedence.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

try:
    from asr_dialogue import NONLEXICAL_WORDS
    from reaction_layers import NON_REACTION_EVENT_RE, NONVERBAL_EVENT_RE
except ImportError:  # pragma: no cover - package-style import fallback
    from tools.asr_dialogue import NONLEXICAL_WORDS
    from tools.reaction_layers import NON_REACTION_EVENT_RE, NONVERBAL_EVENT_RE


# Canonical scene mix roles
CANONICAL_ROLES = ("lead", "supporting", "offscreen", "incidental_crowd", "unknown")

_ROLE_ALIASES: dict[str, str] = {
    "lead": "lead",
    "principal": "lead",
    "main": "lead",
    "foreground": "lead",
    "plot": "lead",
    "protagonist": "lead",
    "supporting": "supporting",
    "secondary": "supporting",
    "plot_secondary": "supporting",
    "minor_plot": "supporting",
    "offscreen": "offscreen",
    "off_screen": "offscreen",
    "off-screen": "offscreen",
    "plot_offscreen": "offscreen",
    "distant_plot": "offscreen",
    "pa": "offscreen",
    "radio": "offscreen",
    "incidental_crowd": "incidental_crowd",
    "background_chatter": "incidental_crowd",
    "crowd_chatter": "incidental_crowd",
    "ambient_crowd": "incidental_crowd",
    "crowd_bg": "incidental_crowd",
    "walla": "incidental_crowd",
    "unknown": "unknown",
    "unlabeled": "unknown",
}

_WHISPER_TAG_RE = re.compile(r"\[\s*(?:whispers?|whispering)\s*\]", flags=re.I)
_SHOUT_TAG_RE = re.compile(r"\[\s*(?:shouting|screaming|yelling|roaring)\s*\]", flags=re.I)


def active_rms_db(y: np.ndarray, sr: int, rel_db: float = 35.0) -> float:
    """Computes active-frame RMS in dBFS (matches `dub.py` active_rms_db)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.size == 0:
        return -90.0
    hop = max(1, int(round(sr * 0.02)))
    n_frames = len(arr) // hop
    if n_frames == 0:
        rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
        return float(20.0 * math.log10(max(rms, 1e-6)))
    r = np.sqrt((arr[: n_frames * hop].reshape(n_frames, hop) ** 2).mean(axis=1) + 1e-12)
    d = 20.0 * np.log10(np.maximum(r, 1e-6))
    peak_d = float(d.max())
    if peak_d <= -85.0:
        return -90.0
    act = d > (peak_d - float(rel_db))
    if not np.any(act):
        return -90.0
    return float(20.0 * math.log10(max(float(np.sqrt(np.mean(r[act] ** 2))), 1e-6)))


def extract_manual_mix_override(
    line: dict[str, Any],
    *,
    has_override_wav: bool = False,
    engine: str = "elevenlabs",
) -> dict[str, Any]:
    """Reads explicit `mix_override` and legacy manual fields from `line`.

    Explicit supported schema on `line["mix_override"]`:
      - `role`: str ("lead" | "supporting" | "offscreen" | "incidental_crowd" | "unknown")
      - `gain_db`: float (explicit target absolute dB)
      - `gain_rel_db`: float (explicit relative gain dB)
      - `extra_gain_db`: float (explicit delta dB)
      - `mute`: bool (the ONLY supported path to mute a line)
      - `whisper_dsp`: bool (explicitly force whisper DSP on/off)
      - `keep_original_reaction`: bool (explicitly force/block original reaction)
    """
    mo = line.get("mix_override") if isinstance(line.get("mix_override"), dict) else {}
    fields: list[str] = []

    raw_role = mo.get("role")
    role_override: str | None = None
    if isinstance(raw_role, str) and raw_role.strip():
        role_override = _ROLE_ALIASES.get(raw_role.strip().lower(), "unknown")
        fields.append("mix_override.role")

    mute_override: bool | None = None
    if isinstance(mo.get("mute"), bool):
        mute_override = mo["mute"]
        fields.append("mix_override.mute")
    elif isinstance(line.get("manual_mute"), bool):
        mute_override = line["manual_mute"]
        fields.append("manual_mute")

    gain_db_override: float | None = None
    if mo.get("gain_db") is not None and not isinstance(mo.get("gain_db"), bool):
        gain_db_override = float(mo["gain_db"])
        fields.append("mix_override.gain_db")
    elif line.get("manual_gain_db") is not None and not isinstance(line.get("manual_gain_db"), bool):
        gain_db_override = float(line["manual_gain_db"])
        fields.append("manual_gain_db")
    elif line.get("gain_db") is not None and not isinstance(line.get("gain_db"), bool):
        gain_db_override = float(line["gain_db"])
        fields.append("gain_db")

    gain_rel_override: float | None = None
    if mo.get("gain_rel_db") is not None and not isinstance(mo.get("gain_rel_db"), bool):
        gain_rel_override = float(mo["gain_rel_db"])
        fields.append("mix_override.gain_rel_db")
    elif line.get("gain_rel_db") is not None and not isinstance(line.get("gain_rel_db"), bool):
        gain_rel_override = float(line["gain_rel_db"])
        fields.append("gain_rel_db")

    extra_gain_override: float | None = None
    if mo.get("extra_gain_db") is not None and not isinstance(mo.get("extra_gain_db"), bool):
        extra_gain_override = float(mo["extra_gain_db"])
        fields.append("mix_override.extra_gain_db")

    whisper_dsp_override: bool | None = None
    if isinstance(mo.get("whisper_dsp"), bool):
        whisper_dsp_override = mo["whisper_dsp"]
        fields.append("mix_override.whisper_dsp")

    keep_reaction_override: bool | None = None
    if isinstance(mo.get("keep_original_reaction"), bool):
        keep_reaction_override = mo["keep_original_reaction"]
        fields.append("mix_override.keep_original_reaction")

    locked_or_manual_line = bool(
        has_override_wav
        or line.get("has_override_wav")
        or line.get("locked")
        or line.get("manual_fx")
        or line.get("manual_delivery_override")
        or bool((line.get("delivery_plan") or {}).get("manual_override"))
        or bool(((line.get("overrides") or {}).get(engine)))
    )
    if line.get("locked"):
        fields.append("locked")
    if has_override_wav or line.get("has_override_wav"):
        fields.append("override_wav")
    if line.get("manual_fx"):
        fields.append("manual_fx")
    if line.get("manual_delivery_override") or bool((line.get("delivery_plan") or {}).get("manual_override")):
        fields.append("manual_delivery_override")

    return {
        "role": role_override,
        "mute": mute_override,
        "gain_db": gain_db_override,
        "gain_rel_db": gain_rel_override,
        "extra_gain_db": extra_gain_override,
        "whisper_dsp": whisper_dsp_override,
        "keep_original_reaction": keep_reaction_override,
        "locked_or_manual": locked_or_manual_line,
        "has_any_gain_lock": bool(
            locked_or_manual_line
            or gain_db_override is not None
            or gain_rel_override is not None
            or extra_gain_override is not None
        ),
        "fields": fields,
    }


def resolve_line_scene_role(
    line: dict[str, Any],
    *,
    crowd_confidence_threshold: float = 0.75,
    manual_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Conservatively resolves a line's scene role.

    Rules:
      - Manual role override (`mix_override.role`) takes highest precedence.
      - `plot_relevant=True` or `is_plot=True` ALWAYS prevents `incidental_crowd`.
      - `incidental_crowd` requires an explicit crowd/chatter label AND confidence
        >= `crowd_confidence_threshold` (never inferred from `cinema_far`, `offscreen`,
        or low volume alone!).
      - Low-confidence or unlabeled lines resolve conservatively to `unknown`
        (or `offscreen` if explicitly marked offscreen/cinema_far), which receive
        0.0 dB extra role attenuation and NEVER auto-mute.
    """
    ov = manual_override if manual_override is not None else extract_manual_mix_override(line)
    if ov.get("role") is not None:
        role = ov["role"]
        return {
            "role": role,
            "confidence": 1.0,
            "is_plot_line": role in ("lead", "supporting", "offscreen"),
            "is_confident_incidental_crowd": role == "incidental_crowd",
            "source": "manual_override",
        }

    is_plot_flag = bool(line.get("plot_relevant") or line.get("is_plot"))
    raw_role = (
        line.get("scene_role")
        or line.get("mix_role")
        or line.get("role")
        or line.get("speaker_role")
        or ""
    )
    raw_role_s = str(raw_role).strip().lower()
    mapped = _ROLE_ALIASES.get(raw_role_s) if raw_role_s else None

    # Explicit role confidence (defaults to 1.0 when explicitly set as non-crowd, or checked for crowd)
    raw_conf = line.get("role_confidence")
    if raw_conf is None:
        raw_conf = line.get("crowd_confidence")
    has_explicit_conf = raw_conf is not None and not isinstance(raw_conf, bool)
    conf = float(np.clip(float(raw_conf), 0.0, 1.0)) if has_explicit_conf else None

    is_incidental_flag = bool(line.get("is_incidental_crowd") or line.get("is_background_chatter"))
    if is_incidental_flag and not mapped:
        mapped = "incidental_crowd"

    fx_mode = str(line.get("fx") or "").strip().lower()
    is_offscreen_flag = bool(line.get("offscreen") or line.get("is_offscreen") or fx_mode in ("cinema_far", "open_air"))

    # Plot relevance always protects a line from being treated as incidental background chatter
    if is_plot_flag and mapped == "incidental_crowd":
        mapped = "offscreen" if is_offscreen_flag else "supporting"

    if mapped == "incidental_crowd":
        # Confident crowd requires confidence >= threshold (if confidence is omitted on an explicit
        # `is_incidental_crowd=True` / `scene_role="incidental_crowd"`, require explicit label -> 0.85;
        # if explicit confidence < threshold, downgrade conservatively to "unknown").
        eff_conf = conf if conf is not None else 0.85
        if eff_conf >= float(crowd_confidence_threshold):
            return {
                "role": "incidental_crowd",
                "confidence": round(eff_conf, 3),
                "is_plot_line": False,
                "is_confident_incidental_crowd": True,
                "source": "explicit_crowd_label",
            }
        return {
            "role": "unknown",
            "confidence": round(eff_conf, 3),
            "is_plot_line": False,
            "is_confident_incidental_crowd": False,
            "source": "low_confidence_crowd_downgraded",
        }

    if mapped in ("lead", "supporting", "offscreen"):
        eff_conf = conf if conf is not None else 0.90
        return {
            "role": mapped,
            "confidence": round(eff_conf, 3),
            "is_plot_line": True,
            "is_confident_incidental_crowd": False,
            "source": "explicit_role_label",
        }

    if is_offscreen_flag:
        return {
            "role": "offscreen",
            "confidence": round(conf if conf is not None else 0.70, 3),
            "is_plot_line": True,
            "is_confident_incidental_crowd": False,
            "source": "offscreen_or_far_fx_protected",
        }

    return {
        "role": "unknown",
        "confidence": round(conf if conf is not None else 0.0, 3),
        "is_plot_line": False,
        "is_confident_incidental_crowd": False,
        "source": "unlabeled_conservative",
    }


def classify_whisper_vs_quiet(
    line: dict[str, Any],
    *,
    audio_features: dict[str, Any] | None = None,
    delivery_plan: dict[str, Any] | None = None,
    manual_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classifies whisper vs quiet spoken dialogue using explicit audio evidence
    and flags — NEVER from low volume (`orig_rel_db` / `active_rms_db`) or
    `cinema_far` / `offscreen` alone."""
    ov = manual_override if manual_override is not None else extract_manual_mix_override(line)
    dp = delivery_plan if isinstance(delivery_plan, dict) else (
        line.get("delivery_plan") if isinstance(line.get("delivery_plan"), dict) else {}
    )
    feats = audio_features if isinstance(audio_features, dict) else (
        dp.get("features") if isinstance(dp.get("features"), dict) else (
            line.get("audio_features") if isinstance(line.get("audio_features"), dict) else None
        )
    )

    tags_s = str((line.get("emotion") or {}).get("el_tags") or line.get("el_tags") or "")
    dp_style = str(dp.get("delivery_style") or "").strip().lower()
    legacy_delivery = str(line.get("delivery") or "").strip().upper()

    orig_rel = line.get("orig_rel_db")
    if orig_rel is None:
        orig_rel = dp.get("orig_rel_db")
    orig_rel_f = float(orig_rel) if (orig_rel is not None and not isinstance(orig_rel, bool)) else None

    evidence_sources: list[str] = []

    # 1) Explicit manual whisper DSP override always wins
    if ov.get("whisper_dsp") is True:
        return {
            "classification": "whisper",
            "is_whisper": True,
            "is_quiet_spoken": False,
            "apply_whisper_dsp": True,
            "confidence": 1.0,
            "needs_review": False,
            "evidence_sources": ["mix_override.whisper_dsp=True"],
            "reason": "Manual override explicitly enabled whisper DSP",
        }
    if ov.get("whisper_dsp") is False:
        return {
            "classification": "quiet_spoken" if (orig_rel_f is not None and orig_rel_f <= -4.5) else "normal_spoken",
            "is_whisper": False,
            "is_quiet_spoken": bool(orig_rel_f is not None and orig_rel_f <= -4.5),
            "apply_whisper_dsp": False,
            "confidence": 1.0,
            "needs_review": False,
            "evidence_sources": ["mix_override.whisper_dsp=False"],
            "reason": "Manual override explicitly disabled whisper DSP",
        }

    # 2) Inspect explicit whisper flags (excluding ambiguous low volume alone)
    has_explicit_flag = False
    if line.get("is_whisper") is True:
        has_explicit_flag = True
        evidence_sources.append("line.is_whisper")
    if dp_style == "whisper":
        has_explicit_flag = True
        evidence_sources.append("delivery_plan.whisper")
    if _WHISPER_TAG_RE.search(tags_s):
        has_explicit_flag = True
        evidence_sources.append("el_tags.whispers")
    if legacy_delivery == "WHISPER" or (legacy_delivery == "WHISPER/QUIET" and has_explicit_flag):
        has_explicit_flag = True
        if "delivery.whisper" not in evidence_sources:
            evidence_sources.append("delivery.whisper")

    # 3) Inspect explicit acoustic features (voiced_ratio + breathiness / zcr)
    acoustic_confirmed_whisper = False
    acoustic_contradicts_whisper = False
    has_usable_audio = False
    if isinstance(feats, dict) and feats:
        ev_q = str(feats.get("evidence_quality") or "medium").lower()
        dur = float(feats.get("dur") or 0.5)
        rms_db = float(feats.get("active_rms_db") if feats.get("active_rms_db") is not None else -30.0)
        voiced = feats.get("voiced_ratio")
        breath = feats.get("breathiness")
        zcr = feats.get("zcr")
        has_usable_audio = (
            ev_q != "low"
            and dur >= 0.22
            and rms_db > -62.0
            and voiced is not None
            and (breath is not None or zcr is not None)
        )
        if has_usable_audio:
            v_f = float(voiced)
            b_f = float(breath) if breath is not None else 0.0
            z_f = float(zcr) if zcr is not None else 0.0
            # True breathy/unvoiced whisper signature (never volume alone!)
            if v_f <= 0.35 and (b_f >= 0.32 or z_f >= 0.10):
                acoustic_confirmed_whisper = True
                evidence_sources.append(f"audio_whisper(voiced={v_f:.2f},breath={b_f:.2f},zcr={z_f:.2f})")
            elif v_f >= 0.65 and b_f <= 0.20:
                acoustic_contradicts_whisper = True
                evidence_sources.append(f"audio_voiced_speech(voiced={v_f:.2f},breath={b_f:.2f})")

    is_manual_deliv = bool(line.get("manual_delivery_override") or dp.get("manual_override"))
    if is_manual_deliv and has_explicit_flag:
        return {
            "classification": "whisper",
            "is_whisper": True,
            "is_quiet_spoken": False,
            "apply_whisper_dsp": True,
            "confidence": 0.95,
            "needs_review": bool(acoustic_contradicts_whisper),
            "evidence_sources": [*evidence_sources, "manual_delivery_override"],
            "reason": "Manual delivery override labels line as whisper",
        }

    # Explicit flag contradicted by strongly voiced, non-breathy audio -> protect voiced speech!
    if has_explicit_flag and acoustic_contradicts_whisper:
        return {
            "classification": "quiet_spoken",
            "is_whisper": False,
            "is_quiet_spoken": True,
            "apply_whisper_dsp": False,
            "confidence": 0.72,
            "needs_review": True,
            "evidence_sources": evidence_sources,
            "reason": "Whisper flag contradicted by strongly voiced non-breathy audio — treated as quiet_spoken to protect voiced speech",
        }

    # Confirmed whisper via acoustic evidence OR uncontradicted explicit whisper flag
    if acoustic_confirmed_whisper or has_explicit_flag:
        conf = 0.92 if (acoustic_confirmed_whisper and has_explicit_flag) else (0.84 if acoustic_confirmed_whisper else 0.78)
        return {
            "classification": "whisper",
            "is_whisper": True,
            "is_quiet_spoken": False,
            "apply_whisper_dsp": True,
            "confidence": conf,
            "needs_review": False,
            "evidence_sources": evidence_sources,
            "reason": "Confirmed whisper from explicit audio evidence and/or whisper flag",
        }

    # Quiet spoken (low volume, calm, distant, or ambiguous WHISPER/QUIET without whisper evidence)
    is_quiet = bool(
        (orig_rel_f is not None and orig_rel_f <= -4.5)
        or dp_style == "calm"
        or legacy_delivery in ("QUIET", "WHISPER/QUIET")
        or str(line.get("fx") or "").lower() in ("cinema_far", "open_air")
    )
    if is_quiet:
        return {
            "classification": "quiet_spoken",
            "is_whisper": False,
            "is_quiet_spoken": True,
            "apply_whisper_dsp": False,
            "confidence": 0.80 if has_usable_audio else 0.65,
            "needs_review": False,
            "evidence_sources": evidence_sources or ["low_volume_or_calm_without_whisper_evidence"],
            "reason": "Quiet or distant spoken line without whisper audio evidence — whisper DSP skipped",
        }

    return {
        "classification": "normal_spoken",
        "is_whisper": False,
        "is_quiet_spoken": False,
        "apply_whisper_dsp": False,
        "confidence": 0.85,
        "needs_review": False,
        "evidence_sources": evidence_sources or ["normal_dialogue"],
        "reason": "Normal spoken dialogue",
    }


def _line_span(line: dict[str, Any]) -> tuple[float, float]:
    st = float(line.get("placed_start") if line.get("placed_start") is not None else line.get("start", 0.0))
    en = float(line.get("placed_end") if line.get("placed_end") is not None else line.get("end", st))
    return st, max(st, en)


def compute_scene_line_mix_plan(
    lines: list[dict[str, Any]],
    line_idx: int,
    *,
    orig_rel_db: float,
    base_rel_db: float,
    existing_extra_db: float = 0.0,
    fx_mode: str = "cinema_close",
    adaptive: bool = True,
    has_override_wav: bool = False,
    engine: str = "elevenlabs",
    audio_features: dict[str, Any] | None = None,
    delivery_plan: dict[str, Any] | None = None,
    crowd_confidence_threshold: float = 0.75,
    crowd_solo_target_rel_db: float = -5.5,
    crowd_under_lead_target_rel_db: float = -8.5,
    crowd_max_solo_cut_db: float = 2.0,
    crowd_max_under_lead_cut_db: float = 4.5,
    crowd_floor_rel_db: float = -11.5,
    already_quiet_orig_rel_db: float = -8.5,
) -> dict[str, Any]:
    """Conservative role-level rules and optional adaptive per-line gain helper
    for `dub.py` `stage_mix`.

    Guarantees:
      - NEVER auto-mutes from `cinema_far`, `offscreen`, or role rules.
      - Only lowers confidently labeled `incidental_crowd`, deeper when overlapping
        an active lead/plot line.
      - Avoids lowering twice when source is already quiet or `base_rel_db + existing_extra_db`
        already sits at or below the desired crowd target.
      - Honors explicit `mix_override` and legacy manual fields verbatim.
    """
    line = lines[line_idx]
    lid = str(line.get("id", line_idx + 1))
    spk = str(line.get("speaker") or "")
    ov = extract_manual_mix_override(line, has_override_wav=has_override_wav, engine=engine)
    role_info = resolve_line_scene_role(
        line,
        crowd_confidence_threshold=crowd_confidence_threshold,
        manual_override=ov,
    )
    whisper_info = classify_whisper_vs_quiet(
        line,
        audio_features=audio_features,
        delivery_plan=delivery_plan,
        manual_override=ov,
    )

    # Check overlap with active lead / plot lines of a different speaker
    st, en = _line_span(line)
    overlaps_lead = False
    overlapping_lead_ids: list[str] = []
    for j, other in enumerate(lines):
        if j == line_idx:
            continue
        if str(other.get("speaker") or "") == spk and spk:
            continue
        o_role = resolve_line_scene_role(other, crowd_confidence_threshold=crowd_confidence_threshold)
        # Treat explicit lead/supporting or unlabeled foreground lines (not incidental_crowd) as lead/plot context
        is_lead_like = o_role["role"] == "lead" or (
            o_role["role"] in ("supporting", "unknown")
            and not o_role["is_confident_incidental_crowd"]
            and str(other.get("fx") or "").lower() not in ("cinema_far", "open_air")
        )
        if not is_lead_like:
            continue
        ost, oen = _line_span(other)
        if min(en, oen) - max(st, ost) > 0.04:
            overlaps_lead = True
            overlapping_lead_ids.append(str(other.get("id", j + 1)))

    # Hard invariant: mute is NEVER set automatically (only explicit manual override)
    mute = bool(ov["mute"]) if ov["mute"] is not None else False
    already_rel = float(base_rel_db) + float(existing_extra_db)
    extra_gain_db = 0.0
    avoided_double_lower = False
    reason = "No extra role attenuation"

    # Explicit manual gain overrides always take precedence
    if ov["gain_rel_db"] is not None:
        effective_rel = float(ov["gain_rel_db"])
        extra_gain_db = round(effective_rel - already_rel, 2)
        reason = "Manual gain_rel_db override applied"
    elif ov["extra_gain_db"] is not None:
        extra_gain_db = round(float(ov["extra_gain_db"]), 2)
        effective_rel = round(already_rel + extra_gain_db, 2)
        reason = "Manual extra_gain_db override applied"
    elif ov["gain_db"] is not None or ov["locked_or_manual"]:
        extra_gain_db = 0.0
        effective_rel = round(already_rel, 2)
        reason = "Manual/locked line preserved without automatic role attenuation"
    elif role_info["is_confident_incidental_crowd"] and not whisper_info["is_whisper"]:
        # Only confidently labeled incidental crowd gets automatic attenuation
        target_rel = float(crowd_under_lead_target_rel_db if overlaps_lead else crowd_solo_target_rel_db)
        max_cut = float(crowd_max_under_lead_cut_db if overlaps_lead else crowd_max_solo_cut_db)
        if not adaptive:
            # Conservative non-adaptive fixed role cut, still checking double-lowering!
            max_cut = min(max_cut, 3.0 if overlaps_lead else 1.5)

        # Avoid lowering twice if source was already quiet and base_rel preserved it,
        # OR if already_rel is already at/below target_rel.
        source_already_quiet_preserved = (
            float(orig_rel_db) <= float(already_quiet_orig_rel_db)
            and already_rel <= float(orig_rel_db) + 1.5
        )
        if already_rel <= target_rel + 0.05:
            extra_gain_db = 0.0
            avoided_double_lower = True
            reason = (
                f"Incidental crowd already at/below target ({already_rel:.1f} dB <= {target_rel:.1f} dB) — avoided double lowering"
            )
        elif source_already_quiet_preserved and not overlaps_lead:
            extra_gain_db = 0.0
            avoided_double_lower = True
            reason = (
                f"Incidental crowd source already quiet (orig={orig_rel_db:.1f} dB, cur={already_rel:.1f} dB) — avoided double lowering"
            )
        else:
            needed_cut = max(0.0, already_rel - target_rel)
            if source_already_quiet_preserved and overlaps_lead:
                # Source is already quiet, so even under a lead only allow a minimal nudge (<= 1.5 dB)
                max_cut = min(max_cut, 1.5)
                avoided_double_lower = True
            # Never push below hard crowd floor (and when source is already quiet, don't push far below source)
            floor_rel = float(crowd_floor_rel_db)
            if float(orig_rel_db) <= float(already_quiet_orig_rel_db):
                floor_rel = max(floor_rel, float(orig_rel_db) - 1.0)
            max_before_floor = max(0.0, already_rel - floor_rel)
            cut = min(max_cut, needed_cut, max_before_floor)
            extra_gain_db = -round(cut, 2) if cut > 0.05 else 0.0
            if extra_gain_db == 0.0:
                avoided_double_lower = True
                reason = "Incidental crowd already near floor — avoided double lowering"
            elif overlaps_lead:
                reason = f"Confident incidental crowd lowered {extra_gain_db:.2f} dB under lead line(s) {overlapping_lead_ids}"
            else:
                reason = f"Confident incidental crowd gently tucked {extra_gain_db:.2f} dB"
        effective_rel = round(already_rel + extra_gain_db, 2)
    else:
        effective_rel = round(already_rel, 2)
        if role_info["role"] == "offscreen" or str(fx_mode).lower() in ("cinema_far", "open_air"):
            reason = "Offscreen/cinema_far line protected (no auto-mute, no incidental crowd cut)"
        elif role_info["role"] == "unknown":
            reason = "Unknown/low-confidence role conservatively preserved (0.0 dB extra cut)"
        elif role_info["is_plot_line"]:
            reason = f"Plot line ({role_info['role']}) preserved (0.0 dB extra cut)"

    return {
        "id": lid,
        "speaker": spk,
        "role": role_info["role"],
        "role_confidence": role_info["confidence"],
        "role_source": role_info["source"],
        "is_plot_line": role_info["is_plot_line"],
        "overlaps_lead": overlaps_lead,
        "overlapping_lead_ids": overlapping_lead_ids,
        "mute": mute,
        "orig_rel_db": round(float(orig_rel_db), 2),
        "base_rel_db": round(float(base_rel_db), 2),
        "existing_extra_db": round(float(existing_extra_db), 2),
        "extra_gain_db": round(float(extra_gain_db), 2),
        "effective_rel_db": round(float(effective_rel), 2),
        "manual_gain_db": ov["gain_db"],
        "avoided_double_lower": avoided_double_lower,
        "whisper_classification": whisper_info["classification"],
        "is_whisper": whisper_info["is_whisper"],
        "apply_whisper_dsp": whisper_info["apply_whisper_dsp"],
        "whisper_needs_review": whisper_info["needs_review"],
        "whisper_reason": whisper_info["reason"],
        "manual_override_applied": bool(ov["fields"]),
        "manual_override_fields": list(ov["fields"]),
        "affects_music_or_beds": False,
        "reason": reason,
    }


def compute_scene_mix_gain_plan(
    lines: list[dict[str, Any]],
    orig_rel_by_id: dict[str, float],
    base_rel_by_id: dict[str, float],
    *,
    existing_extra_by_id: dict[str, float] | None = None,
    audio_features_by_id: dict[str, dict[str, Any]] | None = None,
    delivery_plan_by_id: dict[str, dict[str, Any]] | None = None,
    override_wav_ids: set[str] | None = None,
    engine: str = "elevenlabs",
    adaptive: bool = True,
    crowd_confidence_threshold: float = 0.75,
) -> dict[str, Any]:
    """Batch pure helper computing per-line conservative mix plans for an entire scene/job."""
    plans_by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    ov_wavs = override_wav_ids or set()
    ex_map = existing_extra_by_id or {}
    af_map = audio_features_by_id or {}
    dp_map = delivery_plan_by_id or {}

    for idx, l in enumerate(lines):
        lid = str(l.get("id", idx + 1))
        plan = compute_scene_line_mix_plan(
            lines,
            idx,
            orig_rel_db=float(orig_rel_by_id.get(lid, l.get("orig_rel_db") or 0.0)),
            base_rel_db=float(base_rel_by_id.get(lid, 0.0)),
            existing_extra_db=float(ex_map.get(lid, 0.0)),
            fx_mode=str(l.get("fx") or "cinema_close"),
            adaptive=adaptive,
            has_override_wav=(lid in ov_wavs),
            engine=engine,
            audio_features=af_map.get(lid),
            delivery_plan=dp_map.get(lid),
            crowd_confidence_threshold=crowd_confidence_threshold,
        )
        plans_by_id[lid] = plan
        ordered.append(plan)

    return {
        "plans_by_id": plans_by_id,
        "plans": ordered,
        "summary": {
            "total_lines": len(ordered),
            "incidental_crowd_lowered": sum(1 for p in ordered if p["extra_gain_db"] < -0.05 and p["role"] == "incidental_crowd"),
            "double_lower_avoided": sum(1 for p in ordered if p["avoided_double_lower"]),
            "whisper_dsp_lines": sum(1 for p in ordered if p["apply_whisper_dsp"]),
            "auto_muted_lines": sum(1 for p in ordered if p["mute"] and "mix_override.mute" not in p["manual_override_fields"] and "manual_mute" not in p["manual_override_fields"]),
            "manual_overridden_lines": sum(1 for p in ordered if p["manual_override_applied"]),
        },
    }


def _normalize_word_spans(asr_words: list[Any] | None) -> list[tuple[float, float, str]] | None:
    if asr_words is None:
        return None
    out: list[tuple[float, float, str]] = []
    for w in asr_words:
        if isinstance(w, (tuple, list)) and len(w) >= 3:
            st, en, txt = float(w[0]), float(w[1]), str(w[2]).strip()
            if re.search(r"\w", txt):
                out.append((st, en, txt))
        elif isinstance(w, dict):
            wtype = str(w.get("type", "word")).lower()
            txt = str(w.get("text", "")).strip()
            if wtype == "word" and re.search(r"\w", txt):
                st = float(w.get("start", 0.0))
                en = float(w.get("end", st))
                out.append((st, en, txt))
    return out


def _normalize_event_spans(asr_events: list[Any] | None) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    for e in (asr_events or []):
        if isinstance(e, (tuple, list)) and len(e) >= 3:
            out.append((float(e[0]), float(e[1]), str(e[2]).strip()))
        elif isinstance(e, dict):
            st = float(e.get("start", 0.0))
            en = float(e.get("end", st))
            txt = str(e.get("text") or e.get("event") or "").strip()
            if txt:
                out.append((st, en, txt))
    return out


def evaluate_original_reaction_candidate(
    candidate: dict[str, Any],
    *,
    asr_words: list[Any] | None = None,
    asr_events: list[Any] | None = None,
    audio_stats: dict[str, Any] | None = None,
    manual_override: dict[str, Any] | None = None,
    bleed_margin_s: float = 0.06,
) -> dict[str, Any]:
    """Evaluates whether an original wordless reaction span may be kept from source vocals.

    Rules:
      - Original wordless reactions are kept ONLY with explicit nonverbal evidence
        AND verified absence of overlapping lexical ASR words.
      - Any overlapping lexical word, lexical candidate text, or missing ASR word
        coverage flags `lexical_bleed_risk=True` and routes to `needs_review`
        (never auto-kept!).
      - Music/singing/radio/TV events are always dropped (`music_or_media_event`).
      - Manual overrides (`mix_override.keep_original_reaction` / `mute` / `manual_nonverbal`)
        are honored explicitly while still reporting lexical bleed diagnostics.
    """
    st = float(candidate.get("start", 0.0))
    en = float(candidate.get("end", st))
    ov = manual_override if manual_override is not None else extract_manual_mix_override(candidate)

    norm_words = _normalize_word_spans(asr_words)
    norm_events = _normalize_event_spans(asr_events)
    stats = audio_stats if isinstance(audio_stats, dict) else (
        candidate.get("audio_stats") if isinstance(candidate.get("audio_stats"), dict) else (
            candidate.get("stats") if isinstance(candidate.get("stats"), dict) else {}
        )
    )

    # 1) Check overlapping ASR words (lexical bleed detection)
    bleed_words: list[str] = []
    if norm_words is not None:
        for ws, we, wtxt in norm_words:
            if min(en + bleed_margin_s, we) > max(st - bleed_margin_s, ws):
                bleed_words.append(wtxt)

    # Check lexical words inside candidate's own text/src field
    cand_text = str(candidate.get("text") or candidate.get("src") or "").strip()
    bare_text = re.sub(r"\[[^\]]+\]|\([^)]+\)", " ", cand_text).strip()
    cand_tokens = [t.lower() for t in re.findall(r"[a-zA-Z\u0400-\u04FF']+", bare_text)]
    lexical_cand_words = [t for t in cand_tokens if t not in NONLEXICAL_WORDS]
    if lexical_cand_words:
        for lw in lexical_cand_words:
            if lw not in bleed_words:
                bleed_words.append(lw)

    # 2) Check overlapping ASR audio_events & candidate event tags
    matched_nonverbal_events: list[str] = []
    matched_media_events: list[str] = []
    cand_evt = str(candidate.get("event") or "").strip()
    event_pool: list[str] = []
    if cand_evt:
        event_pool.append(cand_evt)
    for es, ee, etxt in norm_events:
        if min(en, ee) > max(st, es):
            event_pool.append(etxt)

    for etxt in event_pool:
        if NON_REACTION_EVENT_RE.search(etxt):
            matched_media_events.append(etxt)
        elif NONVERBAL_EVENT_RE.search(etxt):
            matched_nonverbal_events.append(etxt)

    # Explicit nonverbal evidence (from ASR audio_event or verified nonlexical metadata)
    nv_meta = candidate.get("nonverbal_evidence") if isinstance(candidate.get("nonverbal_evidence"), dict) else {}
    has_nonverbal_meta = bool(
        (nv_meta.get("is_nonlexical") and float(nv_meta.get("confidence", 0.0)) >= 0.70)
        or (candidate.get("is_nonlexical_candidate") and float(candidate.get("confidence", 0.0)) >= 0.75)
    )
    has_nonverbal_evidence = bool(matched_nonverbal_events or has_nonverbal_meta)

    # Spectral speech-bleed suspicion when ASR words are missing or no strong event backs it
    voiced_ratio = stats.get("voiced_ratio")
    sp_band = stats.get("speech_band_ratio")
    spectral_speech_like = bool(
        voiced_ratio is not None
        and sp_band is not None
        and float(voiced_ratio) >= 0.55
        and float(sp_band) >= 0.65
    )

    lexical_bleed_risk = bool(
        bleed_words
        or (norm_words is None and not (ov["keep_original_reaction"] is False))
        or (spectral_speech_like and not matched_nonverbal_events)
    )

    # 3) Explicit manual override path
    if ov["mute"] is True or ov["keep_original_reaction"] is False:
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "drop",
            "keep_original": False,
            "needs_review": False,
            "lexical_bleed_risk": bool(bleed_words),
            "bleed_words": bleed_words,
            "has_nonverbal_evidence": has_nonverbal_evidence,
            "matched_events": matched_nonverbal_events,
            "manual_override_applied": True,
            "reason": "Manual override blocked/muted original reaction",
        }
    if ov["keep_original_reaction"] is True or str(candidate.get("kind") or "").lower() == "manual_nonverbal":
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "keep",
            "keep_original": True,
            "needs_review": bool(bleed_words),
            "lexical_bleed_risk": bool(bleed_words),
            "bleed_words": bleed_words,
            "has_nonverbal_evidence": True,
            "matched_events": matched_nonverbal_events,
            "manual_override_applied": True,
            "reason": (
                "Manual override kept original reaction (warning: overlapping lexical words present)"
                if bleed_words
                else "Manual override kept original wordless reaction"
            ),
        }

    # 4) Never keep music/singing/radio/TV as a reaction
    if matched_media_events:
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "drop",
            "keep_original": False,
            "needs_review": False,
            "lexical_bleed_risk": False,
            "bleed_words": bleed_words,
            "has_nonverbal_evidence": False,
            "matched_events": matched_media_events,
            "manual_override_applied": False,
            "reason": f"Music/media event ({matched_media_events[0]}) is not a wordless reaction",
        }

    # 5) Lexical bleed detected -> route to review, NEVER auto-keep!
    if bleed_words:
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "needs_review",
            "keep_original": False,
            "needs_review": True,
            "lexical_bleed_risk": True,
            "bleed_words": bleed_words,
            "has_nonverbal_evidence": has_nonverbal_evidence,
            "matched_events": matched_nonverbal_events,
            "manual_override_applied": False,
            "reason": f"Lexical bleed risk: overlapping source word(s) {bleed_words[:5]} — review required",
        }

    # 6) Require explicit nonverbal evidence
    if not has_nonverbal_evidence:
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "drop",
            "keep_original": False,
            "needs_review": bool(spectral_speech_like),
            "lexical_bleed_risk": bool(spectral_speech_like),
            "bleed_words": [],
            "has_nonverbal_evidence": False,
            "matched_events": [],
            "manual_override_applied": False,
            "reason": "No explicit wordless reaction evidence — not auto-kept",
        }

    # 7) Nonverbal evidence exists, but ASR word spans were not provided -> cannot prove no lexical bleed!
    if norm_words is None:
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "needs_review",
            "keep_original": False,
            "needs_review": True,
            "lexical_bleed_risk": True,
            "bleed_words": [],
            "has_nonverbal_evidence": True,
            "matched_events": matched_nonverbal_events,
            "manual_override_applied": False,
            "reason": "Nonverbal event present but ASR word timestamps unavailable to rule out lexical bleed — review required",
        }

    if spectral_speech_like and not matched_nonverbal_events:
        return {
            "start": round(st, 3),
            "end": round(en, 3),
            "decision": "needs_review",
            "keep_original": False,
            "needs_review": True,
            "lexical_bleed_risk": True,
            "bleed_words": [],
            "has_nonverbal_evidence": True,
            "matched_events": [],
            "manual_override_applied": False,
            "reason": "Speech-like spectral profile without explicit ASR nonverbal event — review for lexical bleed",
        }

    return {
        "start": round(st, 3),
        "end": round(en, 3),
        "decision": "keep",
        "keep_original": True,
        "needs_review": False,
        "lexical_bleed_risk": False,
        "bleed_words": [],
        "has_nonverbal_evidence": True,
        "matched_events": matched_nonverbal_events,
        "manual_override_applied": False,
        "reason": "Verified original wordless reaction with nonverbal evidence and clean ASR word window",
    }


def evaluate_reaction_candidates(
    candidates: list[dict[str, Any]],
    *,
    asr_words: list[Any] | None = None,
    asr_events: list[Any] | None = None,
    bleed_margin_s: float = 0.06,
) -> dict[str, Any]:
    """Batch evaluator for original wordless reaction candidates."""
    results = [
        evaluate_original_reaction_candidate(
            c,
            asr_words=asr_words,
            asr_events=asr_events,
            bleed_margin_s=bleed_margin_s,
        )
        for c in candidates
    ]
    return {
        "candidates": results,
        "summary": {
            "total": len(results),
            "kept": sum(1 for r in results if r["decision"] == "keep"),
            "needs_review": sum(1 for r in results if r["decision"] == "needs_review"),
            "dropped": sum(1 for r in results if r["decision"] == "drop"),
            "lexical_bleed_flagged": sum(1 for r in results if r["lexical_bleed_risk"]),
        },
    }


def _safe_sosfiltfilt(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-phase length-preserving IIR filter with safe fallback for short buffers."""
    min_padlen = 3 * (2 * sos.shape[0] + 1) + 12
    if len(x) > min_padlen:
        return sosfiltfilt(sos, x, axis=0)
    if len(x) >= 8:
        return sosfilt(sos, x, axis=0)
    return np.array(x, dtype=np.float64, copy=True)


def _one_pole_smooth(x: np.ndarray, dt: float, attack_s: float, release_s: float) -> np.ndarray:
    a_atk = 1.0 - math.exp(-dt / max(0.002, float(attack_s)))
    a_rel = 1.0 - math.exp(-dt / max(0.005, float(release_s)))
    out = np.empty(len(x), dtype=np.float64)
    cur = float(x[0]) if len(x) else 0.0
    for i in range(len(x)):
        tgt = float(x[i])
        cur += (a_atk if tgt > cur else a_rel) * (tgt - cur)
        out[i] = cur
    return out


def _compute_voiced_protection_envelope(
    mono: np.ndarray,
    sr: int,
    voiced_band: np.ndarray,
    high_band: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Computes a smooth per-sample voiced-speech protection envelope in [0, 1].
    1.0 = strongly voiced speech (protect from whisper shaping),
    0.0 = unvoiced breath/sibilance (apply full subtle whisper shaping)."""
    n = len(mono)
    hop = max(1, int(round(sr * 0.010)))  # 10 ms hop
    win = max(hop * 2, int(round(sr * 0.025)))  # 25 ms frame
    nf = max(1, (n + hop - 1) // hop)
    dt = hop / float(sr)

    min_lag = max(1, int(sr / 420.0))
    max_lag = min(win - 2, int(sr / 65.0))

    raw_prot = np.zeros(nf, dtype=np.float64)
    for fi in range(nf):
        s0 = fi * hop
        e0 = min(n, s0 + win)
        seg = mono[s0:e0]
        if len(seg) < max_lag + 3:
            continue
        v_e = float(np.mean(voiced_band[s0:e0] ** 2))
        h_e = float(np.mean(high_band[s0:e0] ** 2))
        if v_e + h_e < 1e-10:
            raw_prot[fi] = 0.0
            continue
        mid_dom = v_e / (v_e + h_e + 1e-12)

        seg0 = seg - float(seg.mean())
        e0_ac = float(np.dot(seg0, seg0))
        ac_peak = 0.0
        if e0_ac > 1e-10 and max_lag > min_lag + 1:
            ac = np.correlate(seg0, seg0, mode="full")[len(seg0) - 1 :]
            ac_peak = float(np.max(ac[min_lag:max_lag]) / e0_ac)

        # Combine periodicity + voiced-band dominance smoothly into [0, 1]
        p_score = float(np.clip((ac_peak - 0.30) / 0.30, 0.0, 1.0))
        d_score = float(np.clip((mid_dom - 0.55) / 0.35, 0.0, 1.0))
        raw_prot[fi] = min(1.0, 0.65 * p_score + 0.35 * d_score) if p_score > 0.1 else (0.25 * d_score)

    smooth_f = _one_pole_smooth(raw_prot, dt=dt, attack_s=0.015, release_s=0.040)
    centers = (np.arange(nf, dtype=np.float64) + 0.5) * hop
    sample_idx = np.arange(n, dtype=np.float64)
    env = np.interp(sample_idx, centers, smooth_f)
    env = np.clip(env, 0.0, 1.0)
    return env, float(np.mean(env))


def apply_whisper_dsp(
    y: np.ndarray,
    sr: int,
    *,
    enabled: bool = True,
    is_labeled_whisper: bool = True,
    strength: float = 1.0,
    preserve_level: bool = True,
    protect_voiced: bool = True,
    manual_override: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Smooth, length-preserving, level-preserving DSP strictly for labeled whisper clips:
      1. Subtle proximity softening (<180 Hz low-end tilt)
      2. Smooth dynamic de-essing (5.2–9.5 kHz, attack 8ms / release 65ms, capped ~-4 dB)
      3. Subtle breath/air softening (>8.2 kHz)
      4. Frame-wise voiced-speech protection so voiced vowels/formants are not damaged
      5. Bounded active-RMS level protection & zero new clipping

    Never mutates input `y`. Never touches music/beds. Always returns exact same shape & length.
    """
    arr = np.asarray(y)
    orig_dtype = arr.dtype
    orig_shape = arr.shape
    n = int(arr.shape[0]) if arr.ndim >= 1 else 0

    ov = manual_override or {}
    if isinstance(ov.get("whisper_dsp"), bool):
        should_run = bool(ov["whisper_dsp"])
    else:
        should_run = bool(enabled and is_labeled_whisper)

    in_rms_db = active_rms_db(arr, sr) if n > 0 else -90.0
    in_peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0

    def _bypass(reason: str) -> tuple[np.ndarray, dict[str, Any]]:
        out_copy = np.array(arr, copy=True)
        return out_copy, {
            "applied": False,
            "reason": reason,
            "input_samples": n,
            "output_samples": int(out_copy.shape[0]) if out_copy.ndim >= 1 else 0,
            "input_rms_db": round(in_rms_db, 2),
            "output_rms_db": round(in_rms_db, 2),
            "level_delta_db": 0.0,
            "sibilance_reduction_db": 0.0,
            "voiced_protection_ratio": 0.0,
            "peak_before": round(in_peak, 4),
            "peak_after": round(in_peak, 4),
        }

    if not should_run:
        return _bypass("Not labeled whisper or whisper DSP disabled")
    if n < 64 or sr < 8000 or not np.isfinite(arr).all():
        return _bypass("Clip too short, low sample rate, or non-finite")
    if in_rms_db <= -75.0 or in_peak < 1e-6:
        return _bypass("Silent clip")

    str_scale = float(np.clip(float(strength), 0.0, 1.5))
    if str_scale <= 0.01:
        return _bypass("Zero whisper DSP strength")

    y64 = arr.astype(np.float64, copy=True)
    is_stereo = y64.ndim == 2
    mono = y64.mean(axis=1) if is_stereo else y64
    nyq = 0.5 * float(sr)

    # Filter bands adapted safely to sample rate
    voiced_lo = min(120.0, 0.08 * nyq) / nyq
    voiced_hi = min(2200.0, 0.55 * nyq) / nyq
    sib_lo_hz = min(5200.0, 0.60 * nyq)
    sib_hi_hz = min(9500.0, 0.90 * nyq)
    air_hz = min(8200.0, 0.84 * nyq)
    prox_hz = min(180.0, 0.12 * nyq)

    sos_voiced = butter(2, [voiced_lo, voiced_hi], btype="bandpass", output="sos")
    sos_sib = butter(2, [sib_lo_hz / nyq, sib_hi_hz / nyq], btype="bandpass", output="sos")
    sos_prox = butter(2, prox_hz / nyq, btype="lowpass", output="sos")
    sos_air = butter(2, air_hz / nyq, btype="highpass", output="sos")

    # 1) Voiced-speech protection envelope (smoothly reduces shaping on voiced speech)
    if protect_voiced:
        voiced_band_m = _safe_sosfiltfilt(sos_voiced, mono)
        high_band_m = _safe_sosfiltfilt(sos_sib, mono)
        v_prot, v_prot_ratio = _compute_voiced_protection_envelope(mono, sr, voiced_band_m, high_band_m)
    else:
        v_prot = np.zeros(n, dtype=np.float64)
        v_prot_ratio = 0.0

    v_prot_col = v_prot[:, None] if is_stereo else v_prot

    # Measure pre-DSP sibilance energy for transparent reporting
    pre_sib_m = _safe_sosfiltfilt(sos_sib, mono)
    pre_sib_rms = float(np.sqrt(np.mean(pre_sib_m ** 2) + 1e-12))

    # 2) Subtle proximity softening (<180 Hz)
    low_band = _safe_sosfiltfilt(sos_prox, y64)
    prox_cut = min(0.32, 0.20 * str_scale) * (1.0 - 0.65 * v_prot_col)
    y_step1 = y64 - low_band * prox_cut

    # 3) Smooth dynamic de-essing (5.2–9.5 kHz)
    sib_band = _safe_sosfiltfilt(sos_sib, y_step1)
    sib_mono = sib_band.mean(axis=1) if is_stereo else sib_band
    step1_mono = y_step1.mean(axis=1) if is_stereo else y_step1

    hop = max(1, int(round(sr * 0.010)))
    nf = max(1, (n + hop - 1) // hop)
    dt = hop / float(sr)
    pad = nf * hop - n
    sib_pad = np.pad(sib_mono, (0, pad)) if pad > 0 else sib_mono
    full_pad = np.pad(step1_mono, (0, pad)) if pad > 0 else step1_mono
    sib_rms_f = np.sqrt((sib_pad.reshape(nf, hop) ** 2).mean(axis=1) + 1e-12)
    full_rms_f = np.sqrt((full_pad.reshape(nf, hop) ** 2).mean(axis=1) + 1e-12)
    sib_ratio_f = sib_rms_f / (full_rms_f + 1e-7)

    # Only engage dynamically above mild threshold (avoids dulling low-level speech)
    raw_excess = np.clip((sib_ratio_f - 0.20) / 0.35, 0.0, 1.0)
    smooth_excess_f = _one_pole_smooth(raw_excess, dt=dt, attack_s=0.008, release_s=0.065)
    centers = (np.arange(nf, dtype=np.float64) + 0.5) * hop
    deess_env = np.interp(np.arange(n, dtype=np.float64), centers, smooth_excess_f)
    deess_col = deess_env[:, None] if is_stereo else deess_env

    # Cap dynamic sibilance reduction gently (max ~38% band subtraction => ~-4.1 dB in band)
    deess_amt = min(0.45, 0.38 * str_scale) * deess_col * (1.0 - 0.72 * v_prot_col)
    y_step2 = y_step1 - sib_band * deess_amt

    # 4) Subtle air/breath softening (>8.2 kHz)
    air_band = _safe_sosfiltfilt(sos_air, y_step2)
    air_cut = min(0.32, 0.22 * str_scale) * (1.0 - 0.65 * v_prot_col)
    y_out = y_step2 - air_band * air_cut

    # 5) Active RMS level protection & peak ceiling protection
    if preserve_level:
        proc_rms_db = active_rms_db(y_out, sr)
        if proc_rms_db > -80.0 and in_rms_db > -80.0:
            makeup_db = float(np.clip(in_rms_db - proc_rms_db, -2.0, 2.0))
            y_out = y_out * (10.0 ** (makeup_db / 20.0))

    out_peak = float(np.max(np.abs(y_out)))
    peak_ceil = max(0.98, in_peak)
    if out_peak > peak_ceil and out_peak > 1e-9:
        y_out = y_out * (peak_ceil / out_peak)
        out_peak = float(np.max(np.abs(y_out)))

    out_mono = y_out.mean(axis=1) if is_stereo else y_out
    post_sib_m = _safe_sosfiltfilt(sos_sib, out_mono)
    post_sib_rms = float(np.sqrt(np.mean(post_sib_m ** 2) + 1e-12))
    sib_red_db = 20.0 * math.log10(max(post_sib_rms, 1e-9) / max(pre_sib_rms, 1e-9))

    out_rms_db = active_rms_db(y_out, sr)
    if np.issubdtype(orig_dtype, np.floating):
        y_final = y_out.astype(orig_dtype)
    else:
        y_final = y_out.astype(np.float32)

    assert y_final.shape == orig_shape
    return y_final, {
        "applied": True,
        "reason": "Smooth whisper DSP applied (proximity, dynamic de-ess, breath softening, voiced-protected)",
        "input_samples": n,
        "output_samples": int(y_final.shape[0]),
        "input_rms_db": round(in_rms_db, 2),
        "output_rms_db": round(out_rms_db, 2),
        "level_delta_db": round(out_rms_db - in_rms_db, 2),
        "sibilance_reduction_db": round(sib_red_db, 2),
        "voiced_protection_ratio": round(v_prot_ratio, 3),
        "peak_before": round(in_peak, 4),
        "peak_after": round(out_peak, 4),
    }


def apply_line_mix_plan_to_clip(
    y: np.ndarray,
    sr: int,
    mix_plan: dict[str, Any],
    *,
    base_db: float = -20.0,
    shout_gain_db: float = 0.0,
    whisper_dsp_strength: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Drop-in per-line clip helper for `stage_mix`: applies optional smooth whisper DSP
    and final level scaling strictly to a dialog line clip (never touches music/beds)."""
    arr = np.asarray(y)
    if mix_plan.get("mute"):
        zeros = np.zeros_like(arr)
        return zeros, {
            "muted": True,
            "whisper_dsp": {"applied": False, "reason": "Manual mute"},
            "target_db": -99.0,
            "affects_music_or_beds": False,
        }

    clip_proc = np.array(arr, copy=True)
    dsp_rep = {"applied": False, "reason": "Not whisper"}
    if mix_plan.get("apply_whisper_dsp"):
        clip_proc, dsp_rep = apply_whisper_dsp(
            clip_proc,
            sr,
            enabled=True,
            is_labeled_whisper=True,
            strength=whisper_dsp_strength,
            preserve_level=True,
            protect_voiced=True,
        )

    if mix_plan.get("manual_gain_db") is not None:
        target_db = float(mix_plan["manual_gain_db"])
    else:
        target_db = float(base_db) + float(mix_plan.get("effective_rel_db", 0.0)) + float(shout_gain_db)

    cur_db = active_rms_db(clip_proc, sr)
    if cur_db > -80.0:
        gain = 10.0 ** ((target_db - cur_db) / 20.0)
        clip_proc = (clip_proc.astype(np.float64) * gain).astype(arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32)

    return clip_proc, {
        "muted": False,
        "whisper_dsp": dsp_rep,
        "target_db": round(target_db, 2),
        "output_rms_db": round(active_rms_db(clip_proc, sr), 2),
        "affects_music_or_beds": False,
    }
