#!/usr/bin/env python3
"""
delivery_engine.py — Ijro uslubi (delivery), hissiyot (emotion) va masofa/akustika
(acoustics) ni qat'iy ajratuvchi yagona tahlil va qaror moduli.

Asosiy qoidalar:
  - Masofa (cinema_far / past dB) hech qachon avtomatik pichirlash ([softly]/[whispers]) qilinmaydi.
  - Haqiqiy pichirlash faqat past energiya + past ovozli ulush / nafasli spektr (breathiness) bilan tasdiqlanadi.
  - Oddiy savol ('?') avtomatik [curious] yoki [shouting] qilinmaydi.
  - Barcha kirish yo'llari (tarjima, auto-cast, TTS, bitta qator, miks) yagona `resolve_delivery_plan`
    funksiyasidan foydalanadi — ziddiyatli teglar va ikki karra kuchaytirish bartaraf etiladi.
  - TTS'dan keyingi WAV ijrosi alohida tekshiriladi (`verify_tts_delivery`).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Ruxsat etilgan tizim qiymatlari
DELIVERY_STYLES = ("normal", "calm", "whisper", "projecting", "shouting", "strained")
EMOTIONS = ("neutral", "curious", "surprised", "sarcastic", "threatening", "joyful", "fearful", "angry", "sad", "unknown")
ACOUSTIC_MODES = ("cinema_close", "cinema_room", "cinema_far", "open_air", "video", "pa", "thought", "studio")

# ElevenLabs adapteri tan oladigan yaroqli teglar
ALLOWED_EL_TAGS = {
    "conversational", "annoyed", "nervous", "relieved", "concerned", "apologetic",
    "chuckles", "dramatic", "urgent", "rushed", "confident", "playful", "panicked", "projecting",
    "casual", "calm", "serious", "curious", "surprised", "excited", "angry",
    "shouting", "screaming", "whispers", "whispering", "softly", "sad",
    "fearful", "sarcastic", "threatening", "strained", "laughing", "sighs",
}

LOUD_TAGS = {"shouting", "screaming", "yelling", "roaring", "furious", "panicked"}
WHISPER_TAGS = {"whispers", "whispering", "whisper"}
SOFT_TAGS = {"softly"}
ASPIRATED_SHORT_TAGS = {"whispers", "whispering", "whisper", "softly", "sighs"}
FRAGILE_SHORT_TAGS = {"curious", "nervous", "apologetic"}
TAG_RE = re.compile(r"\[\s*([a-zA-Z_ ]+?)\s*\]")
_FRAGILE_ASPIRATE_REPLY_RE = re.compile(r"^\s*(?:ha+|hm+|hmm+|a+|uh+|eh+|xa+|hoy)\s*[?!.]*\s*$", flags=re.I)


def is_short_reply_text(text: str, dur: float | None = None) -> bool:
    """Qisqa 1-2 so'zli replika ekanini aniqlaydi."""
    clean = re.sub(r"\[[^\]]+\]", " ", str(text or "")).strip()
    words = re.findall(r"[A-Za-z0-9'’-]+", clean)
    alpha_n = sum(ch.isalpha() for ch in clean)
    if 0 < len(words) <= 2 and alpha_n <= 12:
        return True
    return bool(dur is not None and dur <= 0.55 and 0 < len(words) <= 3)


def is_fragile_aspirate_reply(text: str) -> bool:
    """Bir bo'g'inli h/nafas boshlanishli mo'rt javoblarni ('Ha?', 'Ha.', 'Hm?') aniqlaydi."""
    clean = re.sub(r"\[[^\]]+\]", " ", str(text or "")).strip()
    return bool(_FRAGILE_ASPIRATE_REPLY_RE.match(clean))


def _extract_tags(tag_str: str) -> list[str]:
    return [m.group(1).strip().lower() for m in TAG_RE.finditer(str(tag_str or ""))]


def _format_tags(tags: list[str]) -> str:
    seen: set[str] = set()
    clean: list[str] = []
    for t in tags:
        tl = t.strip().lower()
        if tl and tl not in seen:
            seen.add(tl)
            clean.append(f"[{tl}]")
    return " ".join(clean)


def extract_segment_acoustic_features(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Ajratilgan nutq bo'lagidan ko'p-belgili akustik xususiyatlarni o'lchaydi:
    active_rms_db, dynamic_range_db, voiced_ratio, breathiness (yuqori/past energiya nisbati),
    zcr, centroid_hz, f0_med, f0_iqr."""
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    dur = len(y) / max(1, sr)
    if len(y) < int(sr * 0.12):
        return {
            "dur": round(dur, 3), "active_rms_db": -90.0, "dynamic_range_db": 0.0,
            "voiced_ratio": 0.0, "breathiness": 0.0, "zcr": 0.0,
            "centroid_hz": 0.0, "f0_med": 0.0, "f0_iqr": 0.0, "evidence_quality": "low",
        }

    hop = max(1, int(sr * 0.015))
    fl = max(hop * 2, int(sr * 0.030))
    nf = 1 + max(0, (len(y) - fl) // hop)
    if nf < 3:
        rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        return {
            "dur": round(dur, 3), "active_rms_db": round(20.0 * math.log10(max(rms, 1e-6)), 2),
            "dynamic_range_db": 0.0, "voiced_ratio": 0.0, "breathiness": 0.0,
            "zcr": 0.0, "centroid_hz": 0.0, "f0_med": 0.0, "f0_iqr": 0.0, "evidence_quality": "low",
        }

    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    frames = y[idx]
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(np.maximum(f_rms, 1e-6))
    p95 = float(np.percentile(f_db, 95))
    p15 = float(np.percentile(f_db, 15))
    active = f_db >= max(p95 - 22.0, -52.0)
    if not np.any(active):
        active = np.ones(nf, dtype=bool)
    act_rms = float(np.sqrt(np.mean(f_rms[active] ** 2) + 1e-12))
    active_rms_db = 20.0 * math.log10(max(act_rms, 1e-6))

    # Zero-crossing rate (nafasli pichirlashda yuqori, ovozli jarangdor nutqda pastroq)
    act_frames = frames[active]
    zcr = float(np.mean(np.abs(np.diff(np.signbit(act_frames), axis=1))))

    # Spektral tahlil (yuqori chastota nafas ulushi vs past ovozli rezonans)
    n_fft = 1024 if sr >= 16000 else 512
    win = np.hanning(min(fl, n_fft)).astype(np.float32)
    pad_frames = act_frames[:, : len(win)] * win[None, :]
    spec = np.abs(np.fft.rfft(pad_frames, n=n_fft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mean_p = spec.mean(axis=0) + 1e-12
    tot_p = float(mean_p.sum())
    low_voice_p = float(mean_p[(freqs >= 85) & (freqs <= 700)].sum())
    high_breath_p = float(mean_p[(freqs >= 2400) & (freqs <= 7500)].sum())
    # Breathiness: yuqori chastotali shivir energiyasining past ovozli energiyaga nisbati
    breathiness = high_breath_p / max(low_voice_p + high_breath_p, 1e-9)
    centroid_hz = float((freqs * np.sqrt(mean_p)).sum() / max(float(np.sqrt(mean_p).sum()), 1e-9))

    # Ovozli freymlar ulushi (avtokorrelyatsiya / periodiklik bahosi — tez va librosa'siz)
    voiced_cnt = 0
    f0_vals: list[float] = []
    min_lag = max(1, int(sr / 420.0))
    max_lag = min(fl - 2, int(sr / 65.0))
    if max_lag > min_lag + 2:
        step_f = max(1, len(act_frames) // 24)
        for fr in act_frames[::step_f]:
            fr0 = fr - float(fr.mean())
            e0 = float(np.dot(fr0, fr0))
            if e0 < 1e-8:
                continue
            ac = np.correlate(fr0, fr0, mode="full")[len(fr0) - 1 :]
            seg_ac = ac[min_lag:max_lag] / e0
            pk_i = int(np.argmax(seg_ac))
            pk_v = float(seg_ac[pk_i])
            if pk_v >= 0.42:
                voiced_cnt += 1
                f0_vals.append(sr / float(min_lag + pk_i))
        sampled_n = len(act_frames[::step_f])
        voiced_ratio = voiced_cnt / max(1, sampled_n)
    else:
        voiced_ratio = 0.0

    f0_med = float(np.median(f0_vals)) if len(f0_vals) >= 2 else 0.0
    f0_iqr = float(np.percentile(f0_vals, 75) - np.percentile(f0_vals, 25)) if len(f0_vals) >= 4 else 0.0
    ev_q = "high" if (dur >= 0.55 and active_rms_db > -45.0) else ("medium" if dur >= 0.28 else "low")

    return {
        "dur": round(dur, 3),
        "active_rms_db": round(active_rms_db, 2),
        "dynamic_range_db": round(max(0.0, p95 - p15), 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "breathiness": round(breathiness, 3),
        "zcr": round(zcr, 4),
        "centroid_hz": round(centroid_hz, 1),
        "f0_med": round(f0_med, 1),
        "f0_iqr": round(f0_iqr, 1),
        "evidence_quality": ev_q,
    }


def analyze_dialogue_delivery(
    voc_path: Path | None,
    lines: list[dict[str, Any]],
    scene_window_sec: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Har bir qator uchun ijro uslubi, hissiyot, akustika va ishonchni baholaydi.
    Avval spiker bazasi, keyin sahna-lokal, so'ng umumiy statistika bilan solishtiradi."""
    if not lines:
        return {}

    y_voc = None
    sr = 44100
    if voc_path is not None and voc_path.exists():
        try:
            y_voc, sr = sf.read(str(voc_path), dtype="float32")
            if y_voc.ndim == 2:
                y_voc = y_voc.mean(axis=1)
        except Exception:
            y_voc = None

    feats_by_id: dict[str, dict[str, Any]] = {}
    for l in lines:
        lid = str(l["id"])
        st = float(l.get("orig_start") if l.get("orig_start") is not None else l.get("start", 0.0))
        en = float(l.get("orig_end") if l.get("orig_end") is not None else l.get("end", st))
        if y_voc is not None and en > st + 0.05:
            s0 = max(0, int(st * sr))
            e0 = min(len(y_voc), int(en * sr))
            f = extract_segment_acoustic_features(y_voc[s0:e0], sr)
        else:
            f = extract_segment_acoustic_features(np.zeros(0, dtype=np.float32), sr)
        feats_by_id[lid] = f

    # Global va per-speaker median baseline
    valid_dbs = [f["active_rms_db"] for f in feats_by_id.values() if f["active_rms_db"] > -65.0]
    global_med = float(np.median(valid_dbs)) if valid_dbs else -28.0

    spk_dbs: dict[str, list[float]] = {}
    for l in lines:
        lid = str(l["id"])
        dbv = feats_by_id[lid]["active_rms_db"]
        if dbv > -65.0:
            spk_dbs.setdefault(str(l.get("speaker", "")), []).append(dbv)
    spk_med = {s: float(np.median(v)) for s, v in spk_dbs.items() if len(v) >= 3}

    plans: dict[str, dict[str, Any]] = {}
    for idx, l in enumerate(lines):
        lid = str(l["id"])
        spk = str(l.get("speaker", ""))
        st = float(l.get("start", 0.0))
        en = float(l.get("end", st))
        dur = max(0.15, en - st)
        src = str(l.get("src") or l.get("text") or l.get("uz") or "").strip()
        f = feats_by_id[lid]

        # Sahna-lokal mediana
        local_vals = [
            feats_by_id[str(ll["id"])]["active_rms_db"]
            for ll in lines
            if abs(float(ll.get("start", 0.0)) - st) <= scene_window_sec
            and feats_by_id[str(ll["id"])]["active_rms_db"] > -65.0
        ]
        local_med = float(np.median(local_vals)) if len(local_vals) >= 4 else global_med

        if spk in spk_med:
            ref_db = 0.55 * spk_med[spk] + 0.30 * local_med + 0.15 * global_med
            baseline_src = "speaker+scene"
        elif len(local_vals) >= 4:
            ref_db = 0.65 * local_med + 0.35 * global_med
            baseline_src = "scene+global"
        else:
            ref_db = global_med
            baseline_src = "global"

        rel_db = round(f["active_rms_db"] - ref_db, 1) if f["active_rms_db"] > -65.0 else 0.0
        wcnt = max(1, len(re.findall(r"\w+", src)))
        wps = round(wcnt / dur, 2)
        fx = str(l.get("fx") or "cinema_close")
        is_far = fx in ("cinema_far", "open_air")
        is_plain_q = src.endswith("?") and "!" not in src
        has_excl = "!" in src

        # Haqiqiy pichirlash: past signal + nafasli/ovozsiz spektr (faqat past dB emas!)
        is_true_whisper = (
            f["active_rms_db"] > -65.0
            and rel_db <= -8.0
            and f["voiced_ratio"] <= 0.32 and (f["breathiness"] >= 0.32 or f["zcr"] >= 0.10)
        )

        # Uzoqdan chaqirish: cinema_far + energiya/ovozlilik saqlangan yoki undovli chaqiriq
        is_distant_call = (is_far or (has_excl and f["voiced_ratio"]>.45 and rel_db < -5)) and not is_true_whisper and (rel_db >= -6.5 or has_excl or f["voiced_ratio"] >= 0.45)

        # Baqiriq: faqat dB emas, ovozli baland energiya + dinamika / undov
        is_shout = (
            f["active_rms_db"] > -65.0
            and (
                (rel_db >= 6.8 and not is_plain_q)
                or (rel_db >= 8.2 and is_plain_q and f["voiced_ratio"] >= 0.45 and f["dynamic_range_db"]<14 and f["f0_iqr"]>=30)
                or (rel_db >= 5.2 and has_excl and f["voiced_ratio"] >= 0.40)
            )
        )

        if is_true_whisper:
            style = "whisper"
            conf = 0.82 if f["evidence_quality"] == "high" else 0.62
        elif is_shout:
            style = "shouting"
            conf = 0.84 if f["evidence_quality"] == "high" else 0.64
        elif is_distant_call:
            style = "projecting"
            conf = 0.76
        elif rel_db <= -5.5 and not is_far:
            style = "calm"
            conf = 0.72
        else:
            style = "normal"
            conf = 0.78 if f["evidence_quality"] != "low" else 0.55

        pace = "fast" if wps >= 4.3 else ("slow" if (wps <= 1.35 and dur >= 2.0) else "normal")
        plans[lid] = {
            "delivery_style": style,
            "emotion": "unknown",
            "acoustics": fx,
            "pace": pace,
            "emphasis": "strong" if is_shout else "normal",
            "pause": "short" if pace == "fast" else "normal",
            "orig_rel_db": rel_db,
            "baseline_source": baseline_src,
            "evidence_quality": f["evidence_quality"],
            "confidence": round(conf, 2),
            "features": f,
            "manual_override": bool(l.get("manual_delivery_override")),
        }

    # Yonma-yon bo'laklarda asossiz pichirlash <-> baqirish sakrashini yumshatish (haqiqiy keskin o'zgarishni saqlab!)
    for i in range(1, len(lines) - 1):
        l_prev, l_cur, l_nxt = lines[i - 1], lines[i], lines[i + 1]
        if l_prev.get("speaker") == l_cur.get("speaker") == l_nxt.get("speaker"):
            p_prev = plans[str(l_prev["id"])]
            p_cur = plans[str(l_cur["id"])]
            p_nxt = plans[str(l_nxt["id"])]
            if not p_cur["manual_override"] and p_cur["confidence"] < 0.75:
                if p_prev["delivery_style"] == p_nxt["delivery_style"] == "normal" and p_cur["delivery_style"] in ("whisper", "shouting"):
                    if abs(p_cur["orig_rel_db"] - p_prev["orig_rel_db"]) < 5.0:
                        p_cur["delivery_style"] = "normal"
                        p_cur["smoothed_flip"] = True

    return plans


def resolve_delivery_plan(
    line: dict[str, Any],
    analysis: dict[str, Any] | None = None,
    base_stability: float = 0.48,
) -> dict[str, Any]:
    """Yagona ijro qarori funksiyasi: tarjima teglari, auto-cast, akustika, TTS va miks
    uchun ziddiyatsiz, takroriy tegsiz va ikki karra kuchaytirilmagan qaror chiqaradi."""
    manual_locked = bool(line.get("manual_delivery_override") or (line.get("overrides") or {}).get("elevenlabs", {}).get("el_tags"))
    raw_tag_str = str(((line.get("overrides") or {}).get("elevenlabs", {}) or {}).get("el_tags") or (line.get("emotion") or {}).get("el_tags") or "")
    raw_tags = _extract_tags(raw_tag_str)

    src = str(line.get("src") or line.get("en") or line.get("ru") or line.get("uz") or "").strip()
    uz = str(line.get("tts_text") or line.get("uz") or "").strip()
    fx = str(line.get("fx") or (analysis or {}).get("acoustics") or "cinema_close")
    is_far = fx in ("cinema_far", "open_air")
    is_plain_q = src.endswith("?") and "!" not in src

    an = analysis or line.get("delivery_plan") or {}
    style = str(an.get("delivery_style") or "normal")
    rel_db = an.get("orig_rel_db")
    if rel_db is None:
        rel_db = line.get("orig_rel_db")

    # Qo'lda tasdiqlangan teg bo'lsa — faqat yaroqli teg formatida saqlaymiz
    if manual_locked:
        valid_tags = [t for t in raw_tags if t in ALLOWED_EL_TAGS]
        final_tags = _format_tags(valid_tags) if valid_tags else _format_tags(raw_tags)
        is_shout = any(t in LOUD_TAGS for t in valid_tags)
        is_whisper = any(t in WHISPER_TAGS for t in valid_tags)
        return {
            "delivery_style": "shouting" if is_shout else ("whisper" if is_whisper else style),
            "el_tags": final_tags,
            "stability": round(max(0.40, base_stability - 0.08), 2) if is_shout else round(base_stability, 2),
            "shout_boost": is_shout,
            "is_whisper": is_whisper,
            "acoustics": fx,
            "manual_override": True,
            "adjustments": [],
        }

    adjustments: list[str] = []
    filtered: list[str] = []
    equivalent={"authoritative":"confident","intense":"dramatic","awkward":"nervous",
                "thought":"calm","tense":"serious","firm":"confident","low voice":"calm",
                "quick":"rushed","yelling":"shouting","whisper":"whispers","positive":"excited",
                "friendly":"playful","stern":"serious","confused":"curious","neutral":"casual"}
    for t in raw_tags:
        mapped=equivalent.get(t,t)
        if mapped in ALLOWED_EL_TAGS:
            filtered.append(mapped)
        else:
            adjustments.append("unknown_tag:"+t)
    if an and style=="normal" and not is_plain_q and not ("!" in src) and rel_db is not None and rel_db<5.5 and any(t in LOUD_TAGS for t in filtered):
        filtered=[t for t in filtered if t not in LOUD_TAGS and t!="angry"] or ["serious"]
        adjustments.append("unconfirmed_shout")
    if style=="projecting" and not any(t in LOUD_TAGS for t in filtered) and "!" in src:
        filtered=[t for t in filtered if t not in {"calm","casual"}]
        if "urgent" not in filtered:
            filtered.append("urgent")

    # 1) Uzoq masofada (cinema_far) avtomatik pichirlash/softly ni taqiqlash (haqiqiy pichirlash bo'lmasa!)
    if is_far and style != "whisper":
        before = list(filtered)
        filtered = [t for t in filtered if t not in WHISPER_TAGS and t not in SOFT_TAGS]
        if len(filtered) != len(before):
            adjustments.append("removed_whisper_soft_on_far_distance")

    # 2) Normal/baland nutqda sun'iy pichirlash yoki nafasli [softly] ni olib tashlash
    if style != "whisper":
        before = list(filtered)
        filtered = [t for t in filtered if t not in WHISPER_TAGS and t not in SOFT_TAGS]
        if len(filtered) != len(before):
            adjustments.append("removed_whisper_soft_on_normal_voice")

    # 3) Past ovozda baqiriq teglarini olib tashlash
    if style in ("whisper", "calm") or (rel_db is not None and float(rel_db) < -2.0):
        before = list(filtered)
        filtered = [t for t in filtered if t not in LOUD_TAGS]
        if len(filtered) != len(before):
            adjustments.append("removed_loud_on_quiet_voice")

    # 4) Oddiy savol ('?') haqiqiy baqiriq bo'lmasa [shouting]/[angry] dan tozalanadi, lekin majburan [curious] qilinmaydi!
    if is_plain_q and style != "shouting" and not (analysis is None and not an and "shouting" in raw_tags and "angry" not in raw_tags):
        before = list(filtered)
        filtered = [t for t in filtered if t not in LOUD_TAGS and t != "angry"]
        if len(filtered) != len(before):
            adjustments.append("cleaned_plain_question_no_forced_curious")

    # 5) Ziddiyatli teglarni (masalan [whispers] + [shouting] birga) bartaraf etish
    has_loud = any(t in LOUD_TAGS for t in filtered)
    has_whisp = any(t in WHISPER_TAGS for t in filtered)
    if has_loud and has_whisp:
        if style == "whisper":
            filtered = [t for t in filtered if t not in LOUD_TAGS]
        else:
            filtered = [t for t in filtered if t not in WHISPER_TAGS]
        adjustments.append("resolved_conflicting_tags")

    # 6) Agar haqiqiy pichirlash tasdiqlangan bo'lsa, teg qo'shish
    if style == "whisper" and not any(t in WHISPER_TAGS for t in filtered):
        filtered.insert(0, "whispers")
        adjustments.append("added_confirmed_whisper")

    # 6.5) Qisqa replikalarda aspiratsiyalangan/nafasli teglarning ('sighs', 'softly', mo'rt 'Ha?' da 'curious'/'nervous')
    # ovozsiz 'hhh' nafasga aylanib qolishini oldini olish (haqiqiy tasdiqlangan pichirlash bundan mustasno)
    line_dur = None
    if line.get("start") is not None and line.get("end") is not None:
        line_dur = max(0.0, float(line["end"]) - float(line["start"]))
    if style != "whisper" and is_short_reply_text(uz or src, line_dur):
        before = list(filtered)
        filtered = [t for t in filtered if t not in ASPIRATED_SHORT_TAGS]
        if len(filtered) != len(before):
            adjustments.append("prevented_aspirated_tag_on_short_reply")
        if is_fragile_aspirate_reply(uz):
            before_f = list(filtered)
            filtered = [t for t in filtered if t not in FRAGILE_SHORT_TAGS]
            if len(filtered) != len(before_f):
                adjustments.append("prevented_fragile_tag_on_short_reply")

    # 7) Bo'sh qolsa neytral teg (hech qachon "?" sabab majburan [curious] emas)
    if not filtered:
        if style == "projecting":
            filtered = ["urgent"]
        elif style == "calm":
            filtered = ["calm"]
        elif style == "shouting":
            filtered = ["shouting"]
        else:
            filtered = ["casual"]

    # Ikki karra kuchaytirishni oldini olish:
    # Agar matn allaqachon ALL CAPS yoki '!!' bo'lsa va [shouting] tegi bor bo'lsa, stability ni yumshoq tutamiz
    is_shout = any(t in LOUD_TAGS for t in filtered) or style == "shouting"
    is_whisper = any(t in WHISPER_TAGS for t in filtered) or style == "whisper"
    letters = [c for c in uz if c.isalpha()]
    all_caps = len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) >= 0.8
    stab_drop = 0.05 if (is_shout and all_caps) else (0.08 if is_shout else 0.0)
    final_stab = round(max(0.40, base_stability - stab_drop), 2)

    return {
        "delivery_style": "shouting" if is_shout else ("whisper" if is_whisper else style),
        "el_tags": _format_tags(filtered[:2]),  # ko'pi bilan 2 ta teg (ortiqcha stacking yo'q)
        "stability": final_stab,
        "shout_boost": bool(is_shout and (rel_db is None or float(rel_db) >= -1.5)),
        "is_whisper": is_whisper,
        "acoustics": fx,
        "manual_override": False,
        "adjustments": adjustments,
    }


def detect_missing_vocal_content(
    tts_wav_or_y: Path | np.ndarray,
    sr: int | None = None,
    *,
    expected_text: str = "",
    delivery_style: str = "normal",
    speaker_baseline_feats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sintez qilingan (SYNTH) WAV ichida haqiqiy ovozli (vokal/unli) nutq borligini 100% oflayn tekshiradi.
    Juda qisqa javoblar (<0.28s) va faqat nafas ('hhh'/shivir) chiqqan qisqa replikalarni ham ushlaydi!
    Hech qachon pullik qayta urinish qilmaydi — faqat aniq ko'rik hisoboti beradi."""
    if isinstance(tts_wav_or_y, (str, Path)):
        p = Path(tts_wav_or_y)
        if not p.exists():
            return {
                "ok": False, "code": "MISSING_WAV", "severity": "error",
                "reason": "WAV fayl topilmadi", "metrics": {}, "recommendation": "Audio mavjudligini tekshiring.",
            }
        try:
            y, sr_val = sf.read(str(p), dtype="float32")
        except Exception as e:
            return {
                "ok": False, "code": "BROKEN_WAV", "severity": "error",
                "reason": f"WAV o'qib bo'lmadi: {e}", "metrics": {}, "recommendation": "Buzilgan WAV ni tekshiring.",
            }
    else:
        y = np.asarray(tts_wav_or_y, dtype=np.float32)
        sr_val = int(sr or 24000)

    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    dur = len(y) / max(1, sr_val)

    if len(y) < int(sr_val * 0.04) or not np.isfinite(y).all():
        return {
            "ok": False, "code": "SILENT_OR_EMPTY", "severity": "error",
            "reason": f"SYNTH audio bo'sh yoki juda qisqa ({dur:.3f}s)",
            "metrics": {"dur": round(dur, 3), "active_sec": 0.0, "voiced_sec": 0.0, "active_rms_db": -90.0},
            "recommendation": "Matn/tegni tekshiring (avtomatik pullik qayta urinish qilinmaydi).",
        }

    # 20ms oyna, 10ms qadam — qisqa javoblarni ham aniq ko'rish uchun
    fl = max(64, int(sr_val * 0.020))
    hop = max(32, int(sr_val * 0.010))
    if len(y) < fl:
        y = np.pad(y, (0, fl - len(y)))
    nf = 1 + max(0, (len(y) - fl) // hop)
    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    frames = y[idx]
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(np.maximum(f_rms, 1e-6))

    p95 = float(np.percentile(f_db, 95))
    active_mask = f_db >= max(p95 - 22.0, -48.0)
    active_n = int(np.sum(active_mask))
    active_sec = active_n * hop / float(sr_val)

    if active_n == 0 or p95 < -50.0 or active_sec < 0.03:
        return {
            "ok": False, "code": "SILENT_OR_EMPTY", "severity": "error",
            "reason": f"SYNTH audioda faol nutq topilmadi (p95={p95:.1f} dB, active={active_sec:.3f}s).",
            "metrics": {
                "dur": round(dur, 3), "active_sec": round(active_sec, 3), "voiced_sec": 0.0,
                "active_rms_db": round(p95, 2), "voiced_ratio": 0.0, "breathiness": 0.0, "spectral_flatness": 1.0,
            },
            "recommendation": "Matn/tegni ko'rib chiqing va faqat tasdiqlangach qayta yarating.",
        }

    act_frames = frames[active_mask]
    act_rms = float(np.sqrt(np.mean(f_rms[active_mask] ** 2) + 1e-12))
    active_rms_db = 20.0 * math.log10(max(act_rms, 1e-6))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(act_frames), axis=1))))

    n_fft = 1024 if sr_val >= 16000 else 512
    win = np.hanning(min(fl, n_fft)).astype(np.float32)
    pad_frames = act_frames[:, : len(win)] * win[None, :]
    spec = np.abs(np.fft.rfft(pad_frames, n=n_fft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr_val)
    mean_p = spec.mean(axis=0) + 1e-12

    low_voice_p = float(mean_p[(freqs >= 85) & (freqs <= 700)].sum())
    vowel_band_p = float(mean_p[(freqs >= 100) & (freqs <= 1600)].sum())
    high_breath_p = float(mean_p[(freqs >= 2400) & (freqs <= 7500)].sum())
    aspiration_band_p = float(mean_p[(freqs >= 1600) & (freqs <= 7500)].sum())
    breathiness = high_breath_p / max(low_voice_p + high_breath_p, 1e-9)
    aspiration_ratio = aspiration_band_p / max(vowel_band_p + aspiration_band_p, 1e-9)

    # Spektral tekislik (Wiener entropy): toza nafas/shovqin 'hhh' yuqori (>=0.25), unli/vokal past (<0.12)
    speech_p = mean_p[(freqs >= 100) & (freqs <= 6000)]
    geom_mean = float(np.exp(np.mean(np.log(np.maximum(speech_p, 1e-12)))))
    arith_mean = float(np.mean(speech_p)) + 1e-12
    spectral_flatness = geom_mean / arith_mean

    # Har bir faol kadrda haqiqiy garmonik/periodik ovoz borligini o'lchash (nafasli shovqin periodik emas!)
    min_lag = max(1, int(sr_val / 440.0))
    max_lag = min(fl - 2, int(sr_val / 65.0))
    voiced_cnt = 0
    if max_lag > min_lag + 2:
        for fi_idx, fr in enumerate(act_frames):
            fr0 = fr - float(fr.mean())
            e0 = float(np.dot(fr0, fr0))
            if e0 < 1e-8:
                continue
            ac = np.correlate(fr0, fr0, mode="full")[len(fr0) - 1 :]
            pk_v = float(np.max(ac[min_lag:max_lag]) / e0)
            # Kadr ichida past-o'rta unli energiyasi ham yetarli bo'lishi kerak
            fr_sp = spec[fi_idx]
            fr_vow = float(fr_sp[(freqs >= 100) & (freqs <= 1600)].sum())
            fr_asp = float(fr_sp[(freqs >= 2400) & (freqs <= 7500)].sum())
            if pk_v >= 0.44 and fr_vow >= fr_asp * 0.55:
                voiced_cnt += 1
    voiced_ratio = voiced_cnt / max(1, active_n)
    voiced_sec = voiced_cnt * hop / float(sr_val)

    metrics = {
        "dur": round(dur, 3),
        "active_sec": round(active_sec, 3),
        "voiced_sec": round(voiced_sec, 3),
        "voiced_ratio": round(voiced_ratio, 3),
        "active_rms_db": round(active_rms_db, 2),
        "breathiness": round(breathiness, 3),
        "aspiration_ratio": round(aspiration_ratio, 3),
        "spectral_flatness": round(spectral_flatness, 3),
        "zcr": round(zcr, 4),
    }

    want_style = str(delivery_style or "normal").strip().lower()
    base_breath = float((speaker_baseline_feats or {}).get("breathiness", 0.22))
    is_short = is_short_reply_text(expected_text, dur)
    alpha_len = sum(ch.isalpha() for ch in re.sub(r"\[[^\]]+\]", "", str(expected_text or "")))

    # 1) Faqat nafas ('hhh' / shivir / puflash) bo'lib qolgan qator (ayniqsa qisqa javoblar!)
    # Ko'p bo'g'inli aniq so'zlarda (masalan 'k/ch/s' frikativli) yuqori ZCR bilan birga
    # yetarli davomli ovozlilik (voiced_sec >= 0.12) va past breathiness bo'lsa false-positive qilmaymiz.
    spectral_breathy = (
        breathiness >= max(0.32, base_breath + 0.14)
        or spectral_flatness >= 0.24
        or aspiration_ratio >= 0.68
    )
    breathy_sig = spectral_breathy or zcr >= 0.15
    is_breath_only = (
        (breathy_sig and (voiced_sec < 0.08 or (voiced_ratio < 0.24 and voiced_sec < 0.12)))
        or (spectral_breathy and voiced_ratio < 0.14)
    )
    if want_style != "whisper" and is_breath_only:
        return {
            "ok": False,
            "code": "BREATH_ONLY_REPLY",
            "severity": "error",
            "reason": (
                f"SYNTH audio faqat nafas/aspiratsiyadek chiqqan ('hhh'): voiced={voiced_sec:.3f}s "
                f"({voiced_ratio:.0%}), breathiness={breathiness:.2f}, flatness={spectral_flatness:.2f}."
            ),
            "metrics": metrics,
            "recommendation": (
                "Qisqa javob matnini aniq undoshli shaklga (masalan murojaatda 'Labbay?') va tegini '[casual]' ga "
                "almashtiring; ko'r-ko'rona pullik qayta urinish qilmang."
            ),
        }

    # 2) Umuman vokal/unli yadrosi yo'q (shovqin, klik, pufak yoki bo'g'iq tovush)
    if voiced_sec < 0.045 and voiced_ratio < 0.18:
        if want_style != "whisper" or active_sec < 0.10:
            return {
                "ok": False,
                "code": "NO_VOCAL_CONTENT",
                "severity": "error",
                "reason": (
                    f"SYNTH audioda ovozli nutq (unli yadro) topilmadi: voiced={voiced_sec:.3f}s "
                    f"({voiced_ratio:.0%}), active={active_sec:.3f}s, rms={active_rms_db:.1f} dB."
                ),
                "metrics": metrics,
                "recommendation": "Relizdan oldin tinglab tekshiring, matn/tegni tuzatib qo'lda tasdiqlang.",
            }

    # 3) Qisqa javobda vokal yadro juda zaif/bo'g'iq chiqqan bo'lsa ogohlantirish
    if want_style != "whisper" and is_short and alpha_len >= 2 and voiced_sec < 0.075 and (
        active_rms_db < -34.0 or spectral_flatness >= 0.20 or aspiration_ratio >= 0.58
    ):
        return {
            "ok": False,
            "code": "WEAK_SHORT_VOCAL",
            "severity": "warn",
            "reason": (
                f"Qisqa javob juda kuchsiz/nafasli chiqqan: voiced={voiced_sec:.3f}s, "
                f"rms={active_rms_db:.1f} dB, aspiration={aspiration_ratio:.2f}."
            ),
            "metrics": metrics,
            "recommendation": "Relizdan oldin tinglang; kerak bo'lsa matnni aniqroq shaklga va tegini '[casual]' ga o'tkazing.",
        }

    return {"ok": True, "code": None, "severity": "ok", "reason": "Vokal nutq aniq mavjud", "metrics": metrics, "recommendation": ""}


def verify_tts_delivery(
    tts_wav: Path,
    planned: dict[str, Any],
    speaker_baseline_feats: dict[str, Any] | None = None,
    *,
    expected_text: str = "",
) -> dict[str, Any]:
    """TTS'dan keyin haqiqiy WAV ijrosini va vokal mazmunini tekshiradi (0 kredit, oflayn).
    Past miks balandligi bilan nafasli pichirlashni ajratadi, shuningdek qisqa (<0.28s) javoblarda ham
    ovozsiz/faqat-nafas ('hhh') chiqishni ushlaydi. Hech qachon pullik take yaratmaydi."""
    if not tts_wav.exists():
        return {"status": "uncertain", "reason": "WAV fayl topilmadi", "source_of_issue": "missing_wav"}

    try:
        y, sr = sf.read(str(tts_wav), dtype="float32")
    except Exception as e:
        return {"status": "uncertain", "reason": f"WAV o'qib bo'lmadi: {e}", "source_of_issue": "io_error"}

    want_style = str(planned.get("delivery_style") or "normal")
    vocal = detect_missing_vocal_content(
        y, sr, expected_text=expected_text, delivery_style=want_style, speaker_baseline_feats=speaker_baseline_feats,
    )
    f = extract_segment_acoustic_features(y, sr)
    if not vocal["ok"]:
        return {
            "status": "mismatch",
            "source_of_issue": vocal["code"] or "missing_vocal_content",
            "vocal_code": vocal["code"],
            "reason": vocal["reason"],
            "recommendation": vocal["recommendation"],
            "features": f,
            "vocal_metrics": vocal["metrics"],
        }

    if f["evidence_quality"] == "low":
        return {"status": "uncertain", "reason": "Bo'lak juda qisqa (<0.28s), ijro uslubini ishonchli baholab bo'lmaydi", "features": f, "vocal_metrics": vocal["metrics"]}

    base_breath = float((speaker_baseline_feats or {}).get("breathiness", 0.22))
    base_voiced = float((speaker_baseline_feats or {}).get("voiced_ratio", 0.55))

    wav_is_breathy_whisper = (f["breathiness"] >= max(0.42, base_breath + 0.16)) and (f["voiced_ratio"] <= max(0.32, base_voiced - 0.18))

    if want_style in ("normal", "projecting", "shouting") and wav_is_breathy_whisper:
        return {
            "status": "mismatch",
            "source_of_issue": "tts_delivery",
            "reason": f"Rejalashtirilgan uslub '{want_style}', lekin TTS WAV nafasli pichirlashdek chiqqan (breathiness={f['breathiness']:.2f}, voiced={f['voiced_ratio']:.2f}).",
            "features": f,
            "vocal_metrics": vocal["metrics"],
        }
    if want_style == "whisper" and f["voiced_ratio"] >= 0.72 and f["breathiness"] < 0.20:
        return {
            "status": "mismatch",
            "source_of_issue": "tts_delivery",
            "reason": f"Rejalashtirilgan uslub 'whisper', lekin TTS WAV to'liq jarangdor oddiy nutqdek chiqqan (voiced={f['voiced_ratio']:.2f}).",
            "features": f,
            "vocal_metrics": vocal["metrics"],
        }

    return {"status": "ok", "source_of_issue": None, "reason": "TTS ijrosi rejaga mos", "features": f, "vocal_metrics": vocal["metrics"]}
