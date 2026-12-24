#!/usr/bin/env python3
"""
reaction_layers.py — Olomon, kulgi, nafas, qarsak va jang reaksiyalarini
qatlamli (layered) va oynali (windowed) tahlil orqali saqlash moduli.

Eski `dub.py` muammosini (qattiq -28 dB va max 1.25s kesish) hal qiladi:
  - Asl nutq (`orig_speech`) va yangi TTS (`placed_tts`) maskalarini alohida yuritadi.
  - 1.25s dan uzun bo'laklarni kichik oynalarda tahlil qilib, manba tilidagi so'zlarsiz
    (ASR word timestamps + audio_event + spektral baho) kulgi/hayqiriq/jang zo'riqishini saqlaydi.
  - Allaqachon `no_vocals.wav` fon trekida bor tovushni ikki marta qo'shmaydi.
  - Har nomzod oraliq uchun to'liq qarorlar hisoboti (`reactions_report.json`) chiqaradi.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

# ASR audio_event nomlari — ishonchli so'zsiz reaksiyalar
NONVERBAL_EVENT_RE = re.compile(
    r"(laugh|chuckle|giggle|gasp|sigh|groan|grunt|scream|yell|cheer|applause|clap|pant|breath|sob|cry|cough|snort|crowd|whoop)",
    flags=re.I,
)
# So'zli musiqa/radio/TV/hikoyachi belgilari — reaksiya deb OLMASLIGIMIZ kerak
NON_REACTION_EVENT_RE = re.compile(r"(music|singing|song|radio|tv|announcer|narrator)", flags=re.I)


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, 1e-6))


def _load_asr_word_spans(work_dir: Path) -> tuple[list[tuple[float, float, str]], list[tuple[float, float, str]]]:
    """02_asr/scribe.json dan (word_spans, audio_event_spans) ni o'qiydi."""
    asr_p = work_dir / "02_asr" / "scribe.json"
    if not asr_p.exists():
        return [], []
    try:
        data = json.loads(asr_p.read_text(encoding="utf-8"))
    except Exception:
        return [], []
    words: list[tuple[float, float, str]] = []
    events: list[tuple[float, float, str]] = []
    for w in data.get("words", []):
        if not isinstance(w, dict):
            continue
        st = float(w.get("start", 0.0))
        en = float(w.get("end", st))
        txt = str(w.get("text", "")).strip()
        wtype = str(w.get("type", "word")).lower()
        if wtype == "audio_event" or (txt.startswith("(") and txt.endswith(")")):
            events.append((st, en, txt))
        elif wtype == "word" and re.search(r"\w", txt):
            words.append((st, en, txt))
    return words, events


def _window_spectral_stats(seg: np.ndarray, sr: int) -> dict[str, float]:
    """Kichik oynaning nutq vs so'zsiz reaksiya ehtimolini baholovchi spektral ko'rsatkichlar."""
    if len(seg) < int(sr * 0.06):
        return {"rms_db": -90.0, "flatness": 1.0, "speech_band_ratio": 0.0, "zcr": 0.0}
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))))
    n_fft = min(2048, 1 << (len(seg) - 1).bit_length())
    win = np.hanning(min(len(seg), n_fft)).astype(np.float32)
    spec = np.abs(np.fft.rfft(seg[: len(win)] * win, n=n_fft)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    geo = float(np.exp(np.mean(np.log(spec))))
    arith = float(np.mean(spec))
    flatness = geo / max(arith, 1e-12)
    sp_band = float(spec[(freqs >= 250) & (freqs <= 3200)].sum() / max(float(spec.sum()), 1e-12))
    return {
        "rms_db": round(rms_db, 1),
        "flatness": round(flatness, 3),
        "speech_band_ratio": round(sp_band, 3),
        "zcr": round(zcr, 4),
    }


def crowd_features(y, sr):
    # Inspect all 50 ms frames. A diffuse crowd has many simultaneous peaks,
    # unlike a single dominant vowel. This is a heuristic, not a word detector.
    size = int(.05*sr)
    n = len(y)//size
    if n < 4:
        return {"diffuse":0., "spread_db":0., "entropy":0.}
    frames = y[:n*size].reshape(n,size)
    spec = np.abs(np.fft.rfft(frames*np.hanning(size),axis=1)[:,4:200])**2
    prob = spec/(spec.sum(axis=1,keepdims=True)+1e-12)
    h = -(prob*np.log2(prob+1e-12)).sum(axis=1)
    levels = _db(np.sqrt((frames**2).mean(axis=1)+1e-12))
    return {"diffuse":round(float(np.mean((h>4.4) & (prob.max(axis=1)<.25))),3),
            "spread_db":round(float(np.std(levels)),2),"entropy":round(float(h.mean()),2)}


def _compute_dynamic_crowd_duck_frames(
    n_samples: int,
    sr: int,
    placed_spans: list[tuple[float, float, str]],
    dialog: np.ndarray | None,
    nv_crowd: np.ndarray,
    *,
    dialog_base_db: float = -20.0,
    max_duck_db: float = -9.0,
    attack_s: float = 0.035,
    hold_s: float = 0.030,
    release_s: float = 0.110,
    lookahead_s: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Auto-crowd qatlami uchun silliq attack/hold/release dinamik pasaytirish egri chizig'i (dB).
    - Haqiqiy render qilingan `dialog` faol nutq energiyasi bo'yicha ishlaydi:
      jim dumlarda (`d_db <= dialog_base_db - 16 dB`) ortiqcha duck qilmaydi!
    - Tanaffuslarda 0 dB ga qaytib muhitni saqlaydi; ikki karra duck va pumping yo'q."""
    hop_c = max(1, int(round(0.01 * sr)))  # 10 ms nazorat kadrlari
    nf_c = max(1, (n_samples + hop_c - 1) // hop_c)
    dt = hop_c / float(sr)

    placed_frame = np.zeros(nf_c, dtype=bool)
    for pst, pen, _lid in placed_spans:
        f0 = max(0, int(math.floor((pst - 0.03) / dt)))
        f1 = min(nf_c, int(math.ceil((pen + 0.05) / dt)))
        if f1 > f0:
            placed_frame[f0:f1] = True

    def _frame_rms_db(arr: np.ndarray) -> np.ndarray:
        mono = np.abs(arr).max(axis=1) if arr.ndim == 2 else np.abs(arr)
        pad = nf_c * hop_c - len(mono)
        if pad > 0:
            mono = np.pad(mono, (0, pad))
        rms = np.sqrt((mono[: nf_c * hop_c].reshape(nf_c, hop_c) ** 2).mean(axis=1) + 1e-12)
        return _db(rms)

    has_dialog = dialog is not None and len(dialog) == n_samples and float(np.max(np.abs(dialog))) > 1e-5
    if has_dialog:
        d_db = _frame_rms_db(dialog)
        active_floor_db = float(dialog_base_db) - 16.0
        # Faqat haqiqiy faol nutq energiyasi duck uyg'otadi — jim dumlar / reverb qoldiqlari ortiqcha duck bo'lmaydi!
        d_act = np.clip((d_db - active_floor_db) / 14.0, 0.0, 1.0)
        active_frame = d_db > active_floor_db
        raw_act = np.where(placed_frame, d_act, d_act * 0.85)
    else:
        active_frame = placed_frame.copy()
        raw_act = placed_frame.astype(np.float64)

    # Lookahead (faol nutq boshlanishidan 30ms oldin silliq kirish)
    la_f = max(0, int(round(lookahead_s / dt)))
    if la_f > 0 and nf_c > la_f:
        padded = np.pad(raw_act, (0, la_f), mode="edge")
        la_act = raw_act.copy()
        for off in range(1, la_f + 1):
            la_act = np.maximum(la_act, padded[off : off + nf_c])
    else:
        la_act = raw_act

    # Hold (60ms — so'zlar orasidagi mikro-pauzalarda pumping bo'lmasligi uchun)
    hold_f = max(0, int(round(hold_s / dt)))
    if hold_f > 0 and nf_c > hold_f:
        padded_h = np.pad(la_act, (hold_f, 0), mode="edge")
        held = la_act.copy()
        for off in range(1, hold_f + 1):
            held = np.maximum(held, padded_h[hold_f - off : hold_f - off + nf_c])
    else:
        held = la_act

    # Asimmetrik 1-qutbli silliq attack/release ergashuvchi
    alpha_atk = 1.0 - math.exp(-dt / max(0.005, float(attack_s)))
    alpha_rel = 1.0 - math.exp(-dt / max(0.020, float(release_s)))
    env = np.zeros(nf_c, dtype=np.float64)
    cur = 0.0
    for k in range(nf_c):
        tgt = float(held[k])
        cur += (alpha_atk if tgt > cur else alpha_rel) * (tgt - cur)
        env[k] = cur

    # Zaruratga qarab chuqurlik: olomon allaqachon juda past (<-44 dB) bo'lsa kamroq, baland bo'lsa to'liq pasaytirish
    c_db = _frame_rms_db(nv_crowd)
    need = np.clip((c_db - (-44.0)) / 14.0, 0.35, 1.0)
    duck_db_frames = -abs(float(max_duck_db)) * env * need
    return duck_db_frames, placed_frame, active_frame, hop_c


def extract_layered_reactions(
    voc: np.ndarray,
    bg: np.ndarray,
    sr: int,
    lines: list[dict[str, Any]],
    manual_nonverbal: list[dict[str, Any]],
    work_dir: Path,
    nonverbal_db: float = -3.0,
    duck_under_dialog_db: float = -9.0,
    *,
    fit_lines: list[dict[str, Any]] | None = None,
    dialog: np.ndarray | None = None,
    dialog_base_db: float = -20.0,
    dynamic_crowd_duck: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Qatlamli reaksiya ajratish va hisobot yaratish.
    Qaytaradi: (nv_audio_stereo, candidates_report).

    - Manba nutqi bloki (`orig_speech` + `asr_word_mask`) o'zgarishsiz qat'iy saqlanadi.
    - Manual `reaction_edits` / `manual_nonverbal` alohida buferda yuritiladi (hech qachon auto duck tegmaydi).
    - `dynamic_crowd_duck=True` da faqat auto `possible_crowd` qatlami haqiqiy `fit.placed` + `dialog`
      aktivligi bo'yicha yumshoq attack/hold/release bilan BIR MARTA dinamik pasaytiriladi."""
    n = len(bg)
    vmono = voc.mean(1) if voc.ndim == 2 else voc
    bmono = bg.mean(1) if bg.ndim == 2 else bg
    nv_manual = np.zeros_like(bg, dtype=np.float64)
    nv_events = np.zeros_like(bg, dtype=np.float64)
    nv_crowd = np.zeros_like(bg, dtype=np.float64)
    nv_mask = np.zeros(n, dtype=bool)
    base_gain = 10.0 ** (nonverbal_db / 20.0)
    duck_gain = 10.0 ** ((nonverbal_db + duck_under_dialog_db) / 20.0)
    report: list[dict[str, Any]] = []

    # 1) Qo'lda belgilangan nonverbal qatlam har doim ustuvor (auto dynamic duck hech qachon tegmaydi)!
    edit_path = work_dir / "reaction_edits.json"
    edits = json.loads(edit_path.read_text()) if edit_path.exists() else {}
    for r in [*edits.values(), *manual_nonverbal]:
        ms = max(0, int(float(r["start"]) * sr))
        me = min(n, int(float(r["end"]) * sr))
        if me <= ms:
            continue
        if r.get("mute"):
            nv_mask[ms:me] = True
            report.append({
                "start": round(float(r["start"]), 3), "end": round(float(r["end"]), 3),
                "kind": "manual_nonverbal", "confidence": 1.0, "decision": "dropped",
                "reason": "Foydalanuvchi tomonidan mute qilingan", "gain_db": -99.0,
            })
            continue
        s0, e0 = ms, me
        w = np.ones(e0 - s0)
        f = min(int(0.04 * sr), len(w) // 2)
        if f > 1:
            w[:f] = np.linspace(0, 1, f)
            w[-f:] = np.linspace(1, 0, f)
        g_db = float(r.get("gain_db", nonverbal_db))
        g = 10.0 ** (g_db / 20.0)
        seg = voc[s0:e0] if voc.ndim == 2 else np.stack([voc[s0:e0], voc[s0:e0]], axis=1)
        nv_manual[s0:e0] += seg * (w * ~nv_mask[s0:e0])[:, None] * g
        nv_mask[s0:e0] = True
        report.append({
            "start": round(s0 / sr, 3), "end": round(e0 / sr, 3),
            "kind": "manual_nonverbal", "confidence": 1.0, "decision": "kept",
            "reason": "Qo'lda belgilangan nonverbal oraliq", "gain_db": round(g_db, 1),
        })

    # 2) Asl nutq maskasi (orig_speech) va yangi TTS joylashuvi (placed_tts — haqiqiy fit.placed dan!)
    orig_speech = np.zeros(n, dtype=bool)
    placed_tts = np.zeros(n, dtype=bool)
    placed_spans: list[tuple[float, float, str]] = []
    for l in lines:
        ost = float(l.get("orig_start") if l.get("orig_start") is not None else l.get("start", 0.0))
        oen = float(l.get("orig_end") if l.get("orig_end") is not None else l.get("end", ost))
        orig_speech[max(0, int((ost - 0.08) * sr)) : min(n, int((oen + 0.08) * sr))] = True
        if fit_lines is None and l.get("placed_start") is not None and l.get("placed_end") is not None:
            pst, pen = float(l["placed_start"]), float(l["placed_end"])
            if pen > pst:
                placed_spans.append((pst, pen, str(l.get("id", ""))))
    if fit_lines is not None:
        for fr in fit_lines:
            pl = fr.get("placed")
            if isinstance(pl, (list, tuple)) and len(pl) >= 2:
                pst, pen = float(pl[0]), float(pl[1])
                if pen > pst:
                    placed_spans.append((pst, pen, str(fr.get("id", ""))))
    for pst, pen, _lid in placed_spans:
        placed_tts[max(0, int((pst - 0.04) * sr)) : min(n, int((pen + 0.04) * sr))] = True

    asr_words, asr_events = _load_asr_word_spans(work_dir)
    # ASR'da aniq so'z topilgan vaqtlar — manba tilidagi nutq sifatida qat'iy maskalanadi (leak oldini olish!)
    asr_word_mask = np.zeros(n, dtype=bool)
    for ws, we, _ in asr_words:
        asr_word_mask[max(0, int((ws - 0.06) * sr)) : min(n, int((we + 0.06) * sr))] = True

    # 3) ASR audio_event lar (kulgi, qichqiriq, zo'riqish, qarsak) — 1.25s dan uzun bo'lsa ham saqlanadi!
    for es, ee, etxt in asr_events:
        if NON_REACTION_EVENT_RE.search(etxt):
            nv_mask[max(0, int(es * sr)) : min(n, int(ee * sr))] = True
            report.append({
                "start": round(es, 3), "end": round(ee, 3),
                "kind": "music_or_media_event", "confidence": 0.9, "decision": "dropped",
                "reason": f"Qo'shiq/media hodisasi ({etxt}) reaksiya emas", "gain_db": -99.0,
            })
            continue
        if not NONVERBAL_EVENT_RE.search(etxt):
            continue
        s0, e0 = max(0, int(es * sr)), min(n, int(ee * sr))
        if e0 - s0 < int(0.08 * sr):
            continue
        clean_mask = (~asr_word_mask[s0:e0]) & (~nv_mask[s0:e0]) & (~orig_speech[s0:e0])
        if np.sum(clean_mask) < int(0.08 * sr):
            report.append({
                "start": round(es, 3), "end": round(ee, 3),
                "kind": "mixed", "confidence": 0.5, "decision": "needs_review",
                "reason": f"Hodisa ({etxt}) manba nutqi bilan aralashgan", "gain_db": -99.0,
            })
            continue
        under_tts = bool(np.mean(placed_tts[s0:e0]) > 0.35)
        use_gain = duck_gain if under_tts else base_gain
        use_db = (nonverbal_db + duck_under_dialog_db) if under_tts else nonverbal_db
        w = clean_mask.astype(np.float64)
        win_sm = max(1, int(0.025 * sr))
        if len(w) > win_sm * 2:
            kernel = np.ones(win_sm) / win_sm
            w = np.convolve(w, kernel, mode="same") * clean_mask
        seg = voc[s0:e0] if voc.ndim == 2 else np.stack([voc[s0:e0], voc[s0:e0]], axis=1)
        nv_events[s0:e0] += seg * w[:, None] * use_gain
        nv_mask[s0:e0] |= clean_mask
        report.append({
            "start": round(es, 3), "end": round(ee, 3),
            "kind": "nonverbal_reaction", "event": etxt, "confidence": 0.88,
            "decision": "ducked" if under_tts else "kept",
            "reason": f"ASR hodisasi ({etxt}) toza saqlandi" + (" (dialog ostida pasaytirildi)" if under_tts else ""),
            "gain_db": round(use_db, 1),
        })

    # 4) Bo'shliqlardagi qolgan nomzodlarni oynali (windowed) tahlil qilish
    hop = int(sr * 0.02)
    nf = n // hop
    if nf < 5:
        return nv_manual + nv_events, report

    v_rms = np.sqrt((vmono[: nf * hop].reshape(nf, hop) ** 2).mean(1) + 1e-12)
    b_rms = np.sqrt((bmono[: nf * hop].reshape(nf, hop) ** 2).mean(1) + 1e-12)
    v_db = _db(v_rms)
    p95 = float(np.percentile(v_db, 95))
    v_thresh = max(p95 - 22.0, -44.0)

    blocked = (
        orig_speech[: nf * hop].reshape(nf, hop).any(1)
        | asr_word_mask[: nf * hop].reshape(nf, hop).any(1)
        | nv_mask[: nf * hop].reshape(nf, hop).any(1)
    )
    cand_frames = (v_db > v_thresh) & (~blocked)

    raw_spans: list[list[float]] = []
    st_f = None
    for fi, flg in enumerate(np.append(cand_frames, False)):
        if flg and st_f is None:
            st_f = fi
        elif not flg and st_f is not None:
            raw_spans.append([st_f * 0.02, fi * 0.02])
            st_f = None

    merged: list[list[float]] = []
    for s_t, e_t in raw_spans:
        if merged and s_t - merged[-1][1] <= 0.2 and not blocked[round(merged[-1][1] / 0.02) : round(s_t / 0.02)].any():
            merged[-1][1] = e_t
        else:
            merged.append([s_t, e_t])

    crowd_entries: list[tuple[int, float, float, int, int, float]] = []
    base_crowd_db = float(nonverbal_db) - 4.0

    for s_t, e_t in merged:
        dur = e_t - s_t
        if dur < 0.12:
            continue
        sub_windows: list[tuple[float, float]] = []
        if dur <= 1.4:
            sub_windows.append((s_t, e_t))
        else:
            cur = s_t
            while cur < e_t - 0.12:
                nxt = min(e_t, cur + 1.0)
                sub_windows.append((cur, nxt))
                cur = nxt

        for ws, we in sub_windows:
            s0, e0 = max(0, int(ws * sr)), min(n, int(we * sr))
            seg_m = vmono[s0:e0]
            bg_m = bmono[s0:e0]
            if len(seg_m) < int(0.10 * sr):
                continue

            v_e = float(np.sqrt(np.mean(seg_m ** 2) + 1e-12))
            b_e = float(np.sqrt(np.mean(bg_m ** 2) + 1e-12))
            corr = abs(float(np.mean(seg_m * bg_m))) / (v_e * b_e + 1e-12)
            if b_e > v_e * 1.2 and corr > 0.67:
                report.append({
                    "start": round(ws, 3), "end": round(we, 3),
                    "kind": "bgm_sfx", "confidence": 0.78, "decision": "dropped",
                    "reason": "Tovush allaqachon fon (no_vocals) trekida mavjud — ikki marta qo'shilmadi",
                    "gain_db": -99.0,
                })
                continue

            stats = _window_spectral_stats(seg_m, sr)
            stats.update(crowd_features(seg_m, sr))
            diffuse = (
                stats["diffuse"] >= 0.50
                and stats["entropy"] >= 4.4
                and stats["rms_db"] > -39
                and stats["spread_db"] < 9.0
            )
            falling = v_e > 2.5 * (np.mean(seg_m[len(seg_m) * 2 // 3 :] ** 2) + 1e-12) ** 0.5
            if not diffuse or not asr_words or (falling and stats["rms_db"] < -30):
                report.append({
                    "start": round(ws, 3), "end": round(we, 3),
                    "kind": "uncertain", "confidence": 0.45, "decision": "needs_review",
                    "reason": "Nutq yoki yakka ovoz bo‘lishi mumkin. Eshitib tasdiqlang.",
                    "gain_db": -99.0,
                    "stats": stats,
                })
                continue

            # Dinamik rejimda olomon asosiy darajada yoziladi (bir marta dinamik duck qilinadi — ikki karra duck yo'q!)
            if dynamic_crowd_duck:
                use_db = base_crowd_db
                under_tts = False
            else:
                under_tts = bool(np.mean(placed_tts[s0:e0]) > 0.35)
                use_db = base_crowd_db + (duck_under_dialog_db if under_tts else 0.0)
            use_gain = 10.0 ** (use_db / 20.0)
            w = np.ones(e0 - s0)
            f = min(int(0.09 * sr), len(w) // 2)
            if f > 1:
                w[:f] = np.linspace(0, 1, f)
                w[-f:] = np.linspace(1, 0, f)
            seg2 = voc[s0:e0] if voc.ndim == 2 else np.stack([voc[s0:e0], voc[s0:e0]], axis=1)
            valid = ~(orig_speech[s0:e0] | asr_word_mask[s0:e0] | nv_mask[s0:e0])
            if (
                len(report) > 0
                and report[-1]["decision"] in ("kept", "ducked")
                and report[-1].get("kind") == "possible_crowd"
                and abs(report[-1]["end"] - ws) < 0.001
                and s0 >= f
                and f > 1
            ):
                old_gain = 10.0 ** (float(report[-1].get("base_gain_db", report[-1]["gain_db"])) / 20.0)
                prev_valid = ~(orig_speech[s0 - f : s0] | asr_word_mask[s0 - f : s0])
                prev = voc[s0 - f : s0] if voc.ndim == 2 else np.repeat(voc[s0 - f : s0, None], 2, axis=1)
                nv_crowd[s0 - f : s0] = prev * prev_valid[:, None] * old_gain
                w[:f] = np.linspace(old_gain / use_gain, 1.0, f)
            nv_crowd[s0:e0] += seg2 * (w * valid)[:, None] * use_gain
            nv_mask[s0:e0] = True
            ov_lids = [lid for pst, pen, lid in placed_spans if min(we, pen) - max(ws, pst) > 0.01]
            ov_s = round(float(np.mean(placed_tts[s0:e0])) * (we - ws), 3)
            rec = {
                "start": round(ws, 3), "end": round(we, 3),
                "kind": "possible_crowd", "confidence": 0.65,
                "decision": "ducked" if under_tts else "kept",
                "reason": "Ko‘p ovozli fon taxmini, tinglab tekshiring" + (" (dialog ostida pasaytirildi)" if under_tts else ""),
                "base_gain_db": round(base_crowd_db, 1),
                "gain_db": round(use_db, 1),
                "dynamic_duck": bool(dynamic_crowd_duck),
                "dialog_overlap_s": ov_s,
                "overlapping_line_ids": ov_lids,
                "max_duck_db": round(duck_under_dialog_db if under_tts else 0.0, 2),
                "mean_duck_db": round(duck_under_dialog_db if under_tts else 0.0, 2),
                "stats": stats,
            }
            crowd_entries.append((len(report), ws, we, s0, e0, base_crowd_db))
            report.append(rec)

    # 5) Faqat auto-crowd qatlamini yumshoq attack/hold/release bilan BIR MARTA dinamik duck qilish
    if dynamic_crowd_duck and crowd_entries:
        duck_db_frames, placed_frame, active_frame, hop_c = _compute_dynamic_crowd_duck_frames(
            n, sr, placed_spans, dialog, nv_crowd,
            dialog_base_db=dialog_base_db,
            max_duck_db=duck_under_dialog_db,
        )
        frame_centers = (np.arange(len(duck_db_frames), dtype=np.float64) + 0.5) * hop_c
        sample_idx = np.arange(n, dtype=np.float64)
        duck_db_samples = np.interp(sample_idx, frame_centers, duck_db_frames)
        nv_crowd *= (10.0 ** (duck_db_samples / 20.0))[:, None]

        dt_c = hop_c / float(sr)
        for rep_idx, ws, we, s0, e0, b_db in crowd_entries:
            f0 = max(0, int(math.floor(ws / dt_c)))
            f1 = min(len(duck_db_frames), max(f0 + 1, int(math.ceil(we / dt_c))))
            win_duck = duck_db_frames[f0:f1]
            win_act = active_frame[f0:f1]
            max_d = float(np.min(win_duck)) if len(win_duck) else 0.0
            mean_d = float(np.mean(win_duck)) if len(win_duck) else 0.0
            act_ov_s = round(float(np.sum(win_act)) * dt_c, 3)
            pause_mask = ~win_act
            pause_frac = float(np.mean(pause_mask)) if len(win_act) else 0.0
            pause_mean_d = float(np.mean(win_duck[pause_mask])) if np.any(pause_mask) else 0.0
            rec = report[rep_idx]
            is_ducked = bool(act_ov_s >= 0.04 and max_d <= -1.0)
            rec["active_dialog_overlap_s"] = act_ov_s
            rec["decision"] = "ducked" if is_ducked else "kept"
            rec["max_duck_db"] = round(max_d, 2)
            rec["mean_duck_db"] = round(mean_d, 2)
            rec["gain_db"] = round(b_db + mean_d, 1)
            rec["pause_mean_duck_db"] = round(pause_mean_d, 2)
            rec["pause_preserved"] = bool(pause_frac >= 0.25 and pause_mean_d > -2.0)
            rec["reason"] = (
                f"Ko‘p ovozli fon faol dialog ostida dinamik pasaytirildi ({max_d:.1f} dB gacha, faol nutq {act_ov_s:.2f}s)"
                if is_ducked
                else (
                    "Ko‘p ovozli fon jim dumda ortiqcha pasaytirilmasdan saqlandi"
                    if rec["dialog_overlap_s"] > 0.02
                    else "Ko‘p ovozli fon tanaffusda saqlandi"
                )
            )

    return nv_manual + nv_events + nv_crowd, report
