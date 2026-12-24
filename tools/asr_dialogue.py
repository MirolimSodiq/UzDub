#!/usr/bin/env python3
"""
asr_dialogue.py — ASR segmentatsiya, nol/qisqa segmentlarni VAD bilan qayta joylashtirish,
olomon qatorlarini yo'qotmasdan tozalash, o'zbekcha ekran matni (uz) va aytiladigan matn
(tts_text) ni ajratish hamda davomiylik/tezlik budjetini nazorat qilish moduli.
"""
from __future__ import annotations

import array
import math
import re
import wave
from pathlib import Path
from typing import Any

# Mustaqil qisqa javoblar — bularni oldingi/keyingi gapga ko'r-ko'rona qo'shmaslik kerak
STANDALONE_SHORT_RE = re.compile(
    r"^(?:yes|yeah|yep|no|nope|nah|ok|okay|what|who|why|how|hey|hi|stop|wait|go|run|come|please|sorry|thanks|wow|whoa|oh|ah|uh|"
    r"ha|yo'q|yoq|nima|kim|nega|xo'p|xop|to'xta|toxta|ketdik|uzr|rahmat|voy|vov|ey|hey)[.!?…]*$",
    flags=re.I,
)

# Qisqartma unvon/murojaat oxirlari (nuqta bilan tugasa ham gap tugamagan!)
HONORIFIC_END_RE = re.compile(
    r"(?:^|\s)(?:mr|mrs|ms|miss|dr|prof|st|jr|sr|rev|gen|col|lt|sgt|capt|hon|gov|pres|sen|rep|"
    r"janob|xonim|doktor|professor|ustoz)\.$",
    flags=re.I,
)

# So'zsiz hayqiriq/reaksiya matnlari (sun'iy harflarga aylantirmasdan original reaksiya sifatida saqlashga nomzod)
NONLEXICAL_RE = re.compile(
    r"^(?:\[[^\]]+\]|\([^)]+\)|[aeiouo'hmnrgwyf\s\-!?.…]{1,12})$",
    flags=re.I,
)
NONLEXICAL_WORDS = {
    "ah", "ahh", "aah", "oh", "ohh", "ooh", "uh", "ugh", "oof", "ow", "oww",
    "ha", "hah", "haha", "hahaha", "hm", "hmm", "mm", "mhm", "grr", "argh",
    "whoa", "woah", "whew", "phew", "shh", "psst", "huh", "eh", "yay", "yo",
}

UZ_VOWELS = set("aeiouo'AEIOUO'")


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u0400-\u04FF']+", str(text or "").lower())


def _text_similarity(a: str, b: str) -> float:
    wa, wb = set(_norm_words(a)), set(_norm_words(b))
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))


def _scan_local_vad(voc_path: Path, search_start: float, search_end: float) -> list[tuple[float, float, float]]:
    """vocals.wav ichidan berilgan oynadagi faol nutq orolchalarini [(start, end, peak_db)] qaytaradi."""
    if not voc_path.exists() or search_end <= search_start + 0.04:
        return []
    try:
        with wave.open(str(voc_path), "rb") as w:
            if w.getsampwidth() != 2:
                return []
            sr, ch, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
            hop = max(1, int(sr * 0.02))
            s0 = max(0, int(search_start * sr))
            e0 = min(nframes, int(search_end * sr))
            if e0 - s0 < hop * 3:
                return []
            w.setpos(s0)
            raw = w.readframes(e0 - s0)
            samples = array.array("h")
            samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
            step = max(1, ch)
            nf = (len(samples) // step) // hop
            if nf < 3:
                return []
            dbs: list[float] = []
            for fi in range(nf):
                b = fi * hop * step
                e = b + hop * step
                acc = 0.0
                cnt = 0
                for j in range(b, e, step * 4):
                    v = samples[j] / 32768.0
                    acc += v * v
                    cnt += 1
                dbs.append(20.0 * math.log10(max(math.sqrt(acc / max(1, cnt)), 1e-6)))
            peak = max(dbs)
            if peak < -50.0:
                return []
            thr = max(peak - 18.0, -45.0)
            islands: list[list[int]] = []
            cur = None
            for fi, dv in enumerate(dbs):
                if dv >= thr:
                    if cur is None:
                        cur = fi
                elif cur is not None:
                    islands.append([cur, fi])
                    cur = None
            if cur is not None:
                islands.append([cur, nf])
            merged: list[list[int]] = []
            for a_i, b_i in islands:
                if merged and (a_i - merged[-1][1]) * 0.02 <= 0.16:
                    merged[-1][1] = b_i
                else:
                    merged.append([a_i, b_i])
            base_t = s0 / sr
            return [
                (round(base_t + a_i * 0.02, 3), round(base_t + b_i * 0.02, 3), round(max(dbs[a_i:b_i]), 1))
                for a_i, b_i in merged
                if (b_i - a_i) * 0.02 >= 0.08
            ]
    except Exception:
        return []


def clean_and_merge_utts_v2(
    utts: list[dict[str, Any]],
    total_dur: float = 0.0,
    voc_path: Path | None = None,
    scene_cuts: list[float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """ASR qatorlarini xavfsiz tozalash, birlashtirish va nol segmentlarni VAD bilan qayta joylashtirish.
    Qaytaradi: (clean_utts, review_crowd_alts).
    - Bir xil vaqtdagi haqiqiy dublikatlar (matni o'xshash >=0.65) birlashtiriladi.
    - Turli mazmundagi bir vaqtli olomon qatorlari YO'QOTILMAYDI (saqlanadi yoki review_alts ga olinadi).
    - Kadr almashuvi (scene_cuts), mustaqil qisqa javoblar va boshqa spiker ustidan ko'r-ko'rona qo'shilmaydi.
    - 0.00s / <=0.15s segmentlar vocals.wav VAD orqali haqiqiy nutq boshlanishiga qayta joylashtiriladi.
    """
    if not utts:
        return [], []

    cuts = sorted(float(c) for c in (scene_cuts or []))

    def _crosses_scene_cut(t1: float, t2: float) -> bool:
        return any(t1 < c < t2 for c in cuts)

    # 1) Bir xil nuqtaga (<=0.06s) yig'ilgan nol/qisqa qatorlarni tahlil qilish
    deduped: list[dict[str, Any]] = []
    crowd_review_alts: list[dict[str, Any]] = []
    i = 0
    while i < len(utts):
        j = i + 1
        while j < len(utts):
            st_i, en_i = float(utts[i]["start"]), float(utts[i]["end"])
            st_j, en_j = float(utts[j]["start"]), float(utts[j]["end"])
            dur_i, dur_j = en_i - st_i, en_j - st_j
            is_same_point = abs(st_j - st_i) <= 0.06 and st_j <= en_i + 0.02
            is_degenerate = (dur_i <= 0.06 or dur_j <= 0.06)
            if is_same_point and is_degenerate:
                j += 1
            else:
                break
        group = [dict(x) for x in utts[i:j]]
        if len(group) == 1:
            deduped.append(group[0])
        else:
            # Mazmuni bir xil (dublikat) va turli mazmundagi olomon gaplarini ajratamiz
            clusters: list[list[dict[str, Any]]] = []
            for item in group:
                placed = False
                for cl in clusters:
                    if item.get("speaker") == cl[0].get("speaker") and _text_similarity(item.get("text", ""), cl[0].get("text", "")) >= 0.65:
                        cl.append(item)
                        placed = True
                        break
                if not placed:
                    clusters.append([item])

            # Har bir noyob mazmun klasteridan eng yaxshi vakilni olamiz
            reps = [
                max(cl, key=lambda x: (float(x["end"]) - float(x["start"]), len(str(x.get("text", "")))))
                for cl in clusters
            ]
            # Asosiy vakilni deduped ga qo'shamiz; turli mazmundagi boshqa olomon qatorlarini ham yo'qotmaymiz!
            if len(reps) == 1:
                deduped.append(reps[0])
            else:
                for r_idx, rep in enumerate(reps):
                    rep["simultaneous_crowd"] = True
                    rep["crowd_group_size"] = len(reps)
                    if r_idx == 0:
                        deduped.append(rep)
                    else:
                        # Boshqa spiker bo'lsa parallel qator sifatida saqlanadi; bir xil spiker bo'lsa review ga olinadi
                        if rep.get("speaker") != reps[0].get("speaker"):
                            rep["needs_review"] = True
                            deduped.append(rep)
                        else:
                            rep["needs_review"] = True
                            rep["review_reason"] = "Bir xil vaqtda va bir xil spikerda turli mazmundagi olomon qatori"
                            crowd_review_alts.append(rep)
        i = j

    # 2) Bitta spikerning tugallanmagan bo'laklarini ('Did you' + 'see' + 'that?') birlashtirish
    merged: list[dict[str, Any]] = []
    for u in deduped:
        if merged:
            prev = merged[-1]
            prev_txt = str(prev.get("text", "")).strip()
            cur_txt = str(u.get("text", "")).strip()
            gap = float(u["start"]) - float(prev["end"])
            tot_span = float(u["end"]) - float(prev["start"])
            prev_wc = len(_norm_words(prev_txt))
            cur_wc = len(_norm_words(cur_txt))
            prev_standalone = bool(STANDALONE_SHORT_RE.match(prev_txt)) and bool(re.search(r"[.!?…]$", prev_txt))
            cur_standalone = bool(STANDALONE_SHORT_RE.match(cur_txt)) and gap > 0.45
            prev_ends_honorific = bool(HONORIFIC_END_RE.search(prev_txt))
            same_spk_safe = (
                prev.get("speaker") == u.get("speaker")
                and not prev_standalone
                and not cur_standalone
                and not _crosses_scene_cut(float(prev["end"]), float(u["start"]))
            )
            incomplete_merge = (
                same_spk_safe
                and not re.search(r"[.!?…]$", prev_txt)
                and -0.05 <= gap <= 2.2
                and tot_span <= 4.8
                and (prev_wc <= 2 or cur_wc <= 2)
            )
            honorific_merge = (
                same_spk_safe
                and prev_ends_honorific
                and -0.05 <= gap <= 0.65
                and tot_span <= 5.5
                and cur_wc >= 1
            )
            if incomplete_merge or honorific_merge:
                prev["end"] = max(float(prev["end"]), float(u["end"]))
                prev["text"] = (prev_txt + " " + cur_txt).strip()
                prev.setdefault("merged_from", [prev_txt]).append(cur_txt)
                if honorific_merge:
                    prev["merged_reason"] = "split_honorific_address"
                continue
        merged.append(dict(u))

    # 3) Nol / o'ta qisqa (<=0.15s) segmentlarni VAD + qo'shni so'z chegaralari bilan qayta joylashtirish
    for idx, u in enumerate(merged):
        st = float(u["start"])
        en = float(u["end"])
        dur = en - st
        wcnt = max(1, len(_norm_words(u.get("text", ""))))
        min_need = max(0.32, min(1.85, wcnt * 0.34))
        if dur > 0.15 and not (wcnt >= 3 and dur < 0.28):
            u.setdefault("timing_confidence", "high")
            continue

        prev_en = float(merged[idx - 1]["end"]) if idx > 0 else 0.0
        nxt_st = float(merged[idx + 1]["start"]) if idx + 1 < len(merged) else (total_dur or (st + 3.0))
        search_lo = max(0.0, max(prev_en - 0.05, st - 1.2))
        search_hi = min(total_dur or (st + 3.0), min(nxt_st, st + max(3.0, min_need * 5)))

        vad_anchored = False
        if voc_path is not None and voc_path.exists() and search_hi > search_lo + 0.15:
            islands = _scan_local_vad(voc_path, search_lo, search_hi)
            # A stretch of sustained crowd noise or several possible turns cannot
            # identify a speaker. Preserve search bounds for the listening UI.
            u["search_interval"] = [round(search_lo,3),round(search_hi,3)]
            u["vad_candidates"] = [list(x) for x in islands]
            if len(islands)!=1 or islands[0][1]-islands[0][0] > max(1.4,min_need*1.8):
                islands=[]
            elif abs(st-islands[0][0])>1.4:
                u["needs_review"]=True
            if islands:
                best = min(islands, key=lambda isl: abs((isl[0] + isl[1]) * 0.5 - st))
                v_st, v_en, v_pk = best
                if v_en - v_st >= 0.16 and v_pk >= -42.0:
                    new_st = round(max(search_lo, v_st - 0.04), 3)
                    new_en = round(min(search_hi, v_en + 0.06), 3)
                    if new_en - new_st >= 0.22:
                        u["asr_reanchored_from"] = [round(st, 3), round(en, 3)]
                        u["start"] = new_st
                        u["end"] = new_en
                        u["timing_confidence"] = "medium"
                        u["timing_source"] = "vad_reanchor"
                        vad_anchored = True

        if not vad_anchored:
            new_en = min(max(en, nxt_st - 0.06), st + min_need)
            if new_en > en + 0.04:
                u["asr_expanded_from"] = [round(st, 3), round(en, 3)]
                u["end"] = round(new_en, 3)
            u["timing_confidence"] = "low"
            u["timing_source"] = "estimated_gap"
            u["needs_review"] = True

    return merged, crowd_review_alts


def normalize_uz_display_and_tts(uz_text: str, tts_text: str | None = None, aliases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Ekran matni (uz) va aytiladigan (tts_text) matnni toza ajratadi.
    - O', G' apostroflarini birxillashtiradi (hech qachon tushirmaydi).
    - Talaffuz aliaslari faqat tts_text ga qo'llanadi, ekran subtitrini buzmaydi.
    - So'zsiz hayqiriq/reaksiyani aniqlaydi."""
    def _fix_apostrophes(s: str) -> str:
        s = re.sub(r"[\u2018\u2019\u02BC\u02BB`]", "'", s)
        return re.sub(r"\s+", " ", s).strip()

    display_uz = _fix_apostrophes(uz_text or "")
    spoken = _fix_apostrophes(tts_text if tts_text is not None else display_uz)

    # Aliaslarni faqat spoken (tts_text) ga qo'llash
    for r in (aliases or []):
        if not r.get("enabled", True):
            continue
        m = str(r.get("match") or r.get("from") or "").strip()
        rep = str(r.get("replace") or r.get("to") or "").strip()
        if m and rep:
            spoken = re.sub(rf"(?<!\w){re.escape(m)}(?!\w)", rep, spoken)

    # So'zsiz hayqiriq / reaksiya tekshiruvi
    bare = re.sub(r"\[[^\]]+\]", "", display_uz).strip()
    words_low = _norm_words(bare)
    is_nonlexical = bool(words_low) and all(w in NONLEXICAL_WORDS for w in words_low) and len(words_low) <= 2

    return {
        "uz": display_uz,
        "tts_text": spoken,
        "is_nonlexical_candidate": is_nonlexical,
    }


def count_uz_syllables(text: str) -> int:
    """O'zbek lotin matnidagi taxminiy bo'g'inlar sonini (o' va unlilar bo'yicha) hisoblaydi."""
    clean = re.sub(r"\[[^\]]+\]", "", str(text or "")).strip()
    if not clean:
        return 0
    # o' / O' bitta unli bo'g'in hisoblanadi (tutuq belgisi alohida bo'g'in qo'shmaydi!)
    normed = re.sub(r"[oO]['’ʻ`]", "o", clean)
    return max(1, sum(1 for ch in normed.lower() if ch in "aeiou"))


def estimate_uz_duration_sec(
    text: str,
    delivery: str = "NATURAL",
    voice_cps_prior: float | None = None,
) -> float:
    """O'zbekcha gap davomiyligini bo'g'in/so'z, pauza, uslub va ovoz tezligi tarixidan taxmin qiladi."""
    clean = re.sub(r"\[[^\]]+\]", "", str(text or "")).strip()
    if not clean:
        return 0.0
    chars = len(clean)
    syllables = count_uz_syllables(clean)
    pauses = clean.count(",") * 0.10 + (clean.count(".") + clean.count("!") + clean.count("?")) * 0.14
    base_cps = float(voice_cps_prior) if (voice_cps_prior and 6.0 <= voice_cps_prior <= 22.0) else 12.8
    style_mult = {
        "RUSHED/URGENT": 0.86,
        "LOUD/SHOUTING": 1.05,
        "SLOW/DRAMATIC": 1.22,
        "WHISPER/QUIET": 1.15,
        "QUIET": 1.08,
    }.get(str(delivery or "NATURAL").upper(), 1.0)
    est_by_chars = chars / base_cps
    est_by_syl = syllables / 4.3
    return round(max(0.28, (0.55 * est_by_chars + 0.45 * est_by_syl) * style_mult + pauses), 2)


def compute_line_timing_budget(
    lines: list[dict[str, Any]],
    idx: int,
    *,
    max_total_speed: float = 1.25,
    pre_shift_max: float = 0.25,
    post_diff_soft: float = 0.45,
    delivery: str = "NATURAL",
    voice_cps_prior: float | None = None,
    fit_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """TTS oldidan va Studio auto-shorten uchun haqiqiy vaqt byudjetini hisoblaydi:
    - siljish (oldingi gapdan xavfsiz oldinga surish),
    - keyingi gap chegarasi (bir xil spiker vs boshqa spiker),
    - umumiy tezlik cheklovi (`max_total_speed`, standart 1.25x),
    - o'zbekcha bo'g'in va belgi uzunligi bahosi (fit_row bo'lsa haqiqiy ovoz tezligiga kalibrlangan)."""
    l = lines[idx]
    spk = str(l.get("speaker") or "")
    start = float(l.get("start", 0.0))
    end = float(l.get("end", start))
    raw_window = max(0.15, end - start)

    prev_same_end = 0.0
    prev_any_end = 0.0
    for j in range(idx - 1, -1, -1):
        pe = float(lines[j].get("placed_end") or lines[j].get("end", 0.0))
        if prev_any_end == 0.0:
            prev_any_end = pe
        if str(lines[j].get("speaker") or "") == spk:
            prev_same_end = pe
            break

    next_any_start = float(lines[idx + 1]["start"]) if idx + 1 < len(lines) else None
    next_any_is_diff = bool(idx + 1 < len(lines) and str(lines[idx + 1].get("speaker") or "") != spk)
    next_same_start = next(
        (float(nl["start"]) for nl in lines[idx + 1 :] if str(nl.get("speaker") or "") == spk),
        None,
    )

    max_end = float(l.get("max_end") if l.get("max_end") is not None else (
        max(end + 0.15, next_any_start - 0.06) if next_any_start is not None else end + 0.60
    ))
    eff_max_end = max_end
    if next_any_is_diff:
        soft_end = max_end + post_diff_soft
        if next_same_start is not None:
            soft_end = min(soft_end, next_same_start - 0.05)
        eff_max_end = max(eff_max_end, soft_end)
    elif next_same_start is not None:
        eff_max_end = min(eff_max_end, next_same_start - 0.04)

    eff_start = start
    if prev_same_end > 0.0 and eff_start < prev_same_end + 0.03:
        max_push = start + 0.75
        if next_same_start is not None:
            max_push = min(max_push, max(eff_start, next_same_start - 0.35))
        eff_start = min(prev_same_end + 0.03, max_push)

    prev_floor = max(prev_same_end, prev_any_end)
    pre_shift_avail = min(pre_shift_max, max(0.0, eff_start - prev_floor - 0.04)) if prev_floor > 0.0 else min(pre_shift_max, eff_start)
    avail_s = max(0.20, eff_max_end - eff_start)
    if fit_row and fit_row.get("avail_s"):
        avail_s = max(0.20, float(fit_row["avail_s"]))

    cap = max(1.0, float(max_total_speed))
    natural_cap = min(1.12, cap)
    max_natural_tts_s = round(avail_s * natural_cap, 2)
    max_cap_tts_s = round((avail_s + pre_shift_avail) * cap, 2)

    # Haqiqiy ovoz tezligiga kalibrlash (fit_row mavjud bo'lsa — auto-shorten uchun)
    cur_txt = str(l.get("tts_text") or l.get("uz") or "").strip()
    obs_cps = float(voice_cps_prior) if (voice_cps_prior and 6.0 <= voice_cps_prior <= 22.0) else 12.8
    obs_sps = 4.3
    if fit_row and float(fit_row.get("tts_s") or 0) >= 0.35 and cur_txt:
        raw_tts_s = float(fit_row["tts_s"])
        obs_cps = max(6.5, min(20.0, len(cur_txt) / raw_tts_s))
        obs_sps = max(2.2, min(7.0, count_uz_syllables(cur_txt) / raw_tts_s))

    # Maqsadli xavfsiz oyna: 92% safety margin bilan tabiiy + cap oralig'i
    target_tts_s = max(0.30, min(max_cap_tts_s * 0.92, max(max_natural_tts_s, avail_s * 1.15)))
    pause_overhead = 0.14
    eff_speech_s = max(0.22, target_tts_s - pause_overhead)
    target_max_chars = max(5, int(round(eff_speech_s * obs_cps)))
    target_max_syllables = max(2, int(round(eff_speech_s * obs_sps)))

    return {
        "raw_window_s": round(raw_window, 2),
        "avail_s": round(avail_s, 2),
        "pre_shift_avail_s": round(pre_shift_avail, 2),
        "max_total_speed": round(cap, 2),
        "max_natural_tts_s": max_natural_tts_s,
        "max_cap_tts_s": max_cap_tts_s,
        "target_tts_s": round(target_tts_s, 2),
        "target_max_chars": target_max_chars,
        "target_max_syllables": target_max_syllables,
        "calibrated_cps": round(obs_cps, 2),
        "calibrated_sps": round(obs_sps, 2),
        "delivery": str(delivery or "NATURAL"),
    }


def evaluate_speed_budget(
    tts_speed: float,
    atempo: float,
    warn_threshold: float = 1.15,
    review_threshold: float = 1.20,
) -> dict[str, Any]:
    """TTS native speed va FFmpeg atempo ko'paytmasini nazorat qiladi."""
    total = round(max(0.5, float(tts_speed)) * max(0.5, float(atempo)), 3)
    if total > review_threshold:
        status = "needs_review"
    elif total > warn_threshold:
        status = "warn"
    else:
        status = "ok"
    return {
        "tts_speed": round(float(tts_speed), 3),
        "atempo": round(float(atempo), 3),
        "total_speed": total,
        "status": status,
        "warn_threshold": warn_threshold,
        "review_threshold": review_threshold,
    }
