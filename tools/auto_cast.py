#!/usr/bin/env python3
"""auto_cast.py — Avto-Kasting (ovoz chastotasi/tembri bo'yicha rol ajratish)
va Avto-Akustika (asl kinodagi xona/masofa exosini avtomatik moslash).

Asosiy vazifalari:
  1. Avto-Kasting (`analyze_speakers_casting`):
     - Har bir personajning asosiy ovoz chastotasi (F0 Hz), ko'krak rezonansi va spektral
       yorqinligini o'lchaydi (`male_bass`, `male_mid`, `male_young`, `female_mid`, `female_young`, `child`).
     - 18 soniyadan kam gapirgan epizodik rollarni yomon sifatda klonlamasdan `voice_bank.json`
       yoki jins/yoshga mos ElevenLabs arxetipiga avtomatik biriktiradi.
     - Bitta spiker ichiga aralashib qolgan boshqa jinsdagi qatorlarni (masalan, erkak ichidagi ayol/bola)
       avtomatik aniqlaydi va alohida rolga ajrata oladi (`--split-outliers`).
  2. Avto-Akustika (`analyze_cinema_acoustics`):
     - Asl `vocals.wav` dan har bir qatorning xona exosi (reverb dumi), masofasi (EQ) va
       radio/telefon bandpass xususiyatini o'lchaydi.
     - Quruq `studio` (diktor) o'rniga kino kadriga singadigan `cinema_close`, `cinema_room`,
       `cinema_far` yoki `video` akustikasini va aniq `reverb_wet` ni avtomatik belgilaydi.
  3. O'zbekcha Ovoz Bazasi qurish (`--build-bank`):
     - `voice_bank_samples/<arxetip>.mp3` (yoki `.wav`) fayllaridan fon musiqasini tozalab
       (Demucs), eng toza 60 soniyasini kesib, ElevenLabs'da klonlaydi va `voice_bank.json` ga saqlaydi.

Misol:
    ./envs/core/bin/python tools/auto_cast.py --work work/<loyiha> --script work/<loyiha>/script.json --apply-acoustics
    ./envs/core/bin/python tools/auto_cast.py --build-bank --samples voice_bank_samples
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
BANK_PATH = ROOT / "voice_bank.json"
for _p in ("/opt/homebrew/bin", "/usr/local/bin"):
    if _p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _p + ":" + os.environ.get("PATH", "")

ARCHETYPE_LABELS = {
    "male_bass": "Qalin bass erkak",
    "male_mid": "O'rta bariton erkak",
    "male_young": "Yosh yigit",
    "female_mid": "Ayol (o'rta)",
    "female_young": "Yosh qiz",
    "child": "Yosh bola",
}


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-9))


def load_voice_bank(path: Path = BANK_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"min_clone_sec": 18.0, "archetypes": {}}


def measure_segment_f0_and_timbre(y: np.ndarray, sr: int) -> dict[str, float]:
    """Audio bo'lakdan F0 (Hz), spektral markaz va chastota balansini o'lchaydi."""
    if len(y) < int(sr * 0.18):
        return {"f0_med": 0.0, "f0_p25": 0.0, "f0_p75": 0.0, "centroid_hz": 0.0, "low_ratio": 0.0, "voiced_sec": 0.0}

    # 16 kHz ga tushirib tahlil qilish tez va barqaror
    if sr != 16000:
        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
        sr16 = 16000
    else:
        y16 = y.astype(np.float32)
        sr16 = sr

    # Faol nutq freymlarini ajratish (sukunatni chiqarib tashlash)
    hop = 256
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=hop)[0]
    if len(rms) == 0 or float(rms.max()) < 1e-5:
        return {"f0_med": 0.0, "f0_p25": 0.0, "f0_p75": 0.0, "centroid_hz": 0.0, "low_ratio": 0.0, "voiced_sec": 0.0}

    rms_db = _db(rms)
    active = rms_db > (float(np.percentile(rms_db, 95)) - 24.0)

    # YIN fundamental chastota (60–440 Hz: chuqur bassdan yosh bolagacha)
    f0 = librosa.yin(y16, fmin=60.0, fmax=440.0, sr=sr16, frame_length=1024, hop_length=hop)
    min_len = min(len(f0), len(active))
    f0 = f0[:min_len]
    active = active[:min_len]
    valid = active & (f0 > 63.0) & (f0 < 430.0) & np.isfinite(f0)

    voiced_sec = float(np.sum(valid) * hop / sr16)
    if np.sum(valid) < 4:
        return {"f0_med": 0.0, "f0_p25": 0.0, "f0_p75": 0.0, "centroid_hz": 0.0, "low_ratio": 0.0, "voiced_sec": voiced_sec}

    vf0 = f0[valid]
    f0_med = float(np.median(vf0))
    f0_p25 = float(np.percentile(vf0, 25))
    f0_p75 = float(np.percentile(vf0, 75))

    # Spektral markaz (amplituda bo'yicha standart centroid) va past chastota (ko'krak rezonansi 75-240 Hz) ulushi
    S = np.abs(librosa.stft(y16, n_fft=1024, hop_length=hop))[:, :min_len]
    freqs = librosa.fft_frequencies(sr=sr16, n_fft=1024)
    S_act = S[:, valid]
    mag = S_act.mean(axis=1)
    centroid_hz = float((freqs * mag).sum() / (float(mag.sum()) + 1e-12))
    power = (S_act ** 2).mean(axis=1)
    total_p = float(power.sum()) + 1e-12
    low_mask = (freqs >= 75.0) & (freqs <= 240.0)
    low_ratio = float(power[low_mask].sum() / total_p)

    return {
        "f0_med": round(f0_med, 1),
        "f0_p25": round(f0_p25, 1),
        "f0_p75": round(f0_p75, 1),
        "centroid_hz": round(centroid_hz, 0),
        "low_ratio": round(low_ratio, 3),
        "voiced_sec": round(voiced_sec, 2),
    }


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.0
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    half = sum(weights) / 2.0
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= half:
            return float(val)
    return float(pairs[-1][0])


def classify_archetype(f0_med: float, f0_p75: float, centroid_hz: float, low_ratio: float) -> str:
    """Akustik xususiyatlardan ovoz arxetipini aniqlaydi."""
    if f0_med <= 0:
        return "male_mid"
    if f0_med < 118.0:
        return "male_bass"
    if f0_med < 155.0:
        return "male_mid"
    if f0_med < 185.0:
        # Yosh yigit vs past ovozli ayolni ko'krak rezonansi (low_ratio) orqali ajratish
        if low_ratio >= 0.21 and f0_p75 < 205.0:
            return "male_young"
        return "female_mid"
    if f0_med < 252.0:
        if f0_p75 >= 295.0 and low_ratio < 0.03 and centroid_hz >= 2100.0:
            return "child"
        return "female_mid"
    # >= 252 Hz: yosh bola (deyarli ko'krak bassi yo'q) yoki yosh qiz
    if f0_med >= 270.0 and low_ratio < 0.05:
        return "child"
    return "female_young"


def archetype_gender(arch: str) -> str:
    if arch.startswith("male"):
        return "male"
    if arch.startswith("female"):
        return "female"
    return "child"


def analyze_speakers_casting(
    voc_path: Path,
    lines: list[dict[str, Any]],
    min_clone_sec: float = 18.0,
    acoustics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Har bir spikerning ovozini o'lchab, arxetip, klonlash strategiyasi va
    aralashib qolgan (boshqa jinsdagi) qatorlarni aniqlaydi."""
    if not voc_path.exists():
        return {"speakers": {}, "outliers": []}

    y, sr = sf.read(str(voc_path))
    if y.ndim == 2:
        y = y.mean(axis=1)
    n = len(y)
    ac_map = acoustics or {}

    # Har bir qatorning F0/timbrini alohida o'lchash
    line_stats: dict[str, dict[str, Any]] = {}
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for l in lines:
        lid = str(l["id"])
        spk = str(l.get("speaker", "speaker_0"))
        s0 = max(0, int(float(l["start"]) * sr))
        e0 = min(n, int(float(l["end"]) * sr))
        seg = y[s0:e0]
        st = measure_segment_f0_and_timbre(seg, sr)
        st["dur"] = round(max(0.0, (e0 - s0) / sr), 2)
        st["archetype"] = classify_archetype(st["f0_med"], st["f0_p75"], st["centroid_hz"], st["low_ratio"])
        st["id"] = lid
        st["speaker"] = spk
        line_stats[lid] = st
        by_spk.setdefault(spk, []).append(st)

    speakers_report: dict[str, Any] = {}
    outliers: list[dict[str, Any]] = []

    for spk, items in by_spk.items():
        valid_items = [x for x in items if x["f0_med"] > 0 and x["voiced_sec"] >= 0.15]
        total_dur = round(sum(x["dur"] for x in items), 2)
        total_voiced = round(sum(x["voiced_sec"] for x in items), 2)

        if valid_items:
            # Baqiriq/radio qatorlari spikerning asosiy tembrini buzmasligi uchun vaznli MEDIANA ishlatamiz
            weights = [max(0.2, x["voiced_sec"]) for x in valid_items]
            f0_med = _weighted_median([x["f0_med"] for x in valid_items], weights)
            f0_p75 = _weighted_median([x["f0_p75"] for x in valid_items], weights)
            cent = _weighted_median([x["centroid_hz"] for x in valid_items], weights)
            low_r = _weighted_median([x["low_ratio"] for x in valid_items], weights)
            arch = classify_archetype(f0_med, f0_p75, cent, low_r)
        else:
            f0_med, f0_p75, cent, low_r, arch = 0.0, 0.0, 0.0, 0.0, "male_mid"

        spk_gender = archetype_gender(arch)
        spk_outliers = []
        for x in valid_items:
            if f0_med <= 0 or x["voiced_sec"] < 0.70:
                continue
            ac = ac_map.get(x["id"], {})
            # Radio/bandpass yoki uzoqdan qichqirilgan qatorlar (F0 oktavaga sakrashi mumkin) — jins xatosi emas
            if ac.get("fx") in ("video", "cinema_far") or (ac.get("rel_db") is not None and ac["rel_db"] <= -5.5):
                continue
            semitones = 12.0 * np.log2(max(x["f0_med"], 1.0) / max(f0_med, 1.0))
            x_gender = archetype_gender(x["archetype"])
            # Agar qator spikerning asosiy ovozidan >= 4.0 yarimton farq qilsa va jinsi boshqa bo'lsa
            if abs(semitones) >= 4.0 and x_gender != spk_gender:
                o = {
                    "id": x["id"],
                    "assigned_speaker": spk,
                    "speaker_f0_hz": round(f0_med, 1),
                    "line_f0_hz": x["f0_med"],
                    "semitone_diff": round(float(semitones), 1),
                    "detected_archetype": x["archetype"],
                    "detected_label": ARCHETYPE_LABELS.get(x["archetype"], x["archetype"]),
                }
                spk_outliers.append(o)
                outliers.append(o)

        strategy = "clone" if total_dur >= min_clone_sec and len(spk_outliers) == 0 else "voice_bank"
        if total_dur >= min_clone_sec and len(spk_outliers) > 0:
            # Outlier qatorlarni chiqarib tashlab klonlash mumkin
            strategy = "clone_clean"

        speakers_report[spk] = {
            "line_count": len(items),
            "speech_sec": total_dur,
            "voiced_sec": total_voiced,
            "f0_med_hz": round(f0_med, 1),
            "centroid_hz": round(cent, 0),
            "low_ratio": round(low_r, 3),
            "archetype": arch,
            "archetype_label": ARCHETYPE_LABELS.get(arch, arch),
            "gender": spk_gender,
            "strategy": strategy,
            "outlier_line_ids": [o["id"] for o in spk_outliers],
        }

    return {
        "min_clone_sec": min_clone_sec,
        "speakers": speakers_report,
        "outliers": outliers,
        "lines": line_stats,
    }


def analyze_cinema_acoustics(voc_path: Path, lines: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Asl vocals.wav dan har bir qatorning sahna akustikasini (yaqin/xona/uzoq/radio) aniqlaydi."""
    if not voc_path.exists() or not lines:
        return {}

    y, sr = sf.read(str(voc_path))
    if y.ndim == 2:
        y = y.mean(axis=1)
    n = len(y)

    # 1) Barcha qatorlarning faol balandligi (nisbiy masofa uchun)
    body_dbs = []
    raw_info: list[dict[str, Any]] = []
    for i, l in enumerate(lines):
        lid = str(l["id"])
        s0 = max(0, int(float(l["start"]) * sr))
        e0 = min(n, int(float(l["end"]) * sr))
        seg = y[s0:e0]
        if len(seg) < int(sr * 0.12):
            raw_info.append({"id": lid, "valid": False})
            continue

        # Faol RMS (dB)
        hop = max(1, int(sr * 0.02))
        nf = len(seg) // hop
        if nf > 0:
            fr = np.sqrt((seg[: nf * hop].reshape(nf, hop) ** 2).mean(axis=1) + 1e-12)
            fd = _db(fr)
            act = fd > (float(fd.max()) - 30.0)
            body_rms = float(np.sqrt((fr[act] ** 2).mean()))
        else:
            body_rms = float(np.sqrt((seg ** 2).mean() + 1e-12))
        body_db = float(_db(body_rms))
        body_dbs.append(body_db)

        # Exo/reverb dumi (keyingi qatorgacha yetarli bo'shliq bo'lsa)
        nxt = float(lines[i + 1]["start"]) if i + 1 < len(lines) else n / sr
        tail_rel_db = None
        if nxt - float(l["end"]) >= 0.35:
            t0 = min(n, int((float(l["end"]) + 0.06) * sr))
            t1 = min(n, int((float(l["end"]) + 0.34) * sr))
            if t1 - t0 >= int(sr * 0.10):
                tail_rms = float(np.sqrt((y[t0:t1] ** 2).mean() + 1e-12))
                tail_rel_db = float(_db(tail_rms / max(body_rms, 1e-6)))

        # Spektral tahlil: radio/telefon (bandpass) va uzoq masofa (yuqori chastota pasayishi)
        n_fft = 2048
        S = np.abs(librosa.stft(seg.astype(np.float32), n_fft=n_fft)) ** 2
        p = S.mean(axis=1)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        e_low = float(p[(freqs >= 80) & (freqs < 300)].sum()) + 1e-12
        e_mid = float(p[(freqs >= 300) & (freqs <= 3400)].sum()) + 1e-12
        e_hi = float(p[(freqs > 3400) & (freqs <= 8000)].sum()) + 1e-12
        low_vs_mid_db = float(10.0 * np.log10(e_low / e_mid))
        hi_vs_mid_db = float(10.0 * np.log10(e_hi / e_mid))

        raw_info.append({
            "id": lid,
            "valid": True,
            "body_db": body_db,
            "tail_rel_db": tail_rel_db,
            "low_vs_mid_db": round(low_vs_mid_db, 1),
            "hi_vs_mid_db": round(hi_vs_mid_db, 1),
            "cur_fx": l.get("fx", "studio"),
        })

    med_body = float(np.median(body_dbs)) if body_dbs else -22.0
    tails = [r["tail_rel_db"] for r in raw_info if r.get("valid") and r.get("tail_rel_db") is not None]
    med_tail = float(np.median(tails)) if tails else -26.0

    results: dict[str, dict[str, Any]] = {}
    for r in raw_info:
        lid = r["id"]
        if not r.get("valid"):
            results[lid] = {"fx": "cinema_close", "reverb_wet": 0.045, "reason": "default"}
            continue

        rel_db = round(r["body_db"] - med_body, 1)
        tail = r["tail_rel_db"]
        low_db = r["low_vs_mid_db"]
        hi_db = r["hi_vs_mid_db"]

        # Maxsus qo'lda qo'yilgan effektlarni (thought, pa, video) saqlab qolamiz
        if r["cur_fx"] in ("thought", "pa", "video"):
            results[lid] = {
                "fx": r["cur_fx"],
                "reverb_wet": None,
                "rel_db": rel_db,
                "tail_rel_db": round(tail, 1) if tail is not None else None,
                "reason": "manual_preserved",
            }
            continue

        # 1) Radio / telefon / ekran bandpass tekshiruvi
        if low_db < -20.0 and hi_db < -20.0:
            fx, wet, reason = "video", 0.08, f"bandpass (low={low_db}dB, hi={hi_db}dB)"
        # 2) Uzoq masofa / keng maydon (ovoz sezilarli past yoki katta exo + xira yuqori chastota)
        elif (rel_db <= -6.0 and (tail is None or tail > -22.0)) or (
            tail is not None and tail > max(-13.5, med_tail + 7.5) and rel_db <= -2.0
        ):
            wet = round(float(np.clip(0.13 + max(0.0, (-rel_db - 4.0) * 0.01), 0.13, 0.20)), 3)
            fx, reason = "cinema_far", f"uzoq/maydon (rel={rel_db}dB, tail={tail and round(tail,1)}dB)"
        # 3) Xona / o'rmon / o'rta masofa exosi
        elif tail is not None and (tail > -18.5 or tail > med_tail + 4.0):
            # Exo kuchiga qarab yumshoq 0.08..0.14 oralig'ida wet
            extra = max(0.0, (tail - max(-20.0, med_tail + 3.0)) * 0.006)
            wet = round(float(np.clip(0.085 + extra, 0.08, 0.145)), 3)
            fx, reason = "cinema_room", f"xona/o'rmon exosi (tail={round(tail,1)}dB)"
        # 4) Yaqin kino kadri (quruq podkast emas, tabiiy yengil 4.5% kino muhiti!)
        else:
            fx, wet, reason = "cinema_close", 0.045, f"yaqin kino kadri (rel={rel_db}dB)"

        results[lid] = {
            "fx": fx,
            "reverb_wet": wet,
            "rel_db": rel_db,
            "tail_rel_db": round(tail, 1) if tail is not None else None,
            "reason": reason,
        }

    return results


def match_elevenlabs_voice(
    archetype: str,
    bank_cfg: dict[str, Any],
    el_voices: list[dict[str, Any]],
    used_ids: set[str] | None = None,
) -> tuple[str, str]:
    """Arxetip uchun eng mos ElevenLabs ovozini tanlaydi:
    1) voice_bank.json dagi o'zbekcha klon ovoz
    2) Aks holda ElevenLabs akkauntidagi jins/yosh/tembrga eng mos ovoz (takrorlanmasdan).
    """
    used = used_ids if used_ids is not None else set()
    archs = bank_cfg.get("archetypes", {})
    cfg = archs.get(archetype, {})

    # 1. Foydalanuvchining shaxsiy o'zbekcha voice_bank ovozi (agar 1-ovoz band bo'lsa, alt_voice_id ni oladi)
    if cfg.get("voice_id"):
        if cfg["voice_id"] not in used or not cfg.get("alt_voice_id"):
            used.add(cfg["voice_id"])
            return cfg["voice_id"], cfg.get("voice_name") or f"UzBank_{archetype}"
        used.add(cfg["alt_voice_id"])
        return cfg["alt_voice_id"], cfg.get("alt_voice_name") or f"UzBank_{archetype}_2"

    # 2. ElevenLabs mavjud ovozlaridan jins + yosh + tavsif bo'yicha eng aniq mosini tanlash
    want_gender = archetype_gender(archetype)
    hints = [h.lower() for h in cfg.get("el_hints", [])]

    best_score = -999
    best_voice = None
    for v in el_voices:
        vid = v.get("voice_id", "")
        if not vid:
            continue
        labels = v.get("labels") or {}
        v_gender = str(labels.get("gender", "")).lower()
        v_age = str(labels.get("age", "")).lower()
        v_desc = " ".join([
            str(v.get("name", "")),
            str(v.get("description", "")),
            str(labels.get("description", "")),
            str(labels.get("use_case", "")),
            v_age,
            v_gender,
        ]).lower()

        score = 0
        # Jins mosligi eng muhim!
        if want_gender == "male":
            if v_gender == "male":
                score += 40
            elif v_gender == "female":
                score -= 60
        elif want_gender == "female":
            if v_gender == "female":
                score += 40
            elif v_gender == "male":
                score -= 60
        elif want_gender == "child":
            if any(k in v_desc for k in ("child", "kid", "boy", "young")):
                score += 35
            if v_gender == "female" and "young" in v_age:
                score += 15
            elif v_gender == "male" and "old" in v_age:
                score -= 50

        # Yosh va tembr ishoralari
        for h in hints:
            if h in v_desc:
                score += 8

        # Agar allaqachon boshqa personajga berilgan bo'lsa, xilma-xillik uchun jarima
        if vid in used:
            score -= 18

        # Premade ovozlar har doim toza (shovqinsiz); klonlangan ovozlar faqat nomi mos kelsa
        if v.get("category") == "premade":
            score += 4

        if score > best_score:
            best_score = score
            best_voice = v

    if best_voice:
        used.add(best_voice["voice_id"])
        return best_voice["voice_id"], best_voice.get("name", archetype)
    return "", archetype


def apply_auto_cast_and_acoustics(
    work_dir: Path,
    script_path: Path,
    apply_acoustics: bool = True,
    split_outliers: bool = False,
    min_clone_sec: float | None = None,
) -> dict[str, Any]:
    """Loyiha ustida Avto-Kasting + Avto-Akustika tahlilini bajaradi va hisobot saqlaydi."""
    bank = load_voice_bank()
    if min_clone_sec is None:
        min_clone_sec = float(bank.get("min_clone_sec", 18.0))

    voc_path = work_dir / "01_separate/vocals.wav"
    script = json.loads(script_path.read_text(encoding="utf-8"))
    lines = script.get("lines", [])

    acoustics = analyze_cinema_acoustics(voc_path, lines)
    casting = analyze_speakers_casting(voc_path, lines, min_clone_sec=min_clone_sec, acoustics=acoustics)

    changed_script = False

    # Agar aralashib qolgan boshqa jinsdagi qatorlarni ajratish so'ralgan bo'lsa
    if split_outliers and casting.get("outliers"):
        chars = script.setdefault("characters", {})
        outlier_map = {o["id"]: o for o in casting["outliers"]}
        for l in lines:
            lid = str(l["id"])
            if lid in outlier_map:
                o = outlier_map[lid]
                new_spk = f"auto_{o['detected_archetype']}"
                l["speaker"] = new_spk
                chars.setdefault(new_spk, {
                    "name": f"{o['detected_label']} (Avto-ajratilgan)",
                    "gender": archetype_gender(o["detected_archetype"]),
                    "archetype": o["detected_archetype"],
                })
                changed_script = True

    # Arxetip ma'lumotini characters bo'limiga yozish
    chars = script.setdefault("characters", {})
    for spk, info in casting.get("speakers", {}).items():
        c = chars.setdefault(spk, {"name": spk})
        c["gender"] = info["gender"]
        c["archetype"] = info["archetype"]
        c["f0_med_hz"] = info["f0_med_hz"]
        c["speech_sec"] = info["speech_sec"]

    # Avto-Akustika qo'llash
    acoustics_applied = 0
    if apply_acoustics and acoustics:
        for l in lines:
            lid = str(l["id"])
            ac = acoustics.get(lid)
            if not ac or ac.get("reason") == "manual_preserved":
                continue
            l["fx"] = ac["fx"]
            if ac.get("reverb_wet") is not None:
                l["reverb_wet"] = ac["reverb_wet"]
            acoustics_applied += 1
            changed_script = True

    if changed_script:
        script_path.write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "casting": casting,
        "acoustics": acoustics,
        "acoustics_applied": acoustics_applied,
        "split_outliers_applied": bool(split_outliers and casting.get("outliers")),
    }
    rep_path = work_dir / "auto_cast_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _load_env() -> dict[str, str]:
    env = dict(os.environ)
    p = ROOT / ".env"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _el_add_voice(api_key: str, name: str, desc: str, wav_path: Path) -> dict[str, Any]:
    b = f"----UzBankBoundary{int(time.time() * 1000)}"
    body = bytearray()
    for k, v in [("name", name), ("description", desc), ("remove_background_noise", "true")]:
        body.extend(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.extend(
        f'--{b}\r\nContent-Disposition: form-data; name="files"; filename="{wav_path.name}"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
    )
    body.extend(wav_path.read_bytes())
    body.extend(f"\r\n--{b}--\r\n".encode())
    req = urllib.request.Request(
        "https://api.elevenlabs.io/v1/voices/add",
        data=bytes(body),
        headers={"xi-api-key": api_key, "Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def build_voice_bank_from_samples(samples_dir: Path, bank_path: Path = BANK_PATH, use_demucs: bool = True, max_sec: float = 65.0) -> None:
    """voice_bank_samples/<arxetip>.(mp3|wav|m4a) fayllaridan toza o'zbekcha ovoz bazasi yaratadi."""
    env = _load_env()
    api_key = env.get("ELEVENLABS_API_KEY", "")
    if not api_key:
        raise SystemExit("ELEVENLABS_API_KEY .env da topilmadi!")

    bank = load_voice_bank(bank_path)
    archs = bank.setdefault("archetypes", {})
    clean_dir = samples_dir / "_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    exts = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4"}
    files = sorted(p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise SystemExit(f"Namuna fayllar topilmadi: {samples_dir}")

    for fp in files:
        arch = fp.stem.lower().strip()
        if arch not in archs:
            print(f"[O'TKAZILDI] '{fp.name}' — nomi arxetipga mos emas ({list(archs.keys())})", flush=True)
            continue

        print(f"\n[BANK] '{arch}' tayyorlanmoqda: {fp.name}", flush=True)
        src_wav = clean_dir / f"{arch}_raw.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(fp), "-ar", "44100", "-ac", "2", str(src_wav)], check=True)

        voc_wav = src_wav
        if use_demucs:
            sep_out = clean_dir / "demucs"
            print(f"  Demucs orqali fon musiqasi tozalanmoqda...", flush=True)
            subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "--two-stems=vocals", "-o", str(sep_out), str(src_wav)], check=True)
            cand = sep_out / "htdemucs" / src_wav.stem / "vocals.wav"
            if cand.exists():
                voc_wav = cand

        # Faqat uzun bo'shliqlarni (>0.65s) kesib, so'z bosh/oxirini kesmasdan eng toza nutqni yig'ish
        y, sr = sf.read(str(voc_wav))
        if y.ndim == 2:
            y = y.mean(axis=1)
        raw_intervals = librosa.effects.split(y.astype(np.float32), top_db=42, frame_length=2048, hop_length=512)
        # Yaqin (<0.65s) bo'laklarni birlashtirish — so'z va nafaslar hech qachon uzilib qolmaydi
        merged: list[list[int]] = []
        for s0, e0 in raw_intervals:
            if merged and (s0 - merged[-1][1]) / sr < 0.65:
                merged[-1][1] = int(e0)
            else:
                merged.append([int(s0), int(e0)])
        chunks = []
        total = 0.0
        pad = int(0.18 * sr)
        gap = np.zeros(int(0.18 * sr), dtype=np.float32)
        fade = int(0.015 * sr)
        for s0, e0 in merged:
            if (e0 - s0) / sr < 0.50:
                continue
            s0 = max(0, s0 - pad)
            e0 = min(len(y), e0 + pad)
            seg = y[s0:e0].astype(np.float32).copy()
            if len(seg) > 2 * fade:
                seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            chunks.append(seg)
            chunks.append(gap)
            total += len(seg) / sr
            if total >= max_sec:
                break
        if not chunks:
            raise SystemExit(f"Toza nutq topilmadi: {fp.name}")
        clean_y = np.concatenate(chunks)
        # Peak normalize (-1 dB)
        peak = float(np.abs(clean_y).max())
        if peak > 1e-6:
            clean_y = clean_y * (0.89 / peak)
        out_wav = clean_dir / f"{arch}_clean.wav"
        sf.write(str(out_wav), clean_y, sr, subtype="PCM_16")
        print(f"  Tozalangan namuna: {out_wav.name} ({len(clean_y)/sr:.1f}s) — ElevenLabs'ga klonlanmoqda...", flush=True)

        vname = f"UzBank_{arch}"
        res = _el_add_voice(api_key, vname, f"Uzbek cinema voice bank archetype: {archs[arch].get('label', arch)}", out_wav)
        vid = res["voice_id"]
        archs[arch]["voice_id"] = vid
        archs[arch]["voice_name"] = vname
        archs[arch]["sample_file"] = str(out_wav.resolve().relative_to(ROOT.resolve()))
        print(f"  TAYYOR: {vname} -> {vid}", flush=True)

    bank_path.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[BANK] Saqlandi: {bank_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Avto-Kasting va Avto-Akustika")
    ap.add_argument("--work", type=Path, help="Loyiha work papkasi (masalan work/ep_ru)")
    ap.add_argument("--script", type=Path, help="script.json yo'li")
    ap.add_argument("--apply-acoustics", action="store_true", help="Avto-Akustikani script.json ga yozish")
    ap.add_argument("--split-outliers", action="store_true", help="Aralashib qolgan boshqa jinsdagi qatorlarni ajratish")
    ap.add_argument("--min-clone-sec", type=float, default=None)
    ap.add_argument("--build-bank", action="store_true", help="O'zbekcha MP3 namunalardan voice_bank.json qurish")
    ap.add_argument("--samples", type=Path, default=ROOT / "voice_bank_samples")
    ap.add_argument("--no-demucs", action="store_true")
    a = ap.parse_args()

    if a.build_bank:
        build_voice_bank_from_samples(a.samples, use_demucs=not a.no_demucs)
        return

    if not a.work or not a.script:
        raise SystemExit("--work va --script ko'rsatilishi kerak (yoki --build-bank)")

    rep = apply_auto_cast_and_acoustics(
        a.work.resolve(),
        a.script.resolve(),
        apply_acoustics=a.apply_acoustics,
        split_outliers=a.split_outliers,
        min_clone_sec=a.min_clone_sec,
    )
    print("\n=== AVTO-KASTING NATIJASI ===")
    for spk, info in rep["casting"]["speakers"].items():
        print(
            f"  {spk:12s} | {info['f0_med_hz']:5.1f} Hz | {info['archetype']:12s} ({info['archetype_label']}) "
            f"| {info['speech_sec']:5.1f}s | strategiya: {info['strategy']}"
            + (f" | ARALASH QATORLAR: {info['outlier_line_ids']}" if info["outlier_line_ids"] else "")
        )
    if rep["casting"]["outliers"]:
        print("\n=== BOSHQA JINSDAGI ARALASH QATORLAR ===")
        for o in rep["casting"]["outliers"]:
            print(
                f"  #{o['id']:>2}: {o['assigned_speaker']} ({o['speaker_f0_hz']}Hz) ichida -> "
                f"{o['line_f0_hz']}Hz ({o['semitone_diff']:+.1f} st) = {o['detected_label']}"
            )
    fx_counts: dict[str, int] = {}
    for ac in rep["acoustics"].values():
        fx_counts[ac["fx"]] = fx_counts.get(ac["fx"], 0) + 1
    print(f"\n=== AVTO-AKUSTIKA NATIJASI ===\n  Taqsimot: {fx_counts} (qo'llandi: {rep['acoustics_applied']} qator)")


if __name__ == "__main__":
    main()
