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
import base64
import json
import os
import re
import shutil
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
sys.path[:0] = [str(ROOT/"tools"),str(ROOT)]
import pipeline_state as ps
if ps.is_offline_mode():
    ps.activate_offline()
BANK_PATH = ROOT / "voice_bank.json"
_base = ROOT.parent / "anime-dub"
CAMPPLUS_ONNX = (ROOT if (ROOT/"models/CosyVoice2-0.5B/campplus.onnx").is_file() else _base) / "models/CosyVoice2-0.5B/campplus.onnx"
COSY_PY = Path(os.environ.get("DUB_ENVS", (ROOT if (ROOT/"envs/cosyvoice/bin/python").is_file() else _base)/"envs")) / "cosyvoice/bin/python"
SPK_EMBED_SCRIPT = ROOT / "engines/spk_embed.py"
FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
for _p in ("/opt/homebrew/bin", "/usr/local/bin"):
    if _p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _p + ":" + os.environ.get("PATH", "")

ARCHETYPE_LABELS = {
    "male_deep": "Ultra-qalin bass erkak",
    "male_bass": "Qalin bass erkak",
    "male_mid": "O'rta bariton erkak",
    "male_young": "Yosh yigit",
    "female_mid": "Ayol (o'rta)",
    "female_young": "Yosh qiz",
    "boy": "O'spirin bola",
    "child": "Yosh bola",
}
VALID_ARCHETYPES = tuple(ARCHETYPE_LABELS.keys())

# Nafaqaga chiqarilgan (retired) ovozlar: yangi kasting, fallback, UI va yangi TTS sintezidan qat'iy chiqariladi.
# Tarixiy loyihalarda oflayn tinglash/remiks saqlanadi; mahalliy namuna va ElevenLabs kutubxonasi o'chirilmaydi.
# DIQQAT: Faqat UzBank_female_young (oyok9vPOzSqmPaxjxGyJ / studio_female_2.mp3), UzBank_dub_female_young_1 EMAS!
RETIRED_VOICE_IDS: frozenset[str] = frozenset({"oyok9vPOzSqmPaxjxGyJ"})
RETIRED_VOICE_NAMES: frozenset[str] = frozenset({"uzbank_female_young"})
RETIRED_SAMPLE_BASENAMES: frozenset[str] = frozenset({"studio_female_2.mp3"})

DEFAULT_ARCHETYPE_AGE_BAND: dict[str, str] = {
    "child": "child",
    "boy": "child",
    "female_young": "young",
    "male_young": "young",
    "female_mid": "adult",
    "male_mid": "adult",
    "male_bass": "mature_adult",
    "male_deep": "mature_adult",
}
KNOWN_VOICE_AGE_BANDS: dict[str, str] = {
    "HFR5wbmYTYP6fhDb1BHG": "young_adult",
}
KNOWN_VOICE_NAME_AGE_BANDS: dict[str, str] = {
    "uzbank_female_studio": "young_adult",
}


def is_retired_voice(
    voice_id: str = "",
    voice_name: str = "",
    sample_file: str = "",
    bank_cfg: dict[str, Any] | None = None,
) -> bool:
    """Berilgan voice_id / voice_name / sample_file nafaqaga chiqarilgan (retired) ovoz ekanini tekshiradi.
    UzBank_dub_female_young_1 (BgBUvd6NrJOKcL6YNy4g) hech qachon retired hisoblanmaydi."""
    vid = str(voice_id or "").strip()
    vname = str(voice_name or "").strip().lower()
    sbase = Path(str(sample_file or "").strip()).name.lower() if str(sample_file or "").strip() else ""

    if vid and vid in RETIRED_VOICE_IDS:
        return True
    if vname and vname in RETIRED_VOICE_NAMES:
        return True
    if sbase and sbase in RETIRED_SAMPLE_BASENAMES:
        return True

    if isinstance(bank_cfg, dict):
        for r in (bank_cfg.get("retired_voices") or []):
            if not isinstance(r, dict):
                continue
            r_vid = str(r.get("voice_id") or "").strip()
            r_name = str(r.get("voice_name") or "").strip().lower()
            r_sbase = Path(str(r.get("sample_file") or "").strip()).name.lower() if r.get("sample_file") else ""
            if (vid and r_vid and vid == r_vid) or (vname and r_name and vname == r_name) or (sbase and r_sbase and sbase == r_sbase):
                return True
    return False


def retired_voice_reassignment_hint(
    voice_id: str = "",
    voice_name: str = "",
    bank_cfg: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Retired ovoz uchun amaliy almashtirish tavsiyasini qaytaradi."""
    bcfg = bank_cfg if isinstance(bank_cfg, dict) else load_voice_bank()
    vid = str(voice_id or "").strip()
    vname = str(voice_name or "").strip()
    for r in (bcfg.get("retired_voices") or []):
        if not isinstance(r, dict):
            continue
        if (vid and str(r.get("voice_id") or "").strip() == vid) or (
            vname and str(r.get("voice_name") or "").strip().lower() == vname.lower()
        ):
            rec_vid = str(r.get("recommended_voice_id") or "").strip()
            rec_name = str(r.get("recommended_voice_name") or "").strip()
            return {
                "retired_voice_id": str(r.get("voice_id") or vid),
                "retired_voice_name": str(r.get("voice_name") or vname or "UzBank_female_young"),
                "recommended_voice_id": rec_vid,
                "recommended_voice_name": rec_name,
                "recommended_archetype": str(r.get("replacement_archetype") or "female_young"),
                "message": (
                    f"'{r.get('voice_name') or vname or vid}' ({r.get('voice_id') or vid}) nafaqaga chiqarilgan (retired) — "
                    f"yangi sintez bloklandi. Kastingda faol ovozga (masalan, '{rec_name or 'UzBank_dub_female_young_1'}') "
                    "almashtiring. Mavjud keshlangan audio bilan oflayn tinglash va remiks ruxsat etilgan."
                ),
            }
    return {
        "retired_voice_id": vid,
        "retired_voice_name": vname or "UzBank_female_young",
        "recommended_voice_id": "BgBUvd6NrJOKcL6YNy4g",
        "recommended_voice_name": "UzBank_dub_female_young_1",
        "recommended_archetype": "female_young",
        "message": (
            f"'{vname or vid}' nafaqaga chiqarilgan (retired) — yangi sintez bloklandi. "
            "Kastingda faol ovozga (masalan, 'UzBank_dub_female_young_1') almashtiring. "
            "Mavjud keshlangan audio bilan oflayn tinglash va remiks ruxsat etilgan."
        ),
    }


def get_voice_age_band(
    voice_id: str = "",
    voice_name: str = "",
    archetype: str = "",
    bank_cfg: dict[str, Any] | None = None,
) -> str:
    """Ovoz banki metadatasi va arxetipidan ovozning haqiqiy yosh diapazonini (child/young/young_adult/adult/mature_adult) aniqlaydi."""
    vid = str(voice_id or "").strip()
    vname_l = str(voice_name or "").strip().lower()
    arch_l = str(archetype or "").strip().lower()
    known_band = KNOWN_VOICE_AGE_BANDS.get(vid) or KNOWN_VOICE_NAME_AGE_BANDS.get(vname_l) or ""

    if isinstance(bank_cfg, dict):
        vmeta = bank_cfg.get("voice_metadata")
        if isinstance(vmeta, dict) and vid and isinstance(vmeta.get(vid), dict):
            m_band = str(vmeta[vid].get("age_band") or "").strip().lower()
            if m_band:
                return m_band
        archs = bank_cfg.get("archetypes") or {}
        for akey, acfg in archs.items():
            if not isinstance(acfg, dict):
                continue
            for item in list(acfg.get("voices") or []) + list(acfg.get("alternates") or []):
                if not isinstance(item, dict):
                    continue
                ivid = str(item.get("voice_id") or "").strip()
                iname = str(item.get("voice_name") or item.get("name") or "").strip().lower()
                if (vid and ivid == vid) or (vname_l and iname == vname_l):
                    if item.get("age_band"):
                        return str(item["age_band"]).strip().lower()
                    item_known = KNOWN_VOICE_AGE_BANDS.get(ivid) or KNOWN_VOICE_NAME_AGE_BANDS.get(iname) or known_band
                    if item_known:
                        return item_known
                    if acfg.get("age_band"):
                        return str(acfg["age_band"]).strip().lower()
                    return DEFAULT_ARCHETYPE_AGE_BAND.get(str(akey).lower(), "unknown")
            if (vid and str(acfg.get("voice_id") or "").strip() == vid) or (
                vname_l and str(acfg.get("voice_name") or "").strip().lower() == vname_l
            ):
                if known_band:
                    return known_band
                if acfg.get("age_band"):
                    return str(acfg["age_band"]).strip().lower()
                return DEFAULT_ARCHETYPE_AGE_BAND.get(str(akey).lower(), "unknown")

    if known_band:
        return known_band

    if "child" in vname_l or "boy" in vname_l:
        return "child"
    if "young" in vname_l:
        return "young"
    if "deep" in vname_l:
        return "mature_adult"
    if arch_l in DEFAULT_ARCHETYPE_AGE_BAND:
        return DEFAULT_ARCHETYPE_AGE_BAND[arch_l]
    return "unknown"


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-9))


def load_voice_bank(path: Path = BANK_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"min_clone_sec": 18.0, "archetypes": {}}


def measure_segment_f0_and_timbre(y: np.ndarray, sr: int, return_f0_samples: bool = False) -> dict[str, Any]:
    """Audio bo'lakdan F0 (Hz), quyi kvartil (f0_p25), spektral markaz va chastota balansini o'lchaydi."""
    empty: dict[str, Any] = {
        "f0_med": 0.0, "f0_p25": 0.0, "f0_p75": 0.0,
        "centroid_hz": 0.0, "low_ratio": 0.0, "voiced_sec": 0.0,
    }
    if return_f0_samples:
        empty["_f0_frames"] = np.empty(0, dtype=np.float32)
    if len(y) < int(sr * 0.18):
        return empty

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
        return empty

    rms_db = _db(rms)
    active = rms_db > (float(np.percentile(rms_db, 95)) - 22.0)

    # YIN fundamental chastota (2048-sample oyna + trough_threshold=0.15 oktava sakrashini keskin kamaytiradi)
    frame_len = 2048 if len(y16) >= 2048 else 1024
    f0 = librosa.yin(
        y16, fmin=60.0, fmax=420.0, sr=sr16,
        frame_length=frame_len, hop_length=hop, trough_threshold=0.15,
    )
    min_len = min(len(f0), len(active))
    f0 = f0[:min_len]
    active = active[:min_len]
    valid = active & (f0 > 63.0) & (f0 < 410.0) & np.isfinite(f0)

    voiced_sec = float(np.sum(valid) * hop / sr16)
    if np.sum(valid) < 4:
        empty["voiced_sec"] = round(voiced_sec, 2)
        return empty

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

    res: dict[str, Any] = {
        "f0_med": round(f0_med, 1),
        "f0_p25": round(f0_p25, 1),
        "f0_p75": round(f0_p75, 1),
        "centroid_hz": round(centroid_hz, 0),
        "low_ratio": round(low_ratio, 3),
        "voiced_sec": round(voiced_sec, 2),
    }
    if return_f0_samples:
        # Bitta juda uzun (7-10s) qator butun spikerni bosib ketmasligi uchun maksimal 2.5s (~156 freym) namuna olamiz
        if len(vf0) > 156:
            idx = np.linspace(0, len(vf0) - 1, 156, dtype=int)
            vf0 = vf0[idx]
        res["_f0_frames"] = vf0.astype(np.float32)
    return res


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


def classify_archetype(
    f0_med: float,
    f0_p75: float,
    centroid_hz: float,
    low_ratio: float,
    f0_p25: float = 0.0,
) -> str:
    """Akustik xususiyatlardan ovoz arxetipini aniqlaydi (f0_p25 ko'krak chastotasi oktava xatosiga chidamli)."""
    if f0_med <= 0:
        return "male_mid"

    # Asosiy zamonaviy yo'l: f0_p25 (25-persentil) orqali erkak ko'krak registrini aniq ushlash.
    # Multfilm va jangovar filmlarda baqirayotgan erkaklar (Po, Tom Cruise) f0_med=185-205Hz chiqsa ham
    # f0_p25 baribir 85-140Hz atrofida bo'ladi; chuqur ovozli ayollar (Tigress, Zhen) esa p25 >= 160Hz turadi!
    if f0_p25 > 0:
        if f0_p25 < 88.0 and f0_med < 112.0:
            return "male_deep"
        if f0_p25 < 112.0 and f0_med < 145.0:
            return "male_bass"
        if f0_p25 < 148.0 and f0_med < 225.0:
            if f0_med < 168.0:
                return "male_mid"
            return "male_young" if f0_p25 >= 134.0 else "male_mid"
        if f0_p25 < 160.0:
            if f0_med < 185.0 and low_ratio >= 0.14:
                return "male_young"
            return "female_mid"
        # f0_p25 >= 160 Hz -> ayol yoki yosh bola
        if f0_p25 >= 255.0 and f0_med >= 280.0 and low_ratio < 0.05:
            return "child"
        if f0_med >= 245.0:
            return "female_young"
        return "female_mid"

    # Eski 4-argumentli chaqiruvlar uchun zaxira qoidalar
    if f0_med < 118.0:
        return "male_bass"
    if f0_med < 168.0:
        if f0_med >= 158.0 and low_ratio < 0.08 and centroid_hz >= 2050.0:
            return "female_mid"
        return "male_mid"
    if f0_med < 188.0:
        if low_ratio >= 0.14:
            return "male_young"
        return "female_mid"
    if f0_med < 252.0:
        if f0_p75 >= 295.0 and low_ratio < 0.03 and centroid_hz >= 2100.0:
            return "child"
        return "female_mid"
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
    spk_f0_pools: dict[str, list[np.ndarray]] = {}
    for l in lines:
        lid = str(l["id"])
        spk = str(l.get("speaker", "speaker_0"))
        os_t = float(l.get("orig_start") if l.get("orig_start") is not None else l["start"])
        oe_t = float(l.get("orig_end") if l.get("orig_end") is not None else l["end"])
        s0 = max(0, int(os_t * sr))
        e0 = min(n, int(oe_t * sr))
        seg = y[s0:e0]
        st = measure_segment_f0_and_timbre(seg, sr, return_f0_samples=True)
        f0_frames = st.pop("_f0_frames", None)
        st["dur"] = round(max(0.0, (e0 - s0) / sr), 2)
        st["archetype"] = classify_archetype(
            st["f0_med"], st["f0_p75"], st["centroid_hz"], st["low_ratio"], f0_p25=st["f0_p25"]
        )
        st["id"] = lid
        st["speaker"] = spk
        line_stats[lid] = st
        by_spk.setdefault(spk, []).append(st)
        if f0_frames is not None and len(f0_frames) >= 4:
            spk_f0_pools.setdefault(spk, []).append(f0_frames)

    speakers_report: dict[str, Any] = {}
    outliers: list[dict[str, Any]] = []

    for spk, items in by_spk.items():
        valid_items = [x for x in items if x["f0_med"] > 0 and x["voiced_sec"] >= 0.15]
        total_dur = round(sum(x["dur"] for x in items), 2)
        total_voiced = round(sum(x["voiced_sec"] for x in items), 2)

        if valid_items:
            # Barcha qatorlarning (har qator max 2.5s) ovozli freymlaridan umumiy p25 / med / p75 hisoblaymiz:
            # bitta uzun qator yoki baqiriq spikerning haqiqiy ko'krak chastotasini buzib yubormaydi!
            pool = spk_f0_pools.get(spk)
            if pool:
                all_f0 = np.concatenate(pool)
                f0_p25 = float(np.percentile(all_f0, 25))
                f0_med = float(np.median(all_f0))
                f0_p75 = float(np.percentile(all_f0, 75))
            else:
                weights = [min(2.5, max(0.2, x["voiced_sec"])) for x in valid_items]
                f0_p25 = _weighted_median([x["f0_p25"] for x in valid_items], weights)
                f0_med = _weighted_median([x["f0_med"] for x in valid_items], weights)
                f0_p75 = _weighted_median([x["f0_p75"] for x in valid_items], weights)
            weights = [min(2.5, max(0.2, x["voiced_sec"])) for x in valid_items]
            cent = _weighted_median([x["centroid_hz"] for x in valid_items], weights)
            low_r = _weighted_median([x["low_ratio"] for x in valid_items], weights)
            arch = classify_archetype(f0_med, f0_p75, cent, low_r, f0_p25=f0_p25)
        else:
            f0_p25, f0_med, f0_p75, cent, low_r, arch = 0.0, 0.0, 0.0, 0.0, 0.0, "male_mid"

        spk_gender = archetype_gender(arch)
        spk_outliers = []
        for x in valid_items:
            if f0_med <= 0 or x["voiced_sec"] < 1.6:
                continue
            ac = ac_map.get(x["id"], {})
            # Radio/bandpass, uzoqdan shivir (rel_db <= -5.5) YOKI kuchli baqiriq (rel_db >= +1.5 — F0 oktavaga sakraydi!) — jins xatosi emas
            if (
                ac.get("fx") in ("video", "cinema_far")
                or (ac.get("rel_db") is not None and (ac["rel_db"] <= -5.5 or ac["rel_db"] >= 1.5))
            ):
                continue
            semitones = 12.0 * np.log2(max(x["f0_med"], 1.0) / max(f0_med, 1.0))
            x_gender = archetype_gender(x["archetype"])
            # Faqat keskin (>= 9.0 yarimton) va aniq boshqa jins bo'lganda outlier deb hisoblaymiz
            if abs(semitones) >= 9.0 and x_gender != spk_gender:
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
            "f0_p25_hz": round(f0_p25, 1),
            "f0_med_hz": round(f0_med, 1),
            "centroid_hz": round(cent, 0),
            "low_ratio": round(low_r, 3),
            "archetype": arch,
            "archetype_label": ARCHETYPE_LABELS.get(arch, arch),
            "gender": spk_gender,
            "cast_source": "acoustic",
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
        os_t = float(l.get("orig_start") if l.get("orig_start") is not None else l["start"])
        oe_t = float(l.get("orig_end") if l.get("orig_end") is not None else l["end"])
        s0 = max(0, int(os_t * sr))
        e0 = min(n, int(oe_t * sr))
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
            "dur": round(len(seg) / sr, 2),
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
        dur_s = float(r.get("dur") or 0.0)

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

        # 1) Radio / telefon / ekran bandpass tekshiruvi: qisqa baqiriqlar (<0.65s yoki baland >+1.5 dB) telefon deb adashmasligi kerak!
        if dur_s >= 0.65 and rel_db <= 1.5 and low_db < -23.5 and hi_db < -22.0:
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


def iter_archetype_voices(archetype: str, cfg: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Arxetip ichidagi barcha FAOL (retired bo'lmagan) ovozlarni tartib bilan qaytaradi: voices[] -> voice_id -> alt_voice_id."""
    if not isinstance(cfg, dict):
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    v_list = cfg.get("voices")
    if isinstance(v_list, list):
        for idx, item in enumerate(v_list):
            if not isinstance(item, dict):
                continue
            vid = str(item.get("voice_id") or "").strip()
            vname = str(item.get("voice_name") or item.get("name") or f"UzBank_{archetype}_{idx + 1}").strip()
            sfile = str(item.get("sample_file") or "").strip()
            if not vid or vid in seen or is_retired_voice(vid, vname, sfile):
                continue
            seen.add(vid)
            out.append((vid, vname))
    vid = str(cfg.get("voice_id") or "").strip()
    vname = str(cfg.get("voice_name") or f"UzBank_{archetype}").strip()
    sfile = str(cfg.get("sample_file") or "").strip()
    if vid and vid not in seen and not is_retired_voice(vid, vname, sfile):
        seen.add(vid)
        out.append((vid, vname))
    alt_vid = str(cfg.get("alt_voice_id") or "").strip()
    alt_vname = str(cfg.get("alt_voice_name") or f"UzBank_{archetype}_2").strip()
    if alt_vid and alt_vid not in seen and not is_retired_voice(alt_vid, alt_vname):
        seen.add(alt_vid)
        out.append((alt_vid, alt_vname))
    alt_list = cfg.get("alternates")
    if isinstance(alt_list, list):
        for idx, item in enumerate(alt_list):
            if not isinstance(item, dict):
                continue
            avid = str(item.get("voice_id") or "").strip()
            avname = str(item.get("voice_name") or item.get("name") or f"UzBank_{archetype}_alt_{idx + 1}").strip()
            asfile = str(item.get("sample_file") or "").strip()
            if not avid or avid in seen or is_retired_voice(avid, avname, asfile):
                continue
            seen.add(avid)
            out.append((avid, avname))
    return out


def match_elevenlabs_voice(
    archetype: str,
    bank_cfg: dict[str, Any],
    el_voices: list[dict[str, Any]],
    used_ids: set[str] | None = None,
    age_band: str = "unknown",
) -> tuple[str, str]:
    """Arxetip va yosh diapazoni uchun eng mos FAOL (retired bo'lmagan) ElevenLabs ovozini tanlaydi:
    1) voice_bank.json dagi o'zbekcha klon ovoz (age_band mosligi bilan, yosh/bola <-> yetuk bloklanadi)
    2) Aks holda ElevenLabs akkauntidagi jins/yosh/tembrga eng mos ovoz (retired ovozlarsiz).
    """
    from casting_policy import age_group_compatible

    used = used_ids if used_ids is not None else set()
    archs = bank_cfg.get("archetypes", {})
    cfg = archs.get(archetype, {})

    want_gender = archetype_gender(archetype)
    want_age = str(age_band or "unknown").strip().lower()
    forbid_deep = archetype in ("male_young", "male_mid")
    deep_vids: set[str] = set()
    if forbid_deep:
        for dvid, _ in iter_archetype_voices("male_deep", archs.get("male_deep")):
            deep_vids.add(dvid)

    candidates: list[tuple[str, str]] = []
    seen_cand: set[str] = set()

    def _add_cand(vid: str, vname: str, cand_arch: str) -> None:
        if not vid or vid in seen_cand:
            return
        if is_retired_voice(vid, vname, bank_cfg=bank_cfg):
            return
        if forbid_deep and (vid in deep_vids or vname == "UzBank_male_deep"):
            return
        cand_age = get_voice_age_band(vid, vname, cand_arch, bank_cfg=bank_cfg)
        if not age_group_compatible(
            archetype, cand_arch, vname,
            want_age_band=want_age, cand_age_band=cand_age, cand_voice_id=vid, bank_cfg=bank_cfg,
        ):
            return
        seen_cand.add(vid)
        candidates.append((vid, vname))

    for vid, vname in iter_archetype_voices(archetype, cfg):
        _add_cand(vid, vname, archetype)

    for akey, acfg in archs.items():
        if not isinstance(acfg, dict) or akey == archetype:
            continue
        if archetype_gender(akey) != want_gender:
            continue
        if forbid_deep and akey == "male_deep":
            continue
        for vid, vname in iter_archetype_voices(akey, acfg):
            _add_cand(vid, vname, akey)

    for vid, vname in candidates:
        if vid and vid not in used:
            used.add(vid)
            return vid, vname
    if candidates:
        # Agar shu jins/yoshdagi barcha UzBank ovozlari allaqachon ishlatilgan bo'lsa, birinchi mos ovozni qaytaramiz
        vid, vname = candidates[0]
        used.add(vid)
        return vid, vname

    # 2. ElevenLabs mavjud ovozlaridan jins + yosh + tavsif bo'yicha eng aniq mosini tanlash (retired chiqarib tashlanadi!)
    want_gender = archetype_gender(archetype)
    hints = [h.lower() for h in cfg.get("el_hints", [])]

    best_score = -999
    best_voice = None
    for v in el_voices:
        vid = v.get("voice_id", "")
        vname_el = str(v.get("name", ""))
        if not vid or is_retired_voice(vid, vname_el, bank_cfg=bank_cfg):
            continue
        labels = v.get("labels") or {}
        v_gender = str(labels.get("gender", "")).lower()
        v_age = str(labels.get("age", "")).lower()
        v_desc = " ".join([
            vname_el,
            str(v.get("description", "")),
            str(labels.get("description", "")),
            str(labels.get("use_case", "")),
            v_age,
            v_gender,
        ]).lower()

        # Aniq yosh-to'qnashuvini (yetuk ayolga young/schoolgirl yoki yosh qizga old/elder) ElevenLabs fallbackda ham bloklaymiz
        if want_age == "mature_adult" and any(k in v_age or k in v_desc for k in ("young", "teen", "child", "kid", "schoolgirl")):
            continue
        if want_age in ("young", "child") and any(k in v_age or k in v_desc for k in ("old", "elder", "senior")):
            continue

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


def _extract_speaker_voiceprint(y: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> dict[str, Any]:
    """Bitta bo'lak-spiker uchun MFCC[1:20] timbr vektori + F0 (Hz) + jins bahosini hisoblaydi."""
    n = len(y)
    segs = []
    for st, en in spans:
        s0, e0 = max(0, int(st * sr)), min(n, int(en * sr))
        if e0 > s0:
            segs.append(y[s0:e0])
    if not segs:
        return {"vec": None, "f0": 0.0, "dur": 0.0}
    cat = np.concatenate(segs).astype(np.float32)
    dur = len(cat) / sr
    if dur < 0.08:
        return {"vec": None, "f0": 0.0, "dur": dur}
    peak = float(np.abs(cat).max())
    if peak > 1e-6:
        cat = cat * (0.89 / peak)
    cat_16 = librosa.resample(cat, orig_sr=sr, target_sr=16000) if sr != 16000 else cat
    rms = librosa.feature.rms(y=cat_16, frame_length=400, hop_length=160)[0]
    mf = librosa.feature.mfcc(y=cat_16, sr=16000, n_mfcc=20, n_fft=400, hop_length=160)
    act = rms > (float(rms.max()) * 0.12)
    if int(act.sum()) < 3:
        act = np.ones_like(rms, dtype=bool)
    vec = mf[1:, act].mean(axis=1).astype(np.float64)
    f0m = 0.0
    try:
        f0, vf, _ = librosa.pyin(cat_16, fmin=65.0, fmax=420.0, sr=16000)
        f0v = f0[vf & np.isfinite(f0)]
        if len(f0v) >= 3:
            f0m = float(np.median(f0v))
    except Exception:
        pass
    return {"vec": vec, "f0": f0m, "dur": dur}


def merge_chunk_speakers(
    voc_path: Path,
    lines: list[dict[str, Any]],
    threshold: float = 0.52,
) -> dict[str, str]:
    """60-soniyalik Scribe bo'laklaridagi (c0_speaker_0, c1_speaker_1, ...) bir xil aktyorlarni
    MFCC timbr + F0 chastota + 1-ga-1 Hungarian algoritmi bilan global personajlarga birlashtiradi.
    Bitta bo'lak ichidagi ikki xil spiker hech qachon birlashmaydi (cannot-link kafolati)."""
    if not voc_path.exists() or not lines:
        return {}
    chunk_pat = re.compile(r"^c(\d+)_(.+)$")
    by_chunk: dict[int, dict[str, list[tuple[float, float]]]] = {}
    for l in lines:
        spk = str(l.get("speaker", ""))
        m = chunk_pat.match(spk)
        if not m:
            continue
        ci = int(m.group(1))
        by_chunk.setdefault(ci, {}).setdefault(spk, []).append((float(l["start"]), float(l["end"])))
    if len(by_chunk) < 2:
        return {}

    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cosine

    y, sr = sf.read(str(voc_path))
    if y.ndim == 2:
        y = y.mean(axis=1)

    def _vp_dist(a: dict[str, Any], b: dict[str, Any]) -> float:
        if a["vec"] is None or b["vec"] is None:
            return 9.0
        fa, fb = a["f0"], b["f0"]
        # Qattiq jins to'sig'i: aniq erkak (<155Hz) va aniq ayol (>195Hz) hech qachon birlashmaydi
        if fa > 0 and fb > 0:
            if (fa < 155.0 and fb > 195.0) or (fb < 155.0 and fa > 195.0):
                return 9.0
            pit = abs(12.0 * np.log2(max(fa, 50.0) / max(fb, 50.0))) / 12.0
        else:
            pit = 0.25
        cd = float(cosine(a["vec"], b["vec"]))
        if not np.isfinite(cd):
            return 9.0
        d = cd + 0.35 * pit
        # Juda qisqa (<0.8s) shivir-stublar katta asosiy rollarni "yutib yubormasligi" uchun jarima
        if b["dur"] < 0.8:
            d += 0.25
        return d

    globals_vp: list[dict[str, Any]] = []  # [{"id": "speaker_0", "vec": ..., "f0": ..., "dur": ..., "f0_list": [...]}]
    mapping: dict[str, str] = {}

    for ci in sorted(by_chunk.keys()):
        local_spks = sorted(by_chunk[ci].keys())
        local_vps = [_extract_speaker_voiceprint(y, sr, by_chunk[ci][s]) for s in local_spks]

        if not globals_vp:
            for spk, vp in zip(local_spks, local_vps):
                gid = f"speaker_{len(globals_vp)}"
                globals_vp.append({
                    "id": gid,
                    "vec": vp["vec"],
                    "f0": vp["f0"],
                    "dur": max(0.1, vp["dur"]),
                    "f0_items": [(vp["f0"], max(0.1, vp["dur"]))] if vp["f0"] > 0 else [],
                })
                mapping[spk] = gid
            continue

        # 1-ga-1 optimal biriktirish (bir bo'lakdagi 2 spiker bitta global spikerga tushmaydi!)
        cost = np.full((len(local_spks), len(globals_vp)), 9.0, dtype=np.float64)
        for i, lvp in enumerate(local_vps):
            for j, gvp in enumerate(globals_vp):
                cost[i, j] = _vp_dist(lvp, gvp)

        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_local = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= threshold:
                spk = local_spks[r]
                lvp = local_vps[r]
                g = globals_vp[c]
                mapping[spk] = g["id"]
                assigned_local.add(r)
                # Global ovoz izini yangilash (vaznli o'rtacha)
                if lvp["vec"] is not None:
                    w0, w1 = g["dur"], max(0.1, lvp["dur"])
                    if g["vec"] is None:
                        g["vec"] = lvp["vec"]
                    else:
                        g["vec"] = (g["vec"] * w0 + lvp["vec"] * w1) / (w0 + w1)
                    g["dur"] = w0 + w1
                if lvp["f0"] > 0:
                    g["f0_items"].append((lvp["f0"], max(0.1, lvp["dur"])))
                    g["f0"] = _weighted_median([x[0] for x in g["f0_items"]], [x[1] for x in g["f0_items"]])

        # Mos tushmagan yangi personajlar uchun yangi global ID
        for i, (spk, vp) in enumerate(zip(local_spks, local_vps)):
            if i in assigned_local:
                continue
            gid = f"speaker_{len(globals_vp)}"
            globals_vp.append({
                "id": gid,
                "vec": vp["vec"],
                "f0": vp["f0"],
                "dur": max(0.1, vp["dur"]),
                "f0_items": [(vp["f0"], max(0.1, vp["dur"]))] if vp["f0"] > 0 else [],
            })
            mapping[spk] = gid

    for l in lines:
        spk = str(l.get("speaker", ""))
        if spk in mapping:
            l["speaker"] = mapping[spk]
    return mapping


def _extract_jpeg_frame(video_path: Path, timestamp: float, width: int = 480) -> bytes | None:
    """Videodan ko'rsatilgan soniyadagi 1 ta ixcham JPEG kadrni ajratib oladi."""
    try:
        t = max(0.0, float(timestamp))
        proc = subprocess.run(
            [
                FFMPEG_BIN, "-v", "error", "-ss", f"{t:.2f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "6",
                "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
        )
        if proc.returncode == 0 and len(proc.stdout) >= 500:
            return proc.stdout
    except Exception:
        pass
    return None


def _pick_representative_lines(spk_lines: list[dict[str, Any]], max_items: int = 3) -> list[dict[str, Any]]:
    """Spikerning video bo'ylab tarqalgan eng uzun va aniq qatorlarini tanlaydi (bosh/o'rta/oxir)."""
    if not spk_lines:
        return []
    ordered = sorted(spk_lines, key=lambda x: float(x.get("start", 0.0)))
    long_ones = [l for l in ordered if (float(l.get("end", 0.0)) - float(l.get("start", 0.0))) >= 0.8]
    pool = long_ones if len(long_ones) >= max_items else ordered
    if len(pool) <= max_items:
        return pool
    picked: list[dict[str, Any]] = []
    n = len(pool)
    for b in range(max_items):
        s_i = int(b * n / max_items)
        e_i = max(s_i + 1, int((b + 1) * n / max_items))
        bucket = pool[s_i:e_i]
        best = max(bucket, key=lambda l: float(l.get("end", 0.0)) - float(l.get("start", 0.0)))
        picked.append(best)
    return picked


def visual_cast_speakers_gemini(
    video_path: Path | None,
    script: dict[str, Any],
    casting: dict[str, Any],
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Gemini 2.5 Flash (Vision + dialog konteksti) orqali har bir spikerning haqiqiy jinsi,
    arxetipi va personaj nomini aniqlaydi (multfilm/baqiriq akustik xatolarini butunlay yo'q qiladi)."""
    if ps.is_offline_mode():
        return {"applied":False,"reason":"offline"}
    cur_env = env if env is not None else _load_env()
    gem_key = (cur_env.get("GEMINI_API_KEY") or "").strip()
    if not gem_key:
        return {"applied": False, "reason": "no_gemini_key"}

    speakers_report = casting.get("speakers", {})
    if not speakers_report:
        return {"applied": False, "reason": "no_speakers"}

    lines = script.get("lines", [])
    by_spk_lines: dict[str, list[dict[str, Any]]] = {}
    for l in lines:
        by_spk_lines.setdefault(str(l.get("speaker", "speaker_0")), []).append(l)

    # Eng ko'p gapirgan 15 tagacha spikerni tahlil qilamiz
    target_spks = sorted(
        speakers_report.keys(),
        key=lambda s: float(speakers_report[s].get("speech_sec", 0.0)),
        reverse=True,
    )[:15]

    meta = script.get("meta", {}) or {}
    title = meta.get("title") or (video_path.stem if video_path else "Unknown Video")
    src_lang = meta.get("source_lang") or "auto"
    has_video = bool(video_path and video_path.exists())

    parts: list[dict[str, Any]] = []
    parts.append({
        "text": (
            "You are an elite cinema & animation dubbing casting director.\n"
            f"Video title: {title}\n"
            f"Source language: {src_lang}\n\n"
            "Your job: identify the TRUE gender, voice archetype, and short character name for EVERY speaker ID below, "
            "using the provided video keyframes, spoken dialogue lines, and acoustic pitch measurements.\n\n"
            "Allowed 'archetype' values (MUST pick one exact key):\n"
            "- 'male_deep': ultra-deep, raspy, elder master, giant monster, or heavy villain adult male\n"
            "- 'male_bass': deep, authoritative, strict master, older or tough adult male\n"
            "- 'male_mid': standard adult male hero / protagonist / regular man\n"
            "- 'male_young': energetic / youthful / comedic young adult male (late teens to 20s)\n"
            "- 'female_mid': adult woman (warrior, mother, adult female lead)\n"
            "- 'female_young': young woman / bright teenage girl\n"
            "- 'boy': pre-teen / young boy (roughly 10-14 years old)\n"
            "- 'child': small child (under 10 years old)\n\n"
            "CRITICAL RULES:\n"
            "1. Energetic/comedic/shouting adult males (especially in animated films like Kung Fu Panda, anime, or action chases) "
            "often measure high f0_med (175-280 Hz), while their lower quartile f0_p25 is 85-145 Hz. "
            "NEVER classify an adult male character as 'female_*' or 'child'!\n"
            "2. Some video frames may show a listener's reaction shot instead of the speaker. Always cross-check ALL frames + dialogue text + video title together.\n"
            "3. If diarization merged a few lines from another character into one speaker ID, classify by the DOMINANT character speaking the majority of that speaker ID's lines.\n"
            "4. Give a clean short Latin 'character_name' (e.g. 'Po', 'Shifu', 'Tigress', 'Ethan Hunt', or generic Uzbek role like 'Bosh qahramon', 'Ayol', 'Ustoz', max 24 chars).\n"
            "5. Assign distinct male archetypes when clearly appropriate (e.g. elder master -> 'male_bass' or 'male_deep', main hero -> 'male_mid', energetic sidekick/teenager -> 'male_young').\n"
            "6. Set 'is_lead': true ONLY for the main named protagonist(s)/co-lead(s) (e.g. Peter Parker, Po, Flash, Mary Jane, Shifu), and false for generic crowd/background characters ('Basketball Player', 'Student', 'Guard').\n"
            "7. When acoustic_guess says 'borderline_check_video_carefully' (145-165 Hz), IGNORE pitch bias and judge gender STRICTLY from the person actually speaking in the frames and dialogue!\n"
            "8. Judge 'age_band' ('child', 'young', 'young_adult', 'adult', 'mature_adult', 'unknown') from appearance + role + dialogue cues (e.g., an older/middle-aged teacher or parent saying 'a woman my age' MUST be 'mature_adult' and 'female_mid', NEVER 'female_young', even if their voice F0 is high-pitched!). If the speaker is off-screen or unclear, set 'age_band': 'unknown' and 'confidence': 'low'.\n\n"
            "SPEAKERS DATA:\n"
        )
    })

    frames_attached = 0
    for spk in target_spks:
        info = speakers_report[spk]
        slines = by_spk_lines.get(spk, [])
        # 8 tagacha vakil gap matni (bosh/o'rta/oxir va eng uzun qatorlar)
        sample_lines = _pick_representative_lines(slines, max_items=8)
        sample_txt = "\n".join(
            f"  - [{float(l.get('start', 0)):.1f}s-{float(l.get('end', 0)):.1f}s] "
            f"{(l.get('src') or l.get('uz') or '')[:130]}"
            for l in sample_lines
        )
        p25_val = float(info.get("f0_p25_hz") or 0.0)
        ac_hint = (
            "borderline_check_video_carefully"
            if 145.0 <= p25_val <= 165.0
            else str(info.get("archetype") or "unknown")
        )
        parts.append({
            "text": (
                f"\n=== {spk} ===\n"
                f"Stats: lines={info.get('line_count', 0)}, speech={info.get('speech_sec', 0)}s, "
                f"f0_p25={info.get('f0_p25_hz', 0)}Hz, f0_med={info.get('f0_med_hz', 0)}Hz, "
                f"low_ratio={info.get('low_ratio', 0)}, acoustic_guess={ac_hint}\n"
                f"Sample lines:\n{sample_txt}\n"
            )
        })
        if has_video and video_path is not None:
            frame_lines = _pick_representative_lines(slines, max_items=3)
            # Agar spikerda atigi 1-2 ta qator bo'lsa, 1 ta reaction-shotga aldanmaslik uchun uzun qatordan bosh/o'rta/oxir 3 ta kadr olamiz!
            frame_points: list[tuple[float, str]] = []
            if len(frame_lines) < 3 and frame_lines:
                longest = max(frame_lines, key=lambda x: float(x.get("end", 0)) - float(x.get("start", 0)))
                ls, le = float(longest.get("start", 0)), float(longest.get("end", 0))
                ld = le - ls
                ltxt = (longest.get("src") or longest.get("uz") or "")[:100]
                if ld >= 0.8:
                    for frac in (0.18, 0.50, 0.82):
                        frame_points.append((ls + ld * frac, ltxt))
                else:
                    for fl in frame_lines:
                        mid_t = (float(fl.get("start", 0.0)) + float(fl.get("end", 0.0))) / 2.0
                        frame_points.append((mid_t, (fl.get("src") or fl.get("uz") or "")[:100]))
            else:
                for fl in frame_lines:
                    mid_t = (float(fl.get("start", 0.0)) + float(fl.get("end", 0.0))) / 2.0
                    frame_points.append((mid_t, (fl.get("src") or fl.get("uz") or "")[:100]))

            for fi, (ft, ltxt) in enumerate(frame_points[:3], start=1):
                jpg = _extract_jpeg_frame(video_path, ft, width=480)
                if jpg:
                    frames_attached += 1
                    parts.append({"text": f"[{spk} frame {fi} @ {ft:.1f}s] speaking: \"{ltxt}\""})
                    parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(jpg).decode("ascii")}})

    parts.append({
        "text": (
            "\nReturn ONLY valid JSON with this exact structure (include every speaker ID listed above):\n"
            "{\n"
            "  \"speakers\": {\n"
            "    \"speaker_0\": {\n"
            "      \"character_name\": \"Po\",\n"
            "      \"is_lead\": true,\n"
            "      \"gender\": \"male\",\n"
            "      \"archetype\": \"male_mid\",\n"
            "      \"age_band\": \"adult\",\n"
            "      \"role_hint\": \"adult protagonist\",\n"
            "      \"confidence\": \"high\",\n"
            "      \"reason\": \"Short 1-sentence justification\"\n"
            "    }\n"
            "  }\n"
            "}"
        )
    })

    raw_resp: dict[str, Any] | None = None
    used_model = ""
    last_err = ""
    for gmodel, wait_s in (
        ("gemini-2.5-flash", 2.5),
        ("gemini-2.5-flash", 5.0),
        ("gemini-2.5-flash-lite", 2.0),
        ("gemini-2.5-flash", 0.0),
    ):
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={gem_key}"
            payload = json.dumps({
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "temperature": 0.1,
                },
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            ps.guard_network_call("external")
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["candidates"][0]["content"]["parts"][0]["text"]
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict) and isinstance(parsed.get("speakers"), dict):
                    raw_resp = parsed
                    used_model = gmodel
                    break
        except Exception as e:
            last_err = str(e)[:200]
            print(f"[auto_cast vision] {gmodel} xatosi: {last_err}", flush=True)
            if wait_s > 0:
                time.sleep(wait_s)

    if not raw_resp:
        return {"applied": False, "reason": f"gemini_failed: {last_err}", "frames": frames_attached}

    updated: dict[str, Any] = {}
    vis_spks = raw_resp.get("speakers", {})
    for spk in target_spks:
        v = vis_spks.get(spk)
        if not isinstance(v, dict):
            continue
        arch = str(v.get("archetype") or "").strip().lower()
        conf = str(v.get("confidence") or "medium").strip().lower()
        cname = re.sub(r"\s+", " ", str(v.get("character_name") or "").strip())[:28]
        reason = str(v.get("reason") or "").strip()[:220]
        if arch not in VALID_ARCHETYPES:
            continue

        info = speakers_report[spk]
        old_arch = info.get("archetype")
        old_gender = info.get("gender")
        info["acoustic_archetype"] = old_arch
        info["acoustic_gender"] = old_gender

        if conf != "low":
            new_gender = archetype_gender(arch)
            info["archetype"] = arch
            info["archetype_label"] = ARCHETYPE_LABELS.get(arch, arch)
            info["gender"] = new_gender
            info["cast_source"] = "gemini_vision"
            if cname:
                info["character_name"] = cname
            info["is_lead"] = bool(v.get("is_lead", False))
            info["visual_confidence"] = conf
            info["visual_reason"] = reason
            v_age = str(v.get("age_band") or "").strip().lower()
            if v_age in ("child", "young", "young_adult", "adult", "mature_adult", "unknown"):
                info["visual_age_band"] = v_age
            v_role = str(v.get("role_hint") or "").strip()[:80]
            if v_role:
                info["visual_role_hint"] = v_role

            # Agar jins o'zgargan bo'lsa, eski jinsga nisbatan xato belgilangan outlier'larni tozalaymiz
            if new_gender != old_gender and info.get("outlier_line_ids"):
                all_outs = casting.get("outliers", [])
                kept_ids = []
                for oid in info["outlier_line_ids"]:
                    o_obj = next((o for o in all_outs if o.get("id") == oid and o.get("assigned_speaker") == spk), None)
                    if o_obj and archetype_gender(o_obj.get("detected_archetype", "")) != new_gender:
                        kept_ids.append(oid)
                info["outlier_line_ids"] = kept_ids
                casting["outliers"] = [
                    o for o in all_outs
                    if not (o.get("assigned_speaker") == spk and o.get("id") not in kept_ids)
                ]
            updated[spk] = {
                "from": old_arch,
                "to": arch,
                "character_name": cname,
                "confidence": conf,
                "reason": reason,
            }

    return {
        "applied": bool(updated),
        "model": used_model,
        "frames": frames_attached,
        "updated": updated,
    }


def extract_campplus_embeddings(
    voc_path: Path,
    lines: list[dict[str, Any]],
    work_dir: Path,
    min_dur: float = 0.45,
) -> dict[str, np.ndarray]:
    """Mavjud local CAM++ (campplus.onnx) modeli yordamida har bir >=0.45s qator uchun
    192-o'lchamli L2-normallashtirilgan ovoz izini (embedding) ~2-3 soniyada ajratadi (0 kredit)."""
    if not voc_path.exists() or not CAMPPLUS_ONNX.exists() or not COSY_PY.exists() or not SPK_EMBED_SCRIPT.exists():
        return {}
    specs: dict[str, list[Any]] = {}
    for l in lines:
        lid = str(l["id"])
        os_t = float(l.get("orig_start") if l.get("orig_start") is not None else l["start"])
        oe_t = float(l.get("orig_end") if l.get("orig_end") is not None else l["end"])
        if oe_t - os_t >= min_dur:
            specs[lid] = [str(voc_path), round(os_t, 3), round(oe_t, 3)]
    if not specs:
        return {}
    tmp_in = work_dir / "_cam_in.json"
    tmp_out = work_dir / "_cam_out.json"
    try:
        tmp_in.write_text(json.dumps(specs), encoding="utf-8")
        proc = subprocess.run(
            [str(COSY_PY), str(SPK_EMBED_SCRIPT), str(CAMPPLUS_ONNX), str(tmp_in), str(tmp_out)],
            env={**os.environ, "PYTHONPATH":str(ROOT/"tools/offline"), "DUB_OFFLINE":"1","OMP_NUM_THREADS":"2"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if proc.returncode != 0 or not tmp_out.exists():
            print(f"[auto_cast cam++] ishga tushmadi (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'ignore')[-200:]}", flush=True)
            return {}
        raw = json.loads(tmp_out.read_text(encoding="utf-8"))
        out: dict[str, np.ndarray] = {}
        for k, v in raw.items():
            vec = np.asarray(v, dtype=np.float32)
            nrm = float(np.linalg.norm(vec))
            if vec.size >= 64 and nrm > 1e-8:
                out[str(k)] = vec / nrm
        return out
    except Exception as e:
        print(f"[auto_cast cam++] xatosi: {e}", flush=True)
        return {}
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def analyze_campplus_casting(
    voc_path: Path,
    lines: list[dict[str, Any]],
    casting: dict[str, Any],
    acoustics: dict[str, dict[str, Any]],
    work_dir: Path,
    split_cam_outliers: bool = True,
) -> dict[str, Any]:
    """CAM++ embedding + f0_p25 birlashmasi orqali:
    1) Har bir spikerning toza 192-dim ovoz profilini (centroid) hisoblaydi (Voice Lock uchun saqlanadi).
    2) Scribe 2 ga bo'lib yuborgan bir xil aktyorlarni (same_voice_pairs, cos>=0.80) aniqlaydi.
    3) Qisqa (>=0.55s) replikalarda ham boshqa jins/personaj aralashib qolgan qatorlarni
       (masalan Tigress ichidagi Monkey #7/#21/#23) aniqlaydi va avtomatik ajratadi."""
    embs = extract_campplus_embeddings(voc_path, lines, work_dir, min_dur=0.45)
    if not embs:
        return {"enabled": False, "reason": "campplus_unavailable_or_empty"}

    speakers_report = casting.get("speakers", {})
    line_stats = casting.get("lines", {})

    # 1. Har bir spiker uchun jinsga mos toza qatorlardan centroid (ovoz profili) qurish
    by_spk_lines: dict[str, list[dict[str, Any]]] = {}
    for l in lines:
        by_spk_lines.setdefault(str(l.get("speaker", "speaker_0")), []).append(l)

    centroids: dict[str, np.ndarray] = {}
    for spk, slines in by_spk_lines.items():
        spk_info = speakers_report.get(spk, {})
        spk_gender = spk_info.get("gender", "male")
        all_items: list[tuple[np.ndarray, float]] = []
        clean_items: list[tuple[np.ndarray, float]] = []
        for l in slines:
            lid = str(l["id"])
            vec = embs.get(lid)
            if vec is None:
                continue
            st = line_stats.get(lid, {})
            dur = min(3.0, max(0.3, float(st.get("dur") or (float(l["end"]) - float(l["start"])))))
            p25 = float(st.get("f0_p25") or 0.0)
            all_items.append((vec, dur))
            if spk_gender == "female":
                if p25 >= 140.0 or p25 == 0.0:
                    clean_items.append((vec, dur))
            elif spk_gender == "male":
                if 0.0 < p25 < 155.0:
                    clean_items.append((vec, dur))
            else:
                clean_items.append((vec, dur))
        pool = clean_items if len(clean_items) >= 2 else all_items
        if not pool:
            continue
        acc = np.zeros_like(pool[0][0], dtype=np.float64)
        wsum = 0.0
        for v, w in pool:
            acc += v.astype(np.float64) * w
            wsum += w
        nrm = float(np.linalg.norm(acc))
        if nrm > 1e-8:
            centroids[spk] = (acc / nrm).astype(np.float32)

    # 2. Spikerlararo o'xshashlik matritsasi va bir xil aktyor juftliklari (cos >= 0.80 + bir xil jins)
    sim_matrix: dict[str, dict[str, float]] = {}
    same_voice_pairs: list[dict[str, Any]] = []
    same_pair_set: set[tuple[str, str]] = set()
    spk_keys = sorted(centroids.keys())
    for i, s1 in enumerate(spk_keys):
        sim_matrix[s1] = {}
        for j, s2 in enumerate(spk_keys):
            val = round(float(np.dot(centroids[s1], centroids[s2])), 3)
            sim_matrix[s1][s2] = val
            if j > i:
                g1 = speakers_report.get(s1, {}).get("gender", "")
                g2 = speakers_report.get(s2, {}).get("gender", "")
                if g1 and g1 == g2 and val >= 0.80:
                    same_voice_pairs.append({"a": s1, "b": s2, "similarity": val, "gender": g1})
                    same_pair_set.add((s1, s2))
                    same_pair_set.add((s2, s1))

    # 3. Har bir >=0.55s qatorni CAM++ + f0_p25 bo'yicha tekshirish
    cam_outliers: list[dict[str, Any]] = []
    cam_suspects: list[dict[str, Any]] = []
    for l in lines:
        lid = str(l["id"])
        spk = str(l.get("speaker", "speaker_0"))
        vec = embs.get(lid)
        if vec is None or spk not in centroids:
            continue
        st = line_stats.get(lid, {})
        ac = acoustics.get(lid, {})
        dur = float(st.get("dur") or (float(l["end"]) - float(l["start"])))
        if dur < 0.55:
            continue
        p25 = float(st.get("f0_p25") or 0.0)
        f0_med = float(st.get("f0_med") or 0.0)
        rel_db = ac.get("rel_db")
        spk_gender = speakers_report.get(spk, {}).get("gender", "male")

        self_sim = float(np.dot(vec, centroids[spk]))
        best_other_spk, best_other_sim = "", -1.0
        for ospk, ovec in centroids.items():
            if ospk == spk:
                continue
            sv = float(np.dot(vec, ovec))
            if sv > best_other_sim:
                best_other_sim = sv
                best_other_spk = ospk

        # Yuqori ishonchli boshqa jinsli aralash qator (masalan ayol spiker ichidagi chuqur erkak #7/#21/#23)
        det_arch = ""
        reason = ""
        if spk_gender == "female" and 0.0 < p25 < 126.0 and 0.0 < f0_med < 185.0 and self_sim < 0.44:
            det_arch = "male_bass" if (p25 < 102.0 and f0_med < 130.0) else "male_mid"
            reason = f"Ayol spiker ({spk}) ichida erkak ovozi: p25={p25:.0f}Hz, CAM++={self_sim:.2f}"
        elif (
            spk_gender == "male"
            and dur >= 0.65
            and p25 >= 182.0
            and f0_med >= 215.0
            and (rel_db is None or rel_db < 1.5)
            and self_sim < 0.40
        ):
            det_arch = "female_mid"
            reason = f"Erkak spiker ({spk}) ichida ayol ovozi: p25={p25:.0f}Hz, CAM++={self_sim:.2f}"

        if det_arch:
            item = {
                "id": lid,
                "assigned_speaker": spk,
                "self_sim": round(self_sim, 3),
                "best_other_speaker": best_other_spk,
                "best_other_sim": round(best_other_sim, 3),
                "line_p25_hz": round(p25, 1),
                "line_f0_hz": round(f0_med, 1),
                "detected_archetype": det_arch,
                "detected_label": ARCHETYPE_LABELS.get(det_arch, det_arch),
                "reason": reason,
                "source": "campplus",
            }
            cam_outliers.append(item)
            continue

        # O'rta ishonchli shubhali qator (QA Rejissyor panelida ko'rsatish uchun)
        is_cross_match = (
            dur >= 0.70
            and best_other_spk
            and (spk, best_other_spk) not in same_pair_set
            and best_other_sim >= 0.52
            and (best_other_sim - self_sim) >= 0.14
        )
        is_low_sim = dur >= 0.75 and self_sim < 0.34
        if is_cross_match or is_low_sim:
            cam_suspects.append({
                "id": lid,
                "assigned_speaker": spk,
                "self_sim": round(self_sim, 3),
                "best_other_speaker": best_other_spk,
                "best_other_sim": round(best_other_sim, 3),
                "line_p25_hz": round(p25, 1),
                "reason": (
                    f"CAM++ bo'yicha {best_other_spk} ga yaqinroq ({best_other_sim:.2f} vs {self_sim:.2f})"
                    if is_cross_match
                    else f"CAM++ ovoz mosligi past ({self_sim:.2f})"
                ),
            })

    # 4. Yuqori ishonchli boshqa jinsli CAM++ qatorlarni avtomatik alohida rolga ajratish
    reassigned: list[dict[str, Any]] = []
    if split_cam_outliers and cam_outliers:
        out_by_id = {o["id"]: o for o in cam_outliers}
        new_role_lines: dict[str, list[dict[str, Any]]] = {}
        for l in lines:
            lid = str(l["id"])
            if lid not in out_by_id:
                continue
            o = out_by_id[lid]
            det_arch = o["detected_archetype"]
            det_gender = archetype_gender(det_arch)
            # Agar mavjud boshqa spikerning jinsi mos va CAM++ >= 0.52 bo'lsa o'shanga, aks holda yangi cam_<gender> rolga
            target_spk = ""
            b_spk = o.get("best_other_speaker", "")
            if b_spk and o.get("best_other_sim", 0.0) >= 0.52:
                if speakers_report.get(b_spk, {}).get("gender") == det_gender:
                    target_spk = b_spk
            if not target_spk:
                target_spk = f"cam_{det_arch}"
            old_spk = l["speaker"]
            l["speaker"] = target_spk
            o["reassigned_to"] = target_spk
            reassigned.append({"id": lid, "from": old_spk, "to": target_spk, "archetype": det_arch})
            new_role_lines.setdefault(target_spk, []).append(l)

        # Yangi yaratilgan cam_* rollarni speakers_report va centroids ga qo'shish
        for nspk, nlines in new_role_lines.items():
            if nspk in speakers_report:
                speakers_report[nspk]["line_count"] = int(speakers_report[nspk].get("line_count", 0)) + len(nlines)
                continue
            arch = nspk.replace("cam_", "", 1)
            if arch not in VALID_ARCHETYPES:
                arch = "male_mid"
            tot_d = round(sum(max(0.1, float(x["end"]) - float(x["start"])) for x in nlines), 2)
            p25s = [float(line_stats.get(str(x["id"]), {}).get("f0_p25") or 0.0) for x in nlines]
            meds = [float(line_stats.get(str(x["id"]), {}).get("f0_med") or 0.0) for x in nlines]
            p25v = [v for v in p25s if v > 0]
            medv = [v for v in meds if v > 0]
            lbl = ARCHETYPE_LABELS.get(arch, arch)
            speakers_report[nspk] = {
                "line_count": len(nlines),
                "speech_sec": tot_d,
                "voiced_sec": tot_d,
                "f0_p25_hz": round(float(np.median(p25v)), 1) if p25v else 0.0,
                "f0_med_hz": round(float(np.median(medv)), 1) if medv else 0.0,
                "centroid_hz": 0.0,
                "low_ratio": 0.2,
                "archetype": arch,
                "archetype_label": lbl,
                "gender": archetype_gender(arch),
                "character_name": f"{lbl} (CAM++)",
                "cast_source": "campplus_split",
                "strategy": "voice_bank",
                "outlier_line_ids": [],
            }
            nvecs = [embs[str(x["id"])] for x in nlines if str(x["id"]) in embs]
            if nvecs:
                c = np.mean(nvecs, axis=0)
                nrm = float(np.linalg.norm(c))
                if nrm > 1e-8:
                    centroids[nspk] = (c / nrm).astype(np.float32)

    # 5. Toza 192-dim spiker profillarini speaker_embeddings.json ga saqlash (Voice Lock va seriallar uchun!)
    emb_path = work_dir / "speaker_embeddings.json"
    emb_payload = {
        "model": "campplus.onnx",
        "speakers": {
            spk: {
                "gender": speakers_report.get(spk, {}).get("gender", ""),
                "archetype": speakers_report.get(spk, {}).get("archetype", ""),
                "character_name": speakers_report.get(spk, {}).get("character_name", spk),
                "embedding": [round(float(x), 5) for x in vec.tolist()],
            }
            for spk, vec in centroids.items()
        },
    }
    emb_path.write_text(json.dumps(emb_payload, ensure_ascii=False), encoding="utf-8")

    # Eski casting.outliers ga CAM++ topilmalarini ham (takrorlanmasdan) qo'shib qo'yamiz
    existing_out_ids = {str(o.get("id")) for o in casting.get("outliers", [])}
    for o in cam_outliers:
        if o["id"] not in existing_out_ids:
            casting.setdefault("outliers", []).append(o)

    return {
        "enabled": True,
        "embedded_lines": len(embs),
        "speaker_profiles": len(centroids),
        "speaker_similarity": sim_matrix,
        "same_voice_pairs": same_voice_pairs,
        "cam_outliers": cam_outliers,
        "cam_suspects": cam_suspects,
        "reassigned": reassigned,
    }


def apply_auto_cast_and_acoustics(
    work_dir: Path,
    script_path: Path,
    apply_acoustics: bool = True,
    split_outliers: bool = False,
    min_clone_sec: float | None = None,
    merge_chunks: bool = True,
    video_path: Path | None = None,
    use_vision: bool = True,
    use_campplus: bool = True,
    split_cam_outliers: bool = True,
) -> dict[str, Any]:
    """Loyiha ustida Bo'laklararo Spiker Birlashtirish + Avto-Kasting (Akustik + Gemini Vision + CAM++) + Avto-Akustika bajaradi."""
    bank = load_voice_bank()
    if min_clone_sec is None:
        min_clone_sec = float(bank.get("min_clone_sec", 18.0))

    voc_path = work_dir / "01_separate/vocals.wav"
    script = json.loads(script_path.read_text(encoding="utf-8"))
    lines = script.get("lines", [])

    # Agar video_path berilmagan bo'lsa, script.meta.source dan avtomatik topamiz
    resolved_video = video_path
    if resolved_video is None:
        src_rel = str((script.get("meta") or {}).get("source") or "").strip()
        if src_rel:
            cand = Path(src_rel)
            if not cand.is_absolute():
                cand = ROOT / cand
            if cand.exists():
                resolved_video = cand
        if resolved_video is None and (work_dir / "source.mp4").exists():
            resolved_video = work_dir / "source.mp4"

    changed_script = False

    # 0. Bo'laklararo spiker birlashtirish (c0_speaker_* + c1_speaker_* -> speaker_0, speaker_1, ...)
    chunk_merge_map: dict[str, str] = {}
    if merge_chunks:
        chunk_merge_map = merge_chunk_speakers(voc_path, lines)
        if chunk_merge_map:
            changed_script = True
            # Eski c0_/c1_ character yozuvlarini tozalab yangi global spikerlarga moslash
            old_chars = script.get("characters", {}) or {}
            new_chars: dict[str, Any] = {}
            for l in lines:
                s = str(l.get("speaker", ""))
                if s and s not in new_chars:
                    new_chars[s] = old_chars.get(s, {"name": s})
            script["characters"] = new_chars

    acoustics = analyze_cinema_acoustics(voc_path, lines)
    casting = analyze_speakers_casting(voc_path, lines, min_clone_sec=min_clone_sec, acoustics=acoustics)

    # 1.5. Gemini 2.5 Flash Visual + Kontekst Kasting (ekrandagi personaj va dialog bo'yicha 100% aniq jins/rol!)
    vision_info: dict[str, Any] = {"applied": False, "reason": "disabled"}
    if use_vision:
        vision_info = visual_cast_speakers_gemini(resolved_video, script, casting)

    # 1.75. CAM++ Neural Speaker Embeddings: toza spiker profillari + bir xil aktyor juftliklari + qisqa qatorlardagi aralash jinslarni ajratish!
    cam_info: dict[str, Any] = {"enabled": False, "reason": "disabled"}
    if use_campplus:
        cam_info = analyze_campplus_casting(
            voc_path, lines, casting, acoustics, work_dir,
            split_cam_outliers=split_cam_outliers,
        )
        if cam_info.get("reassigned"):
            changed_script = True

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

    # Arxetip va personaj nomini script.json (characters + meta.speaker_names) ga yozish
    chars = script.setdefault("characters", {})
    meta = script.setdefault("meta", {})
    spk_names = meta.setdefault("speaker_names", {})
    for spk, info in casting.get("speakers", {}).items():
        c = chars.setdefault(spk, {"name": spk})
        c["gender"] = info["gender"]
        c["archetype"] = info["archetype"]
        c["f0_p25_hz"] = info.get("f0_p25_hz", 0.0)
        c["f0_med_hz"] = info["f0_med_hz"]
        c["speech_sec"] = info["speech_sec"]
        cname = str(info.get("character_name") or "").strip()
        if cname:
            c["name"] = cname
            if not spk_names.get(spk) or spk_names.get(spk) == spk:
                spk_names[spk] = cname
        changed_script = True

    # Avto-Akustika qo'llash + cinema_far qatorlarida sun'iy [softly]/[whispers] pichirlashini tozalash!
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
            # Uzoqdan (zal/ko'cha) gapirganda [softly]/[whispers] qo'shilib qolsa pichirlashga aylanib ketadi — tozalaymiz!
            if l["fx"] == "cinema_far" and not (l.get("manual_delivery_override") or (l.get("delivery_plan") or {}).get("delivery_style")=="whisper"):
                emo = l.setdefault("emotion", {})
                et = str(emo.get("el_tags") or "")
                if re.search(r"\[\s*(?:softly|whispers?)\s*\]", et, flags=re.I):
                    cleaned = re.sub(r"\[\s*(?:softly|whispers?)\s*\]", "", et, flags=re.I)
                    cleaned = re.sub(r"\s+", " ", cleaned).strip()
                    txt_uz = str(l.get("uz") or "").strip()
                    emo["el_tags"] = cleaned or ("[urgent]" if txt_uz.endswith("!") else "[casual]")
            acoustics_applied += 1
            changed_script = True

    if apply_acoustics:
        from workflow import apply_delivery
        apply_delivery(lines,voc_path)
        changed_script=True
    if changed_script:
        script_path.write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "chunk_merge_map": chunk_merge_map,
        "casting": casting,
        "vision_casting": vision_info,
        "campplus": cam_info,
        "acoustics": acoustics,
        "acoustics_applied": acoustics_applied,
        "split_outliers_applied": bool((split_outliers and casting.get("outliers")) or cam_info.get("reassigned")),
    }
    rep_path = work_dir / "auto_cast_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _load_env() -> dict[str, str]:
    if ps.is_offline_mode():
        return {k:v for k,v in os.environ.items() if not k.endswith(("_API_KEY","_TOKEN"))}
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
    ps.guard_network_call("external")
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
    ap = argparse.ArgumentParser(description="Avto-Kasting (Akustik + Gemini Vision) va Avto-Akustika")
    ap.add_argument("--work", type=Path, help="Loyiha work papkasi (masalan work/ep_ru)")
    ap.add_argument("--script", type=Path, help="script.json yo'li")
    ap.add_argument("--video", type=Path, default=None, help="Asl video (.mp4) yo'li (Gemini Visual Kasting uchun)")
    ap.add_argument("--no-vision", action="store_true", help="Gemini Visual Kastingni o'chirib faqat akustik tahlil ishlatish")
    ap.add_argument("--no-campplus", action="store_true", help="CAM++ neural spiker tahlilini o'chirish")
    ap.add_argument("--no-cam-split", action="store_true", help="CAM++ topgan boshqa jinsli qatorlarni avtomatik ajratmaslik")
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
        video_path=a.video.resolve() if a.video else None,
        use_vision=not a.no_vision,
        use_campplus=not a.no_campplus,
        split_cam_outliers=not a.no_cam_split,
    )
    vis = rep.get("vision_casting") or {}
    cam = rep.get("campplus") or {}
    print(
        f"\n=== AVTO-KASTING NATIJASI (vision={vis.get('applied')}, model={vis.get('model', '-')}, "
        f"frames={vis.get('frames', 0)}, cam++={cam.get('enabled')}, split={len(cam.get('reassigned') or [])}) ==="
    )
    for spk, info in rep["casting"]["speakers"].items():
        cname = f" [{info['character_name']}]" if info.get("character_name") else ""
        src_tag = info.get("cast_source", "acoustic")
        print(
            f"  {spk:12s}{cname:16s} | p25={info.get('f0_p25_hz', 0):5.1f} med={info['f0_med_hz']:5.1f} Hz "
            f"| {info['archetype']:12s} ({info['archetype_label']}) [{src_tag}] "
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
