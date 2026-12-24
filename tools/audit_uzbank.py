#!/usr/bin/env python3
"""
audit_uzbank.py — UzBank ovoz namunalarini 100% oflayn, xolis va qayta ishlatiladigan
lokal audit qilish hamda keyingi A/B sinov matritsasini tayyorlash vositasi.

Fayl nomidan jins yoki uzunlik taxmin qilmaydi — haqiqiy audio signalni o'lchaydi:
  - real davomiylik, faol toza nutq soniyalari, kanal, sample rate
  - SNR, fon darajasi (p15), clipping, uzun sukunatlar, kesilgan gap oxiri
  - ikkinchi ovoz / fon dialogi ehtimoli (oynali F0 sakrashi + energiya profili)
  - tembr barqarorligi va ijro qamrovi (normal/quiet/loud)
  - manba turi (studio vs movie_dub), shubhali joylar taymkodlari
  - A/B sinov matritsasi rejasi (sintez qilinmagan kataklar ochiq qoldiriladi)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from delivery_engine import extract_segment_acoustic_features  # noqa: E402

AB_TEST_PROMPTS = [
    {"scenario": "oddiy_suhbat", "label": "Oddiy suhbat", "text": "Bugun kechqurun hammamiz o'sha eski bekatda uchrashamiz, kechikma."},
    {"scenario": "samimiy_past", "label": "Samimiy past ovoz", "text": "Xavotir olma, hammasi yaxshi bo'ladi, men yoningdaman."},
    {"scenario": "haqiqiy_pichirlash", "label": "Haqiqiy pichirlash", "text": "[whispers] Jim bo'l, eshik ortida kimdir turibdi, ovozingni chiqarma."},
    {"scenario": "uzoq_chaqiriq", "label": "Uzoq chaqiriq", "text": "Hoy! Bu yoqqa qara, tezroq yugurib kel!"},
    {"scenario": "gazab", "label": "G'azab", "text": "[angry] Yetar endi! Senga necha marta aytishim kerak, to'xtat buni!"},
    {"scenario": "sokin_tahdid", "label": "Sokin tahdid", "text": "[serious] Agar yana bir qadam tashlasang, nima bo'lishini o'zing yaxshi bilasan."},
    {"scenario": "hayrat", "label": "Hayrat", "text": "[surprised] Nima?! Sen buni chindan ham yolg'iz o'zing uddaladingmi?"},
    {"scenario": "tez_gap", "label": "Tez gap", "text": "Tezroq chiq, mashina kutib turibdi, uch daqiqada u yerda bo'lishimiz shart!"},
    {"scenario": "qisqa_javob", "label": "Qisqa javob", "text": "Ha, albatta."},
    {"scenario": "soroq", "label": "Oddiy so'roq", "text": "Bu xatni senga kim berdi va qachon olib keldi?"},
]


def _fmt_tc(sec: float) -> str:
    m = int(sec // 60)
    s = sec % 60.0
    return f"{m:02d}:{s:04.1f}"


def audit_single_sample(audio_path: Path, source_type: str = "unknown") -> dict[str, Any]:
    """Bitta audio namunani oflayn to'liq tahlil qiladi (asl faylga tegmaydi!)."""
    if not audio_path.exists():
        return {"path": str(audio_path), "exists": False, "error": "Fayl topilmadi"}

    info = sf.info(str(audio_path))
    y, sr = sf.read(str(audio_path), dtype="float32")
    channels = 1 if y.ndim == 1 else int(y.shape[1])
    y_mono = y.mean(axis=1) if y.ndim == 2 else y
    dur = len(y_mono) / max(1, sr)

    if len(y_mono) < int(sr * 0.2):
        return {"path": str(audio_path), "exists": True, "duration_sec": round(dur, 2), "error": "Juda qisqa audio"}

    # 1) 25ms kadrlar bo'yicha RMS va faol nutq soniyalari
    fl, hop = int(sr * 0.025), int(sr * 0.010)
    nf = 1 + max(0, (len(y_mono) - fl) // hop)
    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    f_rms = np.sqrt(np.mean(y_mono[idx] ** 2, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(np.maximum(f_rms, 1e-6))

    p95 = float(np.percentile(f_db, 95))
    p10 = float(np.percentile(f_db, 10))
    snr_db = round(max(0.0, p95 - p10), 1)
    active_thr = max(p95 - 24.0, -48.0)
    active_mask = f_db >= active_thr
    active_speech_sec = round(float(np.sum(active_mask) * hop / sr), 2)

    # 2) Clipping
    clip_samples = int(np.sum(np.abs(y_mono) >= 0.995))
    clip_ratio = round(clip_samples / max(1, len(y_mono)), 6)

    # 3) Uzun sukunatlar (> 1.5s) va kesilgan gap oxirlari (clipping/abrupt drop)
    long_silences: list[dict[str, Any]] = []
    cur_s = None
    for fi, act in enumerate(np.append(active_mask, True)):
        if not act and cur_s is None:
            cur_s = fi
        elif act and cur_s is not None:
            s_dur = (fi - cur_s) * 0.01
            if s_dur >= 1.5:
                long_silences.append({
                    "start": round(cur_s * 0.01, 2),
                    "end": round(fi * 0.01, 2),
                    "dur": round(s_dur, 2),
                    "tc": _fmt_tc(cur_s * 0.01),
                })
            cur_s = None

    # Abrupt cut detection: faol nutqdan 10ms ichida >30 dB keskin tushish
    abrupt_cuts = 0
    for fi in range(1, len(f_db) - 1):
        if f_db[fi - 1] > p95 - 12.0 and (f_db[fi - 1] - f_db[fi]) > 30.0:
            abrupt_cuts += 1

    # 4) Oynali (2.5s) tahlil: tembr barqarorligi, ikkinchi ovoz / fon dialogi shubhalari, ijro qamrovi
    win_sec = 2.5
    win_n = int(sr * win_sec)
    hop_n = int(sr * 1.5)
    win_f0s: list[float] = []
    win_centroids: list[float] = []
    win_dbs: list[float] = []
    suspect_spots: list[dict[str, Any]] = []

    for pos in range(0, max(1, len(y_mono) - win_n + 1), hop_n):
        seg = y_mono[pos : pos + win_n]
        feats = extract_segment_acoustic_features(seg, sr)
        if feats["active_rms_db"] < active_thr:
            continue
        win_dbs.append(feats["active_rms_db"])
        if feats["f0_med"] > 0:
            win_f0s.append(feats["f0_med"])
        if feats["centroid_hz"] > 0:
            win_centroids.append(feats["centroid_hz"])
        # Shubhali joy: F0 ichki sakrashi juda katta (> 95 Hz) — ikkinchi ovoz aralashuvi ehtimoli
        if feats["f0_iqr"] >= 95.0:
            t_sec = pos / sr
            suspect_spots.append({
                "time_sec": round(t_sec, 1),
                "tc": _fmt_tc(t_sec),
                "reason": f"Katta F0 sakrashi (IQR={feats['f0_iqr']:.0f} Hz) — ikkinchi ovoz yoki fon dialogi ehtimoli",
                "f0_med": feats["f0_med"],
                "f0_iqr": feats["f0_iqr"],
            })

    f0_med = round(float(np.median(win_f0s)), 1) if win_f0s else 0.0
    f0_std = round(float(np.std(win_f0s)), 1) if len(win_f0s) >= 2 else 0.0
    cent_std = round(float(np.std(win_centroids)), 1) if len(win_centroids) >= 2 else 0.0

    # Ijro qamrovi (normal/quiet/loud oynalar ulushi — yetishmasligi klon qila olmaslikka tenglashtirilmaydi!)
    med_db = float(np.median(win_dbs)) if win_dbs else -20.0
    quiet_w = sum(1 for d in win_dbs if d <= med_db - 4.5)
    loud_w = sum(1 for d in win_dbs if d >= med_db + 4.0)
    normal_w = max(0, len(win_dbs) - quiet_w - loud_w)

    # Pauza ichidagi fon qoldig'i (bleed) bahosi: -60..-26 dB oralig'idagi past qatlam ulushi
    non_digital_sil = f_db[f_db > -62.0]
    bleed_band = np.sum((non_digital_sil >= -46.0) & (non_digital_sil <= -26.0))
    bleed_ratio = round(float(bleed_band / max(1, len(non_digital_sil))), 3)

    # Bitta umumiy raqam emas, aniq faktlar va ogohlantirishlar
    warnings: list[str] = []
    if clip_samples > 20:
        warnings.append(f"Clipping aniqlandi ({clip_samples} namuna)")
    if len(long_silences) > 3:
        warnings.append(f"{len(long_silences)} ta uzun sukunat (>=1.5s)")
    if f0_std > 45.0:
        warnings.append(f"Yuqori F0 tarqoqligi (std={f0_std:.1f} Hz) — ikkinchi spiker yoki kuchli emotsiya ehtimoli")
    if source_type == "movie_dub" and bleed_ratio > 0.35:
        warnings.append(f"Kino manbasida past fon/dialog qoldig'i ehtimoli (bleed_ratio={bleed_ratio:.2f})")

    return {
        "name": audio_path.name,
        "path": str(audio_path),
        "exists": True,
        "source_type": source_type,
        "format": info.format,
        "sample_rate": int(sr),
        "channels": channels,
        "duration_sec": round(dur, 2),
        "active_speech_sec": active_speech_sec,
        "snr_db": snr_db,
        "p95_db": round(p95, 1),
        "p10_db": round(p10, 1),
        "bleed_floor_ratio": bleed_ratio,
        "clipping_samples": clip_samples,
        "clipping_ratio": clip_ratio,
        "abrupt_cuts": abrupt_cuts,
        "long_silences_count": len(long_silences),
        "long_silences": long_silences[:8],
        "f0_med_hz": f0_med,
        "f0_std_hz": f0_std,
        "centroid_std_hz": cent_std,
        "timbre_stability": "high" if f0_std < 28.0 else ("medium" if f0_std < 45.0 else "variable"),
        "delivery_coverage": {
            "normal_windows": normal_w,
            "quiet_windows": quiet_w,
            "loud_windows": loud_w,
            "note": "Namunada baqiriq/pichirlash kamligi klon bu uslubni ijro qila olmasligini anglatmaydi.",
        },
        "suspect_spots_count": len(suspect_spots),
        "suspect_spots": suspect_spots[:10],
        "warnings": warnings,
    }


def audit_voice_bank(bank_path: Path, samples_root: Path) -> dict[str, Any]:
    """voice_bank.json va ko'rsatilgan namunalar papkasidagi barcha ovozlarni oflayn audit qiladi."""
    bank = json.loads(bank_path.read_text(encoding="utf-8")) if bank_path.exists() else {}
    archs = bank.get("archetypes", {})
    seen_paths: dict[str, dict[str, Any]] = {}

    for akey, acfg in archs.items():
        if not isinstance(acfg, dict):
            continue
        entries = list(acfg.get("voices") or [])
        if acfg.get("sample_file"):
            entries.insert(0, {
                "voice_id": acfg.get("voice_id", ""),
                "voice_name": acfg.get("voice_name", ""),
                "sample_file": acfg.get("sample_file", ""),
            })
        for e in entries:
            sf_rel = str(e.get("sample_file") or "").strip()
            if not sf_rel:
                continue
            p = (samples_root.parent / sf_rel) if not Path(sf_rel).is_absolute() else Path(sf_rel)
            key = str(p.resolve())
            if key not in seen_paths:
                stype = "movie_dub" if ("uzbank_movies" in sf_rel or "dub_" in str(e.get("voice_name", ""))) else "studio"
                res = audit_single_sample(p, source_type=stype)
                res["voice_name"] = e.get("voice_name", "")
                res["voice_id"] = e.get("voice_id", "")
                res["archetypes"] = [akey]
                seen_paths[key] = res
            else:
                if akey not in seen_paths[key]["archetypes"]:
                    seen_paths[key]["archetypes"].append(akey)

    # A/B sinov matritsasi rejasi (0 kredit — barcha kataklar ochiq qoldiriladi!)
    ab_matrix = {
        "status": "planned_not_synthesized",
        "note": "Oflayn rejimda hech qanday pullik sintez bajarilmadi. Ruxsat berilganda barcha ovozlar bir xil matn, kontekst va miks bilan avval quruq WAV, so'ng FX bilan solishtiriladi.",
        "voices": [
            {"voice_name": v.get("voice_name"), "source_type": v.get("source_type"), "archetypes": v.get("archetypes")}
            for v in seen_paths.values() if v.get("exists")
        ],
        "scenarios": AB_TEST_PROMPTS,
        "results": {},  # ochiq kataklar (tekshirilmagan -> bo'sh, 0 emas!)
    }

    return {
        "bank_path": str(bank_path),
        "total_samples_audited": len(seen_paths),
        "samples": list(seen_paths.values()),
        "retired_voices": list(bank.get("retired_voices") or []),
        "ab_test_matrix": ab_matrix,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="UzBank ovoz namunalarini oflayn audit qilish")
    ap.add_argument("--bank", type=Path, default=ROOT / "voice_bank.json")
    ap.add_argument("--samples-root", type=Path, default=ROOT / "voice_bank_samples")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rep = audit_voice_bank(args.bank, args.samples_root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[audit_uzbank] Saqlandi: {args.out} ({rep['total_samples_audited']} ta namuna)")
    else:
        for s in rep["samples"]:
            if not s.get("exists"):
                print(f"  MISSING: {s.get('path')}")
                continue
            print(
                f"  {s.get('voice_name',''):26s} [{s['source_type']:9s}] dur={s['duration_sec']:5.1f}s "
                f"(act={s['active_speech_sec']:5.1f}s) | {s['sample_rate']}Hz/{s['channels']}ch | "
                f"SNR={s['snr_db']:4.1f}dB | F0={s['f0_med_hz']:5.1f}±{s['f0_std_hz']:4.1f}Hz | "
                f"bleed={s['bleed_floor_ratio']:.2f} | suspects={s['suspect_spots_count']}"
            )


if __name__ == "__main__":
    main()
