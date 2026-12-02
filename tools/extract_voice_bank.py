#!/usr/bin/env python3
"""
extract_voice_bank.py — Stage 3 tozalangan datasetdan (clips.tar / FLAC / WAV)
bo'sh turgan voice_bank.json arxetiplarini (`child`, `female_young`, ...) F0 (Hz)
va SNR bo'yicha avtomatik ajratib olib ElevenLabs Voice Bank'ga qo'shish vositasi.

Misollar:
    # 1. Google Drive'dan yuklab olingan Stage 3 sources papkasidan faqat bo'sh arxetiplarni
    #    (child, female_young) ajratib voice_bank_samples/ ga yozish (bepul, oflayn):
    ./envs/core/bin/python tools/extract_voice_bank.py \
        --stage3-dir ~/Downloads/sources \
        --only-missing

    # 2. Ajratilgan namunalarni ElevenLabs IVC'ga klonlab voice_bank.json ni yangilash:
    ./envs/core/bin/python tools/extract_voice_bank.py \
        --stage3-dir ~/Downloads/sources \
        --only-missing --clone
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from auto_cast import (  # noqa: E402
    BANK_PATH,
    _el_add_voice,
    _load_env,
    load_voice_bank,
    measure_segment_f0_and_timbre,
)

# Arxetip akustik chegaralari (F0 Hz + spektral markaz)
ARCH_RULES = {
    "child":        {"f0_min": 255.0, "f0_max": 430.0, "prefer_sources": ("MJTYR-T34Bw", "CycAHA-q5-s", "nWQS38wkEzE")},
    "female_young": {"f0_min": 225.0, "f0_max": 310.0, "prefer_sources": ("nWQS38wkEzE", "uTAVjdj_TW0", "CycAHA-q5-s")},
    "female_mid":   {"f0_min": 180.0, "f0_max": 245.0, "prefer_sources": ()},
    "male_young":   {"f0_min": 150.0, "f0_max": 195.0, "prefer_sources": ()},
    "male_mid":     {"f0_min": 115.0, "f0_max": 155.0, "prefer_sources": ("EY-PTBa0bY8", "book_mahzun_bolma")},
    "male_bass":    {"f0_min":  65.0, "f0_max": 118.0, "prefer_sources": ("EY-PTBa0bY8", "book_mahzun_bolma")},
}


def compute_snr_db(y: np.ndarray, sr: int) -> float:
    fl, hop = int(sr * 0.025), int(sr * 0.010)
    if len(y) <= fl:
        return 0.0
    nf = 1 + (len(y) - fl) // hop
    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    rms_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12), 1e-6))
    return float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))


def collect_audio_clips(stage3_dir: Path, tmp_root: Path) -> list[tuple[str, Path]]:
    """Collect (source_id, clip_path) from clips.tar archives or loose audio files."""
    clips: list[tuple[str, Path]] = []
    # 1. Stage 3 tar archives
    for tar_p in sorted(stage3_dir.rglob("clips.tar")):
        sid = tar_p.parent.name
        out_d = tmp_root / sid
        out_d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(path=out_d)
        for fp in sorted(out_d.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in (".flac", ".wav", ".mp3"):
                clips.append((sid, fp))

    # 2. Loose audio files directly inside stage3_dir
    for fp in sorted(stage3_dir.rglob("*")):
        if fp.is_file() and fp.suffix.lower() in (".flac", ".wav", ".mp3") and tmp_root not in fp.parents:
            clips.append((fp.parent.name, fp))

    return clips


def stitch_clips(selected: list[tuple[float, Path]], out_wav: Path, target_sec: float = 62.0, target_sr: int = 24000) -> float:
    gap = np.zeros(int(0.18 * target_sr), dtype=np.float32)
    fade = int(0.012 * target_sr)
    parts = []
    total = 0.0

    for _, fp in selected:
        y, sr = sf.read(str(fp), dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if sr != target_sr:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        if len(y) > 2 * fade:
            y[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        parts.append(y)
        parts.append(gap)
        total += len(y) / target_sr
        if total >= target_sec:
            break

    if not parts:
        return 0.0
    combined = np.concatenate(parts)
    peak = float(np.max(np.abs(combined)))
    if peak > 1e-6:
        combined = combined * (0.89 / peak)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), combined, target_sr, subtype="PCM_16")
    return len(combined) / target_sr


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3 datasetdan voice_bank.json arxetiplarini ajratish")
    ap.add_argument("--stage3-dir", type=Path, required=True, help="Stage 3 sources/ papkasi yoki clips.tar joylashgan papka")
    ap.add_argument("--archetypes", nargs="*", default=None, help="Faqat aniq arxetiplar (masalan: child female_young)")
    ap.add_argument("--only-missing", action="store_true", help="voice_bank.json da voice_id bo'sh bo'lgan arxetiplarni olish")
    ap.add_argument("--target-sec", type=float, default=62.0, help="Har bir arxetip uchun yig'iladigan toza audio (soniya)")
    ap.add_argument("--min-snr", type=float, default=26.0, help="Minimal SNR chegarasi (dB)")
    ap.add_argument("--clone", action="store_true", help="Ajratilgan namunalarni ElevenLabs'ga klonlab voice_bank.json ga yozish")
    args = ap.parse_args()

    bank = load_voice_bank(BANK_PATH)
    archs = bank.setdefault("archetypes", {})

    if args.archetypes:
        targets = [a for a in args.archetypes if a in ARCH_RULES]
    elif args.only_missing:
        targets = [k for k, v in archs.items() if not v.get("voice_id") and k in ARCH_RULES]
    else:
        targets = list(ARCH_RULES.keys())

    if not targets:
        print("Barcha tanlangan arxetiplar allaqachon voice_bank.json da to'ldirilgan!")
        return

    print(f"Maqsadli arxetiplar: {targets}", flush=True)
    samples_dir = ROOT / "voice_bank_samples"
    clean_dir = samples_dir / "_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="uz_vbank_") as td:
        clips = collect_audio_clips(args.stage3_dir, Path(td))
        print(f"Jami topilgan kliplar: {len(clips):,}", flush=True)
        if not clips:
            sys.exit(f"Kliplar topilmadi: {args.stage3_dir}")

        # Measure F0 & SNR for every clip
        analyzed = []
        for idx, (sid, fp) in enumerate(clips):
            try:
                y, sr = sf.read(str(fp), dtype="float32", always_2d=False)
                if y.ndim == 2:
                    y = y.mean(axis=1)
                dur = len(y) / sr
                if dur < 1.8 or dur > 12.0:
                    continue
                snr = compute_snr_db(y, sr)
                if snr < args.min_snr:
                    continue
                m = measure_segment_f0_and_timbre(y, sr)
                if m["f0_med"] <= 0 or m["voiced_sec"] < 1.0:
                    continue
                analyzed.append({"sid": sid, "path": fp, "snr": snr, "dur": dur, **m})
            except Exception:
                continue
            if (idx + 1) % 200 == 0:
                print(f"  Tahlil: {idx+1}/{len(clips)} klip...", flush=True)

        print(f"Akustik tahlildan o'tdi (SNR >= {args.min_snr} dB): {len(analyzed)} klip", flush=True)

        created: dict[str, Path] = {}
        for arch in targets:
            rule = ARCH_RULES[arch]
            cands = []
            for item in analyzed:
                if rule["f0_min"] <= item["f0_med"] <= rule["f0_max"]:
                    # Prefer explicit studio sources for this archetype + high SNR
                    bonus = 15.0 if item["sid"] in rule["prefer_sources"] else 0.0
                    # For child, strongly prefer higher F0 (>270Hz) to exclude adult voices
                    if arch == "child" and item["f0_med"] >= 275.0:
                        bonus += 8.0
                    score = item["snr"] + bonus
                    cands.append((score, item["path"], item["f0_med"], item["snr"], item["sid"]))

            cands.sort(key=lambda x: x[0], reverse=True)
            if not cands:
                print(f"[OGOHLANTIRISH] '{arch}' uchun mos klip topilmadi ({rule['f0_min']}-{rule['f0_max']} Hz)", flush=True)
                continue

            out_wav = clean_dir / f"{arch}_stage3_clean.wav"
            got_sec = stitch_clips([(c[0], c[1]) for c in cands], out_wav, target_sec=args.target_sec)
            med_f0 = float(np.median([c[2] for c in cands[:15]]))
            med_snr = float(np.median([c[3] for c in cands[:15]]))
            srcs = sorted(set(c[4] for c in cands[:15]))
            print(
                f"✅ [{arch}] tayyor: {out_wav} ({got_sec:.1f}s | F0≈{med_f0:.0f} Hz | SNR≈{med_snr:.1f} dB | manba: {srcs})",
                flush=True,
            )
            created[arch] = out_wav

        if args.clone and created:
            env = _load_env()
            api_key = env.get("ELEVENLABS_API_KEY", "")
            if not api_key:
                sys.exit("ELEVENLABS_API_KEY .env da topilmadi!")
            for arch, wav_p in created.items():
                vname = f"UzBank_{arch}"
                print(f"  ElevenLabs IVC'ga klonlanmoqda: {vname} <- {wav_p.name}...", flush=True)
                res = _el_add_voice(api_key, vname, f"Uzbek Stage 3 clean voice bank: {archs[arch].get('label', arch)}", wav_p)
                vid = res["voice_id"]
                archs[arch]["voice_id"] = vid
                archs[arch]["voice_name"] = vname
                archs[arch]["sample_file"] = str(wav_p.resolve().relative_to(ROOT.resolve()))
                print(f"  ✅ TAYYOR: {vname} -> {vid}", flush=True)
            BANK_PATH.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"\n[BANK] Yangilandi: {BANK_PATH}", flush=True)


if __name__ == "__main__":
    main()
