#!/usr/bin/env python3
"""
clean_voiceover_bleed.py — Dublyaj (voice-over) audio fayllaridan tagidagi past
inglizcha original ovozni Mel-Band RoFormer Karaoke (Lead vs Backing Vocal) AI modeli
va yumshoq dinamik expander (ffmpeg compand) yordamida tozalash.

Ishlatish:
  ./envs/karaoke/bin/python tools/clean_voiceover_bleed.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "voice_bank_samples" / "uzbank_movies"
OUT_DIR = ROOT / "voice_bank_samples" / "uzbank_movies_clean"
MODEL_DIR = ROOT / "models" / "audio_separator"
TMP_DIR = ROOT / "work" / "uzbank_movies" / "karaoke_tmp"
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

DEFAULT_MODEL = "UVR-MDX-NET_Crowd_HQ_1.onnx"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def measure_levels(wav_path: Path) -> tuple[float, float, float]:
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    fl, hop = int(sr * 0.025), int(sr * 0.010)
    nf = 1 + (len(y) - fl) // hop
    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    rms_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12), 1e-6))
    non_gap = rms_db[rms_db > -65.0]
    if len(non_gap) == 0:
        return -65.0, -65.0, 0.0
    p15 = float(np.percentile(non_gap, 15))
    p90 = float(np.percentile(non_gap, 90))
    return p15, p90, p90 - p15


def main() -> None:
    ap = argparse.ArgumentParser(description="Voice-over orqa fon (inglizcha ovoz) tozalash")
    ap.add_argument("--in-dir", type=Path, default=IN_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--only", nargs="*", default=None, help="Faqat tanlangan fayl prefikslari, masalan speaker_01")
    ap.add_argument("--no-gate", action="store_true", help="Yumshoq expander/gate bosqichini o'tkazib yuborish")
    args = ap.parse_args()

    os.environ["PATH"] = f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wavs = sorted(args.in_dir.glob("speaker_*s.wav"))
    if args.only:
        wavs = [w for w in wavs if any(w.name.startswith(pref) for pref in args.only)]
    if not wavs:
        raise SystemExit(f"WAV fayllar topilmadi: {args.in_dir}")

    log(f"audio-separator yuklanmoqda: {args.model} ({len(wavs)} ta fayl)...")
    from audio_separator.separator import Separator

    sep = Separator(
        model_file_dir=str(MODEL_DIR),
        output_dir=str(TMP_DIR),
        output_format="WAV",
        output_single_stem="No Crowd",
        normalization_threshold=0.9,
        sample_rate=44100,
    )
    sep.load_model(model_filename=args.model)

    for idx, wav_p in enumerate(wavs, 1):
        t0 = time.time()
        b_p15, b_p90, b_gap = measure_levels(wav_p)
        log(f"[{idx}/{len(wavs)}] Tozalanmoqda: {wav_p.name} ...")

        out_files = sep.separate(str(wav_p))
        if not out_files:
            log(f"  OGOHLANTIRISH: {wav_p.name} uchun natija chiqmadi!")
            continue

        lead_path = Path(out_files[0])
        if not lead_path.is_absolute():
            lead_path = TMP_DIR / lead_path

        final_wav = args.out_dir / wav_p.name
        if args.no_gate:
            af = "highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=11"
        else:
            # -21 dB dan yuqori (o'zbekcha asosiy ovoz) 100% o'zgarmaydi;
            # -30...-40 dB (qoldiq inglizcha fon/pichirlash) yumshoq pasaytiriladi
            af = (
                "highpass=f=75,"
                "compand=attacks=0.015:decays=0.12:"
                "points=-90/-90|-40/-72|-30/-38|-21/-21|0/0:soft-knee=4:gain=0,"
                "loudnorm=I=-16:TP=-1.5:LRA=11"
            )

        subprocess.run(
            [
                FFMPEG_BIN, "-y", "-v", "warning",
                "-i", str(lead_path),
                "-af", af,
                "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
                str(final_wav),
            ],
            check=True,
        )
        lead_path.unlink(missing_ok=True)

        # Tegishli map.txt faylini ham nusxalash
        map_stem = "_".join(wav_p.stem.split("_")[:-1]) + "_map.txt"
        src_map = args.in_dir / map_stem
        if src_map.exists():
            shutil.copy2(src_map, args.out_dir / src_map.name)

        a_p15, a_p90, a_gap = measure_levels(final_wav)
        dt = time.time() - t0
        log(
            f"  ✅ {final_wav.name} ({dt:.1f}s) | "
            f"fon p15: {b_p15:.1f} -> {a_p15:.1f} dB | dinamik farq: {b_gap:.1f} -> {a_gap:.1f} dB"
        )

    src_sum = args.in_dir / "summary.json"
    if src_sum.exists():
        shutil.copy2(src_sum, args.out_dir / "summary.json")

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    log(f"BARCHASI TAYYOR -> {args.out_dir}")


if __name__ == "__main__":
    main()
