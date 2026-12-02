"""
F5-TTS O'zbek Tili Katta Model O'qitish (Full Pipeline for Google Colab GPU)
===========================================================================
1. Mutolaa kitoblaridan 40 daqiqalik yuqori sifatli audio yuklab olish
2. T4 GPU da Demucs orqali fon musiqasini 2 daqiqada ajratish
3. VAD + Whisper orqali 400-500 ta toza o'zbekcha jumla yaratish
4. F5-TTS modelini 2000 qadam o'qitish (tabiiy inson ovozi darajasiga chiqarish)
5. Natijaviy modelni Google Drive'ga saqlash
"""

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPLACEMENTS = {
    r"\bsersov\b": "sersuv",
    r"\bbambo'?kzor(lar)?\b": r"bambukzor\1",
    r"\bkolkuta(dan)?\b": r"Kalkutta\1",
    r"\bupurbagrishna(ning)?\b": r"Opurbakrishna\1",
    r"\bopur bakrishna(ning)?\b": r"Opurbakrishna\1",
    r"\bapur bakrishna\b": "Opurbakrishna",
    r"\bmilin moyi\b": "Mrinmoyi",
    r"\bmirinmovi\b": "Mrinmoyi",
    r"\bmillionmoyi\b": "Mrinmoyi",
    r"\buylib\b": "uyulib",
    r"\bqah qaha\b": "qahqaha",
    r"\bfoto surat\b": "fotosurat",
    r"\bto'?kin sochilik(ni)?\b": r"to'kin-sochinlik\1",
    r"\bto'?kin sochillik\b": "to'kin-sochinlik",
    r"\bshart sharoit(lar)?\b": r"shart-sharoit\1",
    r"\bobitalining chakaga\b": "Obidalining chakagi",
    r"\bobidalining chakaga\b": "Obidalining chakagi",
}

def clean_uzbek_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"[\u2018\u2019\u02BC\u02BB\u2032`]", "'", text)
    for pat, rep in REPLACEMENTS.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def run_cmd(cmd, desc=""):
    print(f"\n>>> [{time.strftime('%H:%M:%S')}] {desc}")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        raise RuntimeError(f"Xatolik: {cmd} (kod {res.returncode})")

def main():
    print("=" * 70)
    print("🎙️ O'ZBEK TILI DUBYAJ VA TTS KATTA MODEL MASHG'ULOTI (GPU)")
    print("=" * 70)

    base_dir = Path("/content/F5-TTS/data/uzbek_large")
    wavs_dir = base_dir / "wavs"
    cache_dir = Path("/content/cache")
    wavs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. 20 daqiqa Mrinmoyi va 20 daqiqa Bozor yuklab olish
    books = [
        {"id": "mrinmoyi", "url": "https://www.youtube.com/watch?v=2_f58qMbnfM", "spk": "female_muslima", "dur": 20},
        {"id": "bozor", "url": "https://www.youtube.com/watch?v=hGa1Oobjwoc", "spk": "male_elbek", "dur": 20}
    ]

    for b in books:
        mp3 = cache_dir / f"{b['id']}.mp3"
        if not mp3.exists():
            sec = b["dur"] * 60
            cmd = f'yt-dlp --no-update --extractor-args "youtube:player_client=android" -f 18 --download-sections "*00:00-{sec}" -x --audio-format mp3 -o "{mp3}" "{b["url"]}"'
            run_cmd(cmd, f"{b['id']} audio kitobini yuklab olish ({b['dur']} daqiqa)...")

    # 2. Demucs (T4 GPU da 2-3 daqiqada fon musiqasini ajratadi)
    run_cmd(f"demucs -d cuda --two-stems=vocals -o /content/cache/demucs /content/cache/mrinmoyi.mp3 /content/cache/bozor.mp3",
            "Demucs GPU orqali fon musiqasini tozalash...")

    # 3. Whisper ASR va VAD
    import librosa
    import soundfile as sf
    import torch
    from transformers import pipeline

    print("Whisper modeli yuklanmoqda (islomov/rubaistt_v2_medium, CUDA)...")
    pipe = pipeline("automatic-speech-recognition", model="islomov/rubaistt_v2_medium", device="cuda:0", torch_dtype=torch.float16)

    all_samples = []

    for b in books:
        vocals_path = cache_dir / f"demucs/htdemucs/{b['id']}/vocals.wav"
        print(f"\n{b['id']} qayta ishlanmoqda (24000 Hz)...")
        y, sr = librosa.load(str(vocals_path), sr=24000, mono=True)

        hop = int(sr * 0.01)
        rms = librosa.feature.rms(y=y, frame_length=int(sr * 0.025), hop_length=hop)[0]
        rms_db = 20 * np.log10(np.maximum(rms, 1e-5))
        act = rms_db > (rms_db.max() - 28.0)

        segs, start = [], None
        for i, v in enumerate(np.append(act, False)):
            if v and start is None: start = i
            if not v and start is not None: segs.append([start, i]); start = None

        merged = []
        for s in segs:
            if merged and (s[0] - merged[-1][1]) < int(0.35 / 0.01):
                merged[-1][1] = s[1]
            else:
                merged.append(list(s))

        print(f"{b['id']}: {len(merged)} ta blok topildi. Bo'laklarga ajratilmoqda...")

        count = 0
        for s_idx, (st, en) in enumerate(merged):
            dur = (en - st) * 0.01
            if dur < 2.0 or dur > 9.0:
                continue

            s_sample = max(0, int((st * 0.01 - 0.08) * sr))
            e_sample = min(len(y), int((en * 0.01 + 0.08) * sr))
            chunk = y[s_sample:e_sample].copy()

            peak = np.abs(chunk).max()
            if peak < 0.03: continue
            chunk = chunk / peak * 0.95

            fname = f"{b['spk']}_{b['id']}_{count:04d}.wav"
            fpath = wavs_dir / fname
            sf.write(str(fpath), chunk, sr, subtype="PCM_16")

            # Whisper transcribe (16kHz)
            chunk_16k = librosa.resample(chunk, orig_sr=24000, target_sr=16000)
            res = pipe({"raw": chunk_16k, "sampling_rate": 16000})
            text = clean_uzbek_text(res.get("text", ""))

            if len(text) >= 5:
                all_samples.append((str(fpath), text))
                count += 1
                if count % 25 == 0:
                    print(f"[{b['id']}] {count} ta jumla tayyorlandi...")

    # 4. metadata.csv yozish
    meta_csv = base_dir / "metadata.csv"
    with open(meta_csv, "w", encoding="utf-8") as f:
        f.write("audio_file|text\n")
        for p, t in all_samples:
            f.write(f"{p}|{t}\n")

    print(f"\n✅ JAMI TAYYORLANGAN O'ZBEKCHA JAMLAR: {len(all_samples)} ta!")
    print(f"Dataset manzili: {base_dir}")

    # 5. Arrow formatiga o'tkazish
    run_cmd(f"python src/f5_tts/train/datasets/prepare_csv_wavs.py {meta_csv} data/uzbek_large_pinyin",
            "F5-TTS datasetini tayyorlash...")

    # 6. Modelni to'liq o'qitish (2000 qadam)
    run_cmd(f"""accelerate launch src/f5_tts/train/finetune_cli.py \
        --exp_name F5TTS_Base \
        --dataset_name uzbek_large \
        --finetune \
        --pretrain "ckpts/F5TTS_Base/model_1200000.safetensors" \
        --tokenizer pinyin \
        --learning_rate 2e-5 \
        --batch_size_per_gpu 1600 \
        --batch_size_type frame \
        --max_samples 32 \
        --epochs 35 \
        --num_warmup_updates 100 \
        --save_per_updates 500 \
        --last_per_updates 200""",
        "F5-TTS modelini 2000 qadam o'qitish (GPU da ~35-40 daqiqa)...")

    # 7. Modelni Google Drive'ga saqlash
    drive_dir = Path("/content/drive/MyDrive/F5TTS_Uzbek")
    drive_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy("ckpts/uzbek_large/model_last.pt", drive_dir / "model_uzbek_2000steps.pt")
    shutil.copy("data/uzbek_large_pinyin/vocab.txt", drive_dir / "vocab.txt")
    print("\n🎉 MODEL TO'LIQ O'QITILDI VA GOOGLE DRIVE'GA SAQLANDI: MyDrive/F5TTS_Uzbek/model_uzbek_2000steps.pt")

if __name__ == "__main__":
    main()
