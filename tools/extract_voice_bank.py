#!/usr/bin/env python3
"""
extract_voice_bank.py — Stage 3 tozalangan datasetdan (clips.tar / FLAC / WAV)
100% BITTA ODAM OVOZINI (CAM++ spiker embedding + qat'iy F0 p25/p75 filtri bilan)
ajratib olib, voice_bank.json (`child`, `female_young`, ...) ga qo'shish vositasi.

Misollar:
    # 1. Bo'sh arxetiplar (child, female_young) uchun bitta toza spikerni ajratish (oflayn):
    ./envs/core/bin/python tools/extract_voice_bank.py \
        --stage3-dir ~/Downloads/sources \
        --only-missing

    # 2. Eshitib yoqqach, ElevenLabs'ga klonlab voice_bank.json ga saqlash:
    ./envs/core/bin/python tools/extract_voice_bank.py \
        --stage3-dir ~/Downloads/sources \
        --only-missing --clone
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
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

CAMPPLUS_ONNX = ROOT / "models/CosyVoice2-0.5B/campplus.onnx"
SPK_EMBED_PY = ROOT / "engines/spk_embed.py"
COSY_PY = ROOT / "envs/cosyvoice/bin/python"

# Qat'iy bitta spiker akustik chegaralari (f0_p25 aralash kattalar+bola kliplarini butunlay chiqarib tashlaydi!)
ARCH_RULES = {
    "child": {
        "f0_min": 205.0, "f0_max": 430.0, "f0_p25_min": 185.0, "max_iqr": 125.0,
        "prefer_sources": ("MJTYR-T34Bw", "CycAHA-q5-s", "nWQS38wkEzE", "uTAVjdj_TW0"),
    },
    "female_young": {
        "f0_min": 215.0, "f0_max": 305.0, "f0_p25_min": 195.0, "max_iqr": 110.0,
        "prefer_sources": ("nWQS38wkEzE", "uTAVjdj_TW0", "CycAHA-q5-s"),
    },
    "female_mid": {
        "f0_min": 180.0, "f0_max": 245.0, "f0_p25_min": 165.0, "max_iqr": 100.0,
        "prefer_sources": (),
    },
    "male_young": {
        "f0_min": 150.0, "f0_max": 195.0, "f0_p25_min": 135.0, "max_iqr": 80.0,
        "prefer_sources": (),
    },
    "male_mid": {
        "f0_min": 115.0, "f0_max": 155.0, "f0_p25_min": 100.0, "max_iqr": 70.0,
        "prefer_sources": ("EY-PTBa0bY8", "book_mahzun_bolma"),
    },
    "male_bass": {
        "f0_min": 65.0, "f0_max": 118.0, "f0_p25_min": 62.0, "max_iqr": 60.0,
        "prefer_sources": ("EY-PTBa0bY8", "book_mahzun_bolma"),
    },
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
    clips: list[tuple[str, Path]] = []
    for tar_p in sorted(stage3_dir.rglob("clips.tar")):
        sid = tar_p.parent.name
        out_d = tmp_root / sid
        out_d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(path=out_d)
        for fp in sorted(out_d.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in (".flac", ".wav", ".mp3"):
                clips.append((sid, fp))

    for fp in sorted(stage3_dir.rglob("*")):
        if fp.is_file() and fp.suffix.lower() in (".flac", ".wav", ".mp3") and tmp_root not in fp.parents:
            clips.append((fp.parent.name, fp))
    return clips


def compute_campplus_embeddings(paths_by_key: dict[str, Path], tmp_root: Path) -> dict[str, np.ndarray]:
    """Compute normalized 192-d CAM++ speaker embeddings via engines/spk_embed.py."""
    if not (CAMPPLUS_ONNX.exists() and SPK_EMBED_PY.exists() and COSY_PY.exists()):
        print("[OGOHLANTIRISH] CAM++ (campplus.onnx / envs/cosyvoice) topilmadi, faqat F0 ishlatiladi.", flush=True)
        return {}
    in_json = tmp_root / "emb_in.json"
    out_json = tmp_root / "emb_out.json"
    in_json.write_text(json.dumps({k: str(v) for k, v in paths_by_key.items()}), encoding="utf-8")
    subprocess.run(
        [str(COSY_PY), str(SPK_EMBED_PY), str(CAMPPLUS_ONNX), str(in_json), str(out_json)],
        check=True,
    )
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    out = {}
    for k, vec in raw.items():
        arr = np.asarray(vec, dtype=np.float32)
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-6:
            out[k] = arr / nrm
    return out


def pick_best_single_speaker_cluster(
    cands: list[dict],
    embs: dict[str, np.ndarray],
    sim_threshold: float = 0.70,
    prefer_sources: tuple[str, ...] = (),
) -> tuple[list[dict], float, str]:
    """
    Strictly within ONE single video source, find the purest single-speaker cluster
    using CAM++ cosine similarity. Never mixes speakers from different videos!
    """
    by_src: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        by_src[c["sid"]].append(c)

    best_cluster: list[dict] = []
    best_score = -1.0
    best_mean_sim = 0.0
    best_sid = ""

    for sid, scands in by_src.items():
        # Filter to items that have embeddings
        with_e = [c for c in scands if c["key"] in embs]
        if not with_e:
            continue

        # Greedy medoid clustering inside this single video
        E = np.stack([embs[c["key"]] for c in with_e], axis=0)  # (N, D)
        sim_mat = E @ E.T  # cosine similarity matrix

        for i in range(len(with_e)):
            members_idx = np.where(sim_mat[i] >= sim_threshold)[0]
            if len(members_idx) < 2:
                continue
            # Refine against the cluster centroid to drop borderline outliers!
            centroid = E[members_idx].mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-6)
            sims = E @ centroid
            tight_idx = np.where(sims >= (sim_threshold + 0.02))[0]
            if len(tight_idx) < 2:
                tight_idx = members_idx

            cluster = [with_e[j] for j in tight_idx]
            # Sort cluster members by (similarity to centroid, SNR) descending
            cluster.sort(key=lambda c: (float(embs[c["key"]] @ centroid), c["snr"]), reverse=True)

            tot_dur = sum(c["dur"] for c in cluster)
            mean_sim = float(np.mean([float(embs[c["key"]] @ centroid) for c in cluster]))
            mean_snr = float(np.mean([c["snr"] for c in cluster]))

            # Score rewards reaching 35-65s of pure single-speaker studio audio
            dur_score = min(tot_dur, 65.0)
            pref_bonus = 12.0 if sid in prefer_sources else 0.0
            score = dur_score + 0.6 * mean_snr + 25.0 * mean_sim + pref_bonus
            # Penalize tiny clusters (< 20s) heavily if larger pure ones exist
            if tot_dur < 20.0:
                score -= 25.0

            if score > best_score:
                best_score = score
                best_cluster = cluster
                best_mean_sim = mean_sim
                best_sid = sid

    return best_cluster, best_mean_sim, best_sid


def stitch_clips(selected: list[dict], out_wav: Path, target_sec: float = 55.0, target_sr: int = 24000) -> tuple[float, int]:
    gap = np.zeros(int(0.18 * target_sr), dtype=np.float32)
    fade = int(0.012 * target_sr)
    parts = []
    total = 0.0
    used = 0

    for item in selected:
        y, sr = sf.read(str(item["path"]), dtype="float32", always_2d=False)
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
        used += 1
        if total >= target_sec:
            break

    if not parts:
        return 0.0, 0
    combined = np.concatenate(parts)
    peak = float(np.max(np.abs(combined)))
    if peak > 1e-6:
        combined = combined * (0.89 / peak)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), combined, target_sr, subtype="PCM_16")
    return len(combined) / target_sr, used


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3 datasetdan 100% bitta spikerli voice_bank namunasini ajratish")
    ap.add_argument("--stage3-dir", type=Path, required=True, help="Stage 3 sources/ papkasi")
    ap.add_argument("--archetypes", nargs="*", default=None, help="Masalan: child female_young")
    ap.add_argument("--only-missing", action="store_true", help="Faqat voice_bank.json da bo'sh arxetiplar")
    ap.add_argument("--source", type=str, default=None, help="Ixtiyoriy: faqat bitta video_id ichidan qidirish (masalan MJTYR-T34Bw)")
    ap.add_argument("--target-sec", type=float, default=55.0, help="Yig'iladigan maksimal toza audio (soniya)")
    ap.add_argument("--min-snr", type=float, default=26.0, help="Minimal SNR (dB)")
    ap.add_argument("--sim-threshold", type=float, default=0.70, help="CAM++ bitta spiker o'xshashlik chegarasi (0.65-0.78)")
    ap.add_argument("--clone", action="store_true", help="ElevenLabs'ga klonlab voice_bank.json ga yozish")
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
        print("Barcha tanlangan arxetiplar allaqachon to'ldirilgan!")
        return

    print(f"Maqsadli arxetiplar: {targets} | CAM++ threshold={args.sim_threshold}", flush=True)
    clean_dir = ROOT / "voice_bank_samples" / "_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="uz_vbank_") as td:
        tmp_root = Path(td)
        clips = collect_audio_clips(args.stage3_dir, tmp_root)
        if args.source:
            clips = [(sid, fp) for sid, fp in clips if sid == args.source]
        print(f"Jami topilgan kliplar: {len(clips):,}", flush=True)
        if not clips:
            sys.exit(f"Kliplar topilmadi: {args.stage3_dir}")

        # 1. Qat'iy akustik + bitta spiker F0 (p25/median/p75) filtri
        analyzed = []
        for idx, (sid, fp) in enumerate(clips):
            try:
                y, sr = sf.read(str(fp), dtype="float32", always_2d=False)
                if y.ndim == 2:
                    y = y.mean(axis=1)
                dur = len(y) / sr
                if dur < 1.8 or dur > 11.5:
                    continue
                snr = compute_snr_db(y, sr)
                if snr < args.min_snr:
                    continue
                m = measure_segment_f0_and_timbre(y, sr)
                if m["f0_med"] <= 0 or m["voiced_sec"] < 1.0:
                    continue
                analyzed.append({
                    "key": f"{sid}/{fp.name}",
                    "sid": sid,
                    "path": fp,
                    "snr": snr,
                    "dur": dur,
                    "iqr": m["f0_p75"] - m["f0_p25"],
                    **m,
                })
            except Exception:
                continue
            if (idx + 1) % 300 == 0:
                print(f"  Akustik tahlil: {idx+1}/{len(clips)} klip...", flush=True)

        # 2. Har bir maqsadli arxetip uchun qat'iy nomzodlarni yig'ib, CAM++ embedding hisoblaymiz
        cand_by_arch: dict[str, list[dict]] = {}
        emb_paths: dict[str, Path] = {}
        for arch in targets:
            rule = ARCH_RULES[arch]
            cands = [
                it for it in analyzed
                if rule["f0_min"] <= it["f0_med"] <= rule["f0_max"]
                and it["f0_p25"] >= rule["f0_p25_min"]
                and it["iqr"] <= rule["max_iqr"]
            ]
            cand_by_arch[arch] = cands
            for c in cands:
                emb_paths[c["key"]] = c["path"]
            print(f"  [{arch}] qat'iy F0+p25 nomzodlar: {len(cands)} ta klip", flush=True)

        print(f"CAM++ spiker embedding hisoblanmoqda ({len(emb_paths)} ta klip)...", flush=True)
        embs = compute_campplus_embeddings(emb_paths, tmp_root) if emb_paths else {}

        created: dict[str, Path] = {}
        used_sources_clusters: set[str] = set()
        for arch in targets:
            rule = ARCH_RULES[arch]
            cands = cand_by_arch[arch]
            if not cands:
                print(f"[OGOHLANTIRISH] '{arch}' uchun qat'iy filtrdan o'tgan klip topilmadi!", flush=True)
                if analyzed:
                    top_f0 = sorted(analyzed, key=lambda x: x["f0_med"], reverse=True)[:8]
                    print("  Top F0 kliplar:", [(round(x["f0_med"]), round(x["f0_p25"]), round(x["dur"], 1)) for x in top_f0], flush=True)
                continue

            # Exclude exact clips already taken by a previous archetype (e.g. child vs female_young)
            cands_avail = [c for c in cands if c["key"] not in used_sources_clusters]
            cluster, mean_sim, best_sid = pick_best_single_speaker_cluster(
                cands_avail,
                embs,
                sim_threshold=args.sim_threshold,
                prefer_sources=rule["prefer_sources"],
            )
            if not cluster:
                print(f"[OGOHLANTIRISH] '{arch}' uchun bitta spikerli klaster topilmadi (threshold={args.sim_threshold} ni 0.65 ga tushirib ko'ring).", flush=True)
                continue

            out_wav = clean_dir / f"{arch}_stage3_clean.wav"
            got_sec, used_n = stitch_clips(cluster, out_wav, target_sec=args.target_sec)
            for c in cluster[:used_n]:
                used_sources_clusters.add(c["key"])
            med_f0 = float(np.median([c["f0_med"] for c in cluster[:used_n]]))
            med_snr = float(np.median([c["snr"] for c in cluster[:used_n]]))
            print(
                f"✅ [{arch}] 100% BITTA SPIKER TAYYOR: {out_wav}\n"
                f"   Manba: {best_sid} | {used_n} klip ({got_sec:.1f}s) | F0≈{med_f0:.0f} Hz | SNR≈{med_snr:.1f} dB | CAM++ sim={mean_sim:.2f}",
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
                res = _el_add_voice(api_key, vname, f"Uzbek single-speaker Stage 3 voice bank: {archs[arch].get('label', arch)}", wav_p)
                vid = res["voice_id"]
                archs[arch]["voice_id"] = vid
                archs[arch]["voice_name"] = vname
                archs[arch]["sample_file"] = str(wav_p.resolve().relative_to(ROOT.resolve()))
                print(f"  ✅ TAYYOR: {vname} -> {vid}", flush=True)
            BANK_PATH.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"\n[BANK] Yangilandi: {BANK_PATH}", flush=True)


if __name__ == "__main__":
    main()
