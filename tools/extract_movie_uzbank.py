#!/usr/bin/env python3
"""
extract_movie_uzbank.py — Uchta (yoki bir nechta) dublyaj qilingan kino/multfilmdan
Demucs vokal ajratish + VAD + CAM++ spiker embedding + bir xil ovozlarni barcha kinolar
bo'ylab klasterlash orqali ~3 minutlik toza, bitta spikerli UzBank audio fayllarini yaratish.

Bosqichlar (har biri keshlanadi, qayta ishga tushirilsa davom ettiradi):
  1. separate : Demucs htdemucs bilan vokallarni ajratish + fon musiqa (BGM) darajasini o'lchash
  2. segment  : webrtcvad + energiya + F0 + VBR (vokal/musiqa nisbati) filtri
  3. embed    : CAM++ spiker embeddinglari + klip ichidagi bir xillik (intra-clip) tekshiruvi
  4. cluster  : Barcha kinolar bo'ylab dublyaj ustalarini klasterlash va ~3 min saralash
  5. export   : Studiya tozalash (highpass + gentle afftdn + loudnorm) va WAV + timestamp xarita
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

WORK_DIR = ROOT / "work" / "uzbank_movies"
RAW_DIR = WORK_DIR / "raw"
VOCALS_DIR = WORK_DIR / "vocals"
SEG_DIR = WORK_DIR / "segments"
OUT_DIR = ROOT / "voice_bank_samples" / "uzbank_movies"

CAMPPLUS_ONNX = ROOT / "models" / "CosyVoice2-0.5B" / "campplus.onnx"
SPK_EMBED_PY = ROOT / "engines" / "spk_embed.py"
COSY_PY = ROOT / "envs" / "cosyvoice" / "bin" / "python"
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

DEFAULT_MOVIES = ["halol_ogri", "madagaskar1", "loki_ep1"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compute_snr_db(y: np.ndarray, sr: int) -> float:
    fl, hop = int(sr * 0.025), int(sr * 0.010)
    if len(y) <= fl:
        return 0.0
    nf = 1 + (len(y) - fl) // hop
    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    rms_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12), 1e-6))
    return float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))


def classify_archetype(f0_med: float, low_ratio: float) -> str:
    if f0_med < 95.0:
        return "male_deep"
    if f0_med < 122.0:
        return "male_bass"
    if f0_med < 158.0:
        return "male_mid"
    if f0_med < 185.0:
        return "male_young" if low_ratio >= 0.14 else "female_low"
    if f0_med < 245.0:
        return "female_mid"
    if f0_med < 290.0:
        return "female_young"
    return "child"


# =============================================================================
# STAGE 1: Vocal Separation (Demucs htdemucs in chunks) + BGM RMS tracking
# =============================================================================
def stage_separate(movies: list[str], chunk_sec: int = 180, device: str = "cpu", threads: int = 0) -> None:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if threads > 0:
        torch.set_num_threads(threads)
    local_cache = ROOT / "models" / "torch_cache"
    if local_cache.exists():
        os.environ["TORCH_HOME"] = str(local_cache)

    VOCALS_DIR.mkdir(parents=True, exist_ok=True)
    todo = []
    for m in movies:
        voc_p = VOCALS_DIR / f"{m}_vocals.flac"
        rms_p = VOCALS_DIR / f"{m}_rms.npz"
        if voc_p.exists() and rms_p.exists() and voc_p.stat().st_size > 100_000:
            log(f"[separate] SKIP (allaqachon tayyor): {m}")
        else:
            todo.append(m)

    if not todo:
        return

    log(f"[separate] Demucs htdemucs yuklanmoqda (device={device}, threads={torch.get_num_threads()})...")
    model = get_model("htdemucs")
    model.eval()
    model.to(device)
    voc_idx = model.sources.index("vocals")
    target_sr = model.samplerate  # 44100

    for m in todo:
        raw_p = RAW_DIR / f"{m}.flac"
        if not raw_p.exists():
            raise FileNotFoundError(f"Raw audio topilmadi: {raw_p}")

        info = sf.info(str(raw_p))
        sr = info.samplerate
        total_frames = info.frames
        total_sec = total_frames / sr
        chunk_frames = int(chunk_sec * sr)
        n_chunks = math.ceil(total_frames / chunk_frames)

        log(f"[separate] {m}: {total_sec/60:.1f} min ({n_chunks} bo'lak x {chunk_sec}s)")

        voc_tmp = VOCALS_DIR / f"{m}_vocals.tmp.flac"
        voc_out = VOCALS_DIR / f"{m}_vocals.flac"
        rms_out = VOCALS_DIR / f"{m}_rms.npz"

        voc_rms_list = []
        bgm_rms_list = []
        rms_hop = int(target_sr * 0.1)  # 100ms = 4410 samples

        t_movie = time.time()
        with sf.SoundFile(str(raw_p), "r") as fin, \
             sf.SoundFile(str(voc_tmp), "w", samplerate=target_sr, channels=1, format="FLAC", subtype="PCM_16") as fout:

            for ci in range(n_chunks):
                t0 = time.time()
                y = fin.read(chunk_frames, dtype="float32", always_2d=True)
                if len(y) == 0:
                    break
                if y.shape[1] == 1:
                    y = np.repeat(y, 2, axis=1)
                elif y.shape[1] > 2:
                    y = y[:, :2]

                wav = torch.from_numpy(y.T).unsqueeze(0)  # (1, 2, T)
                with torch.no_grad():
                    sources = apply_model(
                        model, wav, device=device, shifts=0, split=True, overlap=0.15, progress=False
                    )[0]  # (S, 2, T)

                voc_stereo = sources[voc_idx].cpu().numpy()  # (2, T)
                voc_mono = voc_stereo.mean(axis=0).astype(np.float32)

                # Accompaniment = sum of all non-vocal stems
                bgm_stereo = np.zeros_like(voc_stereo)
                for si in range(sources.shape[0]):
                    if si != voc_idx:
                        bgm_stereo += sources[si].cpu().numpy()
                bgm_mono = bgm_stereo.mean(axis=0).astype(np.float32)

                # Write vocals chunk
                fout.write(np.clip(voc_mono, -1.0, 1.0))

                # Compute 100ms RMS envelopes
                n_bins = len(voc_mono) // rms_hop
                if n_bins > 0:
                    v_cut = voc_mono[: n_bins * rms_hop].reshape(n_bins, rms_hop)
                    b_cut = bgm_mono[: n_bins * rms_hop].reshape(n_bins, rms_hop)
                    voc_rms_list.append(np.sqrt(np.mean(v_cut ** 2, axis=1) + 1e-12).astype(np.float32))
                    bgm_rms_list.append(np.sqrt(np.mean(b_cut ** 2, axis=1) + 1e-12).astype(np.float32))

                dt = time.time() - t0
                elapsed = time.time() - t_movie
                eta = (elapsed / (ci + 1)) * (n_chunks - ci - 1)
                log(f"  [{m}] bo'lak {ci+1}/{n_chunks} ({len(voc_mono)/target_sr:.0f}s) -> {dt:.1f}s | qoldi ~{eta/60:.1f} min")

        voc_tmp.rename(voc_out)
        np.savez_compressed(
            str(rms_out),
            vocals_rms=np.concatenate(voc_rms_list) if voc_rms_list else np.zeros(0, dtype=np.float32),
            bgm_rms=np.concatenate(bgm_rms_list) if bgm_rms_list else np.zeros(0, dtype=np.float32),
            hop_sec=np.float32(0.1),
        )
        log(f"[separate] TAYYOR: {m} ({(time.time() - t_movie)/60:.1f} min) -> {voc_out.name}")


# =============================================================================
# STAGE 2: VAD Segmentation + Acoustic / BGM / F0 Filtering
# =============================================================================
def stage_segment(
    movies: list[str],
    min_dur: float = 1.6,
    max_dur: float = 10.5,
    min_snr: float = 18.0,
    min_vbr_db: float = -1.5,
    force: bool = False,
) -> list[dict]:
    import librosa
    from scipy.signal import butter, sosfiltfilt
    from auto_cast import measure_segment_f0_and_timbre

    SEG_DIR.mkdir(parents=True, exist_ok=True)
    seg_json = SEG_DIR / "segments.json"
    if seg_json.exists() and not force:
        segs = json.loads(seg_json.read_text(encoding="utf-8"))
        log(f"[segment] SKIP (keshdan yuklandi: {len(segs)} ta segment)")
        return segs

    sos_speech = butter(4, [120.0, 3800.0], btype="bandpass", fs=16000, output="sos")
    all_segments: list[dict] = []

    for m in movies:
        voc_p = VOCALS_DIR / f"{m}_vocals.flac"
        rms_p = VOCALS_DIR / f"{m}_rms.npz"
        if not voc_p.exists():
            log(f"[segment] OGOHLANTIRISH: {voc_p} topilmadi, o'tkazib yuborildi")
            continue

        log(f"[segment] {m} yuklanmoqda va VAD qilinmoqda...")
        y44, sr = sf.read(str(voc_p), dtype="float32")
        if y44.ndim == 2:
            y44 = y44.mean(axis=1)

        rms_data = np.load(str(rms_p))
        voc_rms = rms_data["vocals_rms"]
        bgm_rms = rms_data["bgm_rms"]
        hop_sec = float(rms_data["hop_sec"])

        # 16 kHz ga tushirish (webrtcvad uchun)
        y16 = librosa.resample(y44, orig_sr=sr, target_sr=16000).astype(np.float32)
        sr16 = 16000
        frame_ms = 30
        frame_len = int(sr16 * frame_ms / 1000)  # 480 samples
        n_frames = len(y16) // frame_len

        # Nutq diapazoni (120-3800 Hz) energiyasi bo'yicha vektorlashtirilgan VAD (Demucs vokali uchun juda aniq va tez)
        y16_bp = sosfiltfilt(sos_speech, y16).astype(np.float32)
        frames_f = y16_bp[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames_f ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
        p95_db = float(np.percentile(frame_db, 95))
        p20_db = float(np.percentile(frame_db, 20))
        thr_db = max(p95_db - 26.0, p20_db + 12.0, -48.0)

        is_speech = frame_db > thr_db
        # 1-freymlik (30ms) tasodifiy shovqin impulslarini olib tashlash
        is_speech_clean = is_speech.copy()
        for fi in range(1, n_frames - 1):
            if is_speech[fi] and not is_speech[fi - 1] and not is_speech[fi + 1]:
                is_speech_clean[fi] = False
        is_speech = is_speech_clean

        # Kichik pauzalarni birlashtirish (<= 0.24s = 8 freym) — ikki aktyor navbati ajralib qolishi uchun qisqa!
        max_gap_frames = 8
        raw_spans: list[tuple[int, int]] = []
        in_sp = False
        s_fi = 0
        gap_cnt = 0
        for fi in range(n_frames):
            if is_speech[fi]:
                if not in_sp:
                    in_sp = True
                    s_fi = fi
                gap_cnt = 0
            else:
                if in_sp:
                    gap_cnt += 1
                    if gap_cnt > max_gap_frames:
                        e_fi = fi - gap_cnt + 1
                        raw_spans.append((s_fi, e_fi))
                        in_sp = False
                        gap_cnt = 0
        if in_sp:
            raw_spans.append((s_fi, n_frames - gap_cnt))

        # Juda uzun segmentlarni (> max_dur) eng jim nuqtadan bo'lish
        refined_spans: list[tuple[float, float]] = []
        for s_fi, e_fi in raw_spans:
            s_sec = max(0.0, s_fi * frame_ms / 1000.0 - 0.04)
            e_sec = min(len(y44) / sr, e_fi * frame_ms / 1000.0 + 0.04)
            dur = e_sec - s_sec
            if dur < min_dur:
                continue
            if dur <= max_dur:
                refined_spans.append((s_sec, e_sec))
            else:
                # 6-8 soniyalik bo'laklarga eng past RMS nuqtasidan bo'lish
                cur = s_sec
                while e_sec - cur > max_dur:
                    lo_f = int((cur + 4.0) * 1000 / frame_ms)
                    hi_f = min(n_frames - 1, int((cur + max_dur - 0.5) * 1000 / frame_ms))
                    if hi_f <= lo_f:
                        split_t = cur + max_dur * 0.7
                    else:
                        best_f = lo_f + int(np.argmin(frame_rms[lo_f:hi_f]))
                        split_t = best_f * frame_ms / 1000.0
                    if split_t - cur >= min_dur:
                        refined_spans.append((cur, split_t))
                    cur = split_t
                if e_sec - cur >= min_dur:
                    refined_spans.append((cur, e_sec))

        log(f"  [{m}] VAD nomzodlar: {len(refined_spans)} ta -> akustik tahlil...")
        kept = 0
        for idx, (s_sec, e_sec) in enumerate(refined_spans):
            s0, e0 = int(s_sec * sr), int(e_sec * sr)
            seg_y = y44[s0:e0]
            dur = len(seg_y) / sr
            if dur < min_dur:
                continue

            # Vocal-to-BGM nisbati (original kinodagi fon musiqa/portlash darajasi)
            b0 = max(0, int(s_sec / hop_sec))
            b1 = min(len(voc_rms), max(b0 + 1, int(e_sec / hop_sec)))
            v_mean = float(np.mean(voc_rms[b0:b1])) if b1 > b0 else 0.0
            bgm_mean = float(np.mean(bgm_rms[b0:b1])) if b1 > b0 else 1e-6
            vbr_db = 20.0 * math.log10((v_mean + 1e-6) / (bgm_mean + 1e-6))
            if vbr_db < min_vbr_db:
                continue

            snr = compute_snr_db(seg_y, sr)
            if snr < min_snr:
                continue

            # 16 kHz da F0 va tembr o'lchash
            seg_16 = y16[int(s_sec * sr16) : int(e_sec * sr16)]
            m_ac = measure_segment_f0_and_timbre(seg_16, sr16)
            if m_ac["f0_med"] <= 0 or m_ac["voiced_sec"] < 0.95:
                continue
            iqr = float(m_ac["f0_p75"] - m_ac["f0_p25"])
            if iqr > 135.0:
                continue

            seg_id = f"{m}_{idx:05d}"
            all_segments.append({
                "id": seg_id,
                "movie": m,
                "vocals_path": str(voc_p),
                "start": round(s_sec, 3),
                "end": round(e_sec, 3),
                "dur": round(dur, 3),
                "snr": round(snr, 2),
                "vbr_db": round(vbr_db, 2),
                "f0_med": float(m_ac["f0_med"]),
                "f0_p25": float(m_ac["f0_p25"]),
                "f0_p75": float(m_ac["f0_p75"]),
                "iqr": round(iqr, 1),
                "centroid_hz": float(m_ac["centroid_hz"]),
                "low_ratio": float(m_ac["low_ratio"]),
                "voiced_sec": float(m_ac["voiced_sec"]),
            })
            kept += 1

        log(f"  [{m}] Filtrdan o'tdi: {kept}/{len(refined_spans)} ta toza segment (jami {sum(s['dur'] for s in all_segments if s['movie']==m)/60:.1f} min)")

    seg_json.write_text(json.dumps(all_segments, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[segment] JAMI saqlandi: {len(all_segments)} ta segment -> {seg_json}")
    return all_segments


# =============================================================================
# STAGE 3: CAM++ Speaker Embeddings + Intra-Clip Single-Speaker Purity Filter
# =============================================================================
def stage_embed(segments: list[dict], intra_min_sim: float = 0.62, force: bool = False) -> tuple[list[dict], np.ndarray]:
    emb_npz = SEG_DIR / "embeddings.npz"
    clean_seg_json = SEG_DIR / "segments_pure.json"

    if emb_npz.exists() and clean_seg_json.exists() and not force:
        pure_segs = json.loads(clean_seg_json.read_text(encoding="utf-8"))
        embs = np.load(str(emb_npz))["embeddings"]
        log(f"[embed] SKIP (keshdan yuklandi: {len(pure_segs)} ta toza bitta-spikerli segment)")
        return pure_segs, embs

    if not (CAMPPLUS_ONNX.exists() and SPK_EMBED_PY.exists() and COSY_PY.exists()):
        raise RuntimeError("CAM++ (campplus.onnx / engines/spk_embed.py / envs/cosyvoice) topilmadi!")

    # Har bir segment uchun to'liq embedding + agar >= 3.2s bo'lsa birinchi/ikkinchi yarmi embeddingi
    req: dict[str, list] = {}
    for s in segments:
        sid = s["id"]
        vp = s["vocals_path"]
        st, en = s["start"], s["end"]
        req[sid] = [vp, st, en]
        if s["dur"] >= 3.2:
            mid = round((st + en) / 2.0, 3)
            req[f"{sid}__h1"] = [vp, st, mid]
            req[f"{sid}__h2"] = [vp, mid, en]

    in_json = SEG_DIR / "cam_in.json"
    out_json = SEG_DIR / "cam_out.json"
    in_json.write_text(json.dumps(req), encoding="utf-8")

    log(f"[embed] CAM++ hisoblanmoqda ({len(segments)} segment, jami {len(req)} so'rov)...")
    t0 = time.time()
    subprocess.run(
        [str(COSY_PY), str(SPK_EMBED_PY), str(CAMPPLUS_ONNX), str(in_json), str(out_json)],
        check=True,
    )
    log(f"[embed] CAM++ tugadi ({time.time() - t0:.1f}s)")

    raw = json.loads(out_json.read_text(encoding="utf-8"))

    pure_segs: list[dict] = []
    emb_list: list[np.ndarray] = []
    dropped_intra = 0

    for s in segments:
        sid = s["id"]
        if sid not in raw:
            continue
        vec = np.asarray(raw[sid], dtype=np.float32)
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-6:
            continue
        vec = vec / nrm

        # Klip ichidagi bir xillik (ikki kishi almashib gapirgan kliplarni tashlab yuborish!)
        h1_k, h2_k = f"{sid}__h1", f"{sid}__h2"
        if h1_k in raw and h2_k in raw:
            v1 = np.asarray(raw[h1_k], dtype=np.float32)
            v2 = np.asarray(raw[h2_k], dtype=np.float32)
            v1 /= max(float(np.linalg.norm(v1)), 1e-6)
            v2 /= max(float(np.linalg.norm(v2)), 1e-6)
            intra_sim = float(np.dot(v1, v2))
            if intra_sim < intra_min_sim:
                dropped_intra += 1
                continue
        else:
            intra_sim = 0.78  # qisqa (< 3.2s) kliplar uchun neytral qiymat

        s_copy = dict(s)
        s_copy["intra_sim"] = round(intra_sim, 3)
        pure_segs.append(s_copy)
        emb_list.append(vec)

    embs = np.stack(emb_list, axis=0) if emb_list else np.zeros((0, 192), dtype=np.float32)
    clean_seg_json.write_text(json.dumps(pure_segs, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(str(emb_npz), embeddings=embs)

    # Vaqtinchalik katta JSONlarni tozalash
    in_json.unlink(missing_ok=True)
    out_json.unlink(missing_ok=True)

    log(f"[embed] Qoldi: {len(pure_segs)} ta 100% bitta-spikerli segment (intra-clip rad etildi: {dropped_intra} ta)")
    return pure_segs, embs


# =============================================================================
# STAGE 4: Cross-Movie Speaker Clustering + 3-Minute Curation
# =============================================================================
def stage_cluster(
    segments: list[dict],
    embs: np.ndarray,
    dist_threshold: float = 0.38,
    min_cluster_sec: float = 45.0,
    target_sec: float = 185.0,
    min_centroid_sim: float = 0.68,
) -> list[dict]:
    from sklearn.cluster import AgglomerativeClustering

    if len(segments) < 5:
        raise RuntimeError("Klasterlash uchun yetarli segment yo'q!")

    log(f"[cluster] {len(segments)} ta segment klasterlanmoqda (cosine average, dist_thr={dist_threshold})...")
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=dist_threshold,
    )
    labels = clustering.fit_predict(embs)

    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, lb in enumerate(labels):
        by_label[int(lb)].append(idx)

    # 1-bosqich: dastlabki klasterlar va ularning centroidlari
    proto_clusters: list[dict] = []
    for lb, idxs in by_label.items():
        if len(idxs) < 4:
            continue
        C = embs[idxs].mean(axis=0)
        C /= max(float(np.linalg.norm(C)), 1e-6)
        sims = embs[idxs] @ C
        med_f0_raw = float(np.median([segments[i]["f0_med"] for i in idxs]))
        kept = [i for i, sm in zip(idxs, sims) if sm >= min_centroid_sim and abs(segments[i]["f0_med"] - med_f0_raw) <= 65.0]
        if len(kept) < 4:
            continue
        dur = sum(segments[i]["dur"] for i in kept)
        if dur < 35.0:
            continue
        C2 = embs[kept].mean(axis=0)
        C2 /= max(float(np.linalg.norm(C2)), 1e-6)
        f0_2 = float(np.median([segments[i]["f0_med"] for i in kept]))
        proto_clusters.append({"lb": lb, "idxs": set(kept), "centroid": C2, "f0": f0_2, "dur": dur})

    # Dublikat klasterlarni birlashtirish (faqat centroid o'xshashligi >= 0.82 va F0 farqi <= 40 Hz bo'lganda!)
    proto_clusters.sort(key=lambda x: x["dur"], reverse=True)
    merged_protos: list[dict] = []
    for pc in proto_clusters:
        matched = None
        best_s = 0.0
        for mp in merged_protos:
            sim_c = float(pc["centroid"] @ mp["centroid"])
            if sim_c >= 0.82 and abs(pc["f0"] - mp["f0"]) <= 40.0 and sim_c > best_s:
                best_s = sim_c
                matched = mp
        if matched is not None:
            matched["idxs"].update(pc["idxs"])
            arr = list(matched["idxs"])
            C_new = embs[arr].mean(axis=0)
            C_new /= max(float(np.linalg.norm(C_new)), 1e-6)
            matched["centroid"] = C_new
            matched["f0"] = float(np.median([segments[i]["f0_med"] for i in arr]))
            matched["dur"] = sum(segments[i]["dur"] for i in arr)
        else:
            merged_protos.append(pc)

    # Barcha 3 kinodagi qolgan toza kliplarni eng mos klasterga qat'iy biriktirish (sim >= 0.74, F0 <= 50 Hz)
    assigned_global: set[int] = set()
    for mp in merged_protos:
        assigned_global.update(mp["idxs"])

    if merged_protos:
        C_mat = np.stack([mp["centroid"] for mp in merged_protos], axis=0)  # (K, D)
        for i, seg in enumerate(segments):
            if i in assigned_global:
                continue
            sims_k = C_mat @ embs[i]
            best_k = int(np.argmax(sims_k))
            best_sim = float(sims_k[best_k])
            if best_sim >= 0.74 and abs(seg["f0_med"] - merged_protos[best_k]["f0"]) <= 50.0:
                merged_protos[best_k]["idxs"].add(i)
                assigned_global.add(i)

    clusters_info: list[dict] = []
    for mp in merged_protos:
        lb = mp["lb"]
        kept_idxs = sorted(mp["idxs"])
        if len(kept_idxs) < 5:
            continue
        C2 = embs[kept_idxs].mean(axis=0)
        C2 /= max(float(np.linalg.norm(C2)), 1e-6)
        sims2 = embs[kept_idxs] @ C2

        total_avail = sum(segments[i]["dur"] for i in kept_idxs)
        if total_avail < min_cluster_sec:
            continue

        # Agar audio juda ko'p (> 280s) bo'lsa, centroid o'xshashlik chegarasini yanada qattiqlashtiramiz!
        tight_thr = min_centroid_sim
        if total_avail > 280.0:
            for thr_try in (0.76, 0.74, 0.72, 0.70):
                cand_dur = sum(segments[i]["dur"] for i, sm in zip(kept_idxs, sims2) if sm >= thr_try)
                if cand_dur >= target_sec * 1.15:
                    tight_thr = thr_try
                    break

        scored_clips = []
        for i, sm in zip(kept_idxs, sims2):
            if sm < tight_thr:
                continue
            s = dict(segments[i])
            s["centroid_sim"] = round(float(sm), 3)
            # Sifat balli: 1) bir xil aktyor (centroid_sim), 2) ichki barqarorlik (intra_sim), 3) jim fon (vbr_db), 4) yuqori SNR
            q = (
                50.0 * float(sm)
                + 25.0 * float(s.get("intra_sim", 0.75))
                + 1.3 * min(max(float(s["vbr_db"]), -2.0), 22.0)
                + 0.6 * min(float(s["snr"]), 36.0)
            )
            s["quality"] = round(q, 2)
            scored_clips.append(s)

        scored_clips.sort(key=lambda x: x["quality"], reverse=True)

        # ~3 minut (target_sec) gacha eng sifatli kliplarni saralash
        selected = []
        acc_dur = 0.0
        for c in scored_clips:
            selected.append(c)
            acc_dur += c["dur"]
            if acc_dur >= target_sec:
                break

        if acc_dur < min_cluster_sec:
            continue

        by_movie_all = defaultdict(float)
        for c in scored_clips:
            by_movie_all[c["movie"]] += c["dur"]

        by_movie_sel = defaultdict(float)
        for c in selected:
            by_movie_sel[c["movie"]] += c["dur"]

        f0_med = float(np.median([c["f0_med"] for c in selected]))
        low_ratio = float(np.median([c["low_ratio"] for c in selected]))
        mean_sim = float(np.mean([c["centroid_sim"] for c in selected]))
        mean_vbr = float(np.mean([c["vbr_db"] for c in selected]))
        mean_snr = float(np.mean([c["snr"] for c in selected]))
        arch = classify_archetype(f0_med, low_ratio)

        clusters_info.append({
            "raw_label": lb,
            "archetype": arch,
            "f0_med": round(f0_med, 1),
            "low_ratio": round(low_ratio, 3),
            "selected_sec": round(acc_dur, 1),
            "total_pure_sec": round(sum(c["dur"] for c in scored_clips), 1),
            "selected_clips_n": len(selected),
            "total_pure_clips_n": len(scored_clips),
            "mean_centroid_sim": round(mean_sim, 3),
            "tight_thr": round(tight_thr, 2),
            "mean_vbr_db": round(mean_vbr, 1),
            "mean_snr_db": round(mean_snr, 1),
            "movies_all_sec": {k: round(v, 1) for k, v in sorted(by_movie_all.items())},
            "movies_selected_sec": {k: round(v, 1) for k, v in sorted(by_movie_sel.items())},
            "n_movies": len(by_movie_all),
            "clips": selected,
        })

    # Avval uchala/ikkala kinoda qatnashgan va ko'p toza audiosi bor spikerlarni yuqoriga chiqaramiz
    clusters_info.sort(key=lambda x: (x["selected_sec"] >= 150.0, x["n_movies"], x["total_pure_sec"]), reverse=True)

    for idx, cl in enumerate(clusters_info, 1):
        cl["speaker_id"] = f"speaker_{idx:02d}"

    log(f"[cluster] Topilgan dublyaj ustalari (toza >= {min_cluster_sec:.0f}s): {len(clusters_info)} ta")
    for cl in clusters_info:
        mv_str = ", ".join(f"{k}:{v:.0f}s" for k, v in cl["movies_all_sec"].items())
        log(
            f"  {cl['speaker_id']} [{cl['archetype']:12s}] F0={cl['f0_med']:5.1f}Hz | "
            f"tanlandi={cl['selected_sec']:5.1f}s (jami={cl['total_pure_sec']:5.1f}s) | "
            f"sim={cl['mean_centroid_sim']:.2f} | VBR={cl['mean_vbr_db']:+4.1f}dB | kinolar: {mv_str}"
        )

    return clusters_info


# =============================================================================
# STAGE 5: Studio Cleanup & Export (~3-min WAV + Timestamp Map)
# =============================================================================
def stage_export(clusters: list[dict], target_sr: int = 44100) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Eski export fayllarini tozalash (chalkashmaslik uchun)
    for old in OUT_DIR.glob("speaker_*"):
        old.unlink()

    # Audio kesh (har bir movie vocals.flac ni bir marta o'qish)
    audio_cache: dict[str, tuple[np.ndarray, int]] = {}

    def get_audio(path: str) -> tuple[np.ndarray, int]:
        if path not in audio_cache:
            y, sr = sf.read(path, dtype="float32")
            if y.ndim == 2:
                y = y.mean(axis=1)
            audio_cache[path] = (y, sr)
        return audio_cache[path]

    gap = np.zeros(int(0.25 * target_sr), dtype=np.float32)
    fade = int(0.015 * target_sr)

    summary = []
    for cl in clusters:
        sid = cl["speaker_id"]
        arch = cl["archetype"]
        f0_int = int(round(cl["f0_med"]))
        dur_int = int(round(cl["selected_sec"]))

        parts = []
        map_lines = [
            f"# {sid} | {arch} | F0≈{cl['f0_med']} Hz | Jami toza: {cl['total_pure_sec']}s | Tanlandi: {cl['selected_sec']}s",
            f"# Kinolar bo'yicha (tanlangan): {cl['movies_selected_sec']}",
            f"# CAM++ o'rtacha o'xshashlik: {cl['mean_centroid_sim']} | VBR: {cl['mean_vbr_db']:+.1f} dB | SNR: {cl['mean_snr_db']:.1f} dB",
            "#",
            "# Output Vaqt        | Manba Kino & Vaqt      | Davom | CAM++ | VBR(dB) | SNR(dB) | F0(Hz)",
        ]

        cur_t = 0.0
        for c in cl["clips"]:
            y, sr = get_audio(c["vocals_path"])
            s0 = max(0, int(c["start"] * sr))
            e0 = min(len(y), int(c["end"] * sr))
            seg = y[s0:e0].copy()
            if len(seg) < int(0.5 * sr):
                continue

            # Har bir klipni alohida yengil RMS tekislash (bitta klip haddan tashqari baland/past bo'lmasin)
            rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
            if rms > 1e-5:
                gain = min(3.0, max(0.35, 0.12 / rms))
                seg = np.clip(seg * gain, -0.95, 0.95)

            if len(seg) > 2 * fade:
                seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

            seg_dur = len(seg) / sr
            out_s = cur_t
            out_e = cur_t + seg_dur
            map_lines.append(
                f"{int(out_s//60):02d}:{out_s%60:04.1f} - {int(out_e//60):02d}:{out_e%60:04.1f} | "
                f"{c['movie']:12s} @ {int(c['start']//60):02d}:{c['start']%60:04.1f} | "
                f"{seg_dur:4.1f}s | {c['centroid_sim']:.3f} | {c['vbr_db']:+6.1f} | {c['snr']:6.1f} | {c['f0_med']:5.1f}"
            )
            parts.append(seg)
            parts.append(gap)
            cur_t = out_e + 0.25

        if not parts:
            continue

        raw_wav = OUT_DIR / f"{sid}_raw.wav"
        final_wav = OUT_DIR / f"{sid}_{arch}_{f0_int}Hz_{int(round(cur_t))}s.wav"
        map_txt = OUT_DIR / f"{sid}_{arch}_{f0_int}Hz_map.txt"

        combined = np.concatenate(parts)
        sf.write(str(raw_wav), combined, target_sr, subtype="PCM_16")

        # Yengil studiya tozalash: sub-bass kesish + yumshoq shovqin tozalash + loudness normallashtirish
        af = "highpass=f=75,afftdn=nf=-28:nr=8:nt=w,loudnorm=I=-16:TP=-1.5:LRA=11"
        subprocess.run(
            [FFMPEG_BIN, "-y", "-v", "warning", "-i", str(raw_wav), "-af", af, "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s16le", str(final_wav)],
            check=True,
        )
        raw_wav.unlink(missing_ok=True)
        map_txt.write_text("\n".join(map_lines) + "\n", encoding="utf-8")

        cl_summary = {k: v for k, v in cl.items() if k != "clips"}
        cl_summary["output_wav"] = str(final_wav)
        cl_summary["output_map"] = str(map_txt)
        cl_summary["final_sec"] = round(cur_t, 1)
        summary.append(cl_summary)
        log(f"[export] ✅ {final_wav.name} ({cur_t:.1f}s, {len(cl['clips'])} klip)")

    sum_path = OUT_DIR / "summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[export] Jami {len(summary)} ta ovoz banki yaratildi -> {OUT_DIR}")
    return sum_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Kinolardan 3 minutlik toza UzBank ovozlarini ajratish")
    ap.add_argument("--stage", choices=["all", "separate", "segment", "embed", "cluster"], default="all")
    ap.add_argument("--movies", nargs="+", default=DEFAULT_MOVIES)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--chunk-sec", type=int, default=180)
    ap.add_argument("--dist-threshold", type=float, default=0.38)
    ap.add_argument("--min-cluster-sec", type=float, default=45.0)
    ap.add_argument("--target-sec", type=float, default=185.0)
    ap.add_argument("--min-centroid-sim", type=float, default=0.68)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage in ("all", "separate"):
        stage_separate(args.movies, chunk_sec=args.chunk_sec, device=args.device, threads=args.threads)
        if args.stage == "separate":
            return

    segs = stage_segment(args.movies, force=args.force and args.stage == "segment")
    if args.stage == "segment":
        return

    pure_segs, embs = stage_embed(segs, force=args.force and args.stage == "embed")
    if args.stage == "embed":
        return

    clusters = stage_cluster(
        pure_segs,
        embs,
        dist_threshold=args.dist_threshold,
        min_cluster_sec=args.min_cluster_sec,
        target_sec=args.target_sec,
        min_centroid_sim=args.min_centroid_sim,
    )
    stage_export(clusters)


if __name__ == "__main__":
    main()
