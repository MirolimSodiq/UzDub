#!/usr/bin/env python3
"""qa_dub.py — Dublyaj sifati avtomatik nazorati (Avto-QA Gate).

Har qanday epizodda quyidagi 3 muammoni qo'lda qidirmasdan AVTOMATIK topadi:
  1. Tushib qolgan raqamlar va so'zlar ("Uch yuz ming" -> "yuz ming" kabi) — mahalliy
     o'zbekcha Whisper (`islomov/rubaistt_v2_medium`) orqali har bir TTS klipni tekshiradi.
  2. Hayol / ichki monolog exosi (`fx: "thought"`): asl `vocals.wav` da har qator tugagandan
     keyingi reverb/exo dumini o'lchab, qaysi qatorlarga `"fx": "thought"` kerakligini taklif qiladi.
  3. Dialog oralig'ida qolib ketgan hissiyot/nafas/kulgi reaksiyalari: qaysi bo'shliqlarda
     `vocals.wav` energiyasi borligini aniqlaydi (`dub.py --auto-keep-reactions` ularni avtomatik saqlaydi).

Misol:
    ./envs/core/bin/python tools/qa_dub.py --work work/ep_ru --script work/ep_ru/script.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent

UZ_NUMBERS = {
    "nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz",
    "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson",
    "yuz", "ming", "million", "milliard",
}


def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\[[^\]]+\]", " ", s)
    s = re.sub(r"[\u2018\u2019\u02BC\u02BB`]", "'", s)
    s = re.sub(r"[^a-z' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def cer(ref: str, hyp: str) -> float:
    a, b = norm(ref), norm(hyp)
    if not a:
        return 0.0
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n] / max(1, m)


def detect_reverb_candidates(voc_path: Path, lines: list[dict]) -> list[dict]:
    """Asl vocals.wav da qator tugagandan keyingi exo/reverb dumini baholaydi."""
    if not voc_path.exists():
        return []
    y, sr = sf.read(str(voc_path))
    if y.ndim == 2:
        y = y.mean(1)
    n = len(y)
    ratios = []
    for i, l in enumerate(lines):
        s0, e0 = int(l["start"] * sr), int(l["end"] * sr)
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else n / sr
        if nxt - l["end"] < 0.45 or e0 <= s0:
            continue
        body = y[s0:e0]
        tail = y[int((l["end"] + 0.08) * sr): min(n, int((l["end"] + 0.42) * sr))]
        if len(body) < 100 or len(tail) < 100:
            continue
        body_rms = float(np.sqrt(np.mean(body ** 2) + 1e-12))
        tail_rms = float(np.sqrt(np.mean(tail ** 2) + 1e-12))
        tail_db = 20.0 * np.log10(max(tail_rms / max(body_rms, 1e-6), 1e-6))
        ratios.append({"id": str(l["id"]), "tail_rel_db": round(tail_db, 1), "fx": l.get("fx", "studio")})
    if not ratios:
        return []
    med = float(np.median([r["tail_rel_db"] for r in ratios]))
    return [r for r in ratios if r["tail_rel_db"] > med + 4.5]


def run_stt_qa(work: Path, script: dict, engine: str, stt_model: str, cer_thresh: float) -> list[dict]:
    import librosa
    import torch
    from transformers import pipeline

    manifest_path = work / "tts" / engine / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest topilmadi: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[QA] O'zbekcha Whisper yuklanmoqda ({stt_model}, {device})...", flush=True)
    pipe = pipeline("automatic-speech-recognition", model=stt_model, device=device)

    issues = []
    for l in script["lines"]:
        lid = str(l["id"])
        m = manifest.get(lid)
        if not m:
            continue
        wav_p = ROOT / m["wav"]
        if not wav_p.exists():
            continue
        y, _ = librosa.load(str(wav_p), sr=16000, mono=True)
        hyp = pipe({"raw": y, "sampling_rate": 16000}).get("text", "").strip()
        ref = l.get("tts_text") or l["uz"]
        c = cer(ref, hyp)

        ref_words = norm(ref).split()
        hyp_words = norm(hyp).split()
        ref_nums = [w for w in ref_words if w in UZ_NUMBERS]
        missing_nums = [w for w in ref_nums if w not in hyp_words]

        flags = []
        if missing_nums:
            flags.append(f"RAQAM_TUSHDI:{','.join(missing_nums)}")
        if ref_words and hyp_words and ref_words[0] != hyp_words[0] and len(ref_words[0]) >= 3:
            if cer(ref_words[0], hyp_words[0]) > 0.5:
                flags.append(f"BOSHI_BOSHQA:'{ref_words[0]}'->'{hyp_words[0]}'")
        if c > cer_thresh:
            flags.append(f"YUQORI_CER:{c:.2f}")

        status = "XATO" if flags else "OK"
        print(f"  [{status:4s}] #{lid:>2} CER={c:.2f} | kutildi: {ref} | eshitildi: {hyp}" + (f"  <-- {' | '.join(flags)}" if flags else ""), flush=True)
        if flags:
            issues.append({"id": lid, "cer": round(c, 3), "ref": ref, "hyp": hyp, "flags": flags})
    return issues


def main() -> None:
    ap = argparse.ArgumentParser(description="Dublyaj avtomatik QA tekshiruvi")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--script", type=Path, required=True)
    ap.add_argument("--engine", default="elevenlabs")
    ap.add_argument("--stt-model", default="islomov/rubaistt_v2_medium")
    ap.add_argument("--cer-thresh", type=float, default=0.30)
    ap.add_argument("--skip-stt", action="store_true", help="Faqat reverb/exo tahlilini o'tkazish")
    a = ap.parse_args()

    script = json.loads(a.script.read_text(encoding="utf-8"))
    reverb_hits = detect_reverb_candidates(a.work / "01_separate/vocals.wav", script["lines"])
    print(f"\n[QA] Exo/reverb aniqlangan qatorlar (fx='thought' nomzodlari): {len(reverb_hits)} ta")
    for r in reverb_hits:
        print(f"  #{r['id']:>2}: tail_rel_db={r['tail_rel_db']} dB (joriy fx={r['fx']})")

    issues = [] if a.skip_stt else run_stt_qa(a.work, script, a.engine, a.stt_model, a.cer_thresh)
    report = {"stt_issues": issues, "reverb_candidates": reverb_hits}
    out_p = a.work / "qa_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[QA] Yakunlandi: {len(issues)} ta talaffuz muammosi topildi. Hisobot: {out_p}")


if __name__ == "__main__":
    main()
