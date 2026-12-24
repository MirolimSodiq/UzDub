#!/usr/bin/env python3
"""uz_postflight.py — final ElevenLabs WAV vs transcript check with local Uzbek STT (offline)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_state import atomic_write_json, override_path, wav_path  # noqa: E402
from qa_dub import UZ_NUMBERS, cer, norm  # noqa: E402

ENGINE = "elevenlabs"
CER_MAX = 0.32
OVERRUN_MAX = 0.02
SPEED_MAX = 1.25
OVERLAP_MAX = 0.02
OUT_NAME = "uz_postflight.json"
CACHE_NAME = "uz_postflight_cache.json"


class SttUnavailable(RuntimeError):
    pass


def _snapshot() -> Path:
    env = os.environ.get("UZ_STT_DIR")
    if env:
        cands = [Path(env).expanduser()]
    else:
        base = Path.home() / ".cache/huggingface/hub/models--islomov--rubaistt_v2_medium/snapshots"
        cands = sorted(base.glob("*")) if base.is_dir() else []
    for c in cands:
        c = c.resolve()
        if (c / "model.safetensors").is_file():
            return c
    raise SttUnavailable("local Uzbek STT snapshot (model.safetensors) not found")


def _identity(snap: Path) -> str:
    st = (snap / "model.safetensors").stat()
    return hashlib.sha256(f"{snap}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def _make_recognizer() -> tuple[Callable[[Path], str], str]:
    snap = _snapshot()
    ident = _identity(snap)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        import librosa
        import torch
        from transformers import pipeline
        pipe = pipeline("automatic-speech-recognition", model=str(snap),
                        device="mps" if torch.backends.mps.is_available() else "cpu")
    except Exception as exc:  # noqa: BLE001
        raise SttUnavailable(f"STT load failed: {exc}") from exc

    def rec(p: Path) -> str:
        y, _ = librosa.load(str(p), sr=16000)
        out = pipe({"raw": y, "sampling_rate": 16000}, chunk_length_s=30)
        return str(out.get("text", "") if isinstance(out, dict) else out)

    return rec, ident


def _load_json(p: Path, default: Any) -> tuple[Any, str | None]:
    if not p.exists():
        return default, "missing"
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except Exception as exc:  # noqa: BLE001
        return default, f"unreadable: {exc}"


def _num_count(text: str) -> int:
    n = norm(text).split()
    return sum(w in UZ_NUMBERS for w in n)


def _ref_numbers(text: str) -> int:
    return _num_count(text) + len(re.findall(r"\d+", re.sub(r"\[[^\]]*\]", " ", text)))


def _names(text: str) -> list[str]:
    clean = re.sub(r"\[[^\]]*\]", " ", text)
    out = []
    for m in re.finditer(r"(?<![.!?…]\s)(?<!^)\b([A-Z][A-Za-z'’ʻ`-]{2,})", clean):
        pre = clean[:m.start()].rstrip()
        if pre and pre[-1] not in ".!?…\"«“":
            w = norm(m.group(1))
            if w:
                out.append(w)
    return out


def _name_missing(names: list[str], hyp: str) -> list[str]:
    words = norm(hyp).split()
    miss = []
    for n in names:
        if not any(cer(n, w) <= 0.34 for w in words):
            miss.append(n)
    return miss


def _num(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def run(work: Path, script: dict, *, recognize: Callable[[Path], str] | None = None) -> dict:
    work = Path(work)
    root = Path(__file__).resolve().parents[1]
    result: dict[str, Any] = {"status": "unavailable", "engine": ENGINE, "lines": [], "errors": []}
    out_p = work / OUT_NAME

    def finish() -> dict:
        try:
            atomic_write_json(out_p, result)
        except Exception as exc:  # noqa: BLE001
            result["status"] = "unavailable"
            result["errors"].append(f"save failed: {exc}")
        return result

    try:
        lines = list((script or {}).get("lines") or [])
    except Exception:  # noqa: BLE001
        lines = []
    if not lines:
        result["errors"].append("script has no lines")
        return finish()

    if len({str(line.get("id")) for line in lines}) != len(lines):
        result["errors"].append("duplicate line id")
        return finish()
    manifest, merr = _load_json(work / "tts" / ENGINE / "manifest.json", {})
    if not isinstance(manifest, dict):
        manifest, merr = {}, "invalid manifest"
    if merr and merr != "missing":
        result["errors"].append(f"manifest {merr}")
        return finish()
    fit_raw, ferr = _load_json(work / "mix" / ENGINE / "fit.json", {})
    fit_map: dict[str, dict] = {}
    if ferr is None and isinstance(fit_raw, dict):
        for r in fit_raw.get("lines") or []:
            if isinstance(r, dict) and "id" in r:
                fit_map[str(r["id"])] = r
    else:
        result["errors"].append(f"fit.json {ferr or 'invalid'}")

    rec = recognize
    ident = "injected"
    use_cache = recognize is None
    stt_down = False
    cache: dict[str, str] = {}
    if use_cache:
        try:
            ident = _identity(_snapshot())
        except SttUnavailable as exc:
            stt_down = True
            result["errors"].append(str(exc))
        c, _ = _load_json(work / CACHE_NAME, {})
        if isinstance(c, dict):
            cache = {k: v for k, v in c.items() if isinstance(v, str)}
    cache_dirty = False


    rows: list[dict] = []
    for l in lines:
        lid = str(l.get("id"))
        override = (l.get("overrides") or {}).get(ENGINE) or {}
        ref = str(override.get("tts_text") or l.get("tts_text") or l.get("uz") or "")
        row: dict[str, Any] = {"id": lid, "flags": [], "ref": ref, "hyp": ""}
        flags = row["flags"]
        rows.append(row)

        # --- locate wav
        wav: Path | None = None
        try:
            ov = override_path(work, ENGINE, l)
            if ov.exists():
                wav = ov
            else:
                m = manifest.get(lid)
                if isinstance(m, dict) and m.get("wav"):
                    wav = wav_path(work, ENGINE, m["wav"], root)
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
        if wav is None or not wav.is_file() or wav.stat().st_size <= 44:
            flags.append("missing_wav")
        else:
            row["wav"] = str(wav)
            if not norm(ref) and not re.search(r"\d",ref):
                flags.append("empty_ref")
            if not stt_down:
                try:
                    key = None
                    hyp = None
                    if use_cache:
                        key = hashlib.sha256(wav.read_bytes()).hexdigest()[:24] + ":" + ident
                        hyp = cache.get(key)
                    if hyp is None:
                        if rec is None:
                            rec, ident = _make_recognizer()
                        hyp = str(rec(wav))
                        if key:
                            cache[key] = hyp
                            cache_dirty = True
                    row["hyp"] = hyp
                except SttUnavailable as exc:
                    stt_down = True
                    result["errors"].append(str(exc))
                except Exception as exc:  # noqa: BLE001
                    flags.append("stt_error")
                    row["error"] = str(exc)
            if stt_down:
                flags.append("stt_unavailable")
            elif "stt_error" not in flags:
                hyp = row["hyp"]
                if not norm(hyp):
                    flags.append("empty_hyp")
                else:
                    row["cer"] = round(cer(ref, hyp), 4)
                    if row["cer"] > CER_MAX:
                        flags.append("high_cer")
                    need = _ref_numbers(ref)
                    have = _num_count(hyp) + len(re.findall(r"\d+", hyp))
                    expected = {x for x in norm(ref).split() if x in UZ_NUMBERS}
                    heard = {x for x in norm(hyp).split() if x in UZ_NUMBERS}
                    if need and (have < need or (expected and heard and expected != heard)):
                        flags.append("missing_number")
                    miss = _name_missing(_names(ref), hyp)
                    if miss:
                        flags.append("name_mismatch")
                        row["missing_names"] = miss

        # --- fit checks
        f = fit_map.get(lid)
        if f is None:
            flags.append("missing_fit")
        else:
            ov_s = _num(f.get("overrun_s"))
            sp = _num(f.get("total_speed"))
            entry = manifest.get(lid) or {}
            if sp is None and _num(f.get("atempo")) is not None and _num(entry.get("speed")) is not None:
                sp = float(f["atempo"]) * float(entry["speed"])
            if ov_s is None or sp is None:
                flags.append("incomplete_fit")
            row["overrun_s"], row["total_speed"] = ov_s, sp
            if ov_s is not None and ov_s > OVERRUN_MAX:
                flags.append("overrun")
            if sp is not None and sp > SPEED_MAX:
                flags.append("high_speed")

    # --- placed overlaps
    spans = []
    for row in rows:
        p = (fit_map.get(row["id"]) or {}).get("placed")
        if isinstance(p, (list, tuple)) and len(p) >= 2 and _num(p[0]) is not None and _num(p[1]) is not None:
            spans.append((float(p[0]), float(p[1]), row))
        else:
            row["flags"].append("missing_placement")
    spans.sort(key=lambda x: (x[0], x[1]))
    for i, (s1, e1, r1) in enumerate(spans):
        for j in range(i + 1, len(spans)):
            s2, e2, r2 = spans[j]
            if s2 >= e1 - OVERLAP_MAX:
                break
            ov = min(e1, e2) - max(s1, s2)
            if ov > OVERLAP_MAX:
                for a, b in ((r1, r2), (r2, r1)):
                    if "overlap" not in a["flags"]:
                        a["flags"].append("overlap")
                    a.setdefault("overlaps", []).append({"with": b["id"], "s": round(ov, 3)})

    if cache_dirty:
        try:
            atomic_write_json(work / CACHE_NAME, cache)
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"cache save failed: {exc}")

    result["lines"] = rows
    result["stt_model"] = ident
    result["flagged"] = sum(bool(r["flags"]) for r in rows)
    if stt_down:
        result["status"] = "unavailable"
    elif result["flagged"] or result["errors"]:
        result["status"] = "needs_review"
    else:
        result["status"] = "passed"
    return finish()


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    script = json.loads((folder/"script.json").read_text(encoding="utf-8"))
    report = run(folder, script)
    print(report["status"], report.get("flagged", 0))
