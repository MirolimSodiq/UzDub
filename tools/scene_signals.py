"""Stage 1: local scene signals per utterance (no cloud, no identity inference).

enrich(utts, video_path, vocals_path=None) -> summary dict
Adds utt["scene_signal"] = compact JSON-serialisable dict. Missing data -> None
values plus "missing" list; never raises on bad media.
"""
import math
import os

import numpy as np
import sys
from pathlib import Path
_runtime = Path(__file__).resolve().parents[1] / ".runtime"
if _runtime.is_dir() and str(_runtime) not in sys.path:
    sys.path.append(str(_runtime))

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None
try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

THUMB_W = 96
CUT_HIST_DIST = 0.45     # Bhattacharyya distance
CUT_BRIGHT_DIFF = 40.0   # 0..255
MAX_AUDIO_SEC = 8.0      # bounded read per utterance
_TRAIL = ("-", "\u2014", "\u2013", "...", "\u2026")


def _f(x, d=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else d
    except (TypeError, ValueError):
        return d


def _thumb(frame):
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return None
    return cv2.resize(frame, (THUMB_W, max(1, int(h * THUMB_W / w))), interpolation=cv2.INTER_AREA)


def _feat(thumb):
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    return hist, float(hsv[..., 2].mean())


def _cut(a, b):
    if a is None or b is None:
        return None
    d = float(cv2.compareHist(a[0], b[0], cv2.HISTCMP_BHATTACHARYYA))
    db = abs(a[1] - b[1])
    return bool(d > CUT_HIST_DIST or db > CUT_BRIGHT_DIFF)


def _cascade():
    try:
        c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        return None if c.empty() else c
    except Exception:
        return None


def _faces(casc, thumb):
    if casc is None or thumb is None:
        return None
    try:
        g = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        return int(len(casc.detectMultiScale(g, 1.1, 4, minSize=(12, 12))))
    except Exception:
        return None


def _audio_db(snd, sr, start, end):
    """RMS dBFS of [start,end] using a bounded read; None if unavailable."""
    if snd is None or sr <= 0:
        return None
    try:
        s = max(0.0, start)
        n = int(min(max(end - s, 0.0), MAX_AUDIO_SEC) * sr)
        if n <= 0:
            return None
        snd.seek(int(s * sr))
        x = snd.read(n, dtype="float32", always_2d=True)
        if x.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(x.mean(axis=1)))))
        return 20.0 * math.log10(max(rms, 1e-7))
    except Exception:
        return None


def enrich(utts, video_path, vocals_path=None):
    n = len(utts)
    summary = {"n": n, "video": False, "audio": False, "faces": False,
               "cuts": 0, "overlaps": 0, "interruptions": 0, "missing": []}
    if n == 0:
        return summary
    order = sorted(range(n), key=lambda i: (_f(utts[i].get("start"), 0.0), i))
    st = [_f(utts[i].get("start"), 0.0) for i in range(n)]
    en = [max(_f(utts[i].get("end"), st[i]), st[i]) for i in range(n)]

    # --- video: sampling plan, executed in time order ---
    cap = None
    if cv2 is not None and video_path and os.path.isfile(str(video_path)):
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                cap.release()
                cap = None
        except Exception:
            cap = None
    feats, center_thumb = {}, {}
    casc = None
    if cap is not None:
        casc = _cascade()
        plan = []  # (t, kind, idx)
        for k, i in enumerate(order):
            plan.append(((st[i] + en[i]) / 2, "c", i))
            plan.append((max(0.0, en[i] - 0.1 if en[i] - st[i] > 0.2 else st[i]), "e", i))
            plan.append((st[i] + 0.1 if en[i] - st[i] > 0.2 else st[i], "s", i))
        plan.sort(key=lambda p: p[0])
        last_t, ok_any = None, False
        for t, kind, i in plan:
            try:
                if last_t is None or t < last_t or t - last_t > 1.0:
                    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)  # seek only on jumps
                else:  # skip forward by decoding
                    while last_t < t - 0.04:
                        if not cap.grab():
                            break
                        last_t += 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
                ok, fr = cap.read()
                last_t = t + 0.04
                if not ok or fr is None:
                    continue
                th = _thumb(fr)
                if th is None:
                    continue
                ok_any = True
                feats[(kind, i)] = _feat(th)
                if kind == "c":
                    center_thumb[i] = th
            except Exception:
                last_t = None
        cap.release()
        summary["video"] = ok_any
        summary["faces"] = bool(ok_any and casc is not None)
    if not summary["video"]:
        summary["missing"].append("video")
    elif casc is None:
        summary["missing"].append("faces")

    # --- audio ---
    snd, sr = None, 0
    if sf is not None and vocals_path and os.path.isfile(str(vocals_path)):
        try:
            snd = sf.SoundFile(str(vocals_path))
            sr = int(snd.samplerate)
        except Exception:
            snd = None
    rms = [_audio_db(snd, sr, st[i], en[i]) for i in range(n)] if snd else [None] * n
    if snd:
        snd.close()
    valid = [r for r in rms if r is not None]
    summary["audio"] = bool(valid)
    if not valid:
        summary["missing"].append("audio")
    ref = float(np.median(valid)) if valid else None

    # --- assemble ---
    for pos, i in enumerate(order):
        u = utts[i]
        prev = order[pos - 1] if pos > 0 else None
        nxt = order[pos + 1] if pos + 1 < n else None
        cut_b = _cut(feats.get(("e", prev)), feats.get(("s", i))) if prev is not None else None
        cut_a = _cut(feats.get(("e", i)), feats.get(("s", nxt))) if nxt is not None else None
        if cut_b:
            summary["cuts"] += 1
        spk = u.get("speaker")
        ov = 0.0
        intr = None
        if prev is not None:
            ov = max(0.0, en[prev] - st[i])
            ptxt = str(utts[prev].get("text") or utts[prev].get("orig") or "").rstrip()
            diff_spk = spk is not None and utts[prev].get("speaker") is not None and spk != utts[prev].get("speaker")
            if diff_spk and (ov > 0.05 or (ptxt.endswith(_TRAIL) and st[i] - en[prev] < 0.3)):
                intr = "prev_cut_off" if ptxt.endswith(_TRAIL) or ov > 0.05 else None
        if nxt is not None:
            ov = max(ov, max(0.0, en[i] - st[nxt]))
        if ov > 0.05:
            summary["overlaps"] += 1
        if intr:
            summary["interruptions"] += 1
        rel = None if rms[i] is None or ref is None else rms[i] - ref
        src = "vocals"
        if rel is None:
            rel = _f(u.get("orig_rel_db"))
            src = "orig_rel_db" if rel is not None else None
        br = feats.get(("c", i))
        miss = []
        if br is None:
            miss.append("video")
        if rel is None:
            miss.append("audio")
        sig = {
            "cut_before": cut_b,
            "cut_after": cut_a,
            "faces": _faces(casc, center_thumb.get(i)),
            "bright": None if br is None else round(br[1] / 255.0, 2),
            "rel_db": None if rel is None else round(rel, 1),
            "db_src": src,
            "overlap_s": round(ov, 2),
            "interrupted": intr,
            "gap_prev": None if prev is None else round(st[i] - en[prev], 2),
            "delivery": u.get("delivery"),
            "missing": miss,
        }
        u["scene_signal"] = sig
    return summary
