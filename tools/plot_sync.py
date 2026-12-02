"""Sinxron grafigi: asl yaponcha vocals konverti va har dvigatelning o'zbekcha dialog yo'li."""
import json, sys, numpy as np, soundfile as sf, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[1]
engines = sys.argv[1:] or ["elevenlabs", "navoiy", "edge"]
def env(p):
    y, sr = sf.read(p); y = y.mean(1) if y.ndim == 2 else y
    hop = sr // 50; n = len(y) // hop
    return np.arange(n) / 50, 20 * np.log10(np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-6)
s = json.load(open(R / "script.json"))
fig, axs = plt.subplots(len(engines) + 1, 1, figsize=(14, 2.1 * (len(engines) + 1)), sharex=True)
t, e = env(R / "work/01_separate/vocals.wav")
axs[0].fill_between(t, -70, np.maximum(e, -70), color="#888"); axs[0].set_title("Asl yaponcha (Demucs vocals)", loc="left", fontsize=10)
for ax, eng in zip(axs[1:], engines):
    t, e = env(R / f"work/mix/{eng}/dialog_stem.wav")
    ax.fill_between(t, -70, np.maximum(e, -70), color="#2a7"); ax.set_title(f"O'zbekcha dialog: {eng}", loc="left", fontsize=10)
    fit = {r["id"]: r for r in json.load(open(R / f"work/mix/{eng}/fit.json"))["lines"]}
    for l in s["lines"]:
        f = fit[l["id"]]
        if f["atempo"] > 1.001 or f["start_shift_s"] > 0:
            ax.text(f["placed"][0], -8, f"x{f['atempo']:.2f}", fontsize=7, color="#c33")
for ax in axs:
    for l in s["lines"]:
        ax.axvspan(l["start"], l["end"], color="#36c", alpha=0.12); ax.axvline(l["max_end"], color="#36c", lw=0.6, ls=":")
        ax.text(l["start"], -66, l["id"], fontsize=7, color="#36c")
    ax.set_ylim(-70, 0); ax.set_ylabel("dB")
axs[-1].set_xlabel("soniya  (ko'k = yaponcha qator oynasi, nuqtali chiziq = maks. chegara, qizil = atempo)")
plt.tight_layout(); plt.savefig(R / "audio_tests/sync.png", dpi=110)
print("audio_tests/sync.png")
