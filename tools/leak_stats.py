"""Demucs ajratish sifatini o'lchash: fon yo'lida ovoz qoldig'i qancha."""
import sys, numpy as np, soundfile as sf
d = sys.argv[1]
v, sr = sf.read(f"{d}/vocals.wav"); b, _ = sf.read(f"{d}/no_vocals.wav"); o, _ = sf.read(sys.argv[2])
v, b, o = (x.mean(1) for x in (v, b, o))
from scipy.signal import butter, sosfilt
sos = butter(4, [300, 3400], btype="band", fs=sr, output="sos")
hop = int(0.05 * sr)
def env(x):
    x = sosfilt(sos, x); n = len(x) // hop
    return np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
ev, eb = env(v), env(b)
db = lambda x: 20 * np.log10(x + 1e-9)
speech = db(ev) > db(ev).max() - 30          # nutq bor kadrlar
print(f"nutq kadrlari: {speech.mean()*100:.0f}%")
print(f"vocals (nutqda), 300-3400Hz: {db(ev[speech]).mean():.1f} dBFS")
print(f"fon   (nutqda), 300-3400Hz: {db(eb[speech]).mean():.1f} dBFS")
print(f"fon   (nutqsiz),300-3400Hz: {db(eb[~speech]).mean():.1f} dBFS")
print(f"nutq/fon farqi nutq paytida: {db(ev[speech]).mean()-db(eb[speech]).mean():.1f} dB")
print(f"vocals va fon konverti korrelyatsiyasi (log): {np.corrcoef(db(ev), db(eb))[0,1]:.2f}")
# 1-soniyalik bloklar
print("soniya: vocals_dB fon_dB")
for s in range(int(len(ev) * 0.05)):
    sl = slice(s * 20, (s + 1) * 20)
    print(f"{s:3d}: {db(ev[sl]).mean():6.1f} {db(eb[sl]).mean():6.1f}", "#" * max(0, int((db(ev[sl]).mean() + 70) / 3)))
