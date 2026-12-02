#!/usr/bin/env python3
"""navoiy-tts (CosyVoice2 + o'zbekcha LLM checkpoint) ishchisi. envs/cosyvoice ichida ishlaydi.

Rasmiy navoiy-tts/inference.py faqat CUDA bilan ishlaydi. Bu variant Mac (CPU) uchun:
  * llm.pt va CosyVoice-BlankEN/model.safetensors yuklanmaydi: Qwen2 skeleti config'dan quriladi,
    og'irliklarning hammasi navoiy checkpointidan olinadi (missing keys tekshiriladi).
  * Model bir marta yuklanadi va jobs.json dagi barcha qatorlar ketma-ket yaratiladi.

jobs.json: [{"text","emotion","reference","out","seed","speed"}...]
"""
import argparse, json, random, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True, type=Path)
ap.add_argument("--cosyvoice-dir", required=True, type=Path)
ap.add_argument("--base-model-dir", required=True, type=Path)
ap.add_argument("--navoiy-dir", required=True, type=Path)
ap.add_argument("--device", default="cpu", help="cpu yoki mps (tajribaviy)")
args = ap.parse_args()

sys.path.insert(0, str(args.cosyvoice_dir.resolve()))
sys.path.insert(0, str((args.cosyvoice_dir / "third_party" / "Matcha-TTS").resolve()))
sys.path.insert(0, str(args.navoiy_dir.resolve()))

import torch, torchaudio
import transformers
from transformers import AutoConfig
import cosyvoice.llm.llm as cv_llm
from cosyvoice.cli import model as cv_model
from cosyvoice.cli.cosyvoice import CosyVoice2
from uztts.normalize import normalize

ckpt_path = args.navoiy_dir / "emotion_600h_joint.pt"


class _QwenFromConfig:
    """Qwen2ForCausalLM.from_pretrained o'rniga: og'irliksiz skelet (og'irliklar navoiy ckpt dan)."""
    @staticmethod
    def from_pretrained(path, **kw):
        cfg = AutoConfig.from_pretrained(path)
        return transformers.Qwen2ForCausalLM(cfg)


cv_llm.Qwen2ForCausalLM = _QwenFromConfig


def _unwrap(v):
    if not isinstance(v, dict):
        return v
    for k in ("state_dict", "model", "llm"):
        if isinstance(v.get(k), dict):
            return _unwrap(v[k])
    return v


_orig_load = cv_model.CosyVoice2Model.load


def _load(self, llm_model, flow_model, hift_model):
    state = _unwrap(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    res = self.llm.load_state_dict(state, strict=False)
    if res.missing_keys:
        raise SystemExit(f"navoiy checkpointida {len(res.missing_keys)} ta kalit yo'q, masalan {res.missing_keys[:3]}")
    if res.unexpected_keys:
        print(f"ogohlantirish: {len(res.unexpected_keys)} ta ortiqcha kalit", file=sys.stderr)
    self.llm.to(self.device).eval()
    self.flow.load_state_dict(torch.load(flow_model, map_location=self.device, weights_only=True), strict=True)
    self.flow.to(self.device).eval()
    hs = {k.replace("generator.", ""): v for k, v in torch.load(hift_model, map_location=self.device, weights_only=True).items()}
    self.hift.load_state_dict(hs, strict=True)
    self.hift.to(self.device).eval()


cv_model.CosyVoice2Model.load = _load

emotions = {}
for e in json.loads((args.navoiy_dir / "emotions_40h.json").read_text(encoding="utf-8")):
    emotions[e["uz"].lower()] = e
    for tag in e["tag"].replace("[", " ").replace("]", " ").split():
        emotions[tag.lower()] = e

t0 = time.time()
tts = CosyVoice2(str(args.base_model_dir.resolve()), load_jit=False, load_trt=False, fp16=False)
if args.device != "cpu":
    dev = torch.device(args.device)
    tts.model.device = dev
    tts.model.llm.to(dev); tts.model.flow.to(dev); tts.model.hift.to(dev)
    tts.frontend.device = dev
print(f"model yuklandi: {time.time() - t0:.1f}s ({args.device})", flush=True)

jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
report = []
for j in jobs:
    emo = emotions.get(j.get("emotion", "calm").lower().strip("[]"))
    if emo is None:
        raise SystemExit(f"noma'lum emotsiya: {j.get('emotion')}")
    seed = int(j.get("seed", 1986))
    random.seed(seed); torch.manual_seed(seed)
    text = normalize(j["text"], mode="infer")
    instr = j.get("instruct") or emo["instruct"]
    t1 = time.time()
    chunks = []
    with torch.inference_mode():
        for r in tts.inference_instruct2(text, instr.strip() + "<|endofprompt|>", j["reference"],
                                         stream=False, speed=float(j.get("speed", 1.0))):
            chunks.append(r["tts_speech"].detach().cpu())
    audio = torch.cat(chunks, dim=1)
    out = Path(j["out"]); out.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out), audio, tts.sample_rate)
    dt = time.time() - t1
    dur = audio.shape[-1] / tts.sample_rate
    report.append({"out": str(out), "seconds": round(dur, 3), "gen_seconds": round(dt, 2), "rtf": round(dt / max(dur, 1e-3), 2)})
    print(f"{out.name}: {dur:.2f}s audio, {dt:.1f}s ishlov (RTF {dt / max(dur, 1e-3):.2f}) | {emo['uz']} | {text}", flush=True)
print(json.dumps(report, ensure_ascii=False))
