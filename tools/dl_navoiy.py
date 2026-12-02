"""navoiy-tts uchun kerakli fayllarni yuklash (llm.pt va Qwen og'irliklarisiz)."""
from huggingface_hub import snapshot_download
base = snapshot_download("FunAudioLLM/CosyVoice2-0.5B", revision="eec1ae6c79877dbd9379285cf8789c9e0879293d",
    local_dir="models/CosyVoice2-0.5B",
    allow_patterns=["cosyvoice2.yaml", "configuration.json", "config.json", "campplus.onnx", "hift.pt",
                    "flow.pt", "speech_tokenizer_v2.onnx", "CosyVoice-BlankEN/*.json", "CosyVoice-BlankEN/*.txt"])
print("base:", base)
nav = snapshot_download("aisha-org/navoiy-tts", local_dir="models/navoiy-tts",
    allow_patterns=["*.py", "*.json", "*.txt", "LICENSE", "NOTICE", "demo/*", "emotion_600h_joint.pt"])
print("navoiy:", nav)
