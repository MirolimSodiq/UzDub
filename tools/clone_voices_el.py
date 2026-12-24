#!/usr/bin/env python3
"""clone_voices_el.py - ElevenLabs Instant Voice Cloning (IVC) orqali videodagi personajlar ovozini klonlash.

Ushbu skript videodan ajratilgan toza yaponcha nutq namunalarini olib,
ElevenLabs akkauntingizda "Custom Cloned Voice" yaratadi va ularning voice_id larini qaytaradi.
Kredit sarflamaydi (Starter tarifida 10 ta bepul ovoz sloti bor).
"""
import os
import sys
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
if __package__:
    from . import pipeline_state as ps
else:
    import pipeline_state as ps

def load_env() -> str:
    ps.guard_network_call("voice_service")
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ELEVENLABS_API_KEY=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not key:
        sys.exit("XATO: ELEVENLABS_API_KEY .env da topilmadi.")
    return key


def get_existing_clones(api_key: str) -> dict[str, str]:
    ps.guard_network_call("voice_service")
    headers = {"xi-api-key": api_key}
    r = requests.get("https://api.elevenlabs.io/v1/voices", headers=headers)
    if r.status_code != 200:
        sys.exit(f"Ovozlarni tekshirib bo'lmadi ({r.status_code}): {r.text}")
    voices = r.json().get("voices", [])
    clones = {}
    for v in voices:
        if v.get("category") == "cloned":
            clones[v["name"]] = v["voice_id"]
    return clones


def create_clone(api_key: str, name: str, audio_file: Path, description: str = "") -> str:
    ps.guard_network_call("voice_service")
    headers = {"xi-api-key": api_key}
    data = {
        "name": name,
        "description": description,
    }
    with open(audio_file, "rb") as f:
        files = [
            ("files", (audio_file.name, f, "audio/wav"))
        ]
        print(f"Klonlanmoqda: {name} ({audio_file.name}, {audio_file.stat().st_size / 1024:.1f} KB)...")
        r = requests.post("https://api.elevenlabs.io/v1/voices/add", headers=headers, data=data, files=files)
        if r.status_code != 200:
            sys.exit(f"Klonlashda xato ({r.status_code}): {r.text}")
        voice_id = r.json().get("voice_id")
        print(f"Muvaffaqiyatli yaratildi! Voice ID: {voice_id}")
        return voice_id


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ElevenLabs Instant Voice Cloning")
    parser.add_argument("--name", help="Klonlanadigan ovoz nomi (masalan: DS_Tanjiro)")
    parser.add_argument("--file", type=Path, help="Audio namuna fayli (.wav)")
    parser.add_argument("--desc", default="", help="Ovoz tavsifi")
    args = parser.parse_args()

    api_key = load_env()
    existing = get_existing_clones(api_key)
    print(f"Mavjud klonlangan ovozlar: {existing}")

    if args.name and args.file:
        if args.name in existing:
            print(f"'{args.name}' allaqachon mavjud! Voice ID: {existing[args.name]}")
            return
        vid = create_clone(api_key, args.name, args.file, args.desc)
        print(f"Natija: {args.name} -> {vid}")
        return

    refs_dir = ROOT / "work/klon_test/refs"
    ayol_wav = refs_dir / "ayol_full_ref.wav"
    yigit_wav = refs_dir / "yigit_full_ref.wav"

    results = {}

    # 1. Ayol ovozi
    name_ayol = "Anime_Ayol_Clone"
    if name_ayol in existing:
        print(f"'{name_ayol}' allaqachon mavjud: {existing[name_ayol]}")
        results["ayol"] = existing[name_ayol]
    else:
        results["ayol"] = create_clone(api_key, name_ayol, ayol_wav, "Anime female character voice clone")

    # 2. Yigit ovozi
    name_yigit = "Anime_Yigit_Clone"
    if name_yigit in existing:
        print(f"'{name_yigit}' allaqachon mavjud: {existing[name_yigit]}")
        results["yigit"] = existing[name_yigit]
    else:
        results["yigit"] = create_clone(api_key, name_yigit, yigit_wav, "Anime male character voice clone")

    print("\nTayyor klonlangan ovozlar:")
    for k, vid in results.items():
        print(f"  {k}: {vid}")


if __name__ == "__main__":
    main()
