#!/usr/bin/env python3
"""
upload_uzbank_movies.py — voice_bank_samples/uzbank_movies_clean_editing/ ichidagi
8 ta saralangan dublyaj ustasi ovozini ElevenLabs'ga yuklaydi va voice_bank.json ni
yangilaydi (har bir arxetipning voices[] massiviga asosiy ovozlar sifatida qo'shadi).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
if __package__:
    from . import pipeline_state as ps
else:
    import pipeline_state as ps
SAMPLES_DIR = ROOT / "voice_bank_samples" / "uzbank_movies_clean_editing"
BANK_PATH = ROOT / "voice_bank.json"
ENV_PATH = ROOT / ".env"
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

CURATED_VOICES = [
    {
        "file": "speaker_01_male_bass_102Hz_205s.wav",
        "voice_name": "UzBank_dub_bass_1",
        "desc": "Uzbek movie dubbing master — deep bass male (~104 Hz, 169s)",
        "archetypes": ["male_bass"],
    },
    {
        "file": "speaker_06_male_bass_112Hz_141s.wav",
        "voice_name": "UzBank_dub_deep_1",
        "desc": "Uzbek movie dubbing master — ultra-resonant chest bass male (~109 Hz, 131s)",
        "archetypes": ["male_deep", "male_bass"],
    },
    {
        "file": "speaker_04_male_bass_119Hz_198s.wav",
        "voice_name": "UzBank_dub_bass_2",
        "desc": "Uzbek movie dubbing master — baritone-bass male (~119 Hz, 168s)",
        "archetypes": ["male_bass", "male_mid"],
    },
    {
        "file": "speaker_07_male_mid_144Hz_119s.wav",
        "voice_name": "UzBank_dub_mid_1",
        "desc": "Uzbek movie dubbing master — clear mid baritone male (~141 Hz, 70s)",
        "archetypes": ["male_mid"],
    },
    {
        "file": "speaker_05_male_mid_150Hz_146s_el_isolated.wav",
        "voice_name": "UzBank_dub_mid_2",
        "desc": "Uzbek movie dubbing master — expressive mid/young male (~160 Hz, 109s, EL isolated)",
        "archetypes": ["male_young", "male_mid"],
    },
    {
        "file": "speaker_02_male_mid_243Hz_199s.wav",
        "voice_name": "UzBank_dub_young_1",
        "desc": "Uzbek movie dubbing master — bright energetic young male (~243 Hz, 138s)",
        "archetypes": ["male_young", "male_mid"],
    },
    {
        "file": "speaker_09_female_mid_191Hz_84s.wav",
        "voice_name": "UzBank_dub_female_1",
        "desc": "Uzbek movie dubbing master — expressive adult female (~189 Hz, 69s)",
        "archetypes": ["female_mid"],
    },
    {
        "file": "speaker_08_female_young_260Hz_104s.wav",
        "voice_name": "UzBank_dub_female_young_1",
        "desc": "Uzbek movie dubbing master — bright young female (~259 Hz, 80s)",
        "archetypes": ["female_young", "female_mid"],
    },
]


def load_api_key() -> str:
    ps.guard_network_call("voice_service")
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("ELEVENLABS_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ELEVENLABS_API_KEY topilmadi!")


def main() -> None:
    api_key = load_api_key()
    headers = {"xi-api-key": api_key}

    # Mavjud ovozlarni tekshirish (dublikat yaratmaslik uchun)
    existing = requests.get("https://api.elevenlabs.io/v1/voices", headers=headers, timeout=20).json().get("voices", [])
    existing_by_name = {v["name"]: v["voice_id"] for v in existing}

    uploaded: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="el_upload_") as td:
        tmp = Path(td)
        for item in CURATED_VOICES:
            vname = item["voice_name"]
            wav_p = SAMPLES_DIR / item["file"]
            if not wav_p.exists():
                raise SystemExit(f"Fayl topilmadi: {wav_p}")

            rel_sample = str(wav_p.resolve().relative_to(ROOT.resolve()))
            if vname in existing_by_name:
                vid = existing_by_name[vname]
                print(f"[SKIP] Allaqachon bor: {vname} -> {vid}", flush=True)
                uploaded[vname] = {"voice_id": vid, "voice_name": vname, "sample_file": rel_sample}
                continue

            # 256 kbps mono MP3 (10 MB limitdan ancha kichik, studiya sifati)
            mp3_p = tmp / f"{vname}.mp3"
            subprocess.run(
                [FFMPEG_BIN, "-y", "-v", "warning", "-i", str(wav_p), "-ac", "1", "-ar", "44100", "-b:a", "256k", str(mp3_p)],
                check=True,
            )
            sz_mb = mp3_p.stat().st_size / 1e6
            print(f"[UPLOAD] {vname} <- {wav_p.name} ({sz_mb:.2f} MB)...", flush=True)

            with open(mp3_p, "rb") as f:
                resp = requests.post(
                    "https://api.elevenlabs.io/v1/voices/add",
                    headers=headers,
                    data={
                        "name": vname,
                        "description": item["desc"],
                        "remove_background_noise": "false",
                    },
                    files={"files": (mp3_p.name, f, "audio/mpeg")},
                    timeout=120,
                )
            if resp.status_code != 200:
                raise SystemExit(f"ElevenLabs xatosi ({vname}, {resp.status_code}): {resp.text[:400]}")

            vid = resp.json()["voice_id"]
            print(f"  ✅ {vname} -> {vid}", flush=True)
            uploaded[vname] = {"voice_id": vid, "voice_name": vname, "sample_file": rel_sample}

    # voice_bank.json zaxira nusxasi
    shutil.copy2(BANK_PATH, BANK_PATH.with_suffix(".json.bak"))
    bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    archs = bank.setdefault("archetypes", {})

    # Har bir arxetipga yangi dublyaj ustalarini BIRINCHI o'ringa qo'yamiz, eski studiya ovozlarini saqlab qolamiz
    new_by_arch: dict[str, list[dict]] = {}
    for item in CURATED_VOICES:
        info = uploaded[item["voice_name"]]
        for akey in item["archetypes"]:
            new_by_arch.setdefault(akey, []).append(info)

    for akey, new_list in new_by_arch.items():
        if akey not in archs:
            continue
        cfg = archs[akey]
        # Eski asosiy ovozni zaxira ro'yxatga olib qo'yamiz
        old_entries: list[dict] = []
        seen_ids = {x["voice_id"] for x in new_list}
        for old_v in cfg.get("voices", []):
            if isinstance(old_v, dict) and old_v.get("voice_id") and old_v["voice_id"] not in seen_ids:
                seen_ids.add(old_v["voice_id"])
                old_entries.append(old_v)
        if cfg.get("voice_id") and cfg["voice_id"] not in seen_ids:
            seen_ids.add(cfg["voice_id"])
            old_entries.append({
                "voice_id": cfg["voice_id"],
                "voice_name": cfg.get("voice_name", ""),
                "sample_file": cfg.get("sample_file", ""),
            })

        full_voices = list(new_list) + old_entries
        cfg["voice_id"] = full_voices[0]["voice_id"]
        cfg["voice_name"] = full_voices[0]["voice_name"]
        cfg["sample_file"] = full_voices[0]["sample_file"]
        if len(full_voices) > 1:
            cfg["alt_voice_id"] = full_voices[1]["voice_id"]
            cfg["alt_voice_name"] = full_voices[1]["voice_name"]
        cfg["voices"] = full_voices

    bank["_izoh"] = (
        "Yangi 8 ta kino dublyaj ustasi (uzbank_movies_clean_editing) barcha asosiy arxetiplarga birinchi o'ringa ulandi; "
        "oldingi 48 kHz studiya ovozlari voices[] zaxirasida va boy/child arxetiplarida saqlangan."
    )
    BANK_PATH.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[BANK] ✅ Yangilandi: {BANK_PATH} (zaxira: voice_bank.json.bak)", flush=True)


if __name__ == "__main__":
    main()
