#!/usr/bin/env python3
"""pronunciation_dict.py — ElevenLabs Pronunciation Dictionary (IPA/Alias) boshqaruvi va A/B sinovi.

ElevenLabs v4 (va v3) modelida o'zbekcha muammoli so'zlar va anime ismlarini
xalqaro fonetik alifbo (IPA) yoki alias qoidalari orqali bir marta sozlab,
butun epizod davomida aniq talaffuzga erishish vositasi.

Misollar:
    # 1. W3C PLS XML faylini yaratish (ElevenLabs saytiga yuklash uchun, bepul/oflayn):
    python3 tools/pronunciation_dict.py --export-pls

    # 2. Akkauntdagi mavjud talaffuz lug'atlarini ko'rish (bepul):
    python3 tools/pronunciation_dict.py --list

    # 3. pronunciation_uz.json ni ElevenLabs API'ga yuklash va voices.json ga ulash (bepul):
    python3 tools/pronunciation_dict.py --sync

    # 4. A/B sinov: lug'atsiz (Before) vs IPA lug'ati bilan (After) taqqoslash:
    python3 tools/pronunciation_dict.py --test-ab --allow-paid

    # 5. Istalgan gapni A/B sinab ko'rish:
    python3 tools/pronunciation_dict.py --test-ab --speaker yigit \
        --text "Qoningiz rosa oqyapti-ku, Ushioning akasi!" --allow-paid
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DICT_JSON = ROOT / "pronunciation_uz.json"
DEFAULT_PLS_OUT = ROOT / "pronunciation_uz.pls"
VOICES_JSON = ROOT / "voices.json"
AB_DIR = ROOT / "audio_tests" / "pronunciation_ab"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_api_key() -> str:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ELEVENLABS_API_KEY=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not key:
        sys.exit("XATO: ELEVENLABS_API_KEY topilmadi (.env faylini tekshiring).")
    return key


def api_call(
    url: str,
    api_key: str,
    method: str = "GET",
    payload: dict | None = None,
    timeout: int = 120,
) -> tuple[int, bytes, dict]:
    headers = {"xi-api-key": api_key}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)
    except Exception as e:
        sys.exit(f"Tarmoq xatosi ({url}): {e}")


def load_local_dict(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"XATO: Lug'at fayli topilmadi: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def to_api_rules(raw_rules: list[dict]) -> list[dict]:
    """pronunciation_uz.json qoidalarini ElevenLabs API formatiga tozalab o'tkazadi."""
    cleaned = []
    for r in raw_rules:
        rtype = r.get("type", "phoneme")
        s = r["string_to_replace"]
        if rtype == "phoneme":
            cleaned.append({
                "type": "phoneme",
                "string_to_replace": s,
                "phoneme": r["phoneme"],
                "alphabet": r.get("alphabet", "ipa"),
            })
        elif rtype == "alias":
            cleaned.append({
                "type": "alias",
                "string_to_replace": s,
                "alias": r["alias"],
            })
        else:
            raise ValueError(f"Noma'lum qoida turi: {rtype}")
    return cleaned


def export_pls(dict_path: Path, out_pls: Path) -> None:
    """W3C Pronunciation Lexicon Specification (PLS 1.0) XML faylini yaratadi."""
    cfg = load_local_dict(dict_path)
    lang = cfg.get("language", "uz")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" alphabet="ipa" xml:lang="{xml_escape(lang)}">',
    ]
    for r in cfg.get("rules", []):
        g = xml_escape(r["string_to_replace"])
        lines.append("  <lexeme>")
        lines.append(f"    <grapheme>{g}</grapheme>")
        if r.get("type", "phoneme") == "phoneme":
            ph = xml_escape(r["phoneme"])
            lines.append(f"    <phoneme>{ph}</phoneme>")
        else:
            al = xml_escape(r["alias"])
            lines.append(f"    <alias>{al}</alias>")
        lines.append("  </lexeme>")
    lines.append("</lexicon>")
    out_pls.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"PLS XML fayli yaratildi: {out_pls} ({len(cfg.get('rules', []))} ta qoida)")


def list_dictionaries(api_key: str) -> list[dict]:
    status, body, _ = api_call(
        "https://api.elevenlabs.io/v1/pronunciation-dictionaries",
        api_key=api_key,
    )
    if status != 200:
        err = body.decode("utf-8", errors="replace")
        sys.exit(
            f"ElevenLabs Pronunciation Dictionaries ro'yxati olinmadi (HTTP {status}):\n{err}\n"
            "Eslatma: API kalitda 'Pronunciation Dictionaries' (Read/Write) ruxsati yoqilganligini tekshiring."
        )
    data = json.loads(body.decode("utf-8"))
    return data.get("pronunciation_dictionaries", [])


def sync_dictionary(
    api_key: str,
    dict_path: Path,
    save_to_voices: bool = True,
    voices_path: Path = VOICES_JSON,
) -> dict:
    """pronunciation_uz.json ni ElevenLabs API'ga yuklaydi (bepul) va voices.json ga ulaydi."""
    cfg = load_local_dict(dict_path)
    rules = to_api_rules(cfg.get("rules", []))
    payload = {
        "name": cfg.get("name", "Uzbek_Anime_Dublyaj_IPA"),
        "description": cfg.get("description", "Uzbek IPA pronunciation dictionary"),
        "rules": rules,
    }
    log(f"ElevenLabs API'ga yuklanmoqda: '{payload['name']}' ({len(rules)} ta qoida)...")
    status, body, _ = api_call(
        "https://api.elevenlabs.io/v1/pronunciation-dictionaries/add-from-rules",
        api_key=api_key,
        method="POST",
        payload=payload,
    )
    if status != 200:
        err = body.decode("utf-8", errors="replace")
        sys.exit(
            f"Lug'atni yuklab bo'lmadi (HTTP {status}):\n{err}\n"
            "Agar 401/403 bo'lsa, ElevenLabs dashboard -> API Keys -> 'Pronunciation Dictionaries' ruxsatini yoqing "
            "yoki --export-pls orqali yaratilgan .pls faylni saytdan qo'lda yuklang."
        )
    res = json.loads(body.decode("utf-8"))
    dict_id = res["id"]
    version_id = res["version_id"]
    log(f"Muvaffaqiyatli yuklandi! ID={dict_id}, version_id={version_id}")

    if save_to_voices and voices_path.exists():
        voices = json.loads(voices_path.read_text(encoding="utf-8"))
        voices.setdefault("elevenlabs", {})["pronunciation_dictionary_locators"] = [
            {
                "pronunciation_dictionary_id": dict_id,
                "version_id": version_id,
            }
        ]
        voices_path.write_text(json.dumps(voices, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log(f"{voices_path.name} yangilandi (dub.py endi ushbu lug'atni avtomatik ishlatadi!).")

    return res


def find_ffmpeg() -> str:
    import shutil
    for cand in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if cand and os.path.exists(cand):
            return cand
    sys.exit("XATO: ffmpeg topilmadi (PATH yoki /opt/homebrew/bin/ffmpeg ni tekshiring).")


def mp3_to_wav(src_mp3: Path, dst_wav: Path, sr: int = 24000) -> None:
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-i", str(src_mp3), "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst_wav)],
        check=True,
    )


def make_ab_compare_wav(before_wav: Path, after_wav: Path, out_wav: Path, sr: int = 24000) -> None:
    """Before + 0.25s sukunat + 0.12s beep + 0.25s sukunat + After bitta WAV ga birlashtiradi."""
    def read_pcm16(p: Path) -> bytes:
        with wave.open(str(p), "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == sr
            return w.readframes(w.getnframes())

    sil = b"\x00\x00" * int(sr * 0.25)
    beep_n = int(sr * 0.12)
    beep = b"".join(
        struct.pack("<h", int(7000 * math.sin(2.0 * math.pi * 880.0 * i / sr)))
        for i in range(beep_n)
    )
    combined = read_pcm16(before_wav) + sil + beep + sil + read_pcm16(after_wav)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(combined)


def synth_one(
    api_key: str,
    voice_id: str,
    model_id: str,
    language_code: str,
    text: str,
    stability: float,
    seed: int,
    locators: list[dict] | None,
    out_wav: Path,
) -> dict:
    body: dict = {
        "text": text,
        "model_id": model_id,
        "language_code": language_code,
        "voice_settings": {"stability": stability},
        "seed": seed,
    }
    if locators:
        body["pronunciation_dictionary_locators"] = locators

    t0 = time.time()
    status, data, headers = api_call(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128",
        api_key=api_key,
        method="POST",
        payload=body,
    )
    if status != 200:
        err = data.decode("utf-8", errors="replace")
        sys.exit(f"ElevenLabs TTS xatosi (HTTP {status}):\n{err[:500]}")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_wav.with_suffix(".mp3")
    tmp_mp3.write_bytes(data)
    mp3_to_wav(tmp_mp3, out_wav)
    tmp_mp3.unlink()
    return {
        "seconds": round(time.time() - t0, 2),
        "chars": len(text),
        "character_cost": headers.get("character-cost") or headers.get("Character-Cost"),
        "request_id": headers.get("request-id") or headers.get("Request-Id"),
    }


def run_ab_test(args: argparse.Namespace, api_key: str) -> None:
    voices = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
    el = voices["elevenlabs"]
    locators = el.get("pronunciation_dictionary_locators")
    if not locators:
        sys.exit("XATO: voices.json da 'pronunciation_dictionary_locators' yo'q. Avval --sync ni ishga tushiring!")

    if args.text:
        cases = [("custom", args.speaker, args.text)]
    else:
        # script.json dagi eng muammoli 3 ta qator (ismlar + G-ku + ahmoq)
        cases = [
            ("06_totsumura", "ayol", "[weakly] Totsumura..."),
            ("08_ryuunosuke", "ayol", "[quietly] Ryuunosuke."),
            ("10_geku_ahmoq", "ayol", "[annoyed] [rushed] G-ku, ahmoq!"),
        ]

    total_chars = sum(len(t) for _, _, t in cases) * 2
    est_credits = int(total_chars * 0.4)
    if not args.allow_paid:
        sys.exit(
            f"A/B sinov {len(cases)} ta qator (x2 = {len(cases) * 2} ta chaqiruv), jami {total_chars} belgi "
            f"(Starter'da ~{est_credits} kredit, ~${total_chars / 1000 * 0.08:.4f}) sarflaydi.\n"
            "Ishga tushirish uchun --allow-paid bayrog'ini qo'shing."
        )

    AB_DIR.mkdir(parents=True, exist_ok=True)
    model_id = el["model_id"]
    lang = el.get("language_code", "uz")

    log(f"A/B sinov boshlandi (model={model_id}, lug'at={locators[0]['pronunciation_dictionary_id']})...")
    for slug, spk, text in cases:
        vcfg = el[spk]
        vid = vcfg["voice_id"]
        stab = vcfg.get("stability", 0.5)
        seed = vcfg.get("seed", 1986)

        wav_before = AB_DIR / f"{slug}_A_before.wav"
        wav_after = AB_DIR / f"{slug}_B_after_ipa.wav"
        wav_cmp = AB_DIR / f"{slug}_COMPARE.wav"

        # Avvalgi uzilgan urinishdan .mp3 qolgan bo'lsa qayta pul sarflamasdan WAV ga o'tkazish
        for w_path in (wav_before, wav_after):
            mp3_p = w_path.with_suffix(".mp3")
            if mp3_p.exists() and not w_path.exists():
                mp3_to_wav(mp3_p, w_path)
                mp3_p.unlink()

        if wav_before.exists() and not args.force:
            m_a = {"character_cost": "cached"}
        else:
            m_a = synth_one(api_key, vid, model_id, lang, text, stab, seed, None, wav_before)

        if wav_after.exists() and not args.force:
            m_b = {"character_cost": "cached"}
        else:
            m_b = synth_one(api_key, vid, model_id, lang, text, stab, seed, locators, wav_after)

        make_ab_compare_wav(wav_before, wav_after, wav_cmp)

        log(
            f"  {slug}: '{text}'\n"
            f"    A (lug'atsiz) : {wav_before.name} (cost={m_a['character_cost']})\n"
            f"    B (IPA lug'at): {wav_after.name} (cost={m_b['character_cost']})\n"
            f"    Solishtirish  : {wav_cmp}"
        )

    log(f"Barcha A/B sinov fayllari tayyor: {AB_DIR}")


def main() -> None:
    p = argparse.ArgumentParser(description="ElevenLabs Pronunciation Dictionary (IPA) boshqaruv vositasi")
    p.add_argument("--dict-file", type=Path, default=DEFAULT_DICT_JSON, help="Mahalliy JSON lug'at fayli")
    p.add_argument("--voices-file", type=Path, default=VOICES_JSON, help="Yangilanadigan voices.json yo'li")
    p.add_argument("--export-pls", nargs="?", const=str(DEFAULT_PLS_OUT), default=None,
                   help="W3C PLS XML fayliga eksport qilish (saytga yuklash uchun, oflayn)")
    p.add_argument("--list", action="store_true", help="Akkauntdagi lug'atlarni ko'rish (bepul)")
    p.add_argument("--sync", action="store_true", help="Lug'atni ElevenLabs API'ga yuklash va voices.json ga ulash (bepul)")
    p.add_argument("--no-save-voices", action="store_true", help="--sync da voices.json ni o'zgartirmaslik")
    p.add_argument("--test-ab", action="store_true", help="Lug'atsiz vs IPA lug'ati A/B audio sinovini o'tkazish")
    p.add_argument("--text", type=str, default=None, help="--test-ab uchun maxsus sinov matni")
    p.add_argument("--speaker", type=str, default="ayol", choices=["ayol", "yigit"], help="--test-ab spikeri")
    p.add_argument("--allow-paid", action="store_true", help="A/B sinovda ElevenLabs TTS kredit sarfiga ruxsat")
    p.add_argument("--force", action="store_true", help="Keshdagi A/B fayllarni qayta yaratish")
    args = p.parse_args()

    if args.export_pls:
        export_pls(args.dict_file, Path(args.export_pls))
        if not (args.list or args.sync or args.test_ab):
            return

    if not (args.list or args.sync or args.test_ab):
        p.print_help()
        return

    api_key = load_api_key()

    if args.list:
        dicts = list_dictionaries(api_key)
        print(f"\nAkkauntdagi Pronunciation Dictionary'lar ({len(dicts)} ta):")
        for d in dicts:
            print(
                f"  • ID: {d.get('id')} | version_id: {d.get('latest_version_id')} | "
                f"Nomi: {d.get('name')} | Qoidalar: {d.get('latest_version_rules_num')}"
            )

    if args.sync:
        sync_dictionary(
            api_key,
            args.dict_file,
            save_to_voices=not args.no_save_voices,
            voices_path=args.voices_file,
        )

    if args.test_ab:
        run_ab_test(args, api_key)


if __name__ == "__main__":
    main()
