#!/usr/bin/env python3
"""dub_elevenlabs.py - ElevenLabs Dubbing API (v2) orqali video dublyaj qilish vositasi.

Asl videodagi aktyorlar ovozini avtomatik klonlab, emotsiya, nafas, foni bilan birga
o'zbek tiliga (yoki boshqa tilga) professional darajada dublyaj qiladi.

Misollar:
    # 1. Mavjud dublyajni yuklab olish (bepul, kredit sarflamaydi):
    python tools/dub_elevenlabs.py --dub-id AnyyA0RSOmlRAq1EvWUy

    # 2. Yangi videoni to'liq API orqali dublyaj qilish (ovozlarni klonlash bilan):
    python tools/dub_elevenlabs.py --video input/source.mp4 --allow-paid

    # 3. Akkauntdagi barcha dublyaj loyihalarini ko'rish:
    python tools/dub_elevenlabs.py --list-dubs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__:
    from . import pipeline_state as ps
else:
    import pipeline_state as ps


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_env() -> str:
    ps.guard_network_call("voice_service")
    """ELEVENLABS_API_KEY ni .env dan yoki muhitdan o'qish."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ELEVENLABS_API_KEY=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not key:
        sys.exit("XATO: ELEVENLABS_API_KEY topilmadi (.env faylini tekshiring)")
    return key


def api_request(url: str, method: str = "GET", headers: dict | None = None,
                data: bytes | None = None, content_type: str | None = None) -> tuple[int, bytes, dict]:
    hdrs = headers or {}
    if content_type:
        hdrs["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        ps.guard_network_call("voice_service")
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp_headers = dict(resp.headers)
            return resp.status, resp.read(), resp_headers
    except urllib.error.HTTPError as e:
        body = e.read()
        return e.code, body, dict(e.headers)
    except Exception as e:
        sys.exit(f"Tarmoq xatosi ({url}): {e}")


def get_subscription_info(api_key: str) -> dict:
    url = "https://api.elevenlabs.io/v1/user/subscription"
    status, body, _ = api_request(url, headers={"xi-api-key": api_key})
    if status == 200:
        return json.loads(body.decode("utf-8"))
    return {}


def list_dubs(api_key: str) -> list[dict]:
    url = "https://api.elevenlabs.io/v1/dubbing"
    status, body, _ = api_request(url, headers={"xi-api-key": api_key})
    if status == 200:
        return json.loads(body.decode("utf-8")).get("dubs", [])
    log(f"Dublyaj ro'yxatini olib bo'lmadi (kod: {status}): {body.decode('utf-8', errors='replace')[:200]}")
    return []


def build_multipart_form(fields: dict, files: dict) -> tuple[bytes, str]:
    boundary = f"----WebKitFormBoundary{int(time.time() * 1000)}"
    body = bytearray()
    for name, value in fields.items():
        if value is None:
            continue
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(str(value).encode())
        body.extend(b"\r\n")

    for name, (filename, file_bytes, content_type) in files.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode())
        body.extend(f"Content-Type: {content_type}\r\n\r\n".encode())
        body.extend(file_bytes)
        body.extend(b"\r\n")

    body.extend(f"--{boundary}--\r\n".encode())
    content_type_header = f"multipart/form-data; boundary={boundary}"
    return bytes(body), content_type_header


def start_dubbing(api_key: str, video_path: Path, target_lang: str = "uz",
                   source_lang: str = "ja", num_speakers: int | None = 2,
                   clone_voices: bool = True, model: str = "dubbing_v2") -> dict:
    url = "https://api.elevenlabs.io/v1/dubbing"
    video_bytes = video_path.read_bytes()
    filename = video_path.name
    content_type = "video/mp4" if video_path.suffix.lower() == ".mp4" else "application/octet-stream"

    fields = {
        "name": f"Dub_{video_path.stem}_{target_lang}",
        "target_lang": target_lang,
        "source_lang": source_lang if source_lang != "auto" else None,
        "highest_resolution": "true",
        "disable_voice_cloning": "false" if clone_voices else "true",
        "drop_background_audio": "false",
        "model": model,
    }
    if num_speakers:
        fields["num_speakers"] = str(num_speakers)

    files = {
        "file": (filename, video_bytes, content_type)
    }

    log(f"Dublyaj so'rovi yuborilmoqda: {filename} ({len(video_bytes) / 1024 / 1024:.2f} MB), model={model}, clone_voices={clone_voices}...")
    data, ct_header = build_multipart_form(fields, files)

    status, resp_bytes, _ = api_request(url, method="POST", headers={"xi-api-key": api_key},
                                        data=data, content_type=ct_header)
    if status != 200:
        err_msg = resp_bytes.decode("utf-8", errors="replace")
        sys.exit(f"ElevenLabs Dubbing API xatosi ({status}):\n{err_msg}")

    result = json.loads(resp_bytes.decode("utf-8"))
    log(f"Dublyaj vazifasi qabul qilindi! ID: {result.get('dubbing_id')}")
    return result


def poll_dubbing(api_key: str, dub_id: str, poll_interval: int = 5, timeout_sec: int = 600) -> dict:
    url = f"https://api.elevenlabs.io/v1/dubbing/{dub_id}"
    start_t = time.time()
    log(f"Dublyaj holati kuzatilmoqda (ID: {dub_id})...")

    while True:
        status, body, _ = api_request(url, headers={"xi-api-key": api_key})
        if status != 200:
            log(f"Ogohlantirish: holat so'rovi {status} qaytardi. 5s dan so'ng qayta uriniladi...")
            time.sleep(5)
            continue

        info = json.loads(body.decode("utf-8"))
        st = info.get("status")
        elapsed = int(time.time() - start_t)
        log(f"[{elapsed}s] Holat: {st}")

        if st == "dubbed":
            log(f"Dublyaj muvaffaqiyatli yakunlandi! ({elapsed}s)")
            return info
        elif st == "failed":
            sys.exit(f"Dublyaj jarayoni muvaffaqiyatsiz tugadi: {info.get('error')}")
        
        if time.time() - start_t > timeout_sec:
            sys.exit(f"Kutish vaqti tugadi ({timeout_sec}s). Dub ID: {dub_id}")

        time.sleep(poll_interval)


def download_result(api_key: str, dub_id: str, target_lang: str, out_video: Path, out_srt: Path | None = None) -> None:
    # 1. Video yuklab olish
    media_url = f"https://api.elevenlabs.io/v1/dubbing/{dub_id}/audio/{target_lang}"
    log(f"Dublyaj qilingan video yuklab olinmoqda: {media_url}")
    status, data, headers = api_request(media_url, headers={"xi-api-key": api_key})
    if status != 200:
        sys.exit(f"Videoni yuklab bo'lmadi ({status}): {data.decode('utf-8', errors='replace')[:300]}")

    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_video.write_bytes(data)
    log(f"Video saqlandi: {out_video} ({len(data) / 1024 / 1024:.2f} MB)")

    # 2. Subtitr (SRT) yuklab olish
    if out_srt:
        srt_url = f"https://api.elevenlabs.io/v1/dubbing/{dub_id}/transcripts/{target_lang}/format/srt"
        s_status, s_data, _ = api_request(srt_url, headers={"xi-api-key": api_key})
        if s_status == 200:
            try:
                srt_json = json.loads(s_data.decode("utf-8"))
                srt_text = srt_json.get("srt", "")
                if srt_text:
                    out_srt.parent.mkdir(parents=True, exist_ok=True)
                    out_srt.write_text(srt_text, encoding="utf-8")
                    log(f"Subtitr saqlandi: {out_srt}")
            except Exception as e:
                log(f"Subtitrni ochishda ogohlantirish: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ElevenLabs Dubbing API (Video Voice Cloning & Dubbing)")
    parser.add_argument("--video", type=Path, default=ROOT / "input/source.mp4",
                        help="Kirish video fayli (default: input/source.mp4)")
    parser.add_argument("--target-lang", default="uz", help="Dublyaj tili (default: uz)")
    parser.add_argument("--source-lang", default="ja", help="Asl til (default: ja)")
    parser.add_argument("--num-speakers", type=int, default=2, help="Spikerlar soni (default: 2)")
    parser.add_argument("--model", default="dubbing_v2", choices=["dubbing_v1", "dubbing_v2"],
                        help="Dublyaj modeli (default: dubbing_v2)")
    parser.add_argument("--no-voice-clone", action="store_true",
                        help="Ovozlarni klonlashni o'chirish (standartda KLONLASH YOQILGAN)")
    parser.add_argument("--dub-id", help="Mavjud dublyaj ID bo'lsa, qayta yaratmasdan to'g'ridan-to'g'ri yuklab olish")
    parser.add_argument("--output", type=Path, default=ROOT / "output/dub_elevenlabs_cloned.mp4",
                        help="Chiqish video fayli")
    parser.add_argument("--output-srt", type=Path, default=ROOT / "output/dub_elevenlabs_cloned.srt",
                        help="Chiqish SRT fayli")
    parser.add_argument("--allow-paid", action="store_true",
                        help="ElevenLabs kredit sarfiga ruxsat berish")
    parser.add_argument("--list-dubs", action="store_true",
                        help="Akkauntdagi mavjud dublyaj loyihalarini ro'yxatlash")
    parser.add_argument("--poll-interval", type=int, default=5, help="Kuzatish intervali (soniya)")

    args = parser.parse_args()
    api_key = load_env()

    if args.list_dubs:
        dubs = list_dubs(api_key)
        print(f"\nElevenLabs akkauntingizdagi dublyaj loyihalari ({len(dubs)} ta):")
        for d in dubs:
            print(f"  • ID: {d.get('dubbing_id')} | Nomi: {d.get('name')} | Holat: {d.get('status')} | "
                  f"Til: {d.get('source_language')} -> {d.get('target_languages')} | Model: {d.get('model')}")
        return

    # Agar to'g'ridan-to'g'ri dub-id berilgan bo'lsa
    if args.dub_id:
        log(f"Mavjud dublyaj yuklab olinmoqda (ID: {args.dub_id})...")
        download_result(api_key, args.dub_id, args.target_lang, args.output, args.output_srt)
        log("Tayyor!")
        return

    # Agar video berilgan bo'lsa, avval mavjud dublyajlar ichidan qidirish (kredit tejamkorligi uchun)
    dubs = list_dubs(api_key)
    existing_dub = None
    for d in dubs:
        d_name = d.get("name", "").lower()
        v_name = args.video.name.lower()
        # Nomi, asl nomi yoki "g cup" bo'yicha moslikni tekshirish
        is_match = (
            v_name in d_name or d_name in v_name or
            ("source" in v_name and ("g cup" in d_name or "they" in d_name)) or
            ("g cup" in v_name and ("g cup" in d_name or "they" in d_name))
        )
        if is_match and d.get("status") == "dubbed" and args.target_lang in d.get("target_languages", []):
            existing_dub = d
            break

    if existing_dub and not args.allow_paid:
        log(f"Akkauntingizda ushbu video uchun tayyor dublyaj topildi: ID={existing_dub['dubbing_id']}, Nomi='{existing_dub['name']}'.")
        log("Qayta kredit sarflamaslik uchun mavjud tayyor natija yuklab olinadi...")
        download_result(api_key, existing_dub["dubbing_id"], args.target_lang, args.output, args.output_srt)
        log(f"Tayyor! Agar yangidan dublyaj qilishni istasangiz, --allow-paid bilan ishga tushiring.")
        return

    # Yangi dublyaj boshlashdan oldin kredit va tarifni tekshirish
    sub = get_subscription_info(api_key)
    tier = sub.get("tier", "unknown")
    used = sub.get("character_count", 0)
    limit = sub.get("character_limit", 0)
    remaining = limit - used

    log(f"ElevenLabs tarifi: {tier}. Kredit qoldig'i: ~{remaining:,} ta (limit: {limit:,}, ishlatilgan: {used:,}).")
    if not args.allow_paid:
        sys.exit(
            f"\nOGOHLANTIRISH: ElevenLabs Dubbing API orqali yangi video dublyaj qilish kredit sarflaydi.\n"
            f"35 soniyalik video uchun taxminan ~7,800 kredit (v2 modelida) yoki ~$1.2 sarflanadi.\n"
            f"Agar yangi dublyajni boshlashni tasdiqlasangiz, quyidagi parametr bilan qayta chaqiring:\n"
            f"    python tools/dub_elevenlabs.py --video {args.video} --allow-paid\n"
        )

    if not args.video.exists():
        sys.exit(f"XATO: Kirish video fayli topilmadi: {args.video}")

    # Dublyajni boshlash
    res = start_dubbing(
        api_key=api_key,
        video_path=args.video,
        target_lang=args.target_lang,
        source_lang=args.source_lang,
        num_speakers=args.num_speakers,
        clone_voices=not args.no_voice_clone,
        model=args.model
    )
    dub_id = res["dubbing_id"]

    # Natijani kutish
    poll_dubbing(api_key, dub_id, poll_interval=args.poll_interval)

    # Yuklab olish
    download_result(api_key, dub_id, args.target_lang, args.output, args.output_srt)
    log(f"\nDublyaj to'liq yakunlandi! Natija: {args.output}")


if __name__ == "__main__":
    main()
