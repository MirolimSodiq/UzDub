# 🎙️ UzDub — Uzbek AI Anime Dubbing & F5-TTS v1 Voice Cloning

**UzDub** — anime, kino va videolarni o'zbek tiliga professional darajada dublyaj qilish hamda **F5-TTS v1 Base** asosida sof, aksentsiz o'zbekcha zero-shot ovoz klonlash modelini o'qitish tizimi.

## ✨ Asosiy imkoniyatlar
- **Avtomatik dublyaj konveyeri (`dub.py`):** Demucs (vokal + M&E fon ajratish), Whisper ASR + speaker diarization, tarjima, TTS/ovoz klonlash, gibrid lip-sync / timing aligner va yakuniy miks (`studio/server.py` web-interfeysi bilan).
- **O'zbekcha talaffuz lug'ati (`pronunciation_uz.json`, `pronunciation_uz.pls`, `tools/pronunciation_dict.py`):** O'zbek fonetikasi va nomlar talaffuzini boshqarish.
- **Xorijiy ismlar fonetik qatlam (`pronunciation_names.json`, `tools/phonetic_names.py`):** TTS nusxasida `Carter → Karter`, `Rogers → Rojers`, `Hodge → Hodj` kabi izchil talaffuzni qo'llaydi. Subtitr va original ssenariy yozuvi o'zgarmaydi. Qoidalar uzun nomni avval tanlaydi, teglar ichiga kirmaydi va butun so'z chegarasini saqlaydi.
- **Tabiiy ijro himoyalari:** `delivery_engine` masofani pichirlashdan, oddiy savolni baqiriqdan va qisqa javobni nafasli tegdan alohida ko'radi. `voice_direction` ovoz profilidagi ehtiyotkor ijro sozlamalarini faqat dalil yetarli bo'lganda qo'llaydi.
- **3 bosqichli F5-TTS v1 Uzbek o'qitish quvuri:**
  1. **Stage 1 (50K):** `DavronSherbaev/uzbekvoice-filtered` bazasidan 50,000 gap (53 soat, 3,049 spiker) — `22,860` qadam.
  2. **Stage 2 (200K High-Purity):** `SNR ≥ 17 dB`, `70 Hz HPF`, `0 downvote` filtri bilan 188,962 gap (203 soat, 4,595 spiker) — `32,634` qadam.
  3. **Stage 3 (Studio & Expressive Acting Polish):** `tools/prepare_stage3_studio.py` orqali YouTube podkastlar, audio kitoblar va o'zbek dublyaj kinolaridan (`Demucs` + `Silero VAD` + `SNR ≥ 18 dB` + `rubaistt_v2_medium`) studiya sifatidagi aktyorlik to'plamini yig'ib past LR bilan jilo berish.

## 📂 Loyiha tuzilmasi
- `dub.py` — asosiy dublyaj CLI va pipeline
- `studio/` — lokal dublyaj boshqaruv web-studiyasi (`./start_studio.sh`)
- `engines/` — TTS va speaker embedding dvigatellari
- `tools/` — dataset tayyorlash (`prepare_uzbekvoice_hf.py`, `prepare_stage3_studio.py`, `build_dataset.py`), QA (`qa_dub.py`, `eval_tts.py`), auto-casting (`auto_cast.py`), aligner (`hybrid_aligner.py`)
- `notebooks/` — Google Colab (T4 / L4 / A100) o'qitish notebook'lari
- `OQITISH_QOLLANMASI.md` — F5-TTS o'zbek tili o'qitish qo'llanmasi
- `REPORT.md` — loyiha texnik hisoboti

## 🚀 Boshlash
```bash
cp .env.example .env
# .env fayliga kerakli API kalitlarni kiriting
./start_studio.sh
```
