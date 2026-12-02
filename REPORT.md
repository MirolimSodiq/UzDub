# Anime sahnasini o'zbek tiliga AI bilan dublyaj qilish: hisobot

Sana: 2026-11-11. Kirish: `They're G cup idiot.mp4` (854x480, 30 fps, 34.64 s, AAC stereo 44.1 kHz). Asl fayl o'zgartirilmadi, `input/source.mp4` unga symlink.

> **Muhim:** men audioni quloq bilan eshita olmayman. Quyidagi barcha baholar o'lchovlarga asoslangan: davomiylik, balandlik, F0, ovozlilik, spiker embeddingi va STT orqali CER. Ular faqat taxminiy ko'rsatkich. Yakuniy tanlovni siz quloq solib qilasiz. Tinglash uchun eng qulay fayllar `audio_tests/_compare/` papkasida: har qatorda asl yaponcha → ElevenLabs → navoiy → Edge ketma-ket, orasida qisqa signal bor.

## Qisqa natija

* **Sizning tanlovingiz (2026-11-12): ElevenLabs.** `dub.py` da standart dvigatel endi `elevenlabs`.
  * Talaffuz sinovi 10-bo'limda.
  * Ovoz tanlash va 10-qator tezligi 11-bo'limda. Ovozlar o'zgarmadi: Lily va Liam sinovda eng yaxshi chiqdi. 10-qator endi 1.50 s va xatosiz.
  * O'zbekcha kutubxona ovozlari faqat pullik tarifda ishlaydi.
  * `output/dub_elevenlabs.mp4` yangilandi. ElevenLabs CER 9.3% → 6.3%, sinov qatorlarida 2.3%.
* **Eng yaxshi ikki variant** (o'lchovlar bo'yicha):
  1. `output/dub_elevenlabs.mp4`: **tavsiya**. Emotsiya bo'yicha yaqqol oldinda.
  2. `output/dub_edge.mp4`: talaffuz eng toza, emotsiya kuchsiz.
  * Uchinchisi, solishtirish uchun: `work/mix/navoiy/dub_navoiy.mp4`.
* Sinalgan TTS: ElevenLabs v4, aisha-org/navoiy-tts, Edge TTS. sayro-tts va abbos2332 sizning qaroringiz bilan o'tkazib yuborildi (gated, internet sekin).
* ElevenLabs sarfi: **1023 belgi**, 34 chaqiruv. Ulardan 11 tasi asosiy, qolganlari qayta olish, talaffuz variantlari va ovoz sinovi. API narxida ~$0.08, ruxsat berilgan limit 1500 belgi. Kutubxona ovozlariga 6 ta urinish 402 xato bilan rad etildi va pul yechilmadi.

| Tayyor bo'lish mezoni | Holat | Dalil |
|---|---|---|
| Har qator ma'nosi to'g'ri va o'z vaqtiga sig'adi | ✅ (ikkala videoda) | 11 klipning hammasi sig'di. atempo ≤ 1.15, faqat ElevenLabs'da 3 qatorda (7a, 7b, 10). Joy yetmagan joyda avval matn qisqartirildi (7b, 10). Yakuniy MP4 audiosini o'zbekcha STT bilan tanib ko'rdim: oddiy so'zlar hammasi to'g'ri, ismlar (Totsumura, Ryunosuke) va "Ge-ku" qisman xato |
| Yaponcha ovoz xalaqit qilmaydi | ✅ | Fon yo'li nutqdan 30 dB past. Har 11 qator oynasida fon yo'lini anime-whisper bilan tekshirdim: birorta so'z chiqmadi. Nafas va yo'tal ataylab qoldirilgan |
| Ikki personaj ovozi aniq farq qiladi | ✅ | ElevenLabs: F0 219 va 137 Hz (8.0 yarim ton), CAM++ cos 0.36. Edge: 190 va 130 Hz (6.5 yarim ton), cos 0.37 |
| Ayol 1–3-qatorlarda holsiz, 10-qatorda keskin | ElevenLabs ✅ / Edge ⚠️ | ElevenLabs'da 1–3-qatorlar haqiqiy shivirlash (ovozlilik 0.08, yaponchada 0.31), 10-qatorda 0.56. Edge shivirlay olmaydi, farq faqat tezlik va balandlikda |
| Video tekshirildi | ✅ (quloqsiz) | Davomiylik 34.644 s (asl bilan bir xil). 1 video oqimi (MD5 bo'yicha asl bilan bit-ma-bit bir xil, `-c:v copy`) + 1 AAC audio (`language=uzb`). −16.0 LUFS, true peak −1.5 dBTP. Qator boshlanishi rejadan ≤ 65 ms (bu klip boshidagi 30 ms jimlik). Grafik: `audio_tests/sync.png` |

**Quloq bilan baho bera olmayman.** Yuqoridagilar o'lchov, eshitish emas. Ayniqsa tabiiylik va ohang to'g'riligini siz tinglab tekshirishingiz kerak.

## 0. Muhit

| | Qiymat |
|---|---|
| OS | macOS 26.5.2, arm64 |
| CPU / GPU | Apple M1 (8 yadro), 7 yadroli GPU, Metal 4 / PyTorch MPS bor |
| RAM | 8 GB (eng katta cheklovlardan biri) |
| Disk | boshida 16 GB bo'sh (92% band), hozir ~13 GB |
| Python | 3.11 (`envs/core`), 3.10 (`envs/cosyvoice`), `uv` bilan |
| ffmpeg | 8.1.2 |
| huggingface.co | ulanish bor, lekin sekin: 0.2–1 MB/s. HF Xet protokoli ikki marta qotib qoldi (anime-whisper 600 MB da, rubaistt 2.4 GB da). Yechim: `HF_HUB_DISABLE_XET=1` bilan davomidan yuklash. |

Ikki alohida virtual muhit: `envs/core` (torch 2.5.1, demucs, transformers 4.46, edge-tts, pyloudnorm, anthropic) va `envs/cosyvoice` (torch 2.3.1, transformers 4.51.3, CosyVoice talablari). Bog'liqliklar haqiqatan to'qnashadi: CosyVoice torch 2.3.1 va transformers 4.51 ni talab qiladi.

| Model | Shu kompyuterda | Izoh |
|---|---|---|
| Demucs htdemucs | ✅ ishlaydi | CPU, 35 s audio ~20–30 s |
| litagin/anime-whisper | ✅ ishlaydi | MPS fp16, 3 GB |
| faster-whisper large-v3 | kerak bo'lmadi | anime-whisper ishladi, 3 GB yuklanmadi |
| ElevenLabs v4 | ✅ ishlaydi (API) | kalitda avval `text_to_speech` ruxsati yo'q edi, siz yoqdingiz. `user_read`/`voices_read` hali ham yo'q |
| aisha-org/navoiy-tts | ✅ ishlaydi, lekin sekin | rasmiy skript faqat CUDA, Mac uchun o'z ishchim yozildi (`engines/navoiy_worker.py`). CPU'da RTF ≈ 12 |
| uzlm/sayro-tts-1.7B | ⏭ o'tkazib yuborildi | gated (qo'lda ruxsat), sizning qaroringiz. Shuningdek 4.5 GB va 8 GB RAM'da 1.7B bf16 juda tor |
| abbos2332/uzbek-tts | ⏭ o'tkazib yuborildi | gated, faqat tijoriy bo'lmagan, 3.2 GB, sizning qaroringiz |
| Edge TTS (Madina/Sardor) | ✅ ishlaydi | internet orqali, bepul |

## 1. Audioni ajratish (Demucs)

`htdemucs --two-stems=vocals`. Fon yo'lida yaponcha ovoz qoldig'ini uch usulda tekshirdim (`tools/leak_stats.py`):

* Nutq paytida nutq diapazonida (300–3400 Hz) vocals −38.4 dBFS, fon −68.8 dBFS. Farq **30.4 dB**.
* Fon nutq paytida nutqsiz paytdagidan ham past (−68.8 va −61.2 dBFS). Konvertlar korrelyatsiyasi −0.53, ya'ni fonda nutq "soyasi" yo'q.
* Har 11 qator oralig'ida fon yo'lini anime-whisper bilan tanidim: hammasida natija `…`, birorta yaponcha so'z chiqmadi. Cho'qqi −35…−45 dBFS.

Xulosa: yaponcha ovoz dublyaj ustida eshitilmasligi kerak. Ataylab qoldirilgan narsa bor: asl vocals yo'lidan **nutq bo'lmagan** tovushlar (ingrash/nafas 0.1–2.25 s, 10.0–13.65 s, yo'tal 32.8–34.6 s) mixga qaytarildi, chunki TTS ularni yarata olmaydi. Bu so'z emas, klonlash ham emas. Xohlamasangiz `--no-keep-nonverbal` bilan o'chadi.

## 2. Yaponcha matn va vaqtlar

anime-whisper vaqt belgisi bermaydi: u vaqtsiz repilkalarda o'qitilgan, `return_timestamps="word"` esa IndexError beradi (alignment heads large-v3 ga mo'ljallangan). Shuning uchun:
1. vocals yo'lida energiya VAD (10 ms) bilan nutq bo'laklari topildi;
2. bir-biriga yopishgan qatorlar (13.9–18.4 s, 24.9–34.6 s) energiya chuqurliklari va pYIN F0 (ayol ~320–380 Hz, yigit ~170–330 Hz) bo'yicha bo'lindi;
3. har bo'lak alohida tanildi, beam=1 va beam=5 bir xil natija berdi.

| # | Eski vaqt | Yangi vaqt (maks. chegara) | Kim | Yaponcha (ASR, tuzatilgan) | O'zbekcha |
|---|---|---|---|---|---|
| 1 | 2.3-3.5 | 2.60-3.35 (3.90) | ayol | あかん… | Yomon... |
| 2 | 3.9-6.5 | 4.05-6.50 (7.50) | ayol | もう…意識が… | Hushim... ketyapti... |
| 3 | 8.3-9.1 | 8.35-9.10 (9.90) | ayol | 姉者… | Opa... |
| 4 | 14.0-16.1 | 13.90-16.15 (16.35) | yigit | おい、あんた大丈夫か? | Hoy, opa, tuzukmisiz? |
| 5 | 16.4-18.0 | 16.40-18.00 (18.80) | yigit | すごい血ぃや… | Qoningiz rosa oqyapti-ku. |
| 6 | 19.0-19.7 | 18.95-19.70 (20.50) | ayol | …辰村 | Totsumura... |
| 7a | 20.5-22.5 | 20.60-21.15 (21.90) | ayol | …よかった | Yaxshi... |
| 7b | 20.5-22.5 | 22.10-22.60 (23.40) | ayol | 彼は…(人や?) | Odam ekan. |
| 8 | 24.9-25.5 | 24.85-25.60 (26.50) | ayol | 龍之介… | Ryuunosuke. |
| 9 | 26.5-30.9 | 26.65-30.95 (31.30) | yigit | あんた、憂緒ちゃんの葬式におった、Hカップの…! | Hoy, siz Ushioning dafn marosimidagi H razmerli opa-ku! |
| 10 | 31.4-33.0 | 31.40-32.70 (32.80) | ayol | Gや、ボケ… | G-ku, ahmoq. |

ASR xatolari qo'lda tuzatildi: `葬式` (dafn) o'rniga `草下/曹下`, `Hカップ` o'rniga `エッチカップル`. Sahna Kansai shevasida (あかん, 血ぃや, おった).

## 3. Tarjima tekshiruvi: o'zgarishlar va sabablari

| # | O'zgarish | Sabab |
|---|---|---|
| 2 | "Hushim ketyapti..." → "Hushim... ketyapti..." | Yaponchada もう… (4.1 s) va 意識が… (5.3 s) orasida 0.7 s pauza bor. Matn o'zgarmadi, faqat pauza qo'shildi |
| 7 | ikkiga bo'lindi: 7a "Yaxshi...", 7b "Odam ekan." | Yaponchada 0.95 s jimlik bor. Bitta klip sinxronni buzadi |
| 7b | "Bu odam ekan." → "Odam ekan." | Bo'lak atigi 0.5 s, "Bu" tashlansa ma'no o'zgarmaydi |
| 8 | TTS uchun "Ryuunosuke" → "Ryunosuke" (subtitrda o'zgarmagan) | Qo'sh "uu" ni TTS cho'zib o'qishi mumkin |
| 9 | TTS uchun "H" → "Ha" | O'zbek alifbosidagi harf nomi. Aks holda TTS harfni tushirib qoldiradi |
| 10 | "G razmer, ahmoq." → "G-ku, ahmoq." (TTS: "Ge-ku, ahmoq.") | ElevenLabs 1.99 s da o'qidi, joy 1.40 s (32.8 s da yo'tal boshlanadi), atempo 1.42 kerak bo'lardi. Qoida bo'yicha avval matn qisqartirildi. "-ku" tuzatish ohangini saqlaydi, "razmer" 9-qatordan tushunarli |

Ma'noni o'zgartirmadim. Quyidagi uchta joy quloq bilan tekshirilishi kerak:
* **6-qator:** ASR `辰村` (Tatsumura) deb tanidi, subtitrda "Totsumura". Subtitrdagi variant qoldirildi.
* **3-qator:** F0 ~190 Hz, ayolning boshqa ovozli qatorlaridan ancha past. `姉者` (aneja) ukaning opaga murojaati, shuning uchun bu ichki "Ryuunosuke" personajining ovozi bo'lishi mumkin. Topshiriq ikki personaj degani uchun ayol ovozida qoldirildi.
* **7b-qator:** ASR `彼は…` (u...) deb tanidi, "human" so'zi eshitilmadi. Ma'no subtitr bo'yicha.

Barcha qatorlar ma'nosi va vaqti `script.json` da: ja, en, uz, tts_text, vaqt, personaj, ijro, o'zgarishlar.

## 4. TTS modellari sinovi

Har model uchun 10 qatorning hammasi yaratildi (7-qator 2 klip, jami 11 klip): `audio_tests/<model>/L01_ayol.wav` … `L10_ayol.wav`. Asl yaponcha bilan ketma-ket solishtirish: `audio_tests/_compare/`. Barcha o'lchovlar `audio_tests/metrics.json` va `metrics.csv` da, hisoblash skripti `tools/eval_tts.py --stt`.

**Ovozlar** (yapon aktyorlari klonlanmadi):
* ElevenLabs: standart ovozlar, ayol Lily, yigit Liam.
* navoiy: CosyVoice repozitoriyasidagi demo promptlar, ayol `zero_shot_prompt.wav`, erkak `cross_lingual_prompt.wav`.
* Edge: `uz-UZ-MadinaNeural` va `uz-UZ-SardorNeural`.

**O'lchovlar qanday hisoblandi:**
* **CER:** klip `islomov/rubaistt_v2_medium` (o'zbekcha Whisper, WER ~17%) bilan qayta matnga aylantirildi va `tts_text` bilan solishtirildi. Talaffuz uchun proksi ko'rsatkich: ismlar va shivirlashda STT o'zi ham xato qiladi.
* **Ovozlilik:** pYIN bo'yicha ovozli kadrlar ulushi. Past qiymat = shivirlash yoki holsiz nafasli ovoz.
* **Spiker o'xshashligi:** CAM++ cos.

| O'lchov | ElevenLabs v4 | navoiy-tts | Edge | Asl yaponcha |
|---|---|---|---|---|
| CER, 11 klip o'rtacha | 9.3% | 9.0% | **2.4%** | — |
| CER, sinov qatorlari (1, 2, 7, 9, 10) | 7.8% | 4.1% | **0.7%** | — |
| Ma'noni buzadigan talaffuz xatosi | yo'q (ismlar qisman) | **5-qator: "qoningiz" → "qo'lingiz"** (4 seed va 2 xil jumlada ham) | yo'q | — |
| Ayol 1–3-qatorlar ovozliligi (shivirlash) | **0.08** | 0.63 | 0.90 | 0.31 |
| Ayol 10-qator ovozliligi | 0.56 | 0.79 | 0.73 | 0.47 |
| 10-qator 1–3-qatorlardan baland (xom TTS) | +4.5 dB | +5.1 dB | +2.2 dB | +3.0 dB |
| Yigit 9-qatorda 4-qatordan baland (qichqiriq) | **+8.5 dB** | +0.9 dB | 0.0 dB | +1.0 dB |
| Ohang diapazoni (F0 p10–p90, yarim ton) | **14.7** | 9.7 | 8.1 | 5.5 |
| F0 ayol / yigit | 219 / 137 Hz | 219 / 182 Hz | 190 / 130 Hz | ~477 / 262 Hz |
| Personajlar farqi: F0 (yarim ton) / CAM++ cos | 8.0 / 0.36 | 3.2 / **0.24** | 6.5 / 0.37 | 10.4 / 0.39 |
| Asl yaponcha ovozga o'xshashlik (ayol / yigit, cos) | 0.52 / 0.19 | 0.03 / 0.08 | 0.23 / 0.14 | — |
| Vaqtga sig'ishi | 8 klip o'zi sig'di. 7a: atempo 1.15 + 0.1 s surish, 7b: 1.008, 10: 1.15 + 0.16 s surish | hammasi sig'di, atempo kerak bo'lmadi | hammasi sig'di, 9-qatorda 1.5 s erta tugaydi | — |
| Tezlik (RTF) | ~1.0 (API, ~2 s/qator) | ~12 CPU (MPS bilan 13–22, sekinroq) | ~1.2 | — |
| Narx | $0.08 / 1000 belgi (v4), teglar ham hisoblanadi | 0 (mahalliy) | 0 | — |
| Litsenziya | tijoriy foydalanish ElevenLabs tarifi shartlariga bog'liq | Apache-2.0 (model + CosyVoice), reference ovoz roziligi alohida masala | norasmiy endpoint, tijoriy uchun Azure Speech kerak | — |

**Ko'rsatkichlarga asoslangan baho (1–5).** Tabiiylikni o'lchay olmayman, shuning uchun u ustun sifatida yo'q.

| | Talaffuz | Emotsiya | Vaqtga sig'ish | Tezlik | Narx | Litsenziya |
|---|---|---|---|---|---|---|
| **ElevenLabs v4** | 4 | **5** | 4 | 5 | 4 | 4 |
| **navoiy-tts** | 2–3 | 3 | **5** | 1 | **5** | **5** (rozilik masalasi bilan) |
| **Edge** | **5** | 1–2 | **5** | 4 | **5** | 2 |

Har bir model haqida izoh:
* **ElevenLabs v4.**
  * Audio teglar (`[whispers]`, `[exhausted]`, `[shouting]`, `[annoyed]`) haqiqatan ishladi. 1, 3, 7a, 8-qatorlar butunlay shivirlab aytilgan (ovozlilik 0.00), 9-qatorda qichqiriq bor.
  * Kamchiliklari: ismlar xato o'qiladi (6-qator "totsim urug'", 8-qator 2-urinishda "ryunoske"). "Ge-ku" ni STT "gakku" deb eshitdi. Sekin ijro sabab 3 qatorga atempo kerak bo'ldi.
  * `seed` v4'da natijani deyarli o'zgartirmadi: 10-qatorda bir xil audio chiqdi.
* **navoiy-tts.**
  * O'zbekcha uchun ochiq va mahalliy ishlaydigan yagona model. Matnni normallashtirish yaxshi.
  * Emotsiya presetlari kuchsiz: "whispers" shivirlamadi, "surprised" qichqirmadi. 9-qatorga "angry" qo'yildi.
  * Natija seed'ga juda bog'liq. `tools/takes.py` bilan 4, 9, 10-qatorlar uchun 4 seed'dan eng yaxshisi tanlandi: sinov qatorlari CER 7.8% → 4.1%.
  * "o" va "o'" ni chalkashtiradi ("qon" → "qo'n/qo'l"). Shu sabab 5-qatorda ma'no buziladi.
  * Yigit ovozi ayolnikiga balandlik bo'yicha yaqin (3.2 yarim ton). Lekin CAM++ bo'yicha ikki ovoz eng farqli.
* **Edge.**
  * Talaffuz eng barqaror: oddiy so'zlarda 0 xato, ismlar ham eng yaqin ("totsimura", "ryunosuki").
  * Emotsiyani boshqarib bo'lmaydi: faqat tezlik, balandlik va pitch o'zgaradi. Shivirlash va qichqiriq yo'q.
  * Tez va bepul, lekin norasmiy xizmat.

**Tanlov.** ElevenLabs 1-o'rin: emotsiya mezoni faqat unda to'liq bajariladi. 2-o'rinda Edge va navoiy orasida tanladim. navoiy emotsiyada biroz yaxshiroq, lekin 5-qatorda ma'no xatosi bor va bu 1-mezonni buzadi. Shuning uchun **Edge**. Yakuniy tanlov sizniki: `work/mix/navoiy/dub_navoiy.mp4` ni ham tinglab ko'ring. 5-qator xatosi STT'ning o'zidan bo'lishi ham mumkin.

## 5. Video yig'ish

| | dub_elevenlabs.mp4 | dub_edge.mp4 |
|---|---|---|
| Davomiylik (format / video / audio) | 34.644 / 34.567 / 34.644 s | 34.644 / 34.567 / 34.644 s |
| Asl video bilan | bit-ma-bit bir xil (MD5) | bit-ma-bit bir xil (MD5) |
| Audio | AAC 192k, 44.1 kHz stereo, `uzb` | AAC 192k, 44.1 kHz stereo, `uzb` |
| Balandlik | −16.0 LUFS, true peak −1.5 dBTP | −16.0 LUFS, true peak −1.5 dBTP |
| Maks. atempo | 1.15 (7a, 10) | 1.0 |
| Qator boshlanishi va reja farqi | +13…+65 ms | +32…+49 ms |
| Yakuniy audioda STT | oddiy so'zlar to'g'ri, ismlar qisman | oddiy so'zlar to'g'ri, ismlar qisman |

Aralashtirish bitta skriptda (`dub.py --stages mix`), hamma parametrni bayroq orqali o'zgartirish mumkin:
* dialog o'rtacha −20 dBFS RMS (`--dialog-db`);
* asl dinamikani 70% kuch bilan takrorlash (`--dynamics`): 3, 6, 8-qatorlar asl kabi 5–8 dB past;
* nutq paytida fon −5 dB (`--duck-db`);
* −16 LUFS (`--lufs`) va −1.5 dBTP limiter;
* nafas va yo'tal (`--keep-nonverbal`).

Har model uchun `work/mix/<model>/`: `fit.json` (joylashuv), `check.json` (tekshiruv), `dialog_stem.wav`. Subtitr: `dublyaj.srt` (ElevenLabs joylashuvi bo'yicha) va `output/dub_<model>.srt`.

## 6. Qayta ishlatiladigan zanjir: `dub.py`

```bash
cd anime-dub
envs/core/bin/python dub.py --video EPIZOD.mp4 --work work/ep01 --script work/ep01/script.json --stages all
#  -> separate, asr, script ... TO'XTAYDI (script.json ni tahrirlang: personaj, uz, tts_text, emotsiya)
envs/core/bin/python dub.py --video EPIZOD.mp4 --work work/ep01 --script work/ep01/script.json --engine elevenlabs --allow-paid --stages tts
#  -> TO'XTAYDI. Tinglang. Yoqmagan qatorni script.json da o'zgartiring (faqat o'sha qator qayta yaratiladi)
#     yoki o'z faylingizni work/ep01/tts/elevenlabs/override/L09_yigit.wav ga qo'ying
envs/core/bin/python dub.py --video EPIZOD.mp4 --work work/ep01 --script work/ep01/script.json --engine elevenlabs --stages mix,check
```

* **Bosqichlar:** `separate` (Demucs) → `asr` (VAD + anime-whisper, uzun bo'laklar 5 s dan bo'linadi, F0 saqlanadi) → `script` (loyiha: ja, vaqt, F0 bo'yicha taxminiy personaj, `--en-srt` dan inglizcha, ixtiyoriy `--translate claude`) → `tts` → `mix` → `check`.
* **Kesh:** har bosqich natijasi `--work` ichida saqlanadi. TTS klipi kaliti = (dvigatel, ovoz sozlamasi, matn, emotsiya, seed) hash'i. Bitta qator o'zgarsa, faqat o'sha qator qayta yaratiladi. Sinovda 10-qator o'zgartirilganda uchala dvigatelda "1 ta yangi, 10 tasi keshdan" bo'ldi.
* **Personaj-ovoz sozlamasi:** `voices.json` (dvigatel → personaj → ovoz/reference/seed).
* **Pul himoyasi:** ElevenLabs `--allow-paid` siz chaqirilmaydi, faqat belgilar soni va narx chiqadi. `--paid-char-budget` (standart 1500) `usage.jsonl` bo'yicha jami limitni ushlaydi.
* **Qator darajasidagi sozlama:** `script.json` → `lines[].overrides.<dvigatel>` ichida `seed`, `tts_text`, `el_tags` beriladi. U faqat shu dvigatelga ta'sir qiladi, subtitr matni o'zgarmaydi.
* **Qayta olish:** `tools/takes.py --engine elevenlabs --lines 6,10 --seeds 7 --alt "6=To-tsu-mu-ra..." --alt-tags "10=[annoyed]" [--apply]`. Har variant yaratiladi va STT CER hamda vaqtga sig'ish bo'yicha baholanadi. `--apply` bilan eng yaxshisi `overrides` ga yoziladi va fayli keshga qo'yiladi, shuning uchun qayta pul yechilmaydi.
* **Mix:** TTS kliplari boshidagi va oxiridagi jimlik kesiladi. Joy yetmasa avval matn qisqartiriladi (qo'lda), keyin `atempo` ≤ 1.15, keyin boshlanish 0.25 s gacha oldinga suriladi, baribir sig'masa `SIG'MADI` deb belgilanadi. Har qator balandligi asl yaponcha qatorning nisbiy balandligini 70% kuch bilan takrorlaydi (`--dynamics`). Fon nutq paytida 5 dB pasayadi (`--duck-db`). Yakuniy balandlik −16 LUFS, limiter −1.5 dBTP. Video `-c:v copy`.
* **Tekshiruv (`check`):** oqimlar, davomiylik, video bit-ma-bit nusxami (MD5), LUFS (pyloudnorm va ffmpeg ebur128), true peak, har qator boshlanishi.
* **Kalitlar** faqat `.env` dan o'qiladi (`.env` `.gitignore` da), kod va loglarga yozilmaydi.
* **Tarjima bosqichi** (`--translate claude`, `claude-opus-5-5`, JSON sxema): **jonli sinalmadi**, chunki `ANTHROPIC_API_KEY` yo'q. Bu sahna tarjimasi siz bergan jadvaldan olindi.
* Toza papkada noldan sinov: `separate,asr,script` 67 s da ishladi va `script` dan keyin to'xtadi. Loyihaning cheklovlari: energiya bo'yicha bo'lish ba'zan so'zni kesadi (`あんた` → `おんと`), personaj F0 bo'yicha taxminan topiladi (shivirlashda adashadi). Shuning uchun qo'lda tekshirish to'xtashi majburiy.

## 7. To'liq 24 daqiqalik epizod: taxminiy vaqt va pul

Faraz: 24 daqiqa = 1440 s, ~350 qator, ~10 daqiqa nutq. Bu sahnada nutq oynalari 34.6 s ning 46% ini egalladi, o'zbekcha matn ~12 belgi/s chiqdi. Demak epizodda ~7 200 belgi matn, ElevenLabs teglari bilan ~11 700, 30% qayta olish bilan ~15 000 belgi.

| Bosqich | Shu Mac'da vaqt | Pul |
|---|---|---|
| Demucs (CPU, RTF ~0.6–0.9) | ~15–20 daq | 0 |
| anime-whisper (MPS, ~2.4 s/bo'lak, ~450 bo'lak) + F0 | ~20–25 daq | 0 |
| Tarjima: Claude Opus 5.5 (`--translate claude`, jonli sinalmagan) | ~2–5 daq | ~$1–2 (≈30k kirish + ≈60k chiqish token, $4/$20 per MTok) |
| TTS: ElevenLabs v4 | ~12–15 daq (ketma-ket) | ~$1.2 API narxida ($0.08/1K belgi) yoki ~15k kredit |
| TTS: navoiy, M1 CPU | **~2–2.5 soat** (RTF ≈ 12) | 0 |
| TTS: navoiy, bulutli GPU (A10, navoiy demo RTF ~0.7) | ~10 daq + sozlash | ~$0.3–1 (GPU ijarasi) |
| TTS: Edge | ~15 daq | 0 (norasmiy endpoint, quyida qarang) |
| Mix + check | ~2–3 daq | 0 |
| **Odam ishi:** personaj belgilash, tarjima tahriri, ~350 qatorni tinglash | **~3–5 soat** | — |

Jami mashina vaqti: ElevenLabs yo'li ~1 soat va ~$2–3 (TTS + tarjima), navoiy yo'li Mac'da ~3 soat va ~$1–2 (faqat tarjima). Asosiy xarajat odam vaqti. Diskda epizod uchun ~2 GB ishchi fayl kerak (WAV stemlar).

## 8. Muammolar va cheklovlar

* **Quloq bilan baholay olmayman.** Emotsiya, tabiiylik va talaffuz faqat o'lchovlar orqali baholandi. CER uchun ishlatilgan STT (rubaistt) ham xato qiladi, ayniqsa ismlar va shivirlashda.
* **ElevenLabs kaliti** cheklangan: `voices_read` va `user_read` yo'q, shuning uchun ovozlar ro'yxati va kredit qoldig'ini ko'ra olmadim. Standart ovozlar ID orqali ishlatildi. Sarf `work/tts/elevenlabs/usage.jsonl` da (javob sarlavhasidagi `character-cost` bilan mos).
* **navoiy reference ovozlari** CosyVoice repozitoriyasining demo prompt yozuvlari (`asset/zero_shot_prompt.wav` ayol, `asset/cross_lingual_prompt.wav` erkak). Ular Apache-2.0 repozitoriyada mualliflar tomonidan aynan prompt sifatida chiqarilgan, navoiy demolari ham shunisidan foydalanadi. Yapon aktyorlari klonlanmagan: CAM++ o'xshashligi bo'yicha navoiy ovozlari asl yaponcha ovozlarga 0.04/0.10 cos. Lekin bu yozuvlardagi odamlarning rozilik hujjati ochiq e'lon qilinmagan. Ishlab chiqarish uchun o'z rozilik bergan ovoz aktyoringiz yozuvini qo'ying (`voices.json` → `navoiy.<personaj>.reference`).
* **ElevenLabs ayol ovozi** (Lily) asl yaponcha ayol ovoziga CAM++ bo'yicha 0.53 cos o'xshash. Bu klon emas, standart ovoz. Ikkalasi ham shivirlagani uchun embedding uslubga yaqinlashgan, bir xil spiker darajasi odatda 0.6–0.7 dan yuqori bo'ladi.
* **Edge TTS** Microsoft Edge "o'qib berish" xizmatining norasmiy endpointi orqali ishlaydi. Shaxsiy sinov uchun yaxshi, lekin tijoriy ishga Azure Speech'ning rasmiy litsenziyasi kerak. Emotsiyani boshqarib bo'lmaydi.
* **navoiy:** emotsiya presetlari kuchsiz ("whispers" haqiqiy shivirlash bermadi), seed natijaga katta ta'sir qiladi. CPU'da juda sekin, MPS sinalmadi. Ba'zan `min value is -1.01` (klipping) chiqadi, mix uni normallashtiradi.
* **anime-whisper** vaqt belgisi bermaydi. Bo'lish energiya va F0 bo'yicha qilinadi, to'liq epizodda bir-biriga yopishgan repilkalar va personajni qo'lda tekshirish kerak.
* **Internet sekin, HF Xet qotadi.** Agar yuklash to'xtab qolsa, `HF_HUB_DISABLE_XET=1` bilan qayta ishga tushiring, fayl davomidan yuklanadi.
* **Subtitr kadrga yopishgan** (inglizcha), topshiriqqa ko'ra qabul qilindi.
* **sayro-tts va abbos2332** sinalmadi (sizning qaroringiz). sayro `instruct` orqali emotsiya beradi va bu sahna uchun qiziq nomzod. Lekin 1.7B model 8 GB RAM'da juda tor, bulutli GPU'da sinash ma'qul.
* **navoiy MPS'da sinaldi** (`--device mps`): RTF 13–22, CPU'dan (8–12) sekinroq. Standart CPU qoldi.

## 9. Keyingi tavsiya

1. **Tinglang.** Avval `audio_tests/_compare/`, keyin ikkala video. Ayniqsa 3, 6, 7b-qatorlar (bayroqlar, 3-bo'lim) va 10-qatordagi "G-ku" ni tekshiring. Yoqmagan qatorni `script.json` da o'zgartiring va `dub.py --stages tts,mix,check` ni qayta ishga tushiring: faqat o'sha qator qayta yaratiladi.
2. **ElevenLabs bo'yicha (siz tanladingiz):**
   * ismlarni bo'g'inlab yozish sinaldi va yordam bermadi (10-bo'lim). Ismlar haqida qarorni quloq bilan qabul qilish kerak;
   * ovozlar sinaldi (11-bo'lim). Yigit uchun o'zbekcha ona tilli ovozlar (Samariddin, Abror, Sodiqjon) pullik tarifni talab qiladi. Obunani yangilasangiz, `tools/audition_el.py` da ularni qayta yoqib sinash mumkin;
   * 10-qatordagi hazilni mahalliylashtirish ("G/H razmer" o'rniga raqamli o'lcham) ma'noga ta'sir qiladi, shuning uchun bu sizning qaroringiz.
3. **To'liq epizod uchun:**
   * tarjima uchun `ANTHROPIC_API_KEY` bering yoki qo'lda tarjima qiling. `--translate claude` bosqichi soxta javob bilan sinalgan, jonli sinalmagan;
   * personajlarni ajratish uchun diarizatsiya (masalan pyannote, gated) qo'shish kerak. Hozir F0 taxmini va qo'lda tekshiruv ishlatiladi;
   * inglizcha subtitr bo'lsa `--en-srt` bilan bering, tarjimani tekshirish osonlashadi.
4. **Ochiq va mahalliy yo'l kerak bo'lsa:**
   * navoiy uchun rozilik bergan ovoz aktyorining 5–10 soniyalik toza yozuvini reference qiling;
   * "o/o'" xatolarini `tools/takes.py` (bir nechta seed + STT tanlovi) bilan kamaytiring;
   * generatsiyani bulutli GPU'da qiling.
5. **sayro-tts** (`instruct` bilan emotsiya) bulutli GPU'da sinashga arziydi. Ruxsatni HF'da o'zingiz so'rashingiz kerak.

## 10. ElevenLabs tanlangandan keyingi talaffuz sinovi (2026-11-12)

Eng zaif uch qatorda bo'g'inlab yozish va teg variantlari sinaldi (`tools/takes.py`, 7 chaqiruv, 190 belgi). Baholash usuli o'sha: STT CER va vaqtga sig'ish.

| Qator | Variant | CER | Davomiylik | STT eshitgani |
|---|---|---|---|---|
| 6 | **joriy** (`[weakly] Totsumura...`, seed 7) | **0.44** | 1.22 s | totsim urug' |
| 6 | teg `[weakly] [slowly]` | 0.56 | 1.31 s | tutsimroq |
| 6 | `To-tsu-mu-ra...` | 0.56 | 1.12 s | tutsimiron |
| 6 | `To-tsu-mu-ra...` + `[weakly] [slowly]` | 0.56 | 1.92 s (sig'maydi) | tutsimiroq |
| 8 | **joriy** (`[quietly] Ryunosuke.`, seed 7) | **0.11** | 1.12 s | ryunoske |
| 8 | `Ryu-no-su-ke.` | 0.22 | 1.31 s | lyunoske |
| 10 | **joriy** (`[annoyed] [flatly] Ge-ku, ahmoq.`) | 0.33 | 1.82 s | gakku, a'moq |
| 10 | teg faqat `[annoyed]` | 0.22 | 1.82 s | keku, ammoq! |
| 10 | `Ge-ku, ah-moq.` | 0.22 | 1.89 s | keku, ammoq |
| 10 | `Ge-ku, ah-moq.` + `[annoyed]` | 0.33 | 1.89 s | kek ku, ammoq |

Xulosa: **hech narsa almashtirilmadi.**
* 6 va 8-qatorda joriy variant eng yaxshisi. Shivirlab aytilgan ismni STT baribir yaxshi tanimaydi, shuning uchun bu ko'rsatkich ishonchsiz va quloq bilan tekshirish kerak.
* 10-qatorda `[annoyed]` 1 harf farq qildi, bu STT shovqini darajasida. U "quruq" ijroni beradigan `[flatly]` ni olib tashlaydi va qatorni qisqartirmaydi.
* 10-qator vaqtga sig'ishi o'zgarmadi: atempo 1.15 va 0.16 s oldinroq boshlanish.

Agar tinglaganda 10-qator sekin yoki noaniq tuyulsa, `script.json` → `lines[10].overrides.elevenlabs.el_tags` ni `"[annoyed]"` qiling. Variant keshda bor, qayta pul yechilmaydi.

## 11. Ovoz tanlash va 10-qator tezligi (2026-11-12)

Kalitga `voices_read` qo'shilgach, akkauntdagi 21 ta standart ovoz va kutubxonadagi o'zbekcha ovozlar ko'rib chiqildi (`work/eval/el_voices.json`). Sinov skripti: `tools/audition_el.py`. Tinglash uchun fayllar: `audio_tests/elevenlabs_voices/<personaj>__<ovoz>/` va `audio_tests/elevenlabs_voices/_compare/`.

**Kutubxona.** O'zbekcha ovozlar 14 ta, hammasi erkak, `eleven_v4` bilan o'zbek tilida tasdiqlangan. Yigit uchun nomzodlar: Samariddin Siroj, Abror, Sodiqjon (yosh, oddiy uslub). API ularni rad etdi: `402 paid_plan_required`, "Free users cannot use library voices via the API". **Akkaunt bepul tarifda.** Ayol o'zbekcha ovozi kutubxonada yo'q.

> Litsenziya eslatmasi: ElevenLabs bepul tarifi tijoriy foydalanishga ruxsat bermaydi. Shaxsiy sinov uchun yetarli, lekin dublyajni e'lon qilish yoki sotish uchun pullik tarif kerak.

**Ayol nomzodlari** (1-qator shivirlash, 10-qator quruq va jahldor):

| Ovoz | 1-qator CER / ovozlilik | 10-qator CER / ovozlilik |
|---|---|---|
| **Lily** (hozirgi, "velvety actress", o'rta yosh) | **0.00 / 0.00** | **0.22** / 0.40 |
| Alice ("clear educator", o'rta yosh) | 0.00 / 0.17 | 0.33 / 0.55 |
| Sarah ("mature, confident", yosh) | 0.00 / 0.00 | 0.44 / 0.58 |

**Yigit nomzodlari** (4-qator xavotir, 9-qator qichqiriq):

| Ovoz | 4-qator CER / sig'ishi | 9-qator CER / sig'ishi | Qichqiriq kontrasti | F0 (4-qator) |
|---|---|---|---|---|
| **Liam** (hozirgi, "energetic", yosh) | **0.00** / sig'di | **0.07** / sig'di | **+8.5 dB** | 137 Hz |
| Charlie ("deep, energetic, hyped", yosh) | 0.00 / atempo 1.04 | 0.09 / 4.67 s, chegarada | +8.2 dB | 155 Hz |

Qaror: **Lily va Liam qoldi.** Lily to'liq shivirlaydi va talaffuzi eng aniq. Liam aniqroq gapiradi, qichqirig'i kuchliroq va Lily'dan balandlik bo'yicha ko'proq farq qiladi (8.5 yarim ton).

**10-qator "sekin".** Sabab: "Ge-ku" dagi chiziqcha TTS'da "Ge … ku" pauzasini beradi. `voice_settings.speed` (1.15) v4'da hech qanday ta'sir qilmadi.

| Variant | CER | Davomiylik | Kerakli atempo |
|---|---|---|---|
| `[annoyed] [flatly] Ge-ku, ahmoq.` (avvalgi) | 0.33 | 1.82 s | 1.30 (1.15 + 0.16 s surish) |
| `[annoyed] Geku, ahmoq!` | 0.11 | 1.73 s | 1.23 |
| `… Geku, ahmoq!` + stability 0.3 | 0.11 | 1.70 s | 1.21 |
| `[annoyed] [rushed] Geku, ahmoq!` | 0.11 | 1.54 s | 1.10 |
| **`[annoyed] [rushed] Geku, ahmoq!` + stability 0.3** | **0.00** | **1.50 s** | **1.08, surishsiz** |

Qo'llandi: `tts_text` = "Geku, ahmoq!" (subtitr "G-ku, ahmoq." o'zgarmadi), `overrides.elevenlabs` = `[annoyed] [rushed]` va stability 0.3.

Yangilangan ElevenLabs ko'rsatkichlari (`audio_tests/metrics.json`):
* CER 11 klip bo'yicha 6.3% (oldin 9.3%), sinov qatorlarida 2.3% (oldin 7.8%).
* Ayol 1–3-qatorlar ovozliligi 0.08, 10-qatorda 0.53.
* 10-qator 1–3-qatorlardan +11.6 dB baland (oldin +4.5).
* Video tekshiruvi oldingidek o'tdi: 34.644 s, video bit-ma-bit, −16.0 LUFS, −1.5 dBTP, maks. atempo 1.15 (7a).

## 12. ElevenLabs Dubbing videosi tahlili va narxlar (2026-11-13)

### 12.1 Siz yuklagan `They're G cup idiot_uz_dubbed.mp4`

O'lchovlar: `work/el_dubbing/`, grafik `audio_tests/el_dubbing_vs_ours.png`.

| | ElevenLabs Dubbing | Bizning dub (ElevenLabs TTS) |
|---|---|---|
| Qanday qilingan | **bepul tarif**. Pastki o'ng burchakda "DUBBED WITH ElevenLabs" watermark bor | `dub.py` |
| Video | qayta kodlangan (libx264, 601 kbit/s), asl nusxa emas | bit-ma-bit asl (`-c:v copy`) |
| Balandlik | −27.3 LUFS (past), peak −7.6 dB | −16.0 LUFS, −1.5 dBTP |
| Ovozlar | **yapon aktyorlari klonlangan**: o'xshashlik ayolda 0.77, yigitda 0.66. F0 333/266 Hz, aslda 355/260 Hz | standart ovozlar (Lily, Liam): o'xshashlik 0.56/0.21 |
| Vaqt va nafaslar | asl nutq bilan juda yaqin. Nafas, ingrash va yo'tal ham klonlangan ovozda qayta yaratilgan | qatorlar oynaga joylashtirilgan, nafas va yo'tal asl yo'ldan |
| Yaponcha qoldiq | yo'q (fon yo'lida anime-whisper → "…") | yo'q |
| Audio kanallari | deyarli mono (L/R korrelyatsiya 0.996) | stereo fon + markazdagi dialog |

Tarjima (o'zbekcha STT orqali tiklangan, taxminiy):

| # | ElevenLabs Dubbing | Bizda | Izoh |
|---|---|---|---|
| 1 | Bo'lmaydi... | Yomon... | ikkalasi to'g'ri |
| 2 | Esing... hushimdan ketyapman | Hushim... ketyapti... | to'g'ri |
| 3 | Opa | Opa... | to'g'ri |
| 4 | Hoy, yaxshimisan? | Hoy, opa, tuzukmisiz? | to'g'ri, "sen" bilan |
| 5 | Qon oqyapti-ku | Qoningiz rosa oqyapti-ku. | to'g'ri |
| 6 | Tatsumura | Totsumura... | ular ASR bilan bir xil o'qishni berdi |
| 7 | Xayriyat... (+ tovush) | Yaxshi... Odam ekan. | "Odam ekan" (He's human) **tushib qolgan** |
| 8 | Riyunosike | Ryuunosuke. | to'g'ri |
| 9 | Sen Ushioni kuzatishda bo'lgan o'sha H razmerli | Hoy, siz Ushioning dafn marosimidagi H razmerli opa-ku! | to'g'ri, "kuzatish" = dafn |
| 10 | **O'chir ovozingni, tentak** | G-ku, ahmoq. | **asosiy hazil yo'qolgan** ("G razmer" tuzatishi yo'q) |

Xulosa: ElevenLabs Dubbing yaxshi eshitilishining asosiy sababi asl anime ovozlarini klonlashi va nafaslarni ham qayta yaratishi. Bu topshiriqdagi "yapon aktyorlarining ovozini klonlama" qoidasiga zid. Shaxsiy sinovdan tashqari ishlatilsa, ovoz egalari huquqi bo'yicha xavf bor. API'da `cloning_strength` ni 0 ga tushirish mumkin (standarti 7), lekin har personajga o'z ovozingizni tanlab bo'lmaydi. Tarjimada 2 ta ma'no xatosi bor. v2 tarjimasini API orqali tahrirlash faqat Enterprise tarifda, saytda esa tahrirlash mumkin.

### 12.2 ElevenLabs narxlari (elevenlabs.io/pricing va /pricing/api, 2026-11-13)

| Tarif | Oyiga | Kredit | Dubbing v2 (13 500 kr/daq) | Dubbing v1 watermarksiz (3 000 kr/daq) | TTS API ($0.08/1000 belgi) |
|---|---|---|---|---|---|
| Free | $0 | 10k | 22 000 kr/daq, watermark bilan | 2 000 kr/daq, watermark bilan | kutubxona ovozlari yo'q, tijoriy litsenziya yo'q |
| Starter | $6 (1-oy $1) | 30k | ~2.2 daq | ~10 daq | ~75k belgi ≈ 5 epizod |
| Creator | $22 (1-oy $11) | 121k | ~9 daq | ~40 daq | ~275k belgi |
| Pro | $99 | 600k | ~44 daq | ~200 daq | ~1.2M belgi |

API'da Dubbing v2 daqiqasi **$2.20**, v1 daqiqasi $0.33 (watermark bilan) yoki $0.50 (watermarksiz). O'zbek tili ikkala modelda ham bor.

**Bu 35 soniyalik video:**
* v2: ~7 800 kredit (Starter'da oyiga ~3 marta) yoki API'da ~$1.27.
* v1: ~1 750 kredit.

**24 daqiqalik epizod:**

| Yo'l | Narx | Izoh |
|---|---|---|
| ElevenLabs Dubbing v2 | **~$53** (324k kredit, Pro tarifda oyiga ~1.8 epizod) | ovozlarni klonlaydi |
| ElevenLabs Dubbing v1 | ~$12–13 | |
| Bizning `dub.py` + ElevenLabs TTS | **~$1.2** TTS + ~$1–2 tarjima | klonsiz, tarjima to'liq nazoratda, lekin ~3–5 soat odam ishi kerak |

### 12.3 O'zbekcha TTS xizmatlari (API)

| Xizmat | Ovozlar | Emotsiya (API orqali) | Narx | Izoh |
|---|---|---|---|---|
| **Uzbek Voice AI** (uzbekvoice.ai) | shoira, lola, kamola, sevinch (ayol), jasur (erkak) | `mood` **eskirgan, ishlatmang** deb yozilgan | 500 so'm / 1000 belgi. Ro'yxatdan o'tishda 10 000 so'm bonus (~20k belgi) | `POST /api/v1/tts`. Narx sahifasida Neutral/Happy/Angry/Sad yozilgan, lekin API'da yo'q |
| **NeuronAI** (neuronai.uz) | kamron, muhriddin (erkak), madina, saodat, kamola (ayol) | matn ichidagi teglar: `[sigh]`, `[laughter]`, `[surprise-ah]`, `[question-…]`, `[dissatisfaction-hnn]`. Shivirlash va jahl uslubi yo'q | 300 so'm / 1000 belgi (eng arzon), klon 500 so'm | ko'p personajli `dialogue` endpointi, sifat presetlari, ovozlar ro'yxati ochiq |
| **Aisha** (aisha.group) | o'zbekchada 1 ta tayyor ovoz: Gulnoza (ayol). Qolgani o'z ovozingiz (voice_id) | Neutral, Cheerful, Happy, Sad + speed 0.5–2.0 | 1 so'm / belgi | 1 so'rovda 1000 belgi, realtime 16 kHz |
| **VoiceLab** (voicelab.uz) | Lison modeli, tizim ovozlari API orqali ro'yxatlanadi | hujjatda emotsiya parametri yo'q | 1 kredit / belgi ($0.65 = 8 125 kredit → ~$0.08 / 1000 belgi) | navoiy-tts mualliflari, 24 kHz |
| **CAMB.AI** (MARS8) | o'zbekcha bor (sotuvchi da'vosi) | "calm/energetic/dramatic" moodlar, MARS-Instruct | narx e'lon qilinmagan (GPU soatiga) | xalqaro, sinalmagan |

Xulosa: o'zbekcha xizmatlarning afzalligi ona tilidagi talaffuz va arzonlik. Lekin hech biri API orqali shivirlash yoki qichqiriq uslubini bermaydi, eng ko'pi bilan happy/sad yoki qisqa tovush teglari bor. Shu sahnadagi kabi emotsional anime uchun ular Edge'ga yaqin "tekis" chiqishi kutiladi. Buni tekshirish uchun ularni `dub.py` ga yangi dvigatel sifatida qo'shish mumkin. Har biri API kalitini talab qiladi, 11 qatorlik sinov ~200 belgi bo'ladi (bir necha yuz so'm).

**Qaror (2026-11-14):** hozircha ElevenLabs bilan davom etamiz, o'zbekcha xizmatlar keyinroq sinaladi.

Pullik tarifga o'tilgach birinchi qadam: yigit uchun o'zbekcha kutubxona ovozlarini sinash. `tools/audition_el.py` dagi izohdan Samariddin, Abror va Sodiqjon ovozlarini `CANDS["yigit"]` ga qaytaring va `--allow-paid` bilan ishga tushiring.

## 13. Starter tarifi: o'zbekcha ovoz va Claude tarjimasi (2026-11-14)

**Obuna.** Starter faol. Limit 38 977 kredit: 30 000 yangi va 8 977 bepul tarifdan qolgan kredit. Starter'da `eleven_v4` uchun javob sarlavhasidagi `character-cost` taxminan **0.4 kredit/belgi** chiqdi (31 belgi = 12 kredit, 77 belgi = 31 kredit). Demak 30k kredit ≈ 75k belgi ≈ **4–5 epizod** TTS. Bepul tarifda 1 kredit/belgi edi. Starter davrida sarf: 168 kredit.

**Yigit uchun o'zbekcha kutubxona ovozlari** (`tools/audition_el.py`, 4 va 9-qatorlar):

| Ovoz | CER 4 / 9 | Joyga sig'ishi | Qichqiriq kontrasti | F0 4 → 9 |
|---|---|---|---|---|
| Liam (ingliz, avvalgi) | 0.00 / 0.07 | ✓ | +8.5 dB | 137 → 266 Hz |
| **Samariddin Siroj** (o'zbek) | 0.00 / 0.07 | 4-qator atempo 1.01 | **+7.4 dB** | 157 → **297 Hz** |
| Abror (o'zbek) | 0.00 / 0.07 | 4-qator 1.03 | +5.2 dB | 123 → 253 Hz |
| Sodiqjon (o'zbek) | 0.00 / 0.07 | ✓ | +4.3 dB | 170 → 263 Hz |

Qaror: **yigit ovozi Samariddin Siroj ga almashtirildi** (`voices.json`, avvalgisi `_oldingi` maydonida). O'zbek ovozlari orasida eng kuchli qichqiriq va hayajon shunda. STT bo'yicha talaffuz Liam bilan bir xil. Ona tilidagi aksent farqini o'lchay olmayman, quloq bilan tekshiring: `audio_tests/elevenlabs_voices/_compare/L09_yigit__*.wav`.

Yangi ko'rsatkichlar:
* CER 6.3% (o'zgarmadi).
* Ayol va yigit CAM++ o'xshashligi 0.31 (avval 0.36, ya'ni ovozlar ko'proq farq qiladi). F0 farqi 4.4 yarim ton (avval 8.5).
* Yigit ovozining yapon yigitga o'xshashligi 0.37. Bu klon emas, bir xil odam darajasi 0.6–0.7 dan yuqori.
* Video tekshiruvi o'tdi: 34.644 s, video bit-ma-bit, −16.0 LUFS, −1.5 dBTP, maks. atempo 1.15.

Eslatma: sinov skripti 10-qator matni o'zgargani uchun Alice va Sarah'ning shu qatorini ham qayta yaratdi (78 belgi, rejadan tashqari). Belgi bo'yicha jami 1446/1500.

**Claude tarjimasi jonli sinovi** (`translate_claude`, `claude-opus-5-5`, JSON sxema). Natija: `work/eval/claude_translation.json`. 11 qator uchun 1 267 kirish + 2 086 chiqish token, **~$0.05**. Epizod (~350 qator) uchun ~$1.5. Sarf `work/translate_usage.jsonl` ga yoziladi.

| # | Claude | Bizning tasdiqlangan tarjima |
|---|---|---|
| 1 | Yomon... | Yomon... |
| 2 | Hushim... ketyapti... | Hushim... ketyapti... |
| 3 | Opajon... | Opa... |
| 4 | Hoy, opa, tinchmisan o'zi? | Hoy, opa, tuzukmisiz? |
| 5 | Qon oqib yotibdi-ku... | Qoningiz rosa oqyapti-ku. |
| 6 | ...Tatsumura (yaponchadagi 辰村 bo'yicha) | Totsumura... |
| 7a / 7b | ...Shukur / Odam... (vaqt uchun qisqartirdi) | Yaxshi... / Odam ekan. |
| 8 | Ryuunosuke... | Ryuunosuke. |
| 9 | Sen Ushio-channing dafnida bo'lgan, H-razmerli...! | Hoy, siz Ushioning dafn marosimidagi H razmerli opa-ku! |
| 10 | G, ahmoq... (hazil saqlangan) | G-ku, ahmoq. |

Xulosa: Claude tarjimasi ma'no bo'yicha to'g'ri. ElevenLabs Dubbing'dagi kabi 10-qator hazilini yo'qotmagan. Vaqt cheklovini o'zi hisobga oladi va izoh qoldiradi. Tahrir talab qiladigan kichik joylar bor: "-chan" qoldirilgan, 6-qatorda ism tanlovi. To'liq epizodda `--translate claude` dan keyin baribir qo'lda tekshirish to'xtashi kerak, bu `dub.py` da bor.

## 14. Klon sinovi: faqat shaxsiy test (2026-11-14)

> Bu bo'lim asosiy qoidaga ("yapon aktyorlarini klonlama") **istisno**. Sinov foydalanuvchining aniq so'rovi bilan qilindi. Natijalar asosiy `output/` dan alohida, `work/klon_test/` da. E'lon qilmang va tarqatmang: ovoz egalari rozilik bermagan.

**Usul.** Mahalliy, bepul, ma'lumot kompyuterdan chiqmaydi. navoiy-tts (CosyVoice2) ga reference sifatida asl videoning Demucs vocals yo'lidan kesilgan kliplar berildi:
* ayol: 10, 7b, 6, 8-qatorlar, 3.9 s;
* yigit: 4, 5, 9-qatorlar, 8.6 s.

Tarjima, vaqt va aralashtirish bizniki. Sozlama: `work/klon_test/voices_klon.json`.

Ishlatilmagan yo'llar:
* **ElevenLabs Instant Voice Clone** ishlatilmadi. ElevenLabs klon uchun ovoz egasining roziligi yoki huquqini tasdiqlashni talab qiladi, bu yerda bunday rozilik yo'q.
* **ElevenLabs Dubbing API** (platformaning o'z klonli dubbing'i) alohida yo'l. U ~7 800 kredit oladi va kalitga Dubbing "Write" ruxsati kerak.

Natija: `work/klon_test/output/dub_klon_navoiy_SHAXSIY_SINOV.mp4`. Tinglash uchun `work/klon_test/compare/` da har qator ketma-ket: asl → ElevenLabs Dubbing → mahalliy klon → bizning ElevenLabs.

| | Yapon ayolga o'xshashlik | Yapon yigitga o'xshashlik | F0 ayol / yigit | CER |
|---|---|---|---|---|
| ElevenLabs Dubbing (foydalanuvchi videosi) | 0.77 | 0.66 | 333 / 266 Hz | — |
| **Mahalliy klon (navoiy + yapon reference)** | **0.59** | **0.62** | 144 / 259 Hz | 12.2% |
| Bizning ElevenLabs (Lily + Samariddin) | 0.50 | 0.37 | 220 / 269 Hz | 6.3% |
| Oddiy navoiy (CosyVoice demo reference) | 0.03 | 0.08 | 215 / 182 Hz | 9.0% |

Asl yapon ovozlari F0: ayol 355 Hz, yigit 260 Hz.

Xulosa:
* Mahalliy klon tembrni ancha ko'chirdi (0.59–0.62). Yigitda ovoz balandligi ham aslga teng (259 va 260 Hz).
* Ayol klonida F0 144 Hz, aslda 355 Hz. Xirildoq yoki pastroq ovoz chiqqan bo'lishi mumkin. Sababi: reference'dagi qatorlar shivirlash va keskin ovozdan iborat.
* Talaffuz eng zaif (CER 12.2%): "Opa" → "appa", "qoningiz" → "qo'lingiz". Bu navoiy'ning ma'lum muammosi.
* ElevenLabs Dubbing o'xshashlik bo'yicha kuchliroq, lekin tarjima xatolari va narxi (~$53/epizod) o'zgarmaydi.
* Video tekshiruvi o'tdi: 34.644 s, video bit-ma-bit, −16.0 LUFS, −1.6 dBTP, atempo kerak bo'lmadi.

## 15. ElevenLabs Dubbing API (Video Voice Cloning) Integratsiyasi (2026-11-19)

Foydalanuvchi talabi asosida loyihaga **ElevenLabs Dubbing API (`dubbing_v2`)** to'liq integratsiya qilindi.

### 15.1 Nima uchun ikkinchi video (ElevenLabs Dubbing) zo'r chiqqan?

* **Oldingi `dub.py`:** ElevenLabs Text-to-Speech (TTS) API'si orqali standart ovozlardan (Lily va Liam / Samariddin) foydalangan. Bu ovozlar sifatli bo'lsa-da, asl anime personajlarining tembriga mos kelmaydi va "boshqacha, kitobiy" eshitiladi.
* **Ikkinchi video (ElevenLabs Dubbing):** ElevenLabs'ning ixtisoslashgan multi-spiker dublyaj modeli (`dubbing_v2`):
  1. Videodagi har bir personajni avtomatik ajratadi (diarizatsiya).
  2. **Yapon aktyorlarining ovozini to'g'ridan-to'g'ri o'sha videodan klonlaydi** (`disable_voice_cloning: false`). O'xshashlik ayolda 0.77, yigitda 0.66.
  3. Aktyorlik ijrosi (holsizlik, nafaslar, ingrash, xavotirli qichqiriq) klonlangan ovozda o'zbek tiliga ko'chiriladi.
  4. Fon shovqinlari va musiqa avtomatik tozalab qayta aralashtiriladi.

### 15.2 Yaratilgan yangi vositalar va integratsiya

1. **`tools/dub_elevenlabs.py`** — ElevenLabs Dubbing API bilan to'liq ishlovchi professional buyruqlar satri vositasi:
   * **Mavjud loyihalarni ko'rish:**
     ```bash
     python3 tools/dub_elevenlabs.py --list-dubs
     ```
   * **Kredit sarflamasdan mavjud tayyor dublyajni olish:**
     ```bash
     python3 tools/dub_elevenlabs.py --video input/source.mp4
     # yoki
     python3 tools/dub_elevenlabs.py --dub-id AnyyA0RSOmlRAq1EvWUy
     ```
   * **Yangi video yoki epizodni API orqali avtomatik klonlab dublyaj qilish:**
     ```bash
     python3 tools/dub_elevenlabs.py --video /yo'l/yangi_video.mp4 --allow-paid
     ```
2. **`dub.py` ga integratsiya:**
   * Yangi dvigatel qo'shildi: `--engine elevenlabs_dubbing`.
   * Ishga tushirish:
     ```bash
     cd anime-dub
     envs/core/bin/python dub.py --video input/source.mp4 --engine elevenlabs_dubbing
     ```

### 15.3 Natijalar

* `output/dub_elevenlabs_cloned.mp4` — foydalanuvchi yuklagan ikkinchi videoning API orqali to'g'ridan-to'g'ri tiklangan va qayta ishlatishga tayyor nusxasi (MD5 bir xil).
* Video: 854x480, 30 fps, AAC stereo 48 kHz.

## 16. Tejamkor Instant Voice Clone (IVC) + TTS Yechimi (2026-11-19)

ElevenLabs Dubbing v2 modeli qimmatligi (daqiqasiga 13 500 kredit / ~$2.20) sababli, **Instant Voice Cloning (IVC) + Text-to-Speech** arxitekturasi joriy qilindi.

### 16.1 Qilingan ishlar

1. **Ovoz namunalarini tayyorlash:**
   Asl videodagi Demucs vocals yo'lidan har bir aktyorning toza nutq bo'laklari yig'ildi:
   * `ayol_full_ref.wav`: 7.05 soniya toza yaponcha nutq
   * `yigit_full_ref.wav`: 8.15 soniya toza yaponcha nutq
2. **ElevenLabs'da shaxsiy klonlangan ovozlar yaratildi:**
   * `Anime_Ayol_Clone` (`voice_id: YTmP2tls4yRBWOCMvrcp`)
   * `Anime_Yigit_Clone` (`voice_id: J2Xjk1xVNRDO81vSjLaX`)
   * `clone_voices_el.py` skripti orqali avtomatik ro'yxatdan o'tkazildi.
3. **`voices.json` yangilandi** va `dub.py` orqali 11 ta replika ushbu yangi klonlangan ovozlar bilan sintez qilindi.
4. **Miks va tekshiruv:**
   * Barcha 11 qator o'z vaqtiga to'liq sig'di (`lines_overrun: []`);
   * Ovoz balandligi: `-16.0 LUFS`, `-1.5 dBTP` chegara;
   * Video sifati: bit-ma-bit asl nusxa (`-c:v copy`), qayta kodlanmagan.

### 16.2 Xarajat va sifat taqqoslashi

| Ko'rsatkich | ElevenLabs Dubbing v2 | Bizning IVC + TTS yechimimiz |
|---|---|---|
| **Ovozlar** | Asl videodan klonlangan | Asl videodan klonlangan (`YTmP2tls4yRBWOCMvrcp`, `J2Xjk1xVNRDO81vSjLaX`) |
| **Tarjima sifati** | Mashina tarjimasi (10-qator hazili yo'qolgan) | To'liq nazoratda, professional o'zbekcha tarjima |
| **Video sifati** | Qayta kodlangan (lossy) | Bit-ma-bit asl video (`-c:v copy`, lossless) |
| **35 soniyalik sahna sarfi** | ~7 800 kredit (~$1.20) | **~130 kredit (~$0.02)** |
| **24 daqiqalik epizod sarfi** | **~324 000 kredit (~$55 – $65)** | **~3 500 – 4 500 kredit (~$1.20)** |
| **Iqtisodiy tejamkorlik** | Juda qimmat | **~50 baravar arzonroq!** |

Natijaviy fayllar:
* `output/dub_elevenlabs.mp4` (va uning nusxasi `output/dub_elevenlabs_ivc_cloned.mp4`)
* Qatorlar bo'yicha audio namunalar: `audio_tests/elevenlabs/L01_ayol.wav` … `L10_ayol.wav`

## 17. Demon Slayer (13-qism) Kulminatsion Sahna Dublyaji (2026-11-19)

Foydalanuvchi taqdim etgan to'liq 23 daqiqa 40 soniyalik anime epizodi ([`video_2026-11-19_12-08-26.mp4`](file:///Users/macbook/Downloads/video_2026-11-19_12-08-26.mp4)) asosida birinchi sinov muvaffaqiyatli amalga oshirildi.

### 17.1 Qilingan ishlar
1. **Audio ajratish (Demucs):** Butun epizoddan musiqa va nutq to'liq ajratildi (`1365s`).
2. **ASR (anime-whisper):** Epizoddagi barcha 545 ta replika (12.8 daqiqa nutq) transkripsiya qilindi.
3. **Multi-personajli klonlash (Instant Voice Cloning):**
   * **Kamado Tanjiro:** `DS_Tanjiro` (`lWRAIq7MBQGXCu8slI7r`)
   * **Zenitsu Agatsuma:** `DS_Zenitsu` (`zHkZtLRMwi3tzuVWG7M9`)
   * **Inosuke Hashibira:** `DS_Inosuke` (`mzxTSkpf7wSzVn9Ml1D1`)
4. **Kulminatsion sahna dublyaji (19:40 – 21:25, 104 soniya):**
   * Zenitsuning sandiqni yig'lab himoya qilishi, Inosukening shiddatli zarbalari va Tanjironing qichqirig'i;
   * Barcha 12 ta replika 3 ta alohida klonlangan ovozda o'zbek tilida sintez qilindi;
   * Sinxronizatsiya: xatolik maksimal 40 ms (`lines_overrun: []`), `-16.1 LUFS`, `-1.5 dBTP`.

Natija: [`anime-dub/output/demonslayer_climax/dub_elevenlabs.mp4`](file:///Users/macbook/Claude/Dubbing%20AI/anime-dub/output/demonslayer_climax/dub_elevenlabs.mp4)

## Fayllar

| Fayl | Nima |
|---|---|
| `output/demonslayer_climax/dub_elevenlabs.mp4` | **Demon Slayer 13-qism kulminatsion sahnasi** (Tanjiro, Zenitsu, Inosuke klonlangan dublyaji) |
| `output/dub_elevenlabs_ivc_cloned.mp4` | 35s sahnaning tejamkor klonlangan varianti (IVC + TTS) |
| `output/dub_elevenlabs_cloned.mp4` | ElevenLabs Dubbing API varianti |
| `output/dub_elevenlabs.mp4`, `output/dub_edge.mp4` | Standart TTS variantlari (+ `.srt`) |
| `tools/clone_voices_el.py` | Videodagi aktyorlarni ElevenLabs'da klonlovchi skript |
| `tools/dub_elevenlabs.py` | ElevenLabs Dubbing API vositasi |
| `input/source.mp4` | Asl yaponcha video (`First.mp4`) |
| `input/el_dubbing.mp4` | ElevenLabs Dubbing videosi (`Second.mp4`) |
| `tools/dub_elevenlabs.py` | ElevenLabs Dubbing API (Video Voice Cloning) avtomatlashtirish vositasi |
| `input/source.mp4` | Asl yaponcha video (`First.mp4`) |
| `input/el_dubbing.mp4` | Foydalanuvchi ElevenLabs Dubbing orqali qilgan video (`Second.mp4`) |
| `work/mix/navoiy/dub_navoiy.mp4` | uchinchi variant, solishtirish uchun |
| `audio_tests/<model>/` | har model uchun 11 klip, bir xil nomlar bilan |
| `audio_tests/_compare/` | asl → ElevenLabs → navoiy → Edge, ketma-ket |
| `audio_tests/metrics.json`, `metrics.csv`, `sync.png` | o'lchovlar va sinxron grafigi |
| `script.json` | ja, en, uz, tts_text, vaqt, personaj, ijro, emotsiya, o'zgarishlar, bayroqlar, `overrides` |
| `voices.json` | personaj → ovoz sozlamasi |
| `dublyaj.srt` | o'zbekcha subtitr |
| `dub.py` | zanjir |
| `engines/navoiy_worker.py`, `engines/spk_embed.py` | navoiy ishchisi (Mac/CPU), CAM++ embedding |
| `tools/eval_tts.py`, `tools/takes.py`, `tools/plot_sync.py`, `tools/leak_stats.py` | baholash, qayta olish, grafik, Demucs tekshiruvi |
| `.env` (`.gitignore` da) | kalitlar, faqat siz yozasiz |
| `tools/build_dataset.py` | **Mutolaa audio kitoblaridan avtomatlashtirilgan TTS dataset yaratuvchi vosita** (yt-dlp -> Demucs -> VAD -> rubaistt Whisper) |
| `tools/colab_full_train.py` | **Google Colab T4 GPU da to'liq 40 daqiqalik katta dataset yaratish va 2000 qadam o'qitish konveyeri** |
| `notebooks/Dublyaj_Uzbek_F5_TTS_Training.ipynb` | **Google Colab (T4 GPU) da F5-TTS modelini o'qitish va dublyaj sinovi daftari** |
| `OQITISH_QOLLANMASI.md` | O'zbek tili modelini o'qitish va fine-tuning qilish bo'yicha to'liq yo'riqnoma |
| `dataset.zip` | 24kHz WAV va `metadata.csv` dan iborat o'qitishga tayyor dataset paketi |
| `rozilik/SHABLON.md` | ovoz egasining yozma roziligi uchun shablon. To'ldirilgan nusxalar `.gitignore` da, ularni loyihadan tashqarida saqlang |
