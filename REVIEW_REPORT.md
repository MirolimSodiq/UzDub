# REVIEW_REPORT.md — V2.2 + 2-Bosqichli LR-ASD + LASER Kaskadi va Yangi Video Sinovi

**Hisobot sanasi:** 2026-12-23  
**Ishchi nusxa:** `/Users/macbook/Claude/Dubbing AI/anime-dub-uzbank-v2.2`  
**Asl loyiha himoyasi:** `/Users/macbook/Claude/Dubbing AI/anime-dub` — **38/38 nazorat fayli SHA-256 tekshiruvidan o‘tdi, 0 bayt o‘zgargan** (`uzbank_v2_deliverables/original_checksums.json` bilan solishtirilgan).  
**Maqsad:** `laser_benchmark` natijalarini yakunlash (`HISOBOT_LASER.md`), `anime-dub-uzbank-v2.2` ga 2-bosqichli LR-ASD + LASER faol gapiruvchi kaskadini (`av-2.3.0`) qo‘shish, oflayn regressiya + unit testlardan o‘tkazish va bitta yangi videoda (`Catch Me If You Can — Pretending to be a Substitute Teacher`) to‘liq 1-bosqichli onlayn dublyaj sinovini bajarish.

---

## 1. O‘zgargan va qo‘shilgan fayllar (SHA-256 dalillari)

| Holat | Fayl yo‘li | Hajm | SHA-256 (birinchi 16 belgi) | Vazifasi |
|---|---|---:|---|---|
| **Yangi** | `laser_benchmark/HISOBOT_LASER.md` | 5,863 B | `c7a70bf8ecc516dd` | 4 filmlik LASER vs LR-ASD benchmark yakuniy hisoboti va tezlik xulosasi |
| **Yangi** | `anime-dub-uzbank-v2.2/tools/laser_runner.py` | 3,353 B | `23df806683a88ebc` | CPU-only TalkNet+LASER (`no_lips` tezkor rejim), lazy load + SHA-256 vazn tekshiruvi |
| **Yangi** | `anime-dub-uzbank-v2.2/tools/laser_asd/TalkNet/*` + `LICENSE` | ~35 KB | `087bac9858f87200` (LICENSE) | LASER upstream TalkNet inference kodi (MIT/BSD upstream litsenziya saqlangan) |
| **Yangi (model)** | `anime-dub-uzbank-v2.2/models/laser/laser_talknet.bin` | 63,251,945 B | `5a3854ed3f65a2c0` | TalkNet+LASER og‘irliklari (upstream `laser_benchmark` dan nusxalangan) |
| **O‘zgargan** | `anime-dub-uzbank-v2.2/tools/active_cast.py` | 16,114 B | `581d8ab12c6b666b` | `VERSION = 'av-2.3.0'`; 2-bosqichli kaskad, to‘liq `112×112` LASER kesimi, `ASD_DISAGREE` |
| **O‘zgargan** | `anime-dub-uzbank-v2.2/tools/director.py` | 9,020 B | `3812f26d9cb4b8bf` | `ASD_DISAGREE` o‘zbekcha yorlig‘i, `cascade` statistikasi, `--asd` CLI flag |
| **Yangi (test)** | `anime-dub-uzbank-v2.2/tests/test_laser_cascade.py` | 3,115 B | `cf9160b96295449c` | Kaskad trigger qoidalari, ziddiyat blokirovkasi va real CPU TalkNet+LASER inference testi |
| **Yangi (patch)** | `uzbank_v2_2_deliverables/UzBank_V22_LASER_Cascade.patch` | 20,834 B | — | Faqat kodga oid unified diff (`V2.2 → V2.2+LASER`, media va maxfiy kalitlarsiz) |
| **Yangi (sinov natija)** | `anime-dub-uzbank-v2.2/output/catch_me_substitute_v22/dub_elevenlabs.mp4` | 45,220,153 B | `7af3f66b483e7331` | Yangi videoning 1-bosqichli onlayn dublyaj chiqishi |
| **Yangi (artefaktlar)** | `work/catch_me_substitute_v22/{av_review,director_review,qa_report,mix/elevenlabs/{check,fit,reactions_report}}.json` | — | `7ab750bb`, `f23fc5fc`, `06fb52ae`, `289b01e3`, `a26c556f`, `f6639796` | Auditor tekshiruvi uchun to‘liq JSON dalillar |

---

## 2. Patch / Unified Diff

- **To‘liq faqat-kod patch fayli:** `/Users/macbook/Claude/Dubbing AI/uzbank_v2_2_deliverables/UzBank_V22_LASER_Cascade.patch` (20,834 B).
- **Bazaviy taqqoslash:** `uzbank_v2_2_deliverables/UzBank_V22.patch` dan olingan asl V2.2 `tools/active_cast.py` (237 qator) va `tools/director.py` (164 qator) bilan joriy fayllar o‘rtasidagi to‘liq unified diff + `tools/laser_runner.py` va `tests/test_laser_cascade.py` yangi fayllari.
- **Patchda yo‘q:** media fayllar, `.bin` model og‘irliklari, `.env` / API kalitlari, `work/` va `output/` chiqishlari.

### Asosiy o‘zgarishlarning qisqacha diff mazmuni
1. `tools/active_cast.py`:
   - `VERSION`: `'av-2.2.2'` → `'av-2.3.0'`
   - Qo‘shildi: `select_laser_indices(stage1_items, dur_sec, asd_mode='cascade')`, `fuse_cascade_track(lr_scores, laser_scores, asd_mode='cascade')`
   - `Active.__init__(self, asd_mode='cascade')`: lazy `_get_laser()` yuklash (`laser_runner.available()` bo‘lmasa xatosiz `lr_only` ga qaytadi)
   - `Active.analyze(...)`: 1-bosqich LR-ASD barcha treklarda → 2-bosqich LASER tanlangan treklarda to‘liq `112×112` `BORDER_REPLICATE` yuz kesimi bilan → birlashgan ball va `asd_disagree`
   - `choose(tracks)`: `if top.get('asd_disagree'): return None` (ziddiyatli yuz hech qachon `active=True` bo‘lmaydi)
   - `fuse(...)`: `ASD_DISAGREE` bayrog‘ini qo‘shadi; `analyze(...)` `av_review.json` ga `asd_mode` va `cascade` statistikasini yozadi; CLI ga `--asd {cascade,lr,laser}` qo‘shildi.
2. `tools/director.py`:
   - `CAST` to‘plamiga va `LABELS` lug‘atiga `'ASD_DISAGREE': 'LR-ASD va LASER qarori zid — kadrni tekshiring'` qo‘shildi
   - `summary` ga `asd_mode` va `cascade` qo‘shildi; CLI ga `--asd {cascade,lr,laser}` qo‘shildi.

---

## 3. Eski va yangi algoritm farqlari

| Jihati | Eski V2.2 (`av-2.2.2`) | Yangi V2.2+LASER (`av-2.3.0`) |
|---|---|---|
| **ASD modeli** | Faqat 1 bosqichli **LR-ASD** (`ava.model`) | **2-bosqichli kaskad:** 1) barcha treklarga LR-ASD; 2) tanlangan treklarga **TalkNet+LASER (`no_lips`)** |
| **2-bosqich trigger qoidasi** | Yo‘q | Trek quyidagi 3 shartdan kamida bittasiga tushsa LASER chaqiriladi: (a) chegaraviy LR-ASD `[-1.0, 2.0]`; (b) ko‘p yuzli kadrda `top-2` va eng yuqori trek `lr ≥ -2.0`; (c) qisqa replika (`≤ 1.2 s`) va `lr ≥ -1.2`. Aniq jim (`<-2.0`) yoki yakka uzoq aniq gapiruvchi (`>2.0`) o‘tkazib yuboriladi. |
| **Yuz kesimi (crop)** | LR-ASD: `0.7×` markaziy-pastki qism (`cy = y0 + h/2 + 0.2*size`, `borderValue=110`) | LR-ASD o‘zining `0.7×` kesimini saqlaydi; **LASER uchun alohida to‘liq yuz ramkasi `112×112` (`BORDER_REPLICATE`)** faqat 2-bosqichga tushgan treklarda hisoblanadi. |
| **Ballarni birlashtirish** | `score = mean(lr_scores)` | `score = 0.35 × mean(lr) + 0.65 × mean(laser)`, `speaking_fraction = 0.35 × frac(lr>0) + 0.65 × frac(laser>0)`. |
| **Ziddiyat himoyasi** | Yo‘q | Agar `(lr > +0.25 va laser < -0.25)` yoki `(laser > +0.25 va lr < -0.25)` bo‘lsa `asd_disagree=True`: `choose()` uni `active=True` qilmaydi va `ASD_DISAGREE` bayrog‘i bilan ko‘rikka chiqaradi. |
| **Lab nuqtalari (MediaPipe)** | Yo‘q | Standart `no_lips` (`landmarks = -1`): 4-film benchmarkida MediaPipe vaqtning 42.3% ini olib, F1 ga atigi `+0.0048` qo‘shgani uchun o‘chirilgan (MediaPipe bog‘liqligi nol). |

---

## 4. Test natijalari (reproduktiv dalillar)

### 4.1. Avtomatlashtirilgan unit va integratsiya testlari (oflayn, 0 kredit)
- **Buyruq:** `DUB_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="tools:." ../anime-dub/envs/core/bin/python -m unittest discover -s tests`
- **Natija:** **41/41 test OK** (`4.736 s`), jumladan:
  - `test_direction_v22.py`: 8/8 OK
  - `test_integration_v21.py`: 15/15 OK (real FFmpeg miks, studio HTTP route’lari, oflayn blokirovka, parallel lock)
  - `test_uzbank_v2_suite.py`: 15/15 OK
  - `test_laser_cascade.py`: 3/3 OK (trigger qoidalari, `ASD_DISAGREE` blokirovkasi, real CPU `LaserScorer` inference `Model para number = 15.01`)
- **Eslatma:** `test_routes` (`aiohttp TestServer`) macOS sandbox ichida `127.0.0.1` port ochishga ruxsat yo‘qligi sabab sandbox’siz (`BypassSandbox`) va `DUB_OFFLINE=1` bilan o‘tkazildi.

### 4.2. 4 ta real film benchmarki (`laser_benchmark/report.json`, 239 replika / 359 trek / 256 belgilangan)
| Model / Kaskad | Accuracy | Precision | Recall | F1 | AUC | FP | FN | Ko‘p yuzli (`multi`, 23) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR-ASD (V2.2) | 87.89% | 82.42% | 83.33% | 0.8287 | 0.9345 | 16 | 15 | 19 / 23 (82.6%) |
| LASER (`no_lips`) | 90.62% | 86.67% | 86.67% | 0.8667 | 0.9508 | 12 | 12 | 22 / 23 (95.7%) |
| LASER (MediaPipe lab bilan) | 91.02% | 87.64% | 86.67% | 0.8715 | 0.9509 | 11 | 12 | 22 / 23 (95.7%) |
| **Kaskad (`[-1.0, 2.0]`, `top-2`, `no_lips`, weighted)** | — | **89.3%** | 83.3% | **0.8621** | — | **9** | 15 | 20 / 23 *(top-3: 21/23)* |
| `Both` (ikkalasi kelishsa) | 89.84% | **93.24%** | 76.67% | 0.8415 | 0.9515 | **5** | 21 | — |

- **95% bootstrap F1 farqi (`diff_f1_ci`, LASER − LR-ASD):** `[-0.0211, +0.1066]`.

### 4.3. Real videolarda oflayn `director.py --mode live --asd cascade` natijalari (0 kredit)
| Loyiha | Qatorlar | V2.2 LR-ASD (`active / possible`) | Yangi Kaskad (`active / possible`) | LASER tekshirgan treklar | `ASD_DISAGREE` | Kasting action (`avval → keyin`) | Vaqt (M1 CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `work/rome` | 47 | 12 / 6 | **14 / 3** | 47 / 53 (89%) | 3 | 18 → **10** | 42.3 s |
| `work/demo` (Peter Parker) | 87 | 19 / 12 | **23 / 4** | **64 / 142 (45%)** | 8 | 20 → 26 | 77.1 s |
| `work/pilot` (Peter Parker) | 79 | — | **22 / 4** | **60 / 144 (42%)** | 6 | 27 | 83.3 s |

**Pilot 6 nazorat replikasi (benchmark bilan 3-xonagacha moslik tasdiqlandi):**
- `#17` (`lr=-2.224`, `lr_only`), `#95` (`lr=-4.446`, `lr_only`) — 2-bosqich o‘tkazib yuborildi.
- `#76`: `lr=+0.675`, `laser=+0.696` → `fused=+0.689` (`WEAK_CANDIDATE`, `dis=False`).
- `#77`: `lr=-1.583`, `laser=+0.111` → `fused=-0.482` (`NO_VISUAL_CONFIRMATION` — LASER’ning yolg‘iz `+0.111` xatosi kaskadda to‘xtatildi!).
- `#84`: `lr=+0.487`, `laser=+0.784` → `fused=+0.680` (`WEAK_CANDIDATE`, `dis=False`).
- `#87`: `lr=-1.488`, `laser=-4.333` → `fused=-3.337` (`NO_VISUAL_CONFIRMATION`).

### 4.4. Yangi videoda to‘liq onlayn dublyaj (`catch_me_substitute_v22`)
- **Manba:** `Catch-me-if-you-can-Pretending-to-be-a-substitute-teacher-HD.mp4` (`229.95 s`, `1920×1080`, `44.1 kHz stereo`)
- **Umumiy vaqt:** `365.7 s` (`6 min 8 s`) — Demucs `122 s`, Scribe ASR `7 s`, Tarjima `32 s`, Auto-cast `17 s`, 2-bosqichli LR-ASD+LASER kaskadi `110 s`, Kasting `1 s`, ElevenLabs TTS + Mix `75 s`, QA `1 s`.
- **Kredit sarfi:** **1,457 ElevenLabs krediti** (`1,056 → 2,513 / 121,609`; qoldiq `119,096`).
- **Texnik ko‘rsatkichlar (`check.json`):** `-16.0 LUFS`, true peak **`-1.3 dBFS`**, `video_bitexact_copy: True`, `max_atempo: 1.25x`, `max_total_speed: 1.25x`, `line_onset_error_ms_max: 150.0 ms`.
- **Ijro/segmentatsiya sifati (`director_review.json` & `qa_report.json`):**
  - `ZERO_DURATION`: **0**, `DISTANT_SOFT`: **0**, `SHOUT_RISK`: **0**, `WHISPER_RISK`: **0**, `EXPRESSION_CHECK`: **0**, `DELIVERY_MISMATCH`: **1**, `FRAGMENT_SPLIT`: **1**.
  - Kaskad: `128` trekdan `67` tasida (52%) LASER ishladi; `23` kuchli (`active`), `10` taxminiy (`possible`), `8` `ASD_DISAGREE`.
  - Qatlamli reaksiyalar (`reactions_report.json`): `13 kept`, `10 ducked`, `2 dropped`, `19 needs_review`.

---

## 5. Ish jarayonida topilgan va tuzatilgan xatolar

1. **KRITIK XATO (tuzatildi) — LASER yuz kesimi nomuvofiqligi (`active_cast.py`):**
   - *Alomat:* Birinchi jonli kaskad sinovida `pilot` `#76` da `lr=+0.675` benchmark bilan bir xil chiqdi, lekin `laser` benchmark’dagi `+0.696` o‘rniga **`-2.472`** chiqdi; `#84` da `+0.784` o‘rniga **`-0.260`** chiqdi.
   - *Asl sabab:* `active_cast.py` LR-ASD uchun yaratgan `0.7×` pastki-yuz kesimini (`cy = y0 + h/2 + 0.2*size`) to‘g‘ridan-to‘g‘ri LASER’ga uzatgan edi. Holbuki `laser_benchmark/prepare.py` (L19–21) LASER (TalkNet) uchun to‘liq yuz ramkasini (`112/w`, `112/h`, `BORDER_REPLICATE`) ishlatgan.
   - *Yechim:* `active_cast.py` da 2-bosqichga tushgan treklarda LASER uchun alohida to‘liq `112×112` `BORDER_REPLICATE` kesimi qo‘shildi. Qayta sinovda `#76` (`+0.696`), `#77` (`+0.111`), `#84` (`+0.784`), `#87` (`-4.333`) benchmark qiymatlari bilan **3-o‘nlik xonagacha aniq mos keldi**.
2. **CLI chaqiruv xatosi (tuzatildi):** `server.JOBS` emas `server.BATCH_JOBS` ishlatilishi aniqlandi.
3. **Sandbox chegarasi (hujjatlashtirildi):** macOS sandbox `127.0.0.1` loopback test server va `envs/cosyvoice` OpenMP `shm_open` chaqiruvini bloklaydi; shuning uchun oflayn testlarda `DUB_OFFLINE=1 HF_HUB_OFFLINE=1` saqlangan holda mahalliy ruxsat bilan ishga tushirildi.

---

## 6. Hal qilinmagan muammolar va cheklovlar (oshkora ro‘yxat)

1. **`voice_id` darajasidagi ustma-ust nutq (`catch_me_substitute_v22` da 7 ta holat):**
   - `qa_report.json` da `VOICE_OVERLAP: 8`, `fit.json` da 5 ta holatda turli spikerlar bir xil `voice_id` bilan parallel gapirgan (`#15 speaker_3` 0.95s, `#17` 0.30s, `#21` 0.49s `UzBank_user_mid`; `#75` 0.23s, `#77` 0.40s `UzBank_dub_mid_2`).
   - *Sababi:* `studio/server.py:process_batch_video` (L1199) hali ham ketma-ket `ac_mod.match_elevenlabs_voice(...)` ni chaqiradi, `casting_policy.assign_voices_scene_aware(...)` (bir sahnadagi suhbatdoshlarga turli `voice_id` beruvchi funksiya) hali `process_batch_video` ga to‘liq ulanmagan.
2. **Vaqtga sig‘maslik (`OVERRUN` / `TIMING_DRIFT`):**
   - `catch_me_substitute_v22` da 82 qatordan **18 tasida `SIG'MADI`** (`max_overrun = 1.54 s`; `director_review` da `23 OVERRUN`, `qa_report` da `22 HIGH_SPEED`), 2 ta `self_overlap` (`#31` 0.17s, `#66` 0.75s). Tarjima bosqichida `max_chars` budjeti qisqa tez sinf dialoglarida (13 belgi/s) hamon uzoqroq o‘zbekcha jumla berishi mumkin — Studio’dagi `auto-shorten` bu sinovda ishlatilmadi.
3. **Konservativ `ASD_DISAGREE` savdosi (`#34` va `#60`):**
   - `catch_me_substitute_v22` da `#34` (`lr=-1.25`, `laser=+3.176`, `fused=+1.627`) va `#60` (`lr=-1.828`, `laser=+3.095`, `fused=+1.372`) da LASER juda kuchli ishonch bildirgan bo‘lsa-da, `asd_disagree` qoidasi ularni `active=False` qilib ko‘rikka yubordi. Bu aniqlikni (precision) saqlaydi, lekin chaqiruvchanlikni (recall) biroz pasaytiradi.
4. **Statistik va domen chegarasi:**
   - 4-film benchmarkida `diff_f1_ci` (`[-0.0211, +0.1066]`) 0 ni kesib o‘tadi va `No Time To Die` (`nttd`) filmida LASER LR-ASD dan ko‘proq FP bergan (`4` vs `1`).
5. **UI boshqaruvi va asosiy repo:**
   - Studio veb-interfeysida (`studio/index.html` / `review.js`) `--asd {cascade,lr,laser}` rejimini tanlash tugmasi hali qo‘shilmagan (hozir faqat sukut bo‘yicha `cascade` ishlaydi va CLI’da o‘zgartiriladi).
   - O‘zgarishlar faqat `anime-dub-uzbank-v2.2` da — asosiy `anime-dub` ga hali qo‘llanmagan.
6. **Inson tinglovi bajarilmagan:**
   - `catch_me_substitute_v22/dub_elevenlabs.mp4` hali inson qulog‘i bilan eshitib/ko‘rib tekshirilmagan; shuning uchun tarjima tabiiyligi, lab sinxronligi hissi, talaffuz va kastingning badiiy mosligi **"inson tinglovi bilan tasdiqlanmagan"** deb qayd etiladi.

---

## 7. Ishlatilgan modellar va versiyalar

| Modul | Model / Xizmat | Joylashuv / ID | SHA-256 / Versiya | Litsenziya / Eslatma |
|---|---|---|---|---|
| Vokal ajratish | Demucs `htdemucs` (`--two-stems=vocals`) | `anime-dub/models/torch_cache/hub/checkpoints/955717e8-8726e21a.th` | `htdemucs` | MIT (lokal CPU/MPS) |
| Yuz aniqlash | OpenCV YuNet | `v2.2/models/opencv/yunet.onnx` | OpenCV Zoo | Apache-2.0 / MIT (lokal) |
| Yuz tanish | OpenCV SFace | `v2.2/models/opencv/sface.onnx` | OpenCV Zoo | Apache-2.0 (lokal) |
| ASD 1-bosqich | LR-ASD (`ava.model`) | `v2.2/models/lr_asd/ava.model` | `85e6c77fc9815952...` | `tools/lr_asd/LICENSE` (lokal) |
| ASD 2-bosqich | TalkNet+LASER (`no_lips`) | `v2.2/models/laser/laser_talknet.bin` | `5a3854ed3f65a2c0...` (`15.01M` param) | `tools/laser_asd/LICENSE` (lokal CPU) |
| Ovoz embedding | CAM++ | `anime-dub/models/CosyVoice2-0.5B/campplus.onnx` | 192-d ONNX | Lokal (`envs/cosyvoice`) |
| ASR (`catch_me` run) | ElevenLabs Scribe (`scribe_v3` / `v2` fallback) | API (`en`, diarization) | Bulutli | Pullik API |
| Tarjima & Vision cast | Gemini / Claude (`server.py` standart oqimi) | API | Bulutli | Pullik API |
| TTS (`catch_me` run) | ElevenLabs `eleven_v4` (`uz`, `use_context=true`, `use_voice_profiles=true`) | 8 ta `UzBank_dub_*` + studiya zaxiralari | Bulutli | 1,457 kredit sarflandi |

---

## 8. Tezlik va sifat ko‘rsatkichlari xulosasi

- **Mikro-benchmark (`laser_benchmark/speed.json`, 412 kadr, 16 trek, Apple M1 CPU):**
  - LR-ASD: `1.254 s` (`3.04 ms/kadr`, `1.00x`)
  - LASER `no_lips`: `4.179 s` (`10.14 ms/kadr`, `3.33x`)
  - LASER to‘liq (+MediaPipe): `7.249 s` (`17.59 ms/kadr`, `5.78x`)
  - Kaskad (baholangan ~50% trek): `~2.67x` LR-ASD (to‘liq LASER’dan `~2.1x` tezroq).
- **Real video wall-clock (`director.py --mode live --asd cascade`, CAM++ + FFmpeg + YuNet + SFace + LR-ASD + LASER):**
  - `Rome` (47 qator, 53 trek, 89% LASER): `42.3 s` (`0.90 s/qator`)
  - `Peter Parker demo` (87 qator, 142 trek, 45% LASER): `77.1 s` (`0.89 s/qator`)
  - `Peter Parker pilot` (79 qator, 144 trek, 42% LASER): `83.3 s` (`1.05 s/qator`)
  - `Catch Me If You Can` (82 qator, 128 trek, 52% LASER): AV kaskad bosqichi `110 s` (`1.34 s/qator`), to‘liq video dublyaj `365.7 s`.

---

## 9. Sinovdan o‘tmagan va qisman sinalgan funksiyalar

| Funksiya / Yo‘l | Holat | Izoh |
|---|---|---|
| `laser_runner.LaserScorer.predict(..., landmarks=<array>)` | **O‘tmagan (kaskadda)** | `landmarks=None` (`no_lips`) sinaldi; real MediaPipe `landmarks` massivi `active_cast.py` ichidan uzatilib sinovdan o‘tkazilmagan (faqat `laser_benchmark/laser.py` da sinalgan). |
| `active_cast.py --asd lr` va `--asd laser` CLI | **Qisman sinalgan** | `select_laser_indices` va `fuse_cascade_track` unit testda sinaldi, lekin to‘liq real video bilan `--asd laser` CLI ishga tushirilmadi. |
| `laser_runner.available() == False` fallback yo‘li | **Sinovdan o‘tmagan** | `models/laser/laser_talknet.bin` mavjud bo‘lmagan muhitda graceful fallback amalda test qilinmadi. |
| `tools/qa_dub.py` Whisper STT (`run_stt_qa`) | **Sinovdan o‘tmagan** | Oflayn/tezkor QA ishlatildi; tayyor `catch_me_substitute_v22` WAV’larida o‘zbekcha STT CER tekshiruvi bajarilmadi. |
| Studio UI (`Studio_V22.command` brauzer tekshiruvi `catch_me_substitute_v22` bilan) | **Sinovdan o‘tmagan** | `director_review.json` va `av_review.json` yaratildi, lekin brauzerda `ASD_DISAGREE` qatorlarini kliklab ochish qo‘lda/Playwright bilan qayta tekshirilmadi. |
| `studio/server.py` `auto-shorten` + `voice_swap` qayta generatsiyasi (`catch_me` da) | **Sinovdan o‘tmagan** | 18 ta `OVERRUN` qatorini qisqartirib qayta sintez qilish bajarilmadi. |
| `UzBank_V22_LASER_Cascade.patch` ni toza V2.2 nusxaga `patch -p1 --dry-run` bilan qo‘llash | **Sinovdan o‘tmagan** | Patch `difflib` bilan yaratildi, lekin alohida toza nusxada `patch -p1` + `-R` rollback testi hali bajarilmadi. |
| `catch_me_substitute_v22/dub_elevenlabs.mp4` badiiy/akustik tinglovi | **Inson tinglovi kutilmoqda** | Ovoz tabiiyligi, tarjima sifati, sinf kulgilari muvozanati va lab mosligi faqat inson tinglovi bilan tasdiqlanishi mumkin. |

---

## 10. Mustaqil AI auditor uchun qayta tekshirish buyruqlari

```bash
# 1. Asl loyiha o'zgarmaganini tekshirish (0 modified bo'lishi shart)
"/Users/macbook/Claude/Dubbing AI/anime-dub/envs/core/bin/python" -c "
import json, hashlib; from pathlib import Path
base = json.loads(Path('/Users/macbook/Claude/Dubbing AI/uzbank_v2_deliverables/original_checksums.json').read_text())
orig = Path('/Users/macbook/Claude/Dubbing AI/anime-dub')
bad = [k for k,v in base.items() if hashlib.sha256((orig/k).read_bytes()).hexdigest()!=v]
print('checked:', len(base), 'modified:', bad); assert not bad
"

# 2. Barcha 41 ta oflayn unit & integratsiya testini qayta ishga tushirish (0 kredit)
cd "/Users/macbook/Claude/Dubbing AI/anime-dub-uzbank-v2.2"
DUB_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="tools:." \
  "/Users/macbook/Claude/Dubbing AI/anime-dub/envs/core/bin/python" -m unittest discover -s tests -v

# 3. Pilot 6 replikada kaskad natijalarini laser_benchmark bilan solishtirish (0 kredit)
"/Users/macbook/Claude/Dubbing AI/anime-dub/envs/core/bin/python" -c "
import json; from pathlib import Path
av = json.loads(Path('work/pilot/av_review.json').read_text())
for lid in ('17','95','76','77','84','87'):
    r = av['rows'][lid]; top = r['candidates'][0] if r['candidates'] else {}
    print(lid, r['active'], r['possible'], r['flags'], top.get('lr_score'), top.get('laser_score'), top.get('score'))
"

# 4. Patch faylini tekshirish
ls -lh "/Users/macbook/Claude/Dubbing AI/uzbank_v2_2_deliverables/UzBank_V22_LASER_Cascade.patch"
```
