# REVIEW_TIMING.md — Vaqt byudjeti, Tarjima/Qisqartirish QA va Dialogga sezgir Olomon Ducking hisoboti (`anime-dub-uzbank-v2.2`)

> [!IMPORTANT]
> **100% oflayn, 0 API krediti tekshiruvi.** Hech qanday pullik API (ElevenLabs, Gemini, OpenAI, Claude), tashqi tarmoq so‘rovi, jonli TTS sintezi, yuklash, paket o‘rnatish yoki o‘chirish bajarilmadi. Asl `anime-dub/`, `work/`, `output/`, media fayllar, `voice_bank.json`, `REVIEW_REPORT.md` va `REVIEW_FOLLOWUP.md` ga yozilmadi. **Jonli onlayn sinov o‘tgani da’vo qilinmaydi** — barcha raqamlar mahalliy oflayn sinov va `/tmp` nusxadagi real `stage_mix` o‘lchovlaridan olingan; qayta TTS talab qiladigan qatorlar aniq **taxmin (re-TTS talab qiladi)** deb ajratilgan.

---

## 1. O‘zgargan va yaratilgan fayllar

Barcha o‘zgarishlar faqat `anime-dub-uzbank-v2.2/` ichida bajarildi va umumiy (filmga bog‘lanmagan) qoidalar bilan yozildi (`HARDCODE_HITS: []` — `dub.py`, `tools/`, `studio/` fayllarida film nomi, qahramon nomi yoki qator ID lari yo‘q):

| Fayl | Holat | Qator | Asosiy o‘zgarish |
| --- | --- | ---: | --- |
| [tools/translation_qa.py](tools/translation_qa.py) | Yangi | 518 | Qat’iy `str` tur tekshiruvi (`123`/not-str rad etish); `uz` va `tts_text` ning HAR IKKISIDA alohida son/inkor/imlo tekshiruvi, `UZ_TTS_CONTRADICTION`, `UZ_TTS_NUMBER_MISMATCH`, `UZ_TTS_MISMATCH`, `UNSPELLED_DIGIT_TTS`; `BLOCKING_QA_CODES`, `build_auto_shorten_prompt`, `validate_shorten_candidates`, `validate_translation_batch_items` |
| [tools/asr_dialogue.py](tools/asr_dialogue.py) | O‘zgargan | 485 | `HONORIFIC_END_RE` va `split_honorific_address` xavfsiz birlashtirish (`clean_and_merge_utts_v2`), `count_uz_syllables`, `compute_line_timing_budget` (`1.25x` cap, `prev_any_end` va `prev_same_end` bo‘sh joyi, qo‘shni qatorlar, bo‘g‘in/belgi kalibratsiyasi) |
| [studio/server.py](studio/server.py) | O‘zgargan | 2983 | `prepare_from_asr` (unvon + `scene_cuts` himoyasi); `_build_translation_prompt` (real byudjet + kengaytirilgan o‘zbekcha qoidalar); `_parse_translation_llm_payload` (begona/dublikat ID bloklash); `translate_lines_auto` + `collect_batch_tts_review_blockers` (xavfli tarjima/kasting javoblarini pullik TTS oldidan `needs_review` da to‘xtatish); `prepare_auto_shorten_payload` + `apply_auto_shorten_results` + `select_safe_shorten_tts_ids` + `handle_auto_shorten` (manual/locked/override himoyasi + review/rad etilgan qatorlarni pullik TTS dan cheklash) |
| [dub.py](dub.py) | O‘zgargan | 1510 | `--dynamic-crowd-duck` / `--no-dynamic-crowd-duck` bayrog‘i; `stage_mix` da `safe_floor = max(floor_sv, floor_any)` (`max_pre <= 0.25` bo‘lsa ham boshqa ovozga yangi kesishuv yaratmasdan faqat haqiqiy bo‘sh joydan foydalanish), orqa bo‘sh sukut (`<= 0.35s`, to‘qnashuvsiz, kesishsiz, `<= eff_max_tempo`); `overrun_category` (`tiny_20ms`, `real_overrun`, `pushed_by_prev`) va `overrun_breakdown`; `compute_far_bg_attenuation_db` (asl juda past + uzoq fon `cinema_far` da max `-3.0 dB`); `extract_layered_reactions` ga `fit_lines` + `dialog` uzatish |
| [tools/reaction_layers.py](tools/reaction_layers.py) | O‘zgargan | 504 | Alohida `nv_manual`, `nv_events`, `nv_crowd` buferlari; manba nutqi (`orig_speech` + `asr_word_mask`) o‘zgarishsiz qat’iy saqlanadi; `_compute_dynamic_crowd_duck_frames` faqat haqiqiy faol dialog energiyasi (`d_db > dialog_base_db - 16 dB`, 10 ms kadrlar, 25 ms lookahead, 30 ms hold, 35 ms attack / 110 ms release) bo‘yicha zaruratga qarab bir marta duck qiladi — jim dumlarda ortiqcha duck yo‘q; `active_dialog_overlap_s` va `dynamic_crowd_duck=False` o‘chirish rejimi |
| [tools/preview_reactions.py](tools/preview_reactions.py) | O‘zgargan | 62 | `fit_lines`, `dialog`, `dialog_base_db` va `--dynamic-crowd-duck` / `--no-dynamic-crowd-duck` ni `extract_layered_reactions` ga uzatish |
| [tools/qa_dub.py](tools/qa_dub.py) | O‘zgargan | 805 | `overrun_breakdown`, `TIMING_DRIFT` da `overrun_category`/`pushed_by_prev_s`, oflayn `TRANSLATION_QUALITY`, faol nutqqa asoslangan `CROWD_OVER_DIALOG` + `silent_tail_kept` (`crowd_ducking_summary`), hamda nazoratli `far_bg_extra_db` uchun `TOO_QUIET` soxta ogohlantirishini oldini olish |
| [CATCH_ME_REVISIONS.json](CATCH_ME_REVISIONS.json) | Yangi | 350 | Barcha 18 `SIG'MADI` qator + `#9`, `#15`, `#50` (jami 21 qator, `dropped_lines=0`), `#25–26` (`Men janob Abanyalman.`), `#51–53`, `#64–66` (`Devenport xonim,`, `Bugun beshinchi va oltinchi darsdan ozodman, mana xat.`, `Shifokorga boraman.`), `#30` (`shikoyat qilaman`), `#44` (`siz` saqlangan) takliflari |
| [tests/test_timing_translation_crowd.py](tests/test_timing_translation_crowd.py) | Yangi | 985 | 19 ta yangi oflayn regression test (unvon ASR birlashuvi, real vaqt byudjeti + `safe_floor` + miks sig‘dirish, qat’iy `uz`/`tts_text` tur/son/inkor/zidlik guardlari, batch & shorten pullik TTS to‘siqlari, faol nutq vs jim dum crowd ducking, uzoq fon `<= 3 dB` daraja himoyasi, `CATCH_ME_REVISIONS.json` tekshiruvi) |

---

## 2. Eski va yangi algoritm farqlari (3 ta tuzatish)

### 2.1. Vaqt byudjeti, xavfsiz ASR unvon birlashuvi, miks sig‘dirish va halol overrun tasnifi
- **Eski holat:**
  - Tarjima prompti faqat `seconds` va oddiy belgi limiti berar, `1.25x` jami tezlik cheklovi, qo‘shni qatorlar, oldinga surish va o‘zbekcha bo‘g‘in sonini hisobga olmasdi.
  - Scribe so‘zlari `Mr.` / `Mrs.` / `Dr.` nuqtasi bilan alohida qatorga bo‘linib ketar (`0.18s–0.32s` fizik jihatdan sig‘maydigan qatorlar paydo bo‘lardi).
  - `dub.py` `stage_mix` pre-shift paytida `prev_voice_end` ni tekshirmas (shuning uchun `#11` `#10` ning ustiga kirib cross-voice to‘qnashuv yaratardi), bo‘sh oldingi sukutda faqat `0.25s` bilan cheklanar, orqa bo‘sh sukutdan foydalanmas, va barcha `SIG'MADI` larni bir qozonda (`0.00s` chegaradan `1.54s` kaskadgacha) ko‘rsatardi.
  - `handle_auto_shorten` himoyalangan qatorlarni (`manual_translation`, `locked`, `overrides`, override WAV) tekshirmas va LLM dan qaytgan begona/dublikat ID, uzunroq matn yoki yo‘qolgan son/inkor javoblarini to‘g‘ridan-to‘g‘ri yozib yuborishi mumkin edi.
- **Yangi holat:**
  - `compute_line_timing_budget` (`tools/asr_dialogue.py`) har qator uchun `avail_s`, `pre_shift_avail_s`, `max_total_speed` (`1.25x`), `target_max_chars`, `target_max_syllables` ni hisoblaydi; `fit_row` mavjud bo‘lganda haqiqiy ovoz CPS/SPS tezligiga kalibrlaydi.
  - Yangi ASR da (`prepare_from_asr` + `clean_and_merge_utts_v2`) bir spikerning `HONORIFIC_END_RE` bilan tugagan murojaat/ism qismlari faqat xavfsiz shartlarda (bir spiker, `scene_cuts` kesib o‘tmaydi, `gap <= 0.65s`, `tot_span <= 5.5s`, mustaqil qisqa javob emas) tarjima oldidan birlashtiriladi. Mavjud `script.json` ID lari buzilmaydi.
  - `dub.py` `stage_mix`:
    1. Oldinga surish HAR DOIM `safe_floor = max(floor_sv, floor_any)` (`floor_sv = max(prev_same_end, prev_voice_end) + 0.04`, `floor_any = last_end_any + 0.04`) ni hurmat qiladi — `max_pre <= 0.25` bo‘lsa ham boshqa ovozga yangi kesishuv yaratmaydi, faqat haqiqiy bo‘sh sukutdan foydalanadi (`free_pre_room > 0.25s` bo‘lsa `<= 0.40s`, aks holda `<= 0.25s`; Catch Me da `new_cross_speaker_pre_shifts = []`, `#2` va `#51` oldingi boshqa spiker ustiga kirmaydi!).
    2. Keyingi gapdan oldin haqiqiy bo‘sh sukut bo‘lsa (`next_any_start - 0.06`, `next_same_start - 0.05`, `next_same_voice_start - 0.05` dan qat’iy oldin), `<= 0.35s` gacha orqa bo‘sh vaqtdan foydalanadi — so‘z kesish va `eff_max_tempo` dan oshish yo‘q.
    3. Har bir `SIG'MADI` qator halol ravishda 3 toifaga ajratiladi: `tiny_20ms` (`<= 0.02s`), `pushed_by_prev` (`pushed_by_prev_s > 0.02s`), `real_overrun`. Xatolar yashirilmaydi.
  - `prepare_auto_shorten_payload` + `validate_shorten_candidates` + `select_safe_shorten_tts_ids` + `collect_batch_tts_review_blockers`:
    - `manual_translation`, `locked`, `overrides`, override WAV qatorlarini himoyalaydi.
    - Qat’iy tur tekshiruvi: `uz` va `tts_text` faqat `str` (`tts_text=123`, `uz=123`, `bool`/`list`/`dict` rad etiladi).
    - Son va inkor `uz` va `tts_text` ning **HAR IKKISIDA ALOHIDA** tekshiriladi (`uz="Besh kun bormayman."`, `tts_text="Boraman."` kabi zid ma’no va son/inkor yo‘qolishi qat’iy rad etiladi).
    - **Pullik TTS to‘sig‘i:** `process_batch_video` xavfli/review-blocking tarjima yoki kasting ziddiyati bo‘lsa `status="needs_review"` da to‘xtaydi; `handle_auto_shorten` esa rad etilgan yoki `needs_review` (`still_tight`) qatorlarni pullik ElevenLabs TTS ga HECH QACHON yubormaydi (`select_safe_shorten_tts_ids`). Qo‘shimcha avtomatik pullik so‘rov yo‘q.

### 2.2. Tarjima/Qisqartirish prompti, oflayn `TRANSLATION_QUALITY` va `CATCH_ME_REVISIONS.json`
- `_build_translation_prompt` (`studio/server.py`) va `build_auto_shorten_prompt` (`tools/translation_qa.py`) haqiqiy vaqt byudjeti (`available_seconds`, `max_chars`, `max_syllables`, `1.25x`), kontekst (`prev_context`/`next_context`), tabiiy og‘zaki o‘zbekcha, `o'/g'` va `x/h` imlo, kinoya, kasb/rol, takror, raqam (`tts_text` da so‘z bilan), inkor, `sen`/`siz` birxilligi qoidalarini oladi (film misollari kiritilmagan).
- `check_uz_spelling_and_style` (`tools/translation_qa.py`) o‘zbekcha `x/h` xatolari (`hohla*`, `xam`, `xamma*`, `xozir*`, `xech`, `xali`, `xayot*`), inglizcha to‘ldiruvchilar (`uh`/`um`), `tts_text` dagi yozilmagan raqamlar, yo‘qolgan sonlar (`besh yuz -> 500`, `beshlik -> 5`, `"a second"` soxta ogohlantirishisiz) va yo‘qolgan inkor (`-may*`, `-magan*`, `-mab*`, `-mang*`, `yo'q`, `emas`) holatlarini oflayn tekshirib `qa_dub.py` da `TRANSLATION_QUALITY` sifatida chiqaradi.
- `CATCH_ME_REVISIONS.json` da barcha 18 ta `SIG'MADI` va `#9`, `#15`, `#50` (jami 21 ta qator, 0 ta yo‘qotilgan replika) guruhlari (`#25–26`, `#51–53`, `#64–66`) bilan oflayn yozildi va 21/21 qator `check_uz_spelling_and_style` dan **0 ta xato** bilan o‘tdi.

### 2.3. Faol dialogga sezgir dinamik olomon ducking (`tools/reaction_layers.py`, `dub.py`, `tools/qa_dub.py`)
- **Eski holat (aniqlashtirilgan asl sabab):** `dub.py` da `l["placed_start"], l["placed_end"]` avval ham miks tsiklida to‘g‘ri yozilgan edi. Haqiqiy muammo `tools/reaction_layers.py` dagi **butun oynaga qat’iy binary chegara (`np.mean(placed_tts[s0:e0]) > 0.35`)** edi:
  - `< 35%` qisqa kesishuvli oynada (`33.78..34.82` da `120 ms` faol nutq `-27.5 dB`) umuman duck qilinmas (`kept -4.0 dB`),
  - aksincha `> 35%` bo‘lgan oynalarda (hatto `13.98..14.46` kabi asosan jim dum/tanaffus bo‘lsa ham) butun 1 soniyalik oyna `-13.0 dB` ga qo‘pol ravishda tushirib yuborilardi.
- **Yangi holat:**
  - Manba nutqini bloklash (`orig_speech` + `asr_word_mask`) o‘zgarishsiz qat’iy qoladi (inglizcha nutq sizib chiqmaydi).
  - Manual `reaction_edits` / `manual_nonverbal` (`nv_manual`), musiqa/fon (`bg`), SFX (`nv_events`) va bosh dialog (`dialog`) buferlari alohida yuritiladi — dinamik crowd duck faqat auto `possible_crowd` (`nv_crowd`) ga qo‘llanadi.
  - `_compute_dynamic_crowd_duck_frames` haqiqiy render qilingan `dialog` energiyasining **faol nutq qismini** (`d_db > dialog_base_db - 16.0 dB`) jim dumdan ajratadi (`placed_frame` jim dumni sun’iy duck ga majburlamaydi!). 10 ms kadrlarda silliq `25 ms` lookahead, `30 ms` hold, `35 ms` attack / `110 ms` release egri chizig‘i bilan zaruratga qarab `duck_under_dialog_db` (`-9.0 dB`) gacha **BIR MARTA** pasaytiradi (ikki karra duck yo‘q, pumping yo‘q, jim dum va tanaffuslarda muhit saqlanadi).
  - CLI o‘chirish: `--no-dynamic-crowd-duck` (`dub.py` va `tools/preview_reactions.py`).
  - QA dalili: `qa_dub.py` da `dialog_stem.wav` / `active_dialog_overlap_s` asosida `CROWD_OVER_DIALOG` (faqat faol nutq `>= 50 ms` bo‘lganda) va `silent_tail_kept` ajratmasi.

### 2.4. Uzoq fon (`cinema_far`) replikalarida daraja farqini saqlash (`dub.py`, `tools/qa_dub.py`)
- **Muammo:** Olomon va fon tovushlari faqat `nv` qatlamida emas — ASR/TTS dialog replikalarida ham uzoq fon qatorlari bor. `MIX_PRESETS["balanced"]` dagi `min_gain_db = -6.0 dB` chegarasi aslida juda past (`-11 dB` va undan past) `cinema_far` fon replikalarini `-6.0 dB` ga ko‘tarib qo‘yar, natijada bosh nutq bilan kesishganda (masalan Catch Me `#23` `-11.3 dB` → `-6.0 dB`, `#24` `+9.7 dB` bosh nutq ustiga chiqqanda) fon qatori oldingi planga chiqib ketardi.
- **Umumiy yechim (`compute_far_bg_attenuation_db` — filmga bog‘lanmagan):**
  - Faqat **barcha** shartlar birga bajarilganda ishlaydi:
    1. `fx_mode == "cinema_far"` (`cinema_close`, `cinema_room`, `studio`, `thought`, `video`, `pa` ga tegmaydi),
    2. `orig_rel <= -9.5 dB` (asl nutq medianadan kamida 9.5 dB past),
    3. Yaqin/bosh nutq spikeri emas (`share >= 12%`, median `> -5.5 dB`, `far_frac < 45%` bo‘lgan asosiy qahramonlar himoyalangan),
    4. Baqiriq (`shout` / `[shouting]`), shivir (`whisper` / `[whispers]`) va manual (`override WAV`, `manual_delivery_override`, `delivery_plan.manual_override`, `locked`, `manual_fx`, `manual_gain_db`, `gain_db`, `overrides`) qatorlarga **HECH QACHON tegmaydi**,
    5. Sahnada baland bosh nutq konteksti mavjud (`±2.5s` da `>= +6 dB` balandroq boshqa spiker, to‘g‘ridan-to‘g‘ri kesishuv yoki doimiy uzoq-fon spiker) — yakka sokin sahnalarga tegmaydi.
  - Qo‘shimcha pasaytirish silliq va qat’iy chegaralangan: **maksimum `-3.0 dB`** (va hech qachon asl `orig_rel` dan chuqurroq tushmaydi). `fit.json` da `far_bg_extra_db` sifatida qayd etiladi; `qa_dub.py` da nazoratli `cinema_far` pasayishi (`>= -9.2 dB`) uchun soxta `TOO_QUIET` ogohlantirishi berilmaydi.

---

## 3. Catch Me: 18 ta `SIG'MADI` va `#9, #15, #50` — Real vs Taxmin vs Yechilmagan

> **Eslatma:** Quyidagi **Real (mavjud WAV miks)** ustuni `work/catch_me_substitute_v22` dagi mavjud WAV fayllarni `/tmp` nusxada yangi `dub.py` bilan haqiqiy miks qilish natijasidir (0 kredit). **Taxmin (re-TTS kerak)** ustuni esa `CATCH_ME_REVISIONS.json` matni qayta TTS qilinganda kuzatilgan spiker tezligiga proporsional oflayn bahodir (**jonli TTS qilinmagan**).

| ID | Eski holat (`fit.json`) | Yangi **REAL** oflayn miks (mavjud WAV) | `CATCH_ME_REVISIONS.json` taklifi (belgi / bo‘g‘in) | Kalibrlangan taxminiy TTS (`avail` / `cap`) | Holat turi |
| --- | --- | --- | --- | --- | --- |
| `#2` | `SIG'MADI` `+0.15s` (`real`, `1.25x`) | `SIG'MADI` (`sh=+0.01s` — `#1` ustiga kirmadi!) | `"Ha, shunaqami?"` → `"Shunaqami?"` (`14→10`, `5→4`) | `1.43s → ~1.08s` (`0.92s` / `1.46s`) | **Taxmin** (re-TTS kerak) |
| `#5` | `SIG'MADI` `+0.01s` (`<=20ms`, `1.25x`) | **`atempo` (`1.234x`, `sh=+0.27s`, SIG‘DI)** | `"Otangni ko'ri."` → `"Voy Xudoyim!"` (`14→12`, `5→4`) | `1.94s → ~1.61s` (`1.30s` / `1.94s`) | **Real yechilgan** (+ ma’no tuzatish uchun re-TTS) |
| `#13` | `SIG'MADI` `+0.46s` (`real`, `1.25x`) | `SIG'MADI` `+0.457s` (`real_overrun`) | `"Joyiga o'tir."` → `"Joyiga o't!"` (`13→11`, `5→4`) | `1.02s → ~0.84s` (`0.48s` / `0.91s`) | **Yechilmagan / `needs_review`** (`0.48s` oyna juda tor) |
| `#14` | `SIG'MADI` `+0.43s` (`pushed -0.45s`) | `SIG'MADI` `+0.425s` (`pushed_by_prev`) | `"O'tir joyingga."` → `"Joyiga o'tir!"` (`15→13`, `5→5`) | `1.09s → ~1.01s` (`1.04s` / `1.35s`) | **Yechilmagan / `needs_review`** (`#13` surilishiga bog‘liq) |
| `#20` | `SIG'MADI` `+0.01s` (`<=20ms`, `1.25x`) | **`atempo` (`1.231x`, `sh=+0.02s`, SIG‘DI)** | `"Bunday qila olmaysan-"` → `"Bunday qilolmaysan..."` (`20→18`, `7→6`) | `1.42s → ~1.25s` (`1.30s` / `1.94s`) | **Real yechilgan** (+ ixcham re-TTS varianti) |
| `#21` | `SIG'MADI` `+0.10s` (`real`, `1.25x`) | `SIG'MADI` `+0.349s` (`real_overrun`, `sh=0.00` — `#20` bir xil ovoz to‘qnashuvini oldini oldi!) | `"Eh, juda sekinsan."` → `"Eh, sekinsan."` (`18→13`, `6→4`) | `2.00s → ~1.39s` (`1.26s` / `1.89s`) | **Taxmin** (re-TTS + `speaker_2`/`speaker_3` kasting ajratilishi) |
| `#22` | `SIG'MADI` `+0.65s` (`pushed -0.07s`) | `SIG'MADI` `+0.895s` (`pushed_by_prev -0.32s`) | `"Haddan tashqari sekin."` → `"Juda sekinsan!"` (`22→14`, `7→5`) | `1.52s → ~1.02s` (`0.84s` / `1.36s`) | **Yechilmagan / `needs_review`** (`#21` ga bog‘liq, `0.84s` tor) |
| `#23` | `SIG'MADI` `+0.27s` (`pushed -0.62s`) | `SIG'MADI` `+0.408s` (`pushed_by_prev -0.75s`) | `uz`: `"Mana, mana, mana."`, `tts`: `"Mana mana mana."` (`17→15`) | `2.15s → ~2.01s` (`2.07s` / `2.90s`) | **Taxmin** (`#22` surilishi ketgach re-TTS bilan sig‘adi) |
| `#25` | `SIG'MADI` `+0.00s` (`<=20ms`, `1.25x`) | **`atempo` (`1.223x`, `sh=+0.16s`, SIG‘DI)** | `#25–26` guruh: `"Ismim janob"` → `"Men janob"` + `#26 "Abanyalman."` (`11→9`, `4→3`; birlashganda `"Men janob Abanyalman."`) | `1.15s → ~0.91s` (`0.78s` / `1.29s`) | **Real yechilgan** (+ tabiiy juftlik uchun re-TTS / yangi ASR birlashuvi) |
| `#30` | `SIG'MADI` `+0.98s` (`real`, `sh=+0.25`) | `SIG'MADI` **`+0.828s`** (`sh=+0.40s`, `-0.15s` yengillashdi) | `"Kechirasizlar, agar yana so'rashga majbur qilsangiz, butun sinfni yozib qo'yaman."` → `"Kechirasiz, yana so'rasam, butun sinf ustidan shikoyat qilaman."` (`81→63`, `26→21`) | `4.88s → ~3.86s` (`3.28s` / `4.41s`) | **Qisman real + Taxmin** (`write up` = shikoyat qilish, re-TTS kerak) |
| `#44` | `SIG'MADI` `+0.09s` (`real`, `1.25x`) | `SIG'MADI` `+0.093s` (`real_overrun`) | `"Kechirasiz, nega o'qimayapsiz?"` → `"Uzr, nega o'qimayapsiz?"` (`30→23`, `11→8`) | `2.15s → ~1.61s` (`1.89s` / `2.67s`) | **Taxmin** (`siz` saqlandi, re-TTS kerak) |
| `#49` | `SIG'MADI` `+0.14s` (`real`, `1.25x`) | `SIG'MADI` `+0.136s` (`real_overrun`) | `"Ahmoqlik."` → `"Safsata!"` (`9→8`, `3→3`) | `0.93s → ~0.87s` (`0.62s` / `0.80s`) | **Yechilmagan / `needs_review`** (`0.62s` oyna zich) |
| `#51` | `SIG'MADI` `+0.11s` (`real`, `1.25x`) | `SIG'MADI` (`sh=0.00s` — `#50` ustiga kirmadi!) | `#51–53` guruh: `"Janob"` (`0.20s` oyna — eski ID buzilmaydi) | `0.55s` (`0.20s` / `0.56s`) | **Yechilmagan (`legacy ID`)** — yangi ASR `#51+#52+#53` birlashuvida yechiladi |
| `#52` | `SIG'MADI` `+0.18s` (`pushed -0.10s`) | `SIG'MADI` (`pushed_by_prev -0.23s`) | `#51–53` guruh: `"va xonim"` (`0.60s` oyna) | `0.84s` (`0.60s` / `0.77s`) | **Yechilmagan (`legacy ID`)** — yangi ASR `#51+#52+#53` birlashuvida yechiladi |
| `#64` | `SIG'MADI` `+0.64s` (`real`, `sh=+0.25`) | `SIG'MADI` **`+0.486s`** (`sh=+0.40s`, `-0.15s` yengillashdi) | `#64–66` guruh: `"Devenport xonim..."` → `"Devenport xonim,"` (`18→16`, `5→5`) | `1.21s → ~1.14s` (`0.24s` / `0.61s`) | **Yechilmagan / `needs_review` (`legacy ID`)** — o‘zbekcha murojaat tartibi saqlangan, yangi ASR da `#64+#65` birlashadi |
| `#65` | `SIG'MADI` `+1.54s` (`pushed -0.63s`) | `SIG'MADI` **`+1.391s`** (`pushed -0.48s`) | `#64–66` guruh: `"Bugun beshinchi va oltinchi darsdan ozodman, mana xat."` (`77→54`, `24→17`) | `4.40s → ~3.10s` (`3.14s` / `3.95s`) | **Taxmin** (re-TTS kerak; `bugun`, `beshinchi va oltinchi dars`, `ozodman`, `xat` saqlangan) |
| `#66` | `SIG'MADI` `+1.16s` (`pushed -0.75s`) | `SIG'MADI` `+1.158s` (`pushed -0.75s`) | `#64–66` guruh: `"Shifokor huzuriga borish kerak."` → `"Shifokorga boraman."` (`31→19`, `11→7`) | `1.82s → ~1.13s` (`1.28s` / `1.70s`) | **Taxmin** (re-TTS kerak; `shifokor` saqlangan) |
| `#78` | `SIG'MADI` `+0.02s` (`<=20ms`, `1.25x`) | `SIG'MADI` `+0.021s` (`real_overrun`, `#77` dan `0.01s` joy) | `"Ha, lekin qog'ozda buk izi yo'q-ku."` → `"Ha, lekin qog'oz buklanmagan-ku."` (`35→32`, `11→10`) | `2.90s → ~2.64s` (`2.36s` / `3.26s`) | **Taxmin** (re-TTS kerak; inkor va ma’no saqlangan) |
| *Qo‘sh. `#11`* | *Eski `atempo` (`sh=+0.17` — `#10` bilan cross-overlap yaratgan!)* | *`SIG'MADI` `+0.182s` (`sh=+0.01` — `#10/#11` ovoz to‘qnashuvini bartaraf etdi!)* | *Kasting tuzatilgach (`speaker_2` ≠ `speaker_3`) xavfsiz surila oladi* | *—* | **Real himoya** (`cross_pairs`: `6 → 5`) |
| *Qo‘sh. `#9`* | `sig'di` (kasb xatosi) | `sig'di` | `"Ha, yangi o'qituvchiga o'xshaydi."` → `"Ha, o'rinbosar o'qituvchiga o'xshaydi."` | `2.38s → ~2.77s` (`2.59s` / `3.55s`) | **Taxmin** (`o'rinbosar` tiklandi, re-TTS kerak) |
| *Qo‘sh. `#15`* | `sig'di` (imlo xatosi) | `sig'di` | `"Hohlamayman."` → `"Xohlamayman."` | `0.93s → ~0.93s` (`1.94s` / `2.74s`) | **Taxmin** (`x/h` imlo tuzatildi, re-TTS kerak) |
| *Qo‘sh. `#50`* | `sig'di` (ma’no/inkor xatosi) | `sig'di` | `"Baribir ularga tupurgan."` → `"Ishoning, ular parvo qilmaydi."` | `1.68s → ~1.99s` (`2.21s` / `2.99s`) | **Taxmin** (to‘g‘ri ega va inkor tiklandi, re-TTS kerak) |

**Qisqa xulosa (18 ta eski `SIG'MADI` bo‘yicha):**
- **Real oflayn miksda (0 kredit, mavjud WAV) hal bo‘lgan:** **3 ta** (`#5`, `#20`, `#25`; `zero_or_20ms`: `4 → 0`), shuningdek `#30` va `#64` ning ortishi `0.15s` ga kamaydi, `#10/#11` cross-voice to‘qnashuvi yo‘qoldi (`voice_overlaps`: `8 → 7`). Eski kolliziyali `voices.json` da `#11` halol `SIG'MADI` ko‘rsatgani uchun umumiy `SIG'MADI` `18 → 16` bo‘ldi.
- **Taxminiy yechim (re-TTS bilan sig‘ishi kutilayotgan):** **8 ta** (`#2`, `#21`, `#23`, `#30`, `#44`, `#65`, `#66`, `#78`, barchasi `needs_review=false` + `#9`, `#15`, `#50`).
- **Yechilmagan / `needs_review` (eski ID da fizik tor oyna yoki kaskadga bog‘liq):** **7 ta** (`#13`, `#14`, `#22`, `#49`, `#51`, `#52`, `#64`). Yangi ASR birlashuvi (`prepare_from_asr` + `clean_and_merge_utts_v2`) `catch_me_substitute_v22/02_asr/scribe.json` da **`82 → 76` qator** berib, `#25–26`, `#51–53`, `#54–55`, `#59–60` va `#64–65` ning barchasini (5/5 unvon bo‘linishini) avtomatik birlashtirdi!

---

## 4. Catch Me Olomon Ducking va Uzoq Fon Darajasi — Real oflayn o‘lchovlar (44.1 kHz stemlar)

### 4.1. Auto-crowd (`nv_crowd`): faol nutq vs jim dum

| Oyna (s) | Tegayotgan qatorlar (`active_dialog_s`) | Eski (`reactions_report.json`) | Yangi **REAL** (`--dynamic-crowd-duck`) | Izoh |
| --- | --- | --- | --- | --- |
| `[33.78..34.82]` | `#18` (**`0.120s` faol nutq**, `-27.5 dB`) | `kept` (`-4.0 dB`) — **CROWD_OVER_DIALOG** | **`ducked`** (`gain=-5.1 dB`, `max_d=-7.11 dB`, `mean_d=-1.08 dB`, `pause_d=-0.71 dB`) | Faqat 120 ms faol nutq ustida silliq duck, tanaffus saqlandi |
| `[30.08..31.12]` | `#14`, `#15` (`0.000s` faol nutq — **jim dum**) | `kept` (`-4.0 dB`) | **`kept`** (`gain=-4.2 dB`, `mean_d=-0.17 dB`, `pause_d=-0.17 dB`) | Jim dumda ortiqcha duck qilinmadi (`silent_tail_kept`) |
| `[44.82..45.62]` | `#26` (`0.010s` chet — **jim dum**) | `kept` (`-4.0 dB`) | **`kept`** (`gain=-4.4 dB`, `mean_d=-0.41 dB`, `pause_d=-0.39 dB`) | Jim dumda ortiqcha duck qilinmadi (`silent_tail_kept`) |
| `[13.98..14.46]` | `#5` (`0.020s` chet — jim dum) | `ducked` (`-13.0 dB`, butun oyna kesilgan!) | **`kept`** (`gain=-4.1 dB`, `mean_d=-0.10 dB`) | Avvalgi qo‘pol `>35%` qat’iy duck dan qutqarildi |
| 10 ta sof tanaffus oynasi (`0.08..19.54`) | Yo‘q (`0.000s`) | `kept` (`-4.0 dB`) | **`kept`** (`gain=-4.0 dB`, `mean_d` `0.00..-0.01 dB`) | Tanaffus muhiti to‘liq saqlandi |
| 9 ta faol dialog oynasi (`2.20..42.24`) | `0.24..0.80s` faol nutq | `ducked` (`-13.0 dB`, statik) | **`ducked`** (`gain=-5.9..-9.1 dB`, `max_d <= -9.0 dB`) | Faol nutqda silliq duck, pauzada muhit qaytadi (ikki karra duck yo‘q) |

- **QA dalili:** `CROWD_OVER_DIALOG`: eski / `--no-dynamic-crowd-duck` = **`1`** (`33.78`, `active_dialog_s=0.12s`, `30.08` va `44.82` esa `silent_tail_kept`) → yangi `--dynamic-crowd-duck` = **`0`** (`dynamic_ducked=10`, `kept=13`, `max_duck_db=-9.0 dB`).

### 4.2. Uzoq fon (`cinema_far`) dialog darajasi (`<= 3.0 dB` qo‘shimcha himoya)

| Loyiha | O‘zgargan `cinema_far` qatorlar (faqat asl juda past + uzoq fon) | Eski → Yangi `gain_rel_db` (`far_bg_extra_db`) | Himoyalangan qatorlar (0.00 dB) |
| --- | --- | --- | --- |
| `catch_me_substitute_v22` | **`#20`** (`speaker_3`, `orig_rel=-10.9 dB`), **`#23`** (`speaker_2`, `orig_rel=-11.3 dB`, `#24` `+9.7 dB` bosh nutq ustiga chiqadi) | `#20`: `-6.0 → -8.7 dB` (`-2.67 dB`); `#23`: `-6.0 → -8.9 dB` (`-2.93 dB`) | Qolgan barcha **80 qator**: yaqin/bosh nutq (`#24` `+4.5 dB`), bosh qahramon sokin qatorlari (`#71`, `#79`, `#81`, `#82`), shivir (`#69`, `#80`), baqiriq, manual (`TOO_QUIET = 0`) |
| `demo` | 7 ta uzoq olomon qatori (`#10`, `#15`, `#16`, `#19`, `#20`, `#85`, `#86`) | `-6.0 → -7.56..-9.00 dB` (`-1.56..-3.00 dB`) | Bosh qahramonlar (`speaker_2`, `speaker_4`, `speaker_9`), yaqin nutq va sokin yakkaxon qatorlar |
| `panda` | `0` ta | O‘zgarmadi | Barcha 5 ta bosh personaj to‘liq himoyalandi |
| `rome` | `0` ta | O‘zgarmadi | Barcha personajlar to‘liq himoyalandi |

---

## 5. Ko‘p filmli oflayn tekshiruv (`catch_me_substitute_v22`, `demo`, `panda`, `rome`)

Barcha 4 ta loyihada `/tmp` nusxada real `dub.stage_mix` (mavjud WAV, 0 kredit) + `qa_dub.run_director_qa` + yangi ASR honorific tekshiruvi yuritildi:

| Loyiha | Eski `SIG'MADI` (`<=20ms / real / pushed`) | Yangi `/tmp` `SIG'MADI` (`<=20ms / real / pushed`) | `voice_overlaps` (eski → yangi) | `CROWD_OVER_DIALOG` (eski → yangi) | `TRANSLATION_QUALITY` | Yangi ASR qatorlar (unvon birlashuv) |
| --- | --- | --- | --- | --- | ---: | --- |
| `catch_me_substitute_v22` | `18` (`4 / 8 / 6`) | **`16`** (`0 / 10 / 6`) | `8 → 7` (`cross 6 → 5`) | **`1 → 0`** (`33.78`, `30.08/44.82` jim dum) | `6` (`#15`, `#36`, `#39`, `#50`, `#59`, `#79`) | `82 → 76` (**5 ta** unvon birlashuvi) |
| `demo` | `20` (`0 / 11 / 9`) | **`18`** (`0 / 10 / 8`) | `14 → 14` | `0 → 0` | `1` (`#66`) | `87 → 79` (`0`) |
| `panda` | `17` (`0 / 9 / 8`) | **`16`** (`0 / 10 / 6`) | `1 → 1` | `0 → 0` | `5` (`#25`, `#33`, `#83`, `#98`, `#132`) | `170 → 165` (`0`) |
| `rome` | `5` (`0 / 3 / 2`) | `6` (`1 / 4 / 1`) * | `0 → 0` | `0 → 0` | `0` | `47 → 50` (`0`) |

> \* **`rome` (`5 → 6`) halol izohi:** Eski `work/rome/mix/elevenlabs/fit.json` avvalgi versiyada yasalgan bo‘lib, `#36` (`speaker_0`) ga keyingi `#37` (`speaker_0`) chegarasini kesib o‘tuvchi `0.43s` oyna bergan va `#37` ni `-0.07s` surgan edi; yangi `dub.py` `#36` ni `next_same_start - 0.04` (`0.36s`) da qat’iy himoyalab `#37` surilishini `-0.01s` ga tushirdi (`#36` halol `SIG'MADI`), `#34` esa `0.05s` dan `<= 0.02s` (`zero_or_20ms`) ga kamaydi va `#47` `+0.26s` oldinga surilib `#48/#49` kaskadini yengillashtirdi (`0` voice overlap).

---

## 6. Oflayn regression test natijalari

Ishga tushirilgan buyruq:
```bash
DUB_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools:. \
  ../anime-dub/envs/core/bin/python -m unittest discover -s tests -v
```

- **Natija:** **`Ran 69 tests in 10.410s — OK`** (50 ta avvalgi test + 19 ta yangi test `tests/test_timing_translation_crowd.py` — barchasi 100% muvaffaqiyatli).
- **Sandbox eslatmasi:** Yangi 19 ta testning barchasi 100% standart sandbox ichida (`19/19 OK`) o‘tadi; mavjud 2 ta `aiohttp TestServer` (`127.0.0.1`) testi uchun to‘liq suite `DUB_OFFLINE=1 HF_HUB_OFFLINE=1` faol holatda loopback ruxsati bilan yuritildi (`69/69 OK`).
- **Yangi test qamrovi (`tests/test_timing_translation_crowd.py`):**
  1. Bir spikerli `Mr.`/`Mrs.`/`Dr.` unvon birlashuvi + boshqa spiker, `scene_cuts`, `gap > 0.65s`, mustaqil qisqa javob himoyalari (`clean_and_merge_utts_v2` va `prepare_from_asr`).
  2. `compute_line_timing_budget` (`1.25x`, qo‘shnilar, `o'/g'` bo‘g‘in sanash, `fit_row` kalibratsiyasi).
  3. `dub.stage_mix` + `stage_check` + `qa_dub.run_director_qa`: `safe_floor = max(floor_sv, floor_any)` (`max_pre <= 0.25` da ham boshqa ovozga yangi kesishuv yaratmaslik!), `<= 0.40s` oldinga surish va `<= 0.35s` orqa bo‘sh sukut bilan sig‘dirish (`<= 1.25x`), hamda `zero_or_20ms` (`<= 0.02s` aniq chegara), `real_overrun`, `pushed_by_prev` halol tasnifi.
  4. `_build_translation_prompt`, `_parse_translation_llm_payload`, `prepare_auto_shorten_payload` (`manual_translation`, `locked`, `overrides`, override WAV himoyasi), `apply_auto_shorten_results` / `validate_shorten_candidates` (begona ID, dublikat ID, `tts_text=123`/`uz=123` tur xatolari, `uz="Besh kun bormayman."` vs `tts_text="Boraman."` zid ma’no va alohida son/inkor yo‘qolishi, bo‘sh, uzunroq, `x/h` imlo, raqamli `tts_text` rad etish + `needs_review`).
  5. `collect_batch_tts_review_blockers` va `select_safe_shorten_tts_ids`: xavfli/review talab qilgan batch va shorten javoblari pullik TTS ga ketmasligi isbotlandi.
  6. `extract_layered_reactions`: manba inglizcha nutq `< 1e-5` bloklangan, manual keep bit-ma-bit bir xil, manual mute `0.0`, faol dialog ostida silliq dinamik duck (pumping va ikki karra duck yo‘q), **jim dumda ortiqcha duck qilmaslik (`silent_tail_kept`)**, tanaffusda muhit saqlanishi, `dynamic_crowd_duck=False` va `CROWD_OVER_DIALOG` QA tekshiruvi.
  7. `compute_far_bg_attenuation_db` va `stage_mix` uzoq fon daraja himoyasi: `cinema_far` + `orig_rel <= -9.5 dB` fon qatorida max `-3.0 dB` qo‘shimcha pasaytirish, `cinema_close`/`cinema_room`, bosh spiker, baqiriq, shivir va manual qatorlarga `0.0 dB` himoya, `TOO_QUIET` soxta ogohlantirishisiz.
  8. `CATCH_ME_REVISIONS.json` to‘liqligi (`21` qator, `0` dublikat, `0` yo‘qolgan replika, `#5/#9/#15/#25–26/#30/#44/#50/#64–66` talablari, `check_uz_spelling_and_style == []`).

---

## 7. Sinovdan o‘tmagan funksiyalar va cheklovlar (ochiq bayonot)

1. **Jonli API / TTS / LLM sinovi bajarilmagan:** `translate_lines_auto`, `handle_auto_shorten` ning Gemini/OpenAI/Claude HTTP chaqiruvlari va ElevenLabs orqali `CATCH_ME_REVISIONS.json` ni haqiqiy qayta sintez qilish oflayn cheklov sababli sinovdan o‘tkazilmadi.
2. **Jonli quloq bilan tinglash (A/B eshitish):** Catch Me va boshqa filmlardagi dinamik crowd ducking faqat raqamli RMS/dB/envelope va QA metrikalari bo‘yicha tasdiqlandi; yakuniy ijodiy tasdiq uchun `preview_reactions.py` orqali jonli tinglov tavsiya etiladi.
3. **Eski loyihadagi bo‘lingan ASR ID lari:** Catch Me dagi `#51` (`0.18s`), `#52` (`0.32s`) va `#64` (`0.22s`) eski ID larni buzmaslik sharti tufayli alohida qator sifatida jismonan torligicha qoladi (`needs_review=True`); to‘liq yechim faqat yangi ASR (`reanalyze_from_asr` / yangi batch) birlashuvida ishlaydi.
4. **Mavjud `voices.json` kolliziyasi:** `work/catch_me_substitute_v22/voices.json` ga yozilmagani uchun `#11` va `#21` eski kolliziyali ovoz xaritasida `#10`/`#20` ga tegmaslik uchun oldinga surilmadi; yangi kasting bilan `speaker_2` ≠ `speaker_3` bo‘lganda bu cheklov ham yechiladi.

AUDIT_DONE
