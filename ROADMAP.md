# UzDub — Kelajakdagi Rivojlantirish Rejasi (Roadmap)

Ushbu hujjat *Kung Fu Panda* va *Spider-Man (Peter Parker)* real dublyaj sinovlari hamda texnik auditlar asosida aniqlangan, kelajakda qo‘shilishi va takomillashtirilishi kerak bo‘lgan barcha funksiyalar ro‘yxatini jamlaydi.

---

## 0. Joriy baza (Allaqachon bajarilgan)

- **Montaj Studio (`/editor`):** ko‘p klipli video/audio timeline, 30 ta CapCut `xfade` o‘tishlari, Demucs SFX ajratish, `.srt`/`.vtt` yuklash, jins-xavfsiz kasting, `Avto (AI)` emotsiya.
- **Kasting:** 2-qatlamli avto-kasting (`f0_p25` akustika + Gemini 2.5 Flash Visual Casting), CAM++ (`campplus.onnx`) spiker embeddinglari, **Voice Lock (`🔒`)**, bosh qahramon ustuvorligi, `male_deep` himoyasi.
- **Audio & Miks:** **Balanced Cinema** (`-6.0 dB` chegara, `dynamics=0.62`), per-line deterministik `seed`, `tts_speed × atempo` cheklovi, `orig_start`/`orig_end`, `cinema_far` da `[softly]` tozalash, `auto_keep_reactions` (`-28 dB`, max `1.25s`).
- **ASR & QA:** `scribe_v3`, cho‘zilgan/nol ASR vaqtlari va bo‘lingan fragmentlarni tozalash, batchlararo tarjima lug‘ati (`glossary`), 14-mezonli **Rejissyor Avto-QA** paneli.

---

## 1. P0 — Bajarilgan tezkor tuzatishlar (Done ✅)

- ✅ **`voice_bank.json` massiv formati (`voices: [...]`):** `auto_cast.py`, `server.py` va `editor_api.py` da ko‘p ovozli massiv qo‘llab-quvvatlandi va `male_deep` cheklovi barcha `alt_voice_id` yo‘llariga ham tatbiq etildi.
- ✅ **Ketma-ket qisqa gaplar himoyasi (`_clean_and_merge_utts`):** `"No!" (1.00–1.10)` + `"Stop!" (1.11–2.00)` kabi ustma-ust tushmagan ketma-ket gaplar saqlanadi; faqat bir nuqtadagi `0.00s` olomon dublikatlari yig‘iladi.
- ✅ **Savol (`?`) va `[angry]` filtri muvofiqlashtirildi:** `_compute_delivery_hints` va `_sanitize_emotion_tags` yagona `6.5 dB` chegarasiga keltirildi; savolda `[angry] [shouting]` ikkalasi ham tozalanadi.

*(Keyingi qadam P0 dan qolgan nozik ish: `#14 "Why did you take it from him?"` kabi baland savollarda F0 intonatsiya/kontekst asosida savol ohangini aniqlash.)*

---

## 2. P1 — UzBank Ovoz Bazasini Kengaytirish (7 → 12–24 ta noyob ovoz)

**Yozuv standarti (ElevenLabs IVC):** 1,5–2,5 daqiqa toza 48 kHz studiya nutqi (exosiz, fon musiqasiz, tabiiy ravon ijro; `auto_cast.py --build-bank` da `max_sec` ni `135s` ga oshirish).

### Birinchi navbatda qo‘shiladigan 7 ta ovoz:
1. **Yosh, yengil erkak (17–24 yosh)** — Peter Parker, asosiy yosh bosh qahramon (`male_young` asosiy).
2. **Yosh, biroz dag‘al erkak (19–27 yosh)** — Flash Thompson, bezori, raqib.
3. **Yosh, quvnoq/komedik erkak (18–25 yosh)** — do‘stlar, hazilkash personajlar.
4. **Past tembrli, vazmin ayol** — jiddiy ayol qahramonlar (Tigress, jangchi, rahbar).
5. **Yosh, tabiiy qiz** — maktab/talaba qizlar, yosh qahramonlar.
6. **Keksa ayol** — ona, buvi, keksa personajlar.
7. **Keksa erkak** — ustoz, qariya (79 Hz `male_deep` dan tabiiyroq va uzunroq 2 daqiqalik namuna).

**Uzoq muddatli maqsad:** 24 ta noyob ovoz (3 yosh yigit, 3 o‘rta erkak, 2 bass erkak, 2 qariya erkak, 3 yosh ayol, 3 o‘rta ayol, 2 keksa ayol, 3 bola, 3 xarakterli/komedik).

---

## 3. P2 — ASR Qayta Sinxronizatsiya, Olomon Rejimi va Reaksiya Filtri

1. **Nol / siljigan ASR vaqtlarini `±5s` oynada qayta aniqlash:**
   - `#75 "How'd he do that?"` (`275.64 → 275.66`, aslida `280.0s`) kabi buzilgan segmentlarni shunchaki `end` ni cho‘zmasdan, `±5s` audio oynada mahalliy Whisper/VAD bilan qayta tekshirib **haqiqiy boshlanish vaqtini** topish.

2. **Crowd Dialogue (Olomon sahnalari) alohida qatlami:**
   - Ko‘pchilik bir vaqtning o‘zida gapiradigan sahnalarni (sport zali, bozor, jang maydoni) avtomatik aniqlash:
     - **Asosiy personajlar:** to‘liq, ravshan, old planda dublyaj.
     - **Ikkinchi darajali / olomon chaqiriqlari:** qisqa tarjima, bir nechta turli ovozlar, pastroq va uzoqroq fon miksi.
     - **Kulgi va shovqin reaksiyalari:** originaldan toza saqlash.

3. **Nutq vs Noverbal Reaksiya ajratuvchi filtr (`auto_keep_reactions`):**
   - Hozirgi `1.25s` va `-28 dB` chegarasi uzun inglizcha gaplarni to‘sadi, lekin `< 1.25s` inglizcha `Hey!`, `Stop!`, `Come on!` so‘zlari qaytib qolishi va `> 1.25s` haqiqiy kulgilar kesilib ketishi mumkin.
   - **Yechim:** qayta qo‘shiladigan har bir audio bo‘lagini yengil mahalliy nutq/so‘z detektori (Whisper tiny / VAD speech classifier) orqali tekshirish — tushunarli so‘z bo‘lsa qo‘shmaslik (yoki QA ga chiqarish), faqat noverbal kulgi/nafas/zarba bo‘lsa miksga qo‘shish.

---

## 4. P3 — Intelligent Casting & Active Speaker (Lip-Sync)

1. **Vision qamrovini kengaytirish (`auto_cast.py`):**
   - `target_spks[:15]` cheklovini 20+ spikerli olomon videolarida barcha faol spikerlarni qamrab oladigan qilib kengaytirish (yoki qisqa spikerlarni ikkinchi yengil batchda yuborish).
   - `0.8s` dan qisqa replikalarda ham kontekst kadrlari (`-0.3s`, `mid`, `+0.3s`) olish.

2. **Og‘iz harakati (Active Speaker Detection / Lip-Sync) va kadr orti (Off-Screen) aniqlash:**
   - Bitta kadrda bir nechta yuz bo‘lganda yoki tinglovchi (reaction shot) ko‘ringanda (`#84` da 3 kadrdan 2 tasida Peter ko‘ringan), og‘iz harakati bo‘yicha aynan **kim gapirayotganini** aniqlash.

3. **`speaker_id` dan mustaqil `character_id` va ikki bosqichli jins tekshiruvi:**
   - Gemini `high` ishonch bilan xato qilgan holatlarni (`speaker_20` → erkakka ayol ovozi) CAM++ embedding + akustik registr + dialog murojaati (`"Peter, that was amazing"`) bilan mustaqil qayta tekshirish.
   - Bitta Scribe spikeri ichiga aralashgan bir nechta personajlarni (`Classify by DOMINANT character` cheklovidan chiqib) alohida `character_id` larga ajratish.

---

## 5. P4 — TTS After-Check (Generatsiyadan keyingi avtomatik nazorat)

ElevenLabs qaytargan har bir WAV faylni miksga yuborishdan **OLDIN** avtomatik tekshirish:
- **Pichirlash / nafas tekshiruvi:** `[softly]`/`[calm]` yuborilganda audio haddan tashqari nafasli (voicing ratio past) chiqmadimi?
- **Ortiqcha baqiriq tekshiruvi:** tinch replikada keskin RMS/F0 sakrashi yo‘qmi?
- **Davomiylik tekshiruvi:** TTS uzunligi oynaga sig‘adimi? Sig‘masa avtomatik qisqartirib qayta generatsiya qilish.
- **Tembr / ovoz tekshiruvi (CAM++):** generatsiya qilingan ovoz tanlangan UzBank namunasi bilan mosmi?
- **Talaffuz tekshiruvi (mahalliy Whisper STT):** so‘z yoki raqam tushib qolmadimi?
- Faqat nuqsonli chiqqan qatorlarni avtomatik (yoki 1 tugma bilan) qayta generatsiya qilish — kreditni tejaydi.

---

## 6. P5 — Professional O‘zbekcha Tarjima va Emotsiya Rejissyori

1. **2-bosqichli adabiy/jonli dialog tahriri:**
   - 1-bosqich: aniq ma’no, lug‘at (`glossary`), vaqt budjeti.
   - 2-bosqich: so‘zma-so‘z tarjimalarni tirik o‘zbekcha kino tiliga o‘tkazish (*"Rad etildi!" → "O‘tmadi!"*, *"Senga tegishni istamayman" → "Urishmoqchi emasman"*, *"Orqangni poylasang yaxshi bo‘ladi" → "Ehtiyot bo‘l!"*).
   - Bo‘g‘inlar soni va har bir UzBank ovozining individual gapirish tezligi (`cps`) asosida vaqt budjetini hisoblash.

2. **Emotsiya turi va kuchini alohida boshqarish (`Emotion Director`):**
   - Har replika uchun strukturalangan profil: `{"emotion": "sad", "intensity": 0.35, "delivery": "calm", "volume": "normal", "confidence": 0.89}`.
   - Ketma-ket dialoglarning hissiy o‘tishini (rivojlanishini) nazorat qilish.
   - Har bir UzBank ovozi uchun individual `stability` va `speed` kalibratsiyasi.

3. **Avtomatik QA’da to‘liq STT (ixtiyoriy fon rejimi):**
   - Tezkor 1-soniyalik Rejissyor QA’dan keyin fon rejimida mahalliy `rubaistt_v2_medium` STT tekshiruvini ham avtomatik ishga tushirish imkoniyati.

---

## 7. Doimiy Sinov Benchmarki — *Spider-Man (Peter Parker)*

Kelajakdagi barcha yaxshilanishlarni bir xil sharoitda solishtirish uchun `Peter_Parker_DESTROYS_His_Bullies_Best_Scenes_Andrew_Garfiel_5Alxu8yUzY8.mp4` videosi asosiy benchmark sifatida saqlanadi (eski versiyani o‘chirmasdan, yangisini alohida loyiha qilib solishtirish).

### 13 ta nazorat nuqtasi:
- `00:38–00:55` — uzoq/sport zali gaplarida keraksiz pichirlash yo‘qolgani
- `00:47` — Peterning oddiy savoli (`Why did you take it from him?`) baqiriqqa aylanmagani
- `01:15–01:24` — Peterning ovozi yoshiga mosligi (`male_young`)
- `01:27–01:39` — basketbol olomon sahnasida ustma-ust bass ovozlar yo‘qolgani
- `02:11` — uzoqdagi oddiy suhbat pichirlashga aylanmagani
- `02:40` — *"Ko‘rishguncha"* tabiiy chiqqani
- `03:25–03:29` — *"Buni ko‘rdingmi?"* 3 ga bo‘linmasdan 1 ta gap bo‘lgani
- `03:29` — *"Parker?"* baqiriqqa aylanmagani
- `04:35–04:41` — inglizcha *"How'd he do that?"* qaytib qolmagani va to‘g‘ri vaqtda chiqqani
- `04:43` — *"Qaysi biri?"* oddiy savol bo‘lgani
- `05:02` — *"O‘rningdan tur!"* pichirlamasdan aniq chaqiriq chiqqani
- `05:08` — yigitning *"Piter, bu juda zo‘r edi!"* gapi erkak ovozida chiqqani
- `05:17` — *"Piter!"* chaqirig‘i erkak ovozida chiqqani

### Sifat maqsadlari:
- **Rejissyor QA balli:** `34/100` → **`80+ / 100`**
- **Vaqtiga sig‘magan gaplar (`SIG'MADI`):** `20` → **`< 5`**
- **O‘z ustidan gapirish (`SELF_OVERLAP`):** `10` → **`0`**
- **Nol/juda qisqa ASR vaqti (`ZERO_DURATION`):** `8` → **`0`**
- **Uzoqdagi pichirlash (`SOFT_FAR_WHISPER`):** `20` → **`0`**
- **Bo‘lingan fragmentlar (`FRAGMENT_SPLIT`):** `5` → **`0`**
- **Tasdiqlangan erkak-ayol almashishi:** `2` → **`0`**
- **Umumiy balandlik / True Peak:** `-16.0 LUFS` / `<= -1.0 dBTP` (saqlanadi)
