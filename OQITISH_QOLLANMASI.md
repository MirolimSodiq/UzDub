# 🎙️ Mutolaa Audio Kitoblaridan Model O'qitish (Fine-Tuning) Qo'llanmasi

Ushbu qo'llanma **Mutolaa** studiya audio kitoblari orqali **F5-TTS (Flow Matching Voice Cloning)** modelini sof o'zbek tiliga o'qitish va dublyajda tabiiy o'zbekcha talaffuzga ega bo'lish yo'lini to'liq tushuntiradi.

---

## 📌 Muammo va Yechim

* **Muammo:** ElevenLabs yoki boshqa xorijiy TTS modellari o'zbek tilidagi so'zlarni mexanik, xorijiy aksent bilan o'qiydi (masalan: *"buni"*, *"seni"* deb so'zma-so'z o'qiydi, jonli o'zbek tilidagi *"bu'nn"*, *"se'nn"* talaffuzini qila olmaydi).
* **Yechim:** Mutolaa loyihasining professional diktorlari (Muslima Murodova, Elbek Mirzohidov va b.) tomonidan o'qilgan kitoblar orqali zamonaviy open-source ovoz modelini (F5-TTS) o'qitamiz. Natijada model o'zbek tilining barcha jonli fonetik xususiyatlarini o'rganadi va har qanday personaj ovozida sof o'zbekcha gapiradi!

---

## 🛠️ 1. Avtomatlashtirilgan Dataset Konveyeri (`build_dataset.py`)

Biz yaratgan konveyer quyidagi ishlarni to'liq avtomatik tarzda bajaradi:
1. **YouTube yuklash:** YouTube'dan faqat audio qismini (MP3) yuklab oladi (video yuklanmaydi, joy tejaladi).
2. **Fon musiqasini tozalash (Demucs):** Audio kitob orqasidagi musiqalar va effektlarni inson ovozidan to'liq ajratib tashlaydi. Faqat "quruq" (dry) studiya vokali qoladi.
3. **Nutq segmentatsiyasi (VAD):** Audioni sukunat joylaridan 3–10 soniyalik tabiiy frazalarga bo'ladi.
4. **O'zbekcha Whisper transkripsiya:** Har bir kesilgan audioni `islomov/rubaistt_v2_medium` modeli orqali so'zma-so'z o'zbekcha matnga aylantiradi.
5. **24kHz WAV + Metadata:** Har bir bo'lak `dataset/wavs/` papkasiga 24kHz formatida saqlanadi va `dataset/metadata.csv` fayliga `wavs/fayl.wav|matn` shaklida yoziladi.

### Buyruqlar:
```bash
# Sinov uchun 5 daqiqalik qismni yaratish:
./envs/core/bin/python tools/build_dataset.py --book mrinmoyi --max-minutes 5

# "Mrinmoyi" va "Bozor" kitoblarini to'liq datasetga aylantirish:
./envs/core/bin/python tools/build_dataset.py --book all
```

---

## 🚀 2. Modelni Google Colab (GPU) da O'qitish

Lokal M1 kompyuterida (8GB RAM) model o'qitish sekin bo'lganligi sababli, o'qitish jarayonini **Google Colab (bepul T4 GPU)** orqali amalga oshirish tavsiya etiladi.

### Qadamlar:
1. Kompyuterdagi `dataset` papkasini zip qiling:
   ```bash
   cd anime-dub && zip -r dataset.zip dataset/wavs dataset/metadata.csv
   ```
2. Brauzeringizda **Google Colab** ga kiring: [colab.research.google.com](https://colab.research.google.com).
3. **File -> Upload notebook** tugmasini bosib, quyidagi faylni yuklang:
   `anime-dub/notebooks/Dublyaj_Uzbek_F5_TTS_Training.ipynb`
4. Notebook ichida yuqori menyudan: **Runtime -> Change runtime type -> T4 GPU** ni tanlang.
5. `dataset.zip` faylini Colab fayllar qismiga yuklang va katakchalarni ketma-ket ishga tushiring (`Shift + Enter`).
6. Model ~1-2 soatda o'qitilib, `uzbek_f5_tts_model.zip` fayli tayyor bo'ladi!

---

## 🎭 3. Personaj Ovozida Dublyaj Sinovi (Inference)

Model o'qitilgach, unga anime personajining (Tanjiro, Zenitsu, Inosuke) 3-5 soniyalik ovozini berasiz:
```python
!f5-tts_infer-cli \
    --model "F5-TTS" \
    --ckpt_file "ckpts/uzbek_dataset/model_last.pt" \
    --ref_audio "tanjiro_ref.wav" \
    --ref_text "Tanjiro aytgan jumla" \
    --gen_text "Endi sen buni ko'rasan, jin!" \
    --output_dir "output/"
```
**Natija:** Tanjiro ovozida, lekin xorijiy aksentsiz, 100% tabiiy o'zbekcha talaffuzda nutq hosil bo'ladi!

---

## 🔥 4. 2-YO'L (TAVSIYA ETILADI): HuggingFace `UzbekVoice` (50,000+ gap, Mohirdev darajasi)

48 ta qisqa gap faqat dastlabki sinov uchun yetarli; **F5-TTS v1 Base** modelini haqiqiy Mohirdev darajasiga olib chiqish uchun **Anvar Narzullayevlar jamoasi** tayyorlagan ochiq **`DavronSherbaev/uzbekvoice-filtered`** (~503,000 gap) bazasidan **eng toza 50,000 ta gap (~65 soat)** tanlab olib o'qitamiz.

### Tayyor fayllar:
1. **Google Colab / RunPod Notebook (bitta fayl, qo'shimcha yuklash shart emas):**
   `anime-dub/notebooks/UzbekVoice_50K_F5_TTS_Training.ipynb`
2. **Mustaqil CLI skript (RunPod / Vast.ai / serverlar uchun):**
   `anime-dub/tools/prepare_uzbekvoice_hf.py`

### Nima uchun bu konveyer oddiy ASR yuklashdan ustun?
- **Streaming + TTS Sifat Filtri:** 14 GB Parquet bazani xotiraga tiqmasdan oqim orqali o'qiydi va faqat **SNR ≥ 14 dB**, klippingsiz, 2–12 soniyalik, to'g'ri nutq tezligiga (`5.5–23 belgi/s`) ega toza yozuvlarni qoldiradi.
- **Sof O'zbek Lotin Normalizatsiyasi:** Kirill uchrasa avtomatik o'zbek lotiniga o'giradi, barcha `o'`/`g'`/`'` apostroflarini F5-TTS `vocab.txt` ga 100% mos ASCII `'` ga keltiradi va raqamli qatorlarni chiqarib tashlaydi (0% `<unk>`).
- **`F5TTS_v1_Base` + Auto-Resume:** Eski v0 emas, yangi **`F5TTS_v1_Base`** (`model_1250000.safetensors`) dan o'qitiladi; checkpointlar bevosita Google Drive (`MyDrive/F5TTS_UzbekVoice_50K/ckpts`) ga yoziladi — Colab uzilsa ham keyingi sessiyada to'xtagan qadamdan avtomatik davom etadi!
- **Ixtiyoriy Stage 2 (Mutolaa Polish):** Katta UzbekVoice bazasida o'zbekcha talaffuzni o'rgangach, 7-qadamda Mutolaa studiya kitoblari bilan past `5e-6` LR da qo'shimcha jilo berish mumkin.
- **Ixcham Eksport:** Yakuniy ~4 GB checkpointdan faqat `fp16` EMA og'irliklari ajratilib, **~660 MB** lik tayyor model saqlanadi.

### Google Colab'da ishga tushirish:
1. [colab.research.google.com](https://colab.research.google.com) ga kiring -> **File -> Upload notebook** -> `anime-dub/notebooks/UzbekVoice_50K_F5_TTS_Training.ipynb` ni yuklang.
2. **Runtime -> Change runtime type** -> **A100** (2–3 soatda 1 sessiyada tugaydi), **L4** (5–7 soat) yoki bepul **T4** (Auto-Resume bilan 3–4 sessiyada) ni tanlang.
3. Katakchalarni 1-qadamdan 9-qadamgacha ketma-ket ishga tushiring.

### Server / RunPod'da CLI orqali tayyorlash:
```bash
python tools/prepare_uzbekvoice_hf.py \
    --source uzbekvoice-filtered \
    --target-samples 50000 \
    --format flac \
    --output-dir /workspace/F5-TTS/data/uzbekvoice_50k \
    --arrow-dir /workspace/F5-TTS/data/uzbekvoice_50k_pinyin \
    --vocab-path /workspace/F5-TTS/ckpts/F5TTS_v1_Base/vocab.txt \
    --resume
```

