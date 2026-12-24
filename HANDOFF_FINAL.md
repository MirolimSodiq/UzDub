# UzDub — keyingi AI uchun topshirish

2026-12-24. Asosiy ish papkasi `/Users/macbook/Claude/Dubbing AI/anime-dub`.

## Birlashtirish

`anime-dub-uzbank-v2.2` dan 86 ta farqli kod, konfiguratsiya va hujjat fayli asosiy papkaga ko'chirildi. Asosiy papkadagi mos fayllarning oldingi holati `../merge_backup_20261224_164403` da. `manifest.json` ko'chirilgan fayllar, oldingi va keyingi SHA-256 hamda 19 ta havolani qayd qiladi. Bu fayl darajasidagi yangilash bo'ldi, uch tomonlama Git merge qilinmadi. Asosiy loyihaning oldindan mavjud o'zgarishlari orasida ustiga yozilgan fayllar zaxirada saqlangan. Mos bo'lmagan fayllar, .env, envs, ovoz namunalari va Git tarixi saqlandi. Commit qilinmadi.

Katta model, input, work va output papkalari eski nusxaga symlink orqali ulangan. Mavjud nom to'qnashsa import `v22_` prefiksi bilan joylashtirildi. `anime-dub-uzbank-v2.2` ni o'chirmang. Barcha media mustaqil ko'chirilgan deb hisoblamang. Keyingi AI birinchi navbatda symlink va cache ichidagi yo'llarni tekshirsin. Hozirgi launcher `Start_UzDub_8.command`, web launcher `start_studio.sh`.

Asosiy papkada 45 ta test o'tdi. Fonetik nomlar, delivery, UzBank, pipeline va idiom testlari. To'liq GUI va yangi film bilan end-to-end pullik sinov o'tkazilmadi.

## Natijalar

Kapitan Amerika 4:54 klipi. 85 replika, 6 UzBank ovozi. Birinchi sintez 2 844 belgi va 1 248 kredit. Yetti tuzatilgan replika yana 160 belgi va 71 kredit. Scribe va Vision alohida hisoblanadi.

Eng oxirgi tayyor video `output/captain_training_repair/dub_elevenlabs.mp4`. Agar nom to'qnashgan bo'lsa `output/v22_captain_training_repair` orqali ochiladi. Taqqoslash audiosi `old_new.wav`. Unda har juftlik avval eski, keyin yangi. Yangi miks QA 83/100, 0 error, 13 warning. Vaqtdan oshish va ovoz kesishuvi 0. −16 LUFS, −1.4 dBTP. QA balli subyektiv sifat kafolati emas.

Oldingi Catch Me natijalari ham work/output havolalari orqali mavjud. Asosiy tahlil va sintez yordamchi skriptlari `../Captain_Training`, `../Captain_Repair`, `../Catch_Me_*` da qolgan. Ularning hardcoded work yo'llarini ishlatishdan oldin tekshiring.

## Hali tugamagan ish

Foydalanuvchi fonetik lug'at bilan muammoli ismlarni ElevenLabs orqali qayta sintez qilish va eskisi bilan solishtirishni so'radi. Bu yangi sinov hali boshlanmadi, API chaqirilmadi. Keyin foydalanuvchi limit sabab birlashtirish va handoff so'radi.

Muammoli ism qatorlari #7, #8, #12, #47 va #78. Xoj/Hodge va Agent Karter talaffuzi hali to'liq hal bo'lmagan. Oxirgi yettilik tuzatishda #78 qayta sintez qilinmagan. #59 Tezroq, #67 Yuqoriga, #70 Ana qarang variantlari yaxshiroq chiqqan. #67 dagi “Turing!” o'zbekcha buyruq edi, xorijiy ism emas.

## Muhim kod kamchiliklari va keyingi reja

1. `pronunciation_names.json` hozir global inglizcha nomlar ro'yxati. Haqiqiy ssenariyda nomlar allaqachon o'zbekchaga o'tgan. Masalan Xoj va Agent Karterga inglizcha Hodge/Carter qoidasi mos kelmasligi mumkin. Sintezdan oldin aynan yuboriladigan job matnini tekshiring. IPA maydoni metadata bo'lib, bu modul uni ElevenLabsga yubormaydi.
2. Global `Turing → Tyuring` qoidasini olib tashlash yoki loyiha/personaj doirasiga cheklash kerak. Aks holda o'zbekcha “Turing!” buyrug'i buziladi. Fonetik qoida uchun film, personaj, ovoz, model va tinglab tasdiqlangan holatni saqlash maqsadga muvofiq. Hodj yozuvi hali ishonchli yechim sifatida tasdiqlanmagan.
3. `dub.apply_aliases` da general alias fayli yo'q yoki buzilgan bo'lsa, nomlar qatlamining natijasi o'rniga eski matn qaytishi mumkin. Xatolarni jim yashirish va taglarni ko'r-ko'rona o'chirishni ko'rib chiqing. Eski sintez cache va manual_audio_slug o'zgargan matnni yashirmasin.
4. `tools/uz_repair_plan.py` alohida oflayn CLI. Studio oqimiga avtomatik ulanmagan. ASR xulosasini tasdiqlangan fonetik qoida deb qabul qilmasin. Replikadagi nomning barcha takrorlari, jumladan #78, review navbatiga tushsin.
5. Tabiiy ijro uchun mavjud delivery_engine va voice_direction ni saqlab, aynan ovoz bo'yicha tinglash natijalari bilan profilni boyiting. Past balandlik, masofa va haqiqiy shivirni ajrating. Hozir 13 ta QA ogohlantirish qolgan, ular orasida delivery, past ovoz va asl nutq aralashish xavfi bor.
6. Keyingi amaliy qadam beshta ism replikasi uchun oldingi haqiqiy job/voice/seed/speed ni qayta tiklash, faqat fonetik matn variantini o'zgartirish va bir martalik A/B. Narxni matn belgilaridan oldindan hisoblang. Avtomatik pullik retry qilmang. Subtitrni saqlang, sinovni yangi work/output papkasiga yozing. ASR tekshiruvi bilan birga tinglab baholang, yaxshi chiqmagan variantni tayyor videoga majburan kiritmang.

## Ishlash odati

Foydalanuvchi Antigravity CLI orqali bajarish va Codex tomonidan mustaqil tekshirishni afzal ko'radi. CLI `/Applications/Gemini.app/Contents/Helpers/agy`, shell PATH da bo'lmasligi mumkin. `tools/cli_translation.py` amaldagi adapter. Headless CLI tool permission bilan to'xtashi mumkin. Oldingi safar plan/text rejimida kod olindi va lokal tekshirildi. Antigravity bergan kodda nafas muammosiga `[breath]` qo'shish xatosi topilib olib tashlangan.

Pullik sintezni faqat so'ralgan doirada bajaring. Foydalanuvchi ruxsatlari va belgi chegaralarini hisobga oling. Maxfiy API kalitlarni hisobotga yoki CLI promptiga kiritmang. Test o'tishi haqiqiy audio yaxshilanganini anglatmaydi. Fonetik lug'at uchun hali yangi audio dalil yo'q.

## Birlashtirishdan keyingi tuzatishlar (2026-12-24 18:00)

Yuqoridagi merge tekshirilib, 4 ta nuqson oflayn (0 kredit) tuzatildi:
1. `.runtime` -> `anime-dub-uzbank-v2.2/.runtime` symlink ulandi (`cv2` / OpenCV, LR-ASD + LASER va `test_visual_cut` endi ishlaydi).
2. `tools/prepare_stage3_studio.py` zaxiradan (`../merge_backup_20261224_164403`, 2026-12-24 02:29 VRAM OOM tuzatishi bilan) tiklandi.
3. `input/studio/` ichiga `captain_training_8.mp4`, `catch_me_substitute_v22.mp4` va `catch_me_uzbank_take2.mp4` symlink qilindi (import qilingan loyihalar `meta.source` yo'li endi topiladi).
4. Keraksiz `work/.DS_Store` symlink olib tashlandi va `Start_UzDub_8.command` ichidagi `.env` yo'li `$PWD/.env` qilindi.

Eslatma: `anime-dub-uzbank-v2.2` papkasini o'chirmang (symlinklar unga ishora qiladi). `tests/test_uz_reviewer.py` va `tests/test_voice_timing.py` `pytest` talab qiladi (`envs/core` da `pytest` yo'q), qolgan barcha `unittest` testlari (jumladan `test_visual_cut`) oflayn o'tadi. Git commit hali qilinmagan.
