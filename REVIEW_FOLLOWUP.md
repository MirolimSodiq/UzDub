# UzBank V2.2 — Mustaqil Auditor Follow-Up Hisoboti (`REVIEW_FOLLOWUP.md`)

**Sana:** 2026-12-23  
**Ishchi nusxa:** `anime-dub-uzbank-v2.2/`  
**Rejim:** 100% oflayn (`DUB_OFFLINE=1 HF_HUB_OFFLINE=1`), 0 API krediti, asl `anime-dub/`, `work/`, `output/`, `voice_bank.json`, `REVIEW_REPORT.md` va oldingi patchlar o‘zgartirilmadi.

---

## 1. Oldingi `REVIEW_REPORT.md` dagi xato sabab tahlilini tuzatish

Oldingi `REVIEW_REPORT.md` da kasting to‘qnashuvlari sababi noto‘g‘ri ko‘rsatilgan edi (`server.py` go‘yoki `assign_voices_scene_aware` ni chaqirmaydi deyilgan). Kod va `work/catch_me_substitute_v22/` artefaktlarini qayta tekshirish haqiqiy sababni aniq ko‘rsatdi:

1. **`studio/server.py:1220` allaqachon `workflow.cast(..., assign=True, av_data=...)` ni chaqiradi**, u esa `assign_voices_scene_aware` ni ishlatadi.
2. **Haqiqiy 1-sabab (oldingi tanlov + `review` himoyasi zanjiri):**
   - `server.py` `workflow.cast` dan oldin barcha spikerlarga ketma-ket `voices_cfg["elevenlabs"][spk]` ni to‘ldirgan (`speaker_2` → `UzBank_dub_young_1`, `speaker_3` → `UzBank_user_mid`).
   - Keyin `workflow.cast` ichida `assign_voices_scene_aware` `speaker_2` ga `UzBank_user_mid` ni taklif qilgan (`review=False`), `speaker_3` ga esa `UzBank_dub_bass_2` (`fallback_used=True` → `review=True`) ni taklif qilgan.
   - `tools/workflow.py:131` dagi `(not review or not cur.get("voice_id"))` sharti `speaker_2` ni `UzBank_user_mid` ga o‘zgartirgan, lekin `speaker_3` da `review=True` va `cur.get("voice_id")` allaqachon to‘ldirilgani uchun uni eski `UzBank_user_mid` da qoldirgan — **natijada qisman qo‘llanishning o‘zi `speaker_2`/`speaker_3` to‘qnashuvini yaratgan**.
3. **Haqiqiy 2-sabab (jins ziddiyati bo‘la turib taxminiy Vision ismi bilan birlashtirish):**
   - `studio/server.py` dagi `can_share_char` faqat `gemini_vision` + `visual_confidence == "high"` ni tekshirgan, `acoustic_gender` va vizual `gender` ziddiyatini tekshirmagan.
   - Catch Me’da `#64–66` va `#75–76` (`speaker_11`) asl audio va kadrda xat tutgan qiz (`acoustic_gender=female`, `F0=235.7 Hz`, `5.51s` ovozli nutq), lekin Vision uni ham `"Frank Abagnale"` (`gender=male`) deb belgilagan va `named_char_voices` uni `speaker_0` (`UzBank_dub_mid_2`) bilan birlashtirib qo‘ygan.
   - Shu bilan birga `tools/workflow.py:113-114` jins ziddiyatida `arch` ni avtomatik `acoustic_archetype` (`female_mid`) ga almashtirib yuborayotgan edi.
4. **Haqiqiy 3-sabab (`ASD_DISAGREE` o‘tkazib yuborilishi):**
   - `tools/workflow.py:104` faqat `x.get("links", [])` ichidagi `reason` larni yig‘gan; `links == []` bo‘lgan `ASD_DISAGREE` qatorlari (Catch Me’da `#8`, `#9`, `#34`; `demo` da 8 tadan 7 tasi) `av_conflicts` ga kirmay qolgan.
5. **Haqiqiy 4-sabab (noto‘g‘ri `voice_overlap_s` va QA kesishuv tekshiruvi):**
   - `dub.py:941-942` kesishuvni `-0.25s` oldinga surishdan (`dub.py:966-967`) **oldin** va faqat `prev_end - start` formulasi bilan hisoblagan — shuning uchun `#10/#11` (`0.12s`) butunlay tushib qolgan, `#20/#21` `0.74s` o‘rniga `0.49s`, ichma-ich `#14/#15` esa `0.93s` o‘rniga `0.95s` chiqqan.
   - `tools/qa_dub.py` esa faqat bitta oldingi qatorni (`prev_placed_by_spk`, `prev_placed_by_voice`) solishtirib, qo‘shni bo‘lmagan (`non_adjacent`), ichma-ich (`nested`) va oldinga surilgan kesishuvlarni tushirib qoldirgan.

---

## 2. O‘zgartirilgan va qo‘shilgan fayllar

| Fayl | Holat | Asosiy o‘zgarish |
|---|---|---|
| `tools/casting_policy.py` | Tahrirlandi | `age_group_compatible`, `detect_scene_cooccurrence_details`, `evaluate_speculative_name_sharing`, `select_batch_speaker_voice`, `collect_compatible_voice_options`, `resolve_final_scene_collisions`, `compute_placed_voice_overlaps` qo‘shildi |
| `tools/workflow.py` | Tahrirlandi | `ASD_DISAGREE` (bo‘sh `links` da ham) `av_conflicts` va `needs_review` ga kiritildi; jins ziddiyatida avtomatik boshqa jinsga o‘tkazish olib tashlandi; eski `review` himoyasi saqlangan holda `resolve_batch_collisions` va `available_voice_ids` qo‘shildi; `scene_collision_audit` va `candidate_options` + `line_ids` `auto_cast_report` ga yoziladi |
| `studio/server.py` | Tahrirlandi | Yangi batchda `select_batch_speaker_voice` ulandi (`gender_conflict` da taxminiy ism birlashuvi va boshqa bahsli-jins ovozi bilan yashirish bloklanadi); `workflow.cast(..., resolve_batch_collisions=True, available_voice_ids=...)` berildi; jins ziddiyati sabab ovozsiz qolgan spikerlar bo‘lsa pullik TTS oldidan `status="needs_review"` bilan to‘xtaydi |
| `studio/index.html` | Tahrirlandi | `renderBatchJobs` da `needs_review` batch kartasi `ready` kabi `openProject(project_id)` bilan ochiladigan (`cursor:pointer`, `badge warn`) qilindi; SSE `job_update` da `needs_review` kelganda `loadProjects()` va `loadStatus()` yangilanadi, avtomatik TTS ishga tushirilmaydi |
| `dub.py` | Tahrirlandi | **Miks audio DSP umuman o‘zgartirilmadi.** `stage_mix` haqiqiy TTS qatorlarida (`not ov.exists()`) `manifest.voice_id` ni `eng_vcfg` dan ustun qiladi, override WAV (`ov.exists()`) esa eski `manifest.voice_id` ni olmaydi; yakuniy `fit.placed` kesishuvlari (`manifest` bilan) `fit.json` va `check.json` ga yoziladi |
| `tools/qa_dub.py` | Tahrirlandi | Eski bitta-oldingi-qator tekshiruvi o‘rniga `compute_placed_voice_overlaps(..., threshold_s=0.02, manifest=manifest)` ulandi (`fit` va `QA` 100% bir xil ovoz ustuvorligini ishlatadi); har bir noyob juft faqat bir marta `VOICE_OVERLAP` sifatida qayd qilinadi |
| `tests/test_casting_and_overlaps.py` | Yangi | 9 ta oflayn regression test (vaqtinchalik `/tmp` fixture bilan; 3 chekka holat, `manifest.voice_id` vs override WAV va `studio/index.html` `needs_review` tekshiruvlari bilan) |
| `REVIEW_FOLLOWUP.md` | Yangi | Ushbu auditor hisoboti |

**Chegara va hardcode tekshiruvi:**
- Ishlab chiqarish kodlarida (`tools/casting_policy.py`, `tools/workflow.py`, `studio/server.py`, `dub.py`, `tools/qa_dub.py`) birorta ham film nomi, personaj ismi, spiker ID yoki `voice_id` hardcode qilinmagan (`HARDCODE_CHECK: hits=[]`).
- `REVIEW_REPORT.md` (`13:12:45`), `voice_bank.json`, `work/*`, `output/*`, `anime-dub/`, boshqa nusxalar va oldingi patchlar o‘zgartirilmagan.

---

## 3. Eski vs Yangi algoritm va asosiy kod farqlari

### 3.1. Yangi batch kasting, himoya va jins ziddiyati qoidasi

- **Himoya (hech qachon avtomatik o‘zgartirilmaydi):** `locked`, `confirmed`, `manual`, `bank_*`, `Tmp_*`, per-line `overrides.elevenlabs.voice_id` (va uning `voice_id` si qo‘shni spikerlar uchun sahnada band hisoblanadi), hamda ikkala spikerda bir xil aniq (`explicit`) `character_id`.
- **Eski `review` himoyasi saqlandi:** `resolve_batch_collisions=False` (standart — `review_api.py`, `server.py:843`, `server.py:2010` re-cast) da `(not review or not cur.get("voice_id"))` saqlanadi va `resolve_final_scene_collisions(..., apply_changes=False)` faqat audit yozadi.
- **Yangi avtomatik batch (`server.py:1220`, `resolve_batch_collisions=True`):** haqiqiy yakuniy `voices_cfg["elevenlabs"]` xaritasini tekshirib, himoyalanmagan va jins ziddiyatisiz bir sahnadagi to‘qnashuvlarni `available_voice_ids` (mavjud/ishonchli UzBank), mos jins va `age_group_compatible` (`child`/`boy` kattalarga tushmaydi; `male_young`/`male_mid` `male_deep` ga tushmaydi) bo‘sh ovoz bilan ajratadi.
- **Umumiy jins-ziddiyati qoidasi (`evidence.conflict == True`):**
  1. **Taxminiy Vision ismi bilan birlashtirmaydi** (`evaluate_speculative_name_sharing` → `False`; `name_lock` ham o‘tkazib yuboriladi; bloklangan juft `blocked_speculative_merges` ga yoziladi).
  2. **Avtomatik boshqa jinsga o‘tkazmaydi** (`workflow.py` dagi `arch = acoustic_archetype` almashtiruvi olib tashlandi).
  3. **Bahsli jinsdagi boshqa ovoz bilan yashirmaydi:**
     - Yangi batchda (`select_batch_speaker_voice`): `voice_id = ""`, `review_status = "gender_conflict_unassigned"` qoldiriladi va pullik TTS boshlanishidan oldin `auto_cast_report.json` ga yozilib, jarayon `status="needs_review"` bilan to‘xtaydi.
     - Mavjud to‘qnashuvli xaritada (`resolve_final_scene_collisions`): jins ziddiyatli spiker (yoki uning sherigi) jim almashtirilmaydi (`_prio` da `gender_conflict` past ustuvorlikda va `mover` ziddiyatli bo‘lsa o‘tkazib yuboriladi); to‘qnashuv `unresolved` da `reason="gender_conflict_requires_review"` bilan qoladi.
  4. **Reviewga aniq dalil chiqariladi:** spikerning barcha `line_ids`, `line_times`, akustik/vizual ziddiyat sababi va har ikkala nomzod jins (`female` va `male`) uchun sahnada bo‘sh mos `candidate_options` (`scene_collision_audit["gender_conflicts"]` va `scene_review[spk]`).
- **`ASD_DISAGREE` (bo‘sh `links` bo‘lsa ham):** `workflow.py` endi `x.get("flags")` ichidagi `"ASD_DISAGREE"` ni `av_conflicts`, `asd_disagree_line_ids`, `needs_review=True` va `scene_collision_audit["asd_disagree_speakers"]` ga kiritadi.

```diff
--- a/tools/workflow.py
+++ b/tools/workflow.py
-def cast(script,voices,report, *, assign=False,av_data=None):
+def cast(script,voices,report, *, assign=False,av_data=None,resolve_batch_collisions=False,available_voice_ids=None):
@@
-        conflicts=sorted({q["reason"] for x in evidence for q in x.get("links",[])})
+        conflict_set={q["reason"] for x in evidence for q in x.get("links",[]) if q.get("reason")}
+        asd_disagree_lines=[str(x.get("id","")) for x in evidence if "ASD_DISAGREE" in (x.get("flags") or [])]
+        if asd_disagree_lines:
+            conflict_set.add("ASD_DISAGREE")
+        conflicts=sorted(conflict_set)
@@
-        locked=bool(cur.get("locked") or cur.get("confirmed") or spk.startswith("bank_")
-                    or cur.get("voice_name","").startswith("Tmp_"))
-        if fused["conflict"] and fused["resolved_gender"]==c.get("acoustic_gender"):
-            arch=c.get("acoustic_archetype") or arch
+        has_line_override=any(bool(((r.get("overrides") or {}).get("elevenlabs") or {}).get("voice_id")) for r in rows)
+        locked=bool(cur.get("locked") or cur.get("confirmed") or cur.get("manual")
+                    or spk.startswith("bank_") or str(cur.get("voice_name") or "").startswith("Tmp_")
+                    or has_line_override)
+        # Jins dalillari zid bo'lsa avtomatik boshqa jinsga o'tkazmaymiz
@@
-        if assign and not item["locked"] and choice.get("voice_id") and (not review or not cur.get("voice_id")):
+        if (assign and not item["locked"] and not item["gender_conflict"]
+                and choice.get("voice_id") and choice_avail and (not review or not cur.get("voice_id"))):
             cur=cfg.setdefault(spk,{})
             cur.update({key:choice[key] for key in ("voice_id","voice_name","archetype","character_id")})
+    audit=resolve_final_scene_collisions(
+        meta,cfg,script["lines"],bank,ac.iter_archetype_voices,ac.archetype_gender,
+        available_voice_ids=available_voice_ids,
+        apply_changes=bool(assign and resolve_batch_collisions),
+        blocked_speculative_merges=(report.get("casting_guard") or {}).get("blocked_speculative_merges"),
+    )
+    report["scene_collision_audit"]=audit
```

```diff
--- a/studio/server.py
+++ b/studio/server.py
-        named_char_voices: dict[tuple[str, str], tuple[str, str]] = {}
+        from casting_policy import select_batch_speaker_voice
+        named_char_voices: dict[tuple[str, str], tuple[str, str, str]] = {}
+        blocked_speculative_merges: list[dict[str, Any]] = []
@@ (batch loop delegates to select_batch_speaker_voice; gender_conflict -> voice_id="" + blocked_merge recorded)
+        ac_report["casting_guard"] = {"blocked_speculative_merges": blocked_speculative_merges}
         from director import av_for
-        workflow.cast(script,voices_cfg,ac_report,assign=True,av_data=av_for(wdir,lines,video_path))
+        avail_vids = {str(v["voice_id"]) for v in all_el_voices if isinstance(v, dict) and v.get("voice_id")} or None
+        workflow.cast(
+            script, voices_cfg, ac_report, assign=True,
+            av_data=av_for(wdir, lines, video_path),
+            resolve_batch_collisions=True, available_voice_ids=avail_vids,
+        )
@@ (after saving auto_cast_report.json, voices.json, stage states — BEFORE paid TTS)
+        unassigned_conflicts = [
+            spk for spk in speakers_seen
+            if not str((voices_cfg.get("elevenlabs") or {}).get(spk, {}).get("voice_id") or "").strip()
+        ]
+        if unassigned_conflicts:
+            update_job(job_id, status="needs_review", progress=72,
+                       message=f"TTS oldidan kasting ko'rigi kerak (jins ziddiyati): {', '.join(unassigned_conflicts)}",
+                       project_id=pid)
+            return
```

### 3.2. Haqiqiy `fit.placed` bo‘yicha aniq kesishuv hisobi (`dub.py`, `tools/qa_dub.py`, `tools/casting_policy.py`)

- `compute_placed_voice_overlaps(fit_lines, voices_cfg, threshold_s=0.02, script_lines=..., engine=...)`:
  - Har bir tartibsiz `(a, b)` (`a < b`) juftini bir xil samarali `voice_id` (per-line `overrides[engine].voice_id` → `fit.voice_id` → `voices[spk].voice_id`) bo‘yicha **faqat bir marta** tekshiradi.
  - Kesishuv: `ov_s = min(ea, eb) - max(sa, sb)` va IEEE-754 suzuvchi nuqta xatosiga chidamli qat'iy chegara `ov_s > threshold_s + 1e-9` (masalan `[0, 1]` va `[0.98, 2]` uchun `1.0 - 0.98 = 0.020000000000000018` aynan `20 ms`, shuning uchun `> 0.02s` deb hisoblanmaydi; `[3.0, 4.0]` va `[3.979, 5.0]` = `21 ms` esa qayd qilinadi).
  - Har juft uchun `line_a`, `line_b`, `speaker_a`, `speaker_b`, `voice_id`, `kind` (`self`/`cross`), `overlap_s`, `overlap_interval`, `placed_a`, `placed_b`, `nested`, `non_adjacent`, `shifted_earlier` saqlanadi.

### 3.3. Auditor aniqlagan 3 ta chekka holat va tuzatish (`tools/casting_policy.py`, `dub.py`)

| # | Holat | Oldingi xato | Yangi aniq yechim |
|---|---|---|---|
| 1 | `resolve_final_scene_collisions`: spikerlar `A` va `B`, `B` qatorida `overrides.elevenlabs.voice_id = A` | Spiker-darajadagi `_effective_vid` solishtirilganda `A != B` deb `1` o‘rniga `0` konflikt berar edi | `_detect_effective_scene_collisions()` har bir `window_sec` ichidagi qator jufti `(i, j)` uchun qatorning haqiqiy samarali ovozini (`override` bo‘lsa `override`, aks holda `voices_el[spk]`) solishtiradi → **aniq `1` konflikt** (`via_override=True`); `apply_changes=True` da `B` override himoyalanib `A` bo‘sh ovozga ko‘chiriladi |
| 2 | `resolve_final_scene_collisions`: spikerlar `A` va `A`, ikkinchi spikerning shu sahnadagi qatorida `override = B` | Spiker-darajadagi `{default} \| {overrides}` birlashmasi `{A, B}` ga aylanib, `0` o‘rniga `1` soxta konflikt berar edi | Qator-darajadagi samarali ovozlar (`A` vs `B`) teng emas → **aniq `0` konflikt** (boshqa sahnadagi `>18s` uzoq qator ham soxta konflikt bermaydi) |
| 3 | `compute_placed_voice_overlaps`: `[0, 1]` va `[0.98, 2]` | IEEE-754 da `1.0 - 0.98 = 0.020000000000000018 > 0.02` bo‘lib, aynan `20 ms` kesishuv noto‘g‘ri kiritilar edi | `ov_s <= threshold_s + 1e-9` (va `dub.py:stage_check` da `> 0.02 + 1e-9`) bilan aynan `20 ms` qat'iy chiqarib tashlandi; `21 ms` (`0.021s`) esa qayd qilinadi |

### 3.4. Yakuniy ikki tuzatish (`studio/index.html`, `dub.py:931`, `tools/casting_policy.py`, `tools/qa_dub.py`)

1. **`studio/index.html` (`needs_review` batch kartasi va SSE yangilash):**
   - `renderBatchJobs`: `canOpen = (j.status === 'ready' || j.status === 'needs_review') && !!j.project_id` — `needs_review` kartasi `ready` kabi `openProject(project_id)` bilan ochiladi (`cursor:pointer`, `badge warn`).
   - SSE `job_update`: `j.status === 'ready' || j.status === 'needs_review'` kelganda `loadProjects()` va `loadStatus()` chaqiriladi, ogohlantiruvchi toast ko‘rsatiladi; hech qanday avtomatik TTS ishga tushirilmaydi.
2. **`dub.py:931`, `casting_policy.py` va `qa_dub.py` (`manifest.voice_id` ustuvorligi va override WAV xavfsizligi):**
   - Haqiqiy TTS WAV (`not ov.exists()`, `source == "tts"`): `manifest.voice_id` (`man_vid`) `overrides` va `eng_vcfg` dan ustun — miksda amalda ishlatilgan TTS ovozi bo‘yicha kesishuv hisoblanadi (masalan `--allow-stale-audio` yoki per-line TTS override holatida ham).
   - Override WAV (`ov.exists()`, `source == "override"`): `manifest.voice_id` umuman ishlatilmaydi (`ov_vid or cfg_vid or spk`), shuning uchun eski `manifest` dagi stale `voice_id` override WAV ga yopishib soxta kesishuv yaratmaydi.
   - `dub.py` (`stage_mix`, `stage_check`) va `qa_dub.py` (`run_director_qa`) bir xil `compute_placed_voice_overlaps(..., manifest=manifest)` qoidasini ishlatadi (`source` bo‘lmagan eski `fit.json` da ham `qa_dub.py` diskdagi `override_path` mavjudligini tekshiradi) — `fit`, `check` va `QA` 100% bir xil natija beradi.
- `dub.py`: `stage_mix` audio hisob-kitobiga (tempo, surish, EQ, gain, ducking, limiter, `mix.wav`, `dialog_stem.wav`) umuman tegmasdan, faqat `fit.json` yozilishidan oldin `fit` qatorlarining `self_overlap_s`, `cross_voice_overlap_s`, `voice_overlap_s`, `overlap_pairs` va umumiy `voice_overlaps` maydonlarini to‘ldiradi; `stage_check` buni `check.json` ga kiritadi.
- `tools/qa_dub.py`: eski bitta-oldingi-qator tekshiruvi olib tashlanib, `compute_placed_voice_overlaps` orqali har noyob juft uchun bitta `VOICE_OVERLAP` xatosi chiqariladi.

---

## 4. Oflayn test natijalari

**Buyruq:**
```bash
DUB_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools:. \
  ../anime-dub/envs/core/bin/python -m unittest discover -s tests -v
```

**Natija:** `Ran 50 tests in 6.294s — OK` (41 ta mavjud test + 9 ta yangi regression test):
1. `test_fresh_batch_collision_resolved_while_preserving_old_review_guard` — `resolve_batch_collisions=False` da eski review himoyasi saqlanishi, `True` da faqat `available_voice_ids` dagi mos jins+yosh bo‘sh ovoz tanlanishi (`male_deep`/`child`/mavjud bo‘lmagan ovozlar rad etilishi).
2. `test_protected_speakers_overrides_and_shared_character_id_preserved` — `locked`, `confirmed`, `manual`, `Tmp_*`, `bank_*`, per-line `overrides` (va uning sahna bandligi), umumiy aniq `character_id`, hamda `child` uchun katta ovozga tushmaslik.
3. `test_per_line_effective_voice_id_collisions_exact_cases` — auditorning 1-holati (`A` va `B`, `B` qator `override=A` → `1` konflikt, `apply_changes=True` da `B` override himoyalanib `A` ajratiladi) va 2-holati (`A` va `A`, ikkinchi qator `override=B` + boshqa sahnadagi `>18s` qator → `0` konflikt).
4. `test_gender_conflict_blocks_speculative_name_merge_no_flip_no_masking` — jins ziddiyatida taxminiy ism birlashuvi bloklanishi, jins almashtirilmasligi, boshqa bahsli-jins ovozi bilan yashirilmasligi, qatorlar va 2 jins variantlari `scene_collision_audit` + `scene_review` ga chiqishi (ham yangi batch, ham mavjud to‘qnashuvli xarita uchun).
5. `test_asd_disagree_with_empty_links_triggers_casting_review` — `links=[]` bo‘lgan `ASD_DISAGREE` qatori `av_conflicts`, `asd_disagree_line_ids`, `needs_review=True` ga tushishi.
6. `test_exact_min_end_minus_max_start_nested_shifted_non_adjacent_and_dedup` — auditorning 3-holati (`[0, 1]` va `[0.98, 2]` aynan `20 ms` → kirmaydi; `21 ms` `[3.0, 4.0]` vs `[3.979, 5.0]` → kiradi), oldinga surilgan, ichma-ich (`min(end)-max(start)`), qo‘shni bo‘lmagan, per-line override, `self`/`cross` va `qa_dub.run_director_qa` da har juft faqat 1 marta chiqishi.
7. `test_dub_stage_mix_and_check_exact_overlaps_without_changing_audio` — `dub.stage_mix` + `stage_check` + `qa_dub` o‘zaro 100% mosligi va `mix.wav` / `dialog_stem.wav` ning baytma-bayt o‘zgarmasligi.
8. `test_dub_mix_manifest_voice_id_priority_and_override_wav_safety_match_qa` — haqiqiy TTS qatorlari (`#1`, `#2`) `eng_vcfg` o‘rniga `manifest.voice_id` (`V_MAN_SHARED`) bilan kesishuv berishi, override WAV (`#3`) esa eski stale `manifest.voice_id` ni olmasligi (`V_CFG_3`, soxta kesishuvsiz), hamda `fit.json`, `check.json`, `qa_dub` (va `source` siz legacy `fit.json`) 100% bir xil natija berishi.
9. `test_needs_review_batch_card_opens_and_refreshes_without_auto_tts` — `studio/index.html` dagi `renderBatchJobs` va `job_update` (ham statik, ham `node` runtime ijrosida) `needs_review` kartasini `openProject` bilan ochishi, ro‘yxat va holatni yangilashi, `casting` kartasini ochmasligi va avtomatik TTS chaqirmasligi.

*Muhit izohi:* Sandbox ichida 48/50 test o‘tdi; faqat 2 ta mavjud `aiohttp TestServer` testi (`test_direction_v22.Review.test_routes`, `test_integration_v21.Integration.test_routes`) `127.0.0.1` loopback soketiga ruxsat talab qilgani uchun to‘liq 50/50 yugurish loopback ochiq holda, lekin qat'iy `DUB_OFFLINE=1 HF_HUB_OFFLINE=1` (Python `socket.connect` oflayn audit hooki faol, `test_offline_child_process` tasdiqlangan) bilan bajarildi.

---

## 5. Xotiradagi simulyatsiyalar (0 disk yozuvi — Eski vs Yangi)

### 5.1. Film 1: Catch Me If You Can (`work/catch_me_substitute_v22`, 82 qator, 13 spiker)

#### A) Haqiqiy `fit.placed` kesishuvlari (Eski vs Yangi)
- **Eski `fit.json` (`voice_overlap_s > 0.02`):** atigi **7 ta qator**; `#10/#11` (`0.12s`) **yo‘q**, `#14/#15` **noto‘g‘ri `0.95s`** (haqiqiy `0.93s`), `#20/#21` **noto‘g‘ri `0.49s`** (haqiqiy `0.74s`).
- **Yangi `compute_placed_voice_overlaps` va `qa_dub.run_director_qa`:** **8 ta noyob juft = 6 `cross` + 2 `self`**, `VOICE_OVERLAP` = **8 ta**:

| Juft | Tur | Spikerlar | Ovoz (`voice_id`) | Kesishuv | Interval | Holat |
|---|---|---|---|---:|---|---|
| `#10/#11` | `cross` | `speaker_3` / `speaker_2` | `ViORF5Jj…` (`UzBank_user_mid`) | **0.120s** | `[25.51, 25.63]` | Eski kodda tushib qolgan (`#11` `-0.25s` surilgan) |
| `#14/#15` | `cross` | `speaker_2` / `speaker_3` | `ViORF5Jj…` (`UzBank_user_mid`) | **0.930s** | `[29.20, 30.13]` | `nested=True` (eski `0.95s` noto‘g‘ri edi) |
| `#16/#17` | `cross` | `speaker_3` / `speaker_2` | `ViORF5Jj…` (`UzBank_user_mid`) | **0.300s** | `[31.80, 32.10]` | `cross` |
| `#20/#21` | `cross` | `speaker_3` / `speaker_2` | `ViORF5Jj…` (`UzBank_user_mid`) | **0.740s** | `[37.01, 37.75]` | Eski `0.49s` kam edi (`#21` `-0.25s` surilgan) |
| `#30/#31` | `self` | `speaker_0` / `speaker_0` | `seHxv0pc…` (`UzBank_dub_mid_2`) | **0.170s** | `[62.21, 62.38]` | `self` (tayming) |
| `#65/#66` | `self` | `speaker_11` / `speaker_11` | `seHxv0pc…` (`UzBank_dub_mid_2`) | **0.750s** | `[170.11, 170.86]` | `self` (tayming) |
| `#74/#75` | `cross` | `speaker_0` / `speaker_11` | `seHxv0pc…` (`UzBank_dub_mid_2`) | **0.230s** | `[181.24, 181.47]` | `speaker_11` jins ziddiyati + taxminiy ism birlashuvi |
| `#76/#77` | `cross` | `speaker_11` / `speaker_0` | `seHxv0pc…` (`UzBank_dub_mid_2`) | **0.400s** | `[183.84, 184.24]` | `speaker_11` jins ziddiyati + taxminiy ism birlashuvi |

#### B) Kasting simulyatsiyasi (Eski vs SIM-B mavjud xarita vs SIM-A yangi batch)

| Spiker | Vision nomi | Akustik / Vizual | Eski (`voices.json`) | SIM-B (mavjud + `resolve=True`) | SIM-A (yangi batch) | `ASD_DISAGREE` | Review |
|---|---|---|---|---|---|---|---|
| `speaker_0` | Frank Abagnale | male / male | `UzBank_dub_mid_2` | `UzBank_dub_mid_2` | `UzBank_dub_mid_2` | `#3,#25,#34,#38,#44` | Ha |
| `speaker_1` | Student | child / male | `UzBank_male_bass` | `UzBank_male_bass` | `UzBank_dub_bass_2` | — | Ha |
| `speaker_2` | Student | male / male | `UzBank_user_mid` | `UzBank_user_mid` | `UzBank_dub_young_1` | — | Ha |
| `speaker_3` | Student | male / male | `UzBank_user_mid` *(to‘qnashuv)* | **`UzBank_dub_mid_1`** *(ajratildi)* | **`UzBank_user_mid`** *(ajratildi)* | — | Ha |
| `speaker_4` | Student | female / female | `UzBank_female_young` | `UzBank_female_young` | `UzBank_female_young` | **`#8`** *(links=[])* | Ha |
| `speaker_5` | Student | **female / male** | `UzBank_dub_bass_2` | `UzBank_dub_bass_2` *(ziddiyat)* | **`[UNASSIGNED_REVIEW]`** | **`#9`** *(links=[])* | Ha |
| `speaker_6` | Student | female / female | `UzBank_dub_female_young_1` | `UzBank_dub_female_young_1` | `UzBank_dub_female_young_1` | — | Ha |
| `speaker_7` | Frank Abagnale | male / male | `UzBank_dub_young_1` | `UzBank_dub_young_1` | `UzBank_dub_young_1` | — | Yo‘q |
| `speaker_8` | Roberta | child / female | `UzBank_dub_female_young_1` | `UzBank_dub_female_1` | `UzBank_dub_female_1` | — | Yo‘q |
| `speaker_9` | Principal | male / male | `UzBank_dub_bass_1` | `UzBank_dub_bass_1` | `UzBank_dub_bass_1` | `#60` | Ha |
| `speaker_10` | Paula Abagnale | female / female | `UzBank_dub_female_1` | `UzBank_dub_female_young_1` | `UzBank_dub_female_young_1` | — | Yo‘q |
| `speaker_11` | Frank Abagnale | **female / male** | `UzBank_dub_mid_2` *(noto‘g‘ri merge)* | `UzBank_dub_mid_2` *(yashirilmadi, `unresolved`)* | **`[UNASSIGNED_REVIEW]`** *(merge bloklandi)* | — | Ha |
| `speaker_12` | Secretary | female / female | `UzBank_female_studio` | `UzBank_dub_female_young_1` | `UzBank_dub_female_young_1` | — | Yo‘q |

**Catch Me natijalari:**
- **SIM-B (mavjud xarita + `resolve=True`):** `speaker_2`/`speaker_3` to‘qnashuvi yechildi (`speaker_3 → UzBank_dub_mid_1`), 4 ta cross kesishuv (`#10/#11, #14/#15, #16/#17, #20/#21`) yo‘qoldi (`8 → 4`: 2 cross qoldi, 2 self qoldi). `speaker_0`/`speaker_11` esa boshqa erkak ovozi bilan **yashirilmadi** — `unresolved` (`reason="gender_conflict_requires_review"`, qatorlar `#64,#65,#66,#75,#76`) sifatida reviewga chiqdi.
- **SIM-A (yangi batch):** `speaker_11` `"Frank Abagnale"` taxminiy ismi bilan `speaker_0` ga birlashtirilmadi (`BLOCKED_MERGE: speaker_11 != speaker_0`, `#64–66, #75–76`), boshqa erkak ovozi bilan yashirilmadi va avtomatik ayol ovoziga ham o‘tkazilmadi; `female` variantlar (`UzBank_female_studio`, `UzBank_dub_female_1`, `UzBank_female_young` — sahnada `speaker_12` band qilgan ovozni chetlab!) hamda `male` variantlar (`UzBank_male_bass`, `UzBank_dub_mid_1`, `UzBank_dub_young_1`) bilan TTS oldidan reviewga chiqarildi. Xuddi shu umumiy qoida `speaker_5` (`#9`) uchun ham ishladi.
- **`ASD_DISAGREE`:** 4 ta spikerning barchasi (`speaker_0`, `speaker_4` `#8`, `speaker_5` `#9`, `speaker_9` `#60`) `needs_review=True` ga tushdi.

---

### 5.2. Film 2: Peter Parker (`work/demo`, 87 qator, 20 spiker)

- **Haqiqiy `fit.placed` kesishuvlari (Eski vs Yangi):**
  - **Eski `fit.json`:** 7 ta qator (hammasi `self`, **0 ta cross**; `#79/#80` `0.63s` nested cross kesishuv va 6 ta `non_adjacent` self kesishuv **butunlay o‘tkazib yuborilgan**, `#31` `0.81s` vs `0.73s` va `#38` `0.88s` vs `0.84s` noto‘g‘ri edi).
  - **Yangi aniq hisob / QA:** **14 ta noyob juft = 1 `cross` (`#79/#80`, `speaker_19`/`speaker_9`, `0.630s`, `nested=True`) + 13 `self`** (jumladan 6 ta qo‘shni bo‘lmagan: `#30/#32`, `#36/#38`, `#36/#39`, `#37/#39`, `#37/#40`, `#38/#40`).
- **Kasting simulyatsiyasi:**
  - **SIM-B (`existing + resolve=True`):** 5 ta sahna to‘qnashuvidan **4 tasi yechildi, 0 ta `unresolved` qoldi** (`speaker_19 → UzBank_dub_female_1`, `speaker_21 → UzBank_female_studio`, `speaker_1 → UzBank_dub_female_young_1`, `speaker_12 → UzBank_dub_mid_1`; `speaker_11` esa `workflow.cast` da ajratildi). Cross kesishuvlar **1 → 0** ga tushdi (`#79/#80` yechildi); 13 ta `self` kesishuv qoldi.
  - **SIM-A (yangi batch):** 5 ta to‘qnashuv → **4 ta yechildi, 0 ta `unresolved`**; `BLOCKED_MERGE: speaker_6 != speaker_2 ('Flash Thompson', #19, female vs male)` bloklandi; `speaker_5` (20 qator) va `speaker_6` (`#19`) jins ziddiyati sabab `[UNASSIGNED_REVIEW]` sifatida har ikkala jins variantlari bilan reviewga chiqdi.
  - **`ASD_DISAGREE`:** 5 ta spikerning barchasi (`speaker_4` `#8,#14,#22`, `speaker_9` `#55,#70`, `speaker_10` `#57`, `speaker_16` `#73`, `speaker_21` `#86` — ularning 4 tasi faqat bo‘sh `links` li edi) `needs_review=True` ga tushdi.

### 5.3. Qo‘shimcha tekshiruvlar (`work/panda` va `work/rome`)
- **`panda` (170 qator, 5 spiker):** `speaker_1` (`Tigress`, `ag=male, vg=female`) avtomatik erkak ovoziga **o‘tkazilmadi**; SIM-A da `[UNASSIGNED_REVIEW]` sifatida `female`/`male` variantlari bilan reviewga chiqdi. Mavjud `fit.placed`: 1 ta `self` (`#60/#61`, `0.31s`), 0 ta `cross`.
- **`rome` (47 qator, 4 spiker):** `ASD_DISAGREE` (`#7, #19, #32`, `links=[]`) `speaker_0` ni `needs_review=True` ga chiqardi; SIM-A da 3 ta `child` spiker uchun bankda faqat 2 ta bola ovozi (`UzBank_boy`, `UzBank_child`) borligi sababli `age_group_compatible` katta ovoz berishni rad etib, `1` ta `unresolved` (`no_free_compatible_voice`) ni ochiq qayd qildi.

---

## 6. Yechilmagan muammolar, cheklovlar va sinovdan o‘tmagan qismlar

1. **O‘z ustiga tushishlar (`self` overlap — tayming/miks muammosi):**
   - Catch Me: `#30/#31` (`speaker_0`, `0.17s`), `#65/#66` (`speaker_11`, `0.75s`).
   - `demo`: 13 ta `self` juft (`#6/#7`, `#28/#29`, `#30/#31`, `#30/#32`, `#33/#34`, `#36..#40`).
   - `panda`: `#60/#61` (`speaker_0`, `0.31s`).
   - Bular ovoz tanlash (kasting) bilan yechilmaydi; miks audio o‘zgarmasligi sharti saqlangani uchun faqat aniq qayd qilinadi (keyingi bosqichda tarjima qisqartirish / tayming tuzatish talab etiladi).
2. **Jins ziddiyati bo‘lgan spikerlar (qasddan inson ko‘rigida qoldirilgan):**
   - Catch Me’da `speaker_5` (`#9`) va `speaker_11` (`#64–66, #75–76`), `demo` da `speaker_5` va `speaker_6` (`#19`), `panda` da `speaker_1` (`Tigress`) — yangi batchda `voice_id=""` qoldirilib TTS oldidan `status="needs_review"` bilan to‘xtatiladi; operator `/api/projects/{pid}/review` orqali tasdiqlaganidan keyingina TTS yugurtiriladi.
3. **Studio frontend UI (`studio/index.html`):** *hal qilindi* — `needs_review` batch kartasi endi `openProject(project_id)` bilan ochiladi va SSE `job_update` da `loadProjects()` + `loadStatus()` yangilanadi (avtomatik TTS chaqirilmaydi). Jonli brauzer DOM tekshiruvi o‘rniga `node` runtime va statik test bilan tasdiqlandi.
4. **Oflayn cheklov sabab sinovdan o‘tmagan funksiyalar:**
   - Jonli ElevenLabs API (`el_get_json`, `el_multipart` `auto_clone`, TTS) va jonli Gemini Vision chaqiruvlari bajarilmadi (`DUB_OFFLINE=1`).
   - `work/catch_me_substitute_v22/mix/elevenlabs/fit.json` va `qa_report.json` diskda qayta yozilmadi (read-only chegara).
5. **Diarization / ASR spiker xatolari:**
   - Scribe diarization ikki personajni bitta `speaker_id` ga qo‘shib yuborsa yoki `child`/`male` akustik xatosi bersa (masalan `rome` da 3 ta `child`), kasting siyosati faqat mavjud spiker chegaralarida va bank sig‘imi doirasida ishlaydi.
