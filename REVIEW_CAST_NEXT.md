# REVIEW_CAST_NEXT.md — First Implementation Pass Report

## Scope & Safety
- **Project**: `anime-dub-uzbank-v2.2` only (no sibling directories modified).
- **Offline / zero paid calls**: All checks and tests ran offline (`DUB_OFFLINE=1`, 0 TTS/API calls, 0 installs, 0 remote changes, 0 file deletions).
- **Active project preservation**: `input/`, `output/`, `work/` (including `work/catch_me_uzbank_take2/script.json`, `voices.json`, and all cached audio), and local samples (`voice_bank_samples/studio_female_2.mp3`) were preserved untouched.
- **Verification honesty**: `work/catch_me_uzbank_take2` has no `av_review.json` (`AV_NOT_RUN`) and no `auto_cast_report.json`. Dry-run casting proposals and QA findings without active-speaker AV evidence are explicitly marked `AV_NOT_RUN` / `verified: false`, never described as verified.

---

## 1) Retired Voice: `UzBank_female_young` (`oyok9vPOzSqmPaxjxGyJ`, `studio_female_2.mp3`)
- **Retired ONLY**: `UzBank_female_young` (`oyok9vPOzSqmPaxjxGyJ`, `voice_bank_samples/studio_female_2.mp3`).
- **Kept active**: `UzBank_dub_female_young_1` (`BgBUvd6NrJOKcL6YNy4g`, `speaker_08_female_young_260Hz_104s.wav`) remains the active `female_young` voice.
- **Preserved**: Historical project files, local sample `studio_female_2.mp3`, and ElevenLabs library entries are not deleted.
- **Enforcement**:
  - `voice_bank.json`: Moved `UzBank_female_young` out of `archetypes.female_young` (`alt_voice_id`, `alt_voice_name`, `voices[]`) into `retired_voices` and `_archived.female_young_studio`.
  - `tools/auto_cast.py`: Added `RETIRED_VOICE_IDS`, `RETIRED_VOICE_NAMES`, `RETIRED_SAMPLE_BASENAMES`, `is_retired_voice()`, and `retired_voice_reassignment_hint()`. Filtered retired voices out of `iter_archetype_voices()` and `match_elevenlabs_voice()` (including ElevenLabs API fallback voices).
  - `tools/casting_policy.py` & `tools/workflow.py`: Excluded retired voices from `assign_voices_scene_aware()`, `collect_compatible_voice_options()`, `age_group_compatible()`, and `select_batch_speaker_voice()` (including stale voice locks). Stale selections in existing projects are flagged with actionable reassignment hints.
  - `dub.py`: Blocked new ElevenLabs synthesis in `stage_tts()` and `gen_elevenlabs()` with `RETIRED_VOICE` actionable reassignment errors whenever any line queued for synthesis (`todo`) uses a retired voice, while still allowing cached `stage_tts`, offline playback, and `stage_mix` remixing of historical WAVs.
  - `studio/server.py`, `studio/editor_api.py`, `studio/review_api.py`: Excluded retired voices from `_load_voice_bank_speakers()`, `_load_voice_catalog()`, `_match_voice_lock()`, auto-heal fallback, and review confirmation (`action="confirm"`). Blocked new TTS/STS synthesis (`handle_regen_line`, `handle_sts_line`, `_generate_tts_wav`, `collect_batch_tts_review_blockers`) with actionable reassignment payloads while keeping `/review/listen` and historical playback/remix functional.
  - `tools/qa_dub.py` & `tools/audit_uzbank.py`: Emit `RETIRED_VOICE` (confirmed error with reassignment hint) in `run_director_qa()` and expose `retired_voices` metadata in `audit_voice_bank()`.

---

## 2) Age-Band & Role-Aware Casting (Blocking Schoolgirl / Youthful Voices for Mature Adults)
- **`voice_bank.json`**:
  - Removed `UzBank_dub_female_young_1` from `archetypes.female_mid` (`alt_voice_id`, `alt_voice_name`, `voices[]`).
  - Added explicit `age_band` metadata (`child`, `young`, `young_adult`, `adult`, `mature_adult`) across archetypes and voice entries, including `UzBank_dub_female_1` (`adult`) and `UzBank_female_studio` (`young_adult`, `studio_female_1.mp3`).
- **`tools/auto_cast.py`**:
  - Added `get_voice_age_band()` (reads `voice_metadata`, `voices[]`, `alternates[]`, archetype metadata, and fallback defaults).
  - Extended `iter_archetype_voices()` to support `alternates[]` while excluding retired voices.
  - Extended `match_elevenlabs_voice(..., age_band="unknown")` to enforce `age_group_compatible()` across both UzBank and ElevenLabs fallbacks.
  - Updated `visual_cast_speakers_gemini()` prompt/parser to capture `age_band` and `role_hint` without hardcoding films or IDs.
- **`tools/casting_policy.py` & `tools/workflow.py` & `tools/qa_dub.py`**:
  - Added general, film-agnostic `infer_speaker_age_evidence()` combining:
    1. Explicit dialogue cues (`"a woman my age"`, `"at my age"`, `"shu yoshimda"` -> `mature_adult`; `"note from my mom"`, `"miss ... period"` -> `young` student, NOT mother).
    2. Character role/title cues (`teacher`/`muallima`/`substitute`/`mother`/`Mrs.`/`xonim`/`grandmother`/`elder` vs `student`/`schoolgirl`/`qiz`/`child`).
    3. Vision age evidence weighted by active-speaker AV status (`av_status == "verified"` vs `"av_not_run"` / `"conflict"`).
    4. F0 as a weak signal only (`weight=0.15`), never overriding dialogue/role/Vision and never creating a verified age band alone.
  - Added `evaluate_voice_age_fit()` and strengthened `age_group_compatible()`:
    - Blocks known `child`/`young`/`young_adult` voices (including `UzBank_dub_female_young_1` and `UzBank_female_studio`) for `mature_adult` speakers and blocks `female_young` for `adult` (`female_mid`), with no fallback bypass.
    - Blocks `adult`/`mature_adult` voices for `young` speakers when `want_age_band="young"` (allowing `young_adult` backup on scene collision or keeping unresolved for review).
    - Uses appropriate adult voice (`UzBank_dub_female_1`) for `mature_adult` with explicit `adult_backup_for_mature` review notice when no dedicated elder timbre exists.
    - Respects `locked` / `confirmed` / `manual` choices without overwriting, while emitting visible `locked_age_mismatch_warning`.
    - Surfaces `AV_NOT_RUN`, `UNKNOWN_AGE`, and `LOW_AGE_EVIDENCE` visibly with `verified: false`.

---

## 3) General Short-Response Context, Aspirated-Tag Prevention & Offline Vocal QA
- **`tools/translation_qa.py`**:
  - Added `classify_short_response_context()` and `evaluate_short_response_line()`:
    - Distinguishes `address_acknowledgment` (`"Excuse me."` -> `"Oh, yeah?"`, `"Hey."` -> `"Yes?"`, `"Sarah?"` -> `"Yes?"`) from `confirming_agreement` (`"Yeah."`, `"Yes."`), `interrupted_direction` (`"Yeah, it's-"` -> `"Ha, ana..."`), `negative_refusal` (`"No."` -> `"Yo'q!"`), `proper_name_or_call` (`"You're Frankie."` -> `"Frenki."`), `challenge_or_disbelief` (`"You can't beat me."` -> `"Oh, yeah?"`), and `clarification_question` (`"What?"`, `"He what?"`).
    - Recommends `"Labbay?"` when time fits (`>=0.34s`) and `"Ha, eshitaman."` only when enough time (`>=0.95s`); flags bare fragile `"Ha?"` on address acknowledgments and flags misapplied `"Labbay"` on non-address turns (no blanket `Yes→Labbay`).
  - Updated `build_auto_shorten_prompt()` and `studio/server.py` `build_translation_prompt()` with concise short-response rules.
- **`tools/delivery_engine.py`**:
  - Prevented aspirated tags (`[whispers]`, `[softly]`, `[sighs]`) on non-whisper short replies and fragile tags (`[curious]`, `[nervous]`, `[apologetic]`) on fragile aspirate-initial monosyllables (`Ha?`, `Ha.`, `Hm?`) in `resolve_delivery_plan()` (respecting `manual_delivery_override`).
  - Added offline `detect_missing_vocal_content()` measuring active RMS, periodic harmonic voiced duration (`voiced_sec` / `voiced_ratio`), spectral flatness, breathiness, and aspiration ratio — catches `BREATH_ONLY_REPLY` (`hhh`), `NO_VOCAL_CONTENT`, `SILENT_OR_EMPTY`, and `WEAK_SHORT_VOCAL` including short replies `<0.28s`.
  - Wired `detect_missing_vocal_content()` into `verify_tts_delivery()` before the `<0.28s` early return.
- **`tools/voice_direction.py`, `tools/director.py`, `tools/qa_dub.py`**:
  - Surfaced `BREATH_ONLY_REPLY`, `NO_VOCAL_CONTENT`, `WEAK_SHORT_VOCAL`, `SHORT_REPLY_RISK`, `RETIRED_VOICE`, `AGE_CAST_MISMATCH`, and `AGE_CAST_REVIEW` as actionable pre-release QA/review flags.
  - Preserved `automatic_retry=False` and `paid_requests=0`; breath-only short replies are routed to review (`LISTEN`), never blindly added to paid `retry_candidates`.

---

## 4) Dry-Run Proposal for Catch Me Take2 (No Active Files Modified)
- Saved separate dry-run proposal JSON at [catch_me_take2_proposed_cast_and_lines.json](file:///Users/macbook/Claude/Dubbing%20AI/anime-dub-uzbank-v2.2/tests/fixtures/catch_me_take2_proposed_cast_and_lines.json):
  - **Casting proposals (`av_status: "av_not_run"`, `verified: false`)**:
    - `speaker_1` (`#2, #4`, `2.52–5.36s`): retired `UzBank_female_young` -> `UzBank_dub_female_young_1` (notes `14.26s` scene-boundary proximity to `speaker_3`).
    - `speaker_6` (`#32`, `67.86–68.78s`): retired `UzBank_female_young` -> `UzBank_dub_female_young_1` (`30.72s` from `speaker_3`, zero conflict).
    - `speaker_8` (`#40–42, #46–50`, `97.18–122.70s`, `"a woman my age"`): `UzBank_female_studio` (`young_adult`, too young) -> `UzBank_dub_female_1` (`adult_backup_for_mature`, `needs_review: true`). Scene conflict check: `13.54s` before Paula `speaker_10` (`#56` at `136.24s`, different scene separated by Principal `#51/#54`, flagged for review within 18s window); `47.40s` before Davenport `speaker_12` (`#67–68` at `170.10–171.78s`, zero conflict).
    - `speaker_10` (Paula): keeps `UzBank_dub_female_1` with `UNKNOWN_AGE` / `AV_NOT_RUN` + `13.54s` scene-boundary review note.
    - `speaker_12` (Devenport xonim): `UzBank_female_studio` -> `UzBank_dub_female_1` (`47.40s` from `speaker_8`, `33.34s` from `speaker_10`, zero conflict with `speaker_11` who uses `UzBank_dub_female_young_1`).
  - **Line corrections**:
    - `#2` (`"Excuse me."` -> `"Oh, yeah?"`, `avail_s=0.46s`): `[curious] Ha?` -> `[casual] Labbay?` (`"Ha, eshitaman."` rejected as too long for `0.46s`).
    - `#70` (`"Hey."` -> `"Yes?"`, `avail_s=0.94s`): `[curious] Ha?` -> `[casual] Labbay?`.
    - Preserved non-address turns (no blanket `Yes→Labbay`): `#4` (`"Ha, ana..."`), `#19` (`"Yo'q!"`), `#72` (`"Nima?"`), `#77` (`"Ha."`), `#81` (`"Ha."`), `#82` (`"Frenki."`).

---

## 5) Files Changed
- `voice_bank.json`
- `tools/auto_cast.py`
- `tools/casting_policy.py`
- `tools/workflow.py`
- `tools/translation_qa.py`
- `tools/delivery_engine.py`
- `tools/voice_direction.py`
- `tools/director.py`
- `tools/qa_dub.py`
- `tools/audit_uzbank.py`
- `dub.py`
- `studio/server.py`
- `studio/editor_api.py`
- `studio/review_api.py`
- `tests/fixtures/catch_me_take2_proposed_cast_and_lines.json` (new, dry-run proposal only)
- `tests/test_retire_age_short_reply.py` (new offline tests)
- `REVIEW_CAST_NEXT.md` (this report)

---

## 6) Actual Offline Tests Executed
Note: `../anime-dub/envs/core/bin/python -m pytest` is not installed in the `core` env (`No module named pytest`), so tests were executed with `unittest`:

1. `../anime-dub/envs/core/bin/python -m unittest discover -s tests`
   - Result: **Ran 129 tests in 15.571s — OK** (0 failures, 0 errors).
   - Covered existing suites plus `test_retire_age_short_reply.py` (9 tests covering retired voice exclusion across bank/fallbacks/locks/UI/synthesis/offline remix, age-band & role evidence across films including high-F0 older woman, unknown age / `AV_NOT_RUN`, locked-choice warnings, contextual short responses, aspirated-tag prevention, offline breath-only/missing-vocal SYNTH detection without paid retries, and read-only Take2 QA + fixture validation) as well as `test_ages_workflow.py` and `test_mature_priority.py`.
2. `../anime-dub/envs/core/bin/python -m unittest tests/test_retire_age_short_reply.py -v`
   - Result: **Ran 9 tests in 2.608s — OK** (all 9 new regression tests passed).
