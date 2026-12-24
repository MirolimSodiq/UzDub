# Production Integration Guide: Scene-Aware Translation & Scene Mix

This document summarizes the production wiring of `tools/scene_editor.py` into `studio/server.py` and `tools/scene_mix.py` into `dub.py`.

## 1. Scene-Aware Uzbek Translation (`studio/server.py` + `tools/scene_editor.py`)

### Environment Settings
| Variable | Default | Description |
| --- | --- | --- |
| `UZ_SCENE_EDITOR` | `1` (enabled) | Enables scene-aware Uzbek dubbing translation end-to-end (`prepare_from_asr` -> `translate_lines_auto` -> `build_script_lines_from_utts` -> `script.json`). Set `UZ_SCENE_EDITOR=0` (`false`/`no`/`off`) to revert immediately to the legacy 30-line batch translator. |
| `UZ_TRANSLATION_MODEL` | `gemini-3.5-flash-lite` | Allowlisted translation model selector: `gemini-3.5-flash-lite` (default), `gemini-3.1-flash-lite` (cheaper trial), `gemini-2.5-flash`, `gemini-2.5-flash-lite`, or `local`. Unknown values safely fall back to `gemini-3.5-flash-lite`. |
| `UZ_LOCAL_LLM_MODEL` | `local` | Model field sent in the JSON payload when `UZ_TRANSLATION_MODEL=local`. |
| `DUB_OFFLINE` | `0` | Explicit offline guard (`DUB_OFFLINE=1` blocks all cloud and local LLM HTTP calls via `pipeline_state.guard_network_call`). |

### Behavior & Safeguards
- **Bounded API Requests (`<= 30` lines)**: `build_scene_chunks` splits long scenes cleanly (`max_editable_lines=28`, `max_whole_scene_lines=30`), and `pack_scene_chunks_into_batches` packs adjacent short scenes into `<= 30`-line batches with explicit `scene_boundaries` in `SCENE_META`. Global line IDs and cross-chunk next-different-speaker timing budgets are preserved across batch boundaries.
- **Gemini 3.5 Safety & Retries**: `generationConfig` sends only `{"responseMimeType": "application/json"}` (no sampling params such as `temperature`, `topP`, or `topK`). Retry count is bounded at `<= 4` attempts (unchanged from legacy).
- **Local-Only `llama-server` (`UZ_TRANSLATION_MODEL=local`)**: Sends OpenAI-compatible requests strictly to `http://127.0.0.1:8080/v1/chat/completions` with no credentials (`Authorization` / API key headers are omitted) and respects `DUB_OFFLINE=1`. On error or invalid JSON, it **never** falls back to Gemini, OpenAI, Claude, or Google Translate; affected lines are marked `translation_model="local_error"`, `needs_review=True`, `review_blocking=True`.
- **Prompting & Fact-Preserving Selection**:
  - Frames the model as a professional Uzbek cinema dubbing editor.
  - Preserves deliberate foreign-language readings (`keep_foreign` / `foreign_kept`).
  - Requests concise/alternative variants **only** for `tight: true` / `very_tight: true` lines.
  - Rejects any candidate that drops numbers, fractions, negation, proper names/glossary terms, foreign readings, or flips `sen`/`siz` register.
  - Distinguishes polite interruptions/disbelief short replies (`Excuse me?`, `Oh, yeah?`, `Pardon?`, `Really?`) from ordinary affirmatives (`Yes`/`Yeah` -> `Ha`). Prefers natural spoken Uzbek (`Labbay?`, `Kechirasiz?`, `Xo'sh?`, `Rostdanmi?`), avoids flat `[curious] Ha?` grunts, and allows tight ~0.52s slots before the next speaker with non-blocking review (`needs_review=True`).
- **Script Metadata Carried**: `build_script_lines_from_utts` carries `scene_id`, `scene_role`, `role_confidence`, `plot_relevant`, `selected_candidate`, `estimated_sec_nnls`, `natural_budget_s`, `max_budget_s`, `intentional_source_overlap`, `address_style`, `foreign_kept`, and `scene_editor_fallback` into `script.json`, merging translation review flags with timing/ASR review flags from `workflow.enrich` without overwriting either.

## 2. Scene Mix & Whisper DSP (`dub.py` + `tools/scene_mix.py`)

### CLI Flags
- `--scene-mix` / `--no-scene-mix` (default: `--scene-mix` ON): Enables conservative `scene_mix` adaptive crowd attenuation, true whisper DSP, and reaction lexical-bleed review. Pass `--no-scene-mix` to opt out cleanly to legacy gain/mix behavior.
- `--whisper-dsp` / `--no-whisper-dsp` (default: `--whisper-dsp` ON when `--scene-mix` is active): Enables smooth, length-preserving, voiced-protected whisper DSP strictly on confirmed whisper lines.
- Active mode (`scene_mix=on|off, whisper_dsp=on|off`) is logged clearly at `stage_mix` start and recorded in `fit.json`, `reactions_report.json`, and pipeline stage state.

### Behavior & Safeguards
- **Conservative Role Attenuation & No Double Gain**:
  - Only confidently labeled `incidental_crowd` lines (confidence `>= 0.75`, not `plot_relevant`) receive automatic attenuation (deeper under active lead lines).
  - `lead`, `supporting`, `offscreen`, `unknown`, and manual/locked lines receive `0.0 dB` extra cut and are never auto-muted.
  - Avoids double lowering when source vocals are already quiet or `far_bg_extra_db` already lowered the line; applies a single final RMS scaling step to `target_db` (honest `gain_rel_db`, `far_bg_extra_db`, `scene_mix_extra_db`, `target_db` recorded in `fit.json`).
  - Explicit `mix_override` (`role`, `gain_db`, `gain_rel_db`, `extra_gain_db`, `mute`, `whisper_dsp`, `keep_original_reaction`) takes highest precedence.
- **True Whispers vs Quiet Spoken**: `classify_whisper_vs_quiet` requires explicit acoustic evidence or uncontradicted whisper flags (never low volume or `cinema_far` alone). Voiced speech contradicting a whisper tag is protected as `quiet_spoken` (`whisper_needs_review=True`).
- **Original Wordless Reactions & Lexical Bleed Review**: Each candidate in `reactions_report.json` is evaluated via `evaluate_original_reaction_candidate` against `02_asr/scribe.json` word/event spans (or `None` when absent), recording `lexical_bleed_risk`, `bleed_words`, `scene_mix_reaction_decision`, and `reaction_bleed_summary`.

## 3. Known Limitations
- **Historical Projects Unchanged**: Existing `work/`, `output/`, and `input/` projects are not modified automatically; new settings apply only when running new jobs or explicit re-mixes.
- **Role Labels Depend on Upstream Evidence**: When `scene_role` is absent or low-confidence (e.g., legacy scripts or ambiguous speakers), `scene_mix` intentionally defaults to `unknown` (`0.0 dB` extra cut) rather than guessing.
- **Local LLM JSON Compliance**: Smaller local `llama-server` models may occasionally omit global IDs or return malformed JSON; strict ID/type parsing and `review_blocking=True` will hold such lines for manual review instead of silently falling back to cloud APIs.
- **Short-Reply Nuance**: Short interruption/disbelief cues are detected heuristically for common English forms; unusual idioms or non-English source languages still rely primarily on the dubbing-editor prompt and human review in Studio.
- **Reaction Audio Masking vs Review**: `scene_mix` audits and flags lexical bleed risk on `reactions_report.json` candidates while `reaction_layers.py` remains responsible for audio-level masking of `asr_word_mask` and `orig_speech`.
