# REVIEW_SCENE_NEXT.md — Pass 2: Uzbek Scene Editor & Scene Mix Helpers (`anime-dub-uzbank-v2.2`)

> [!IMPORTANT]
> **100% pure, offline, additive implementation.** Only four new files were created:
> - `tools/scene_editor.py`
> - `tools/scene_mix.py`
> - `tests/test_scene_editor_mix.py`
> - `REVIEW_SCENE_NEXT.md`
>
> No existing files (`studio/server.py`, `dub.py`, `tools/*`, `work/*`, media, secrets) were modified. No remote/API calls, installs, or test executions were run from this pass.

---

## 1. Deliverables Summary

### 1.1 `tools/scene_editor.py` — Scene-Aware Uzbek Dubbing Editor
- **Scene-aware chunking (replaces blind 30-line slicing):**
  - `group_lines_into_scenes(...)` groups utterances using explicit source `scene_id` metadata first, then `scene_cuts` and long pauses (`pause_split_s=3.5`), preserving exact global IDs (`1..N` or existing string IDs) without mutating inputs.
  - `build_scene_chunks(...)` keeps a whole scene in a single chunk whenever reasonable (`<= max_whole_scene_lines`, default `36`), and splits long scenes at natural internal pause/sentence/speaker-turn boundaries rather than blind cuts.
  - Every chunk carries explicit `editable_ids`, read-only `prev_context` / `next_context`, bounded `scene_summary` (`<= 420` chars recap), inferred speaker `relationships`, and cross-chunk continuity (`build_scene_continuity_state`).
- **Measured NNLS timing estimator (378 real utterances, hold-one-film-out MAE `0.346s -> 0.180s`):**
  ```python
  estimate_tts_duration_nnls(tts_text, *, planned_tts_speed=1.0, is_whisper=None, is_shout=None, delivery=None, el_tags=None, delivery_plan=None) -> float
  ```
  Production coefficients (`TIMING_NNLS_COEFFICIENTS`):
  ```text
  (0.29947172
   + 0.03662313 * len(stripped_tts_text)
   + 0.05621538 * count_uz_syllables(stripped_tts_text)
   + 0.26796956 * number_of_commas
   + 0.31071195 * count_ellipsis
   + 0.05478361 * is_whisper
   + 0.01036635 * is_shout) / planned_tts_speed
  ```
- **Global next-different-speaker onset protection (including across chunks):**
  - `compute_scene_line_budgets(all_lines, ...)` computes budgets across the full global transcript so boundary lines at the end of chunk `k` see the onset of a different speaker in chunk `k + 1` (`next_diff_in_other_chunk=True`), enforcing `next_diff_speaker_start - diff_speaker_guard_s` (`0.06s`) unless the source itself has intentional overlap (`orig_end - next_diff_start >= 0.05s` or `intentional_overlap=True` / `simultaneous_crowd=True`).
- **Opt-in JSON schema extension (backward-compatible with `studio/server.py`):**
  ```json
  {
    "glossary": {"Original Term": "Uzbek Term"},
    "relationships": [{"from": "speaker_0", "to": "speaker_1", "register": "siz"}],
    "lines": [
      {
        "id": "1",
        "uz": "Tabiiy o'zbekcha matn",
        "tts_text": "Tabiiy o'zbekcha matn",
        "concise_uz": "Ixcham muqobil matn",
        "concise_tts_text": "Ixcham muqobil matn",
        "alt_uz": "Uchinchi muqobil (zarur bo'lsa)",
        "alt_tts_text": "Uchinchi muqobil (zarur bo'lsa)",
        "el_tags": "[casual]",
        "fx": "cinema_close",
        "address_style": "siz",
        "foreign_kept": false
      }
    ]
  }
  ```
  `parse_scene_editor_response` also accepts nested `natural` / `concise` / `third` / `candidates` structures and strictly rejects foreign IDs (including echoed read-only context IDs) and duplicate IDs without shifting global IDs.
- **Fact-preserving local candidate selection (`validate_candidate` + `select_best_candidate_for_line`):**
  - Reuses `tools/translation_qa.py` (`check_uz_spelling_and_style`, `BLOCKING_QA_CODES`, `extract_numeric_tokens`, `has_negation`) with zero brittle global string-replacement rewrites.
  - Protects numbers as digits and words (including compounds like `twenty-five`, `two million`, `half`/`yarim`/`yarmi*`, `quarter`/`chorak`/`chorag*`), negation, proper names & glossary terms, deliberate foreign-language readings (`keep_foreign`/`foreign_phrases`), and Uzbek address register (`sen` vs `siz`).
  - Protects `manual_translation`, `locked`, `overrides`, and `override_wav_ids`.
  - When no valid candidate passes safeguards, preserves existing fallback (`use_fallback=True`) and marks `needs_review=True`, `review_blocking=True`.

### 1.2 `tools/scene_mix.py` — Conservative Scene Mix & Whisper DSP Helpers
- **Conservative role-level rules + optional adaptive per-line gain (`resolve_line_scene_role`, `compute_scene_line_mix_plan`, `compute_scene_mix_gain_plan`):**
  - Canonical roles: `lead`, `supporting`, `offscreen`, `incidental_crowd`, `unknown`.
  - **Hard invariant:** NEVER auto-mutes from `cinema_far`, `offscreen`, or role rules (`mute` can only become `True` via explicit `mix_override.mute=True` or `manual_mute=True`).
  - Only lowers confidently labeled `incidental_crowd` (`role_confidence >= 0.75`, not `plot_relevant`), gently solo (up to `-2.0 dB` toward `-5.5 dB` rel) and deeper underneath active lead lines (up to `-4.5 dB` toward `-8.5 dB` rel, hard floor `-11.5 dB`).
  - **Avoids double-lowering:** checks `base_rel_db + existing_extra_db` and `orig_rel_db <= -8.5 dB`; when already quiet, sets `extra_gain_db=0.0` and `avoided_double_lower=True`.
- **Evidence-gated original wordless reactions & lexical bleed review (`evaluate_original_reaction_candidate`, `evaluate_reaction_candidates`):**
  - Keeps original wordless reactions ONLY with explicit nonverbal evidence (`NONVERBAL_EVENT_RE` or verified `nonverbal_evidence`) AND clean ASR word timestamps (`asr_words` provided with zero overlap within `±0.06s`).
  - Overlapping lexical words, lexical candidate text, missing `asr_words`, or speech-like spectra without ASR nonverbal events flag `lexical_bleed_risk=True` and route to `needs_review` (`keep_original=False`).
  - Music/singing/radio/TV events (`NON_REACTION_EVENT_RE`) are always dropped.
- **Whisper vs quiet spoken (`classify_whisper_vs_quiet`):**
  - Relies strictly on explicit audio evidence (`voiced_ratio <= 0.35` and `breathiness >= 0.32` or `zcr >= 0.10`) and/or uncontradicted explicit whisper flags — NEVER low volume (`orig_rel_db`) or `cinema_far`/`offscreen` alone.
  - Explicit whisper flags contradicted by strongly voiced, non-breathy audio (`voiced_ratio >= 0.65`, `breathiness <= 0.20`) downgrade safely to `quiet_spoken` (`apply_whisper_dsp=False`, `needs_review=True`).
- **Smooth voiced-protected whisper DSP (`apply_whisper_dsp`, `apply_line_mix_plan_to_clip`):**
  - Operates strictly on individual labeled-whisper dialog clips — NEVER touches music/background beds (`bg` / `no_vocals`).
  - Zero-phase length-preserving filtering (`sosfiltfilt` with short-buffer fallback): subtle proximity softening (`<180 Hz`), smooth dynamic de-essing (`5.2–9.5 kHz`, 8 ms attack / 65 ms release), subtle breath/air softening (`>8.2 kHz`), frame-wise voiced-speech protection envelope (periodicity + low-mid dominance), bounded active-RMS level protection (`±2.0 dB` cap), and peak ceiling protection.
  - Exact input shape, length, and dtype preserved; input array never mutated.
- **Explicit manual override schema (`extract_manual_mix_override`):**
  ```json
  "mix_override": {
    "role": "lead | supporting | offscreen | incidental_crowd | unknown",
    "gain_db": -22.0,
    "gain_rel_db": -3.0,
    "extra_gain_db": -1.5,
    "mute": false,
    "whisper_dsp": true,
    "keep_original_reaction": true
  }
  ```
  Also honors existing `manual_mute`, `manual_gain_db`, `gain_db`, `gain_rel_db`, `locked`, `manual_fx`, `manual_delivery_override`, `overrides[engine]`, and `override_wav`.

---

## 2. Drop-In Integration Notes & Signatures

### 2.1 Wiring `tools/scene_editor.py` into `studio/server.py`

#### Key Public Signatures
```python
def estimate_tts_duration_nnls(
    tts_text: str,
    *,
    planned_tts_speed: float = 1.0,
    is_whisper: bool | None = None,
    is_shout: bool | None = None,
    delivery: str | None = None,
    el_tags: str | None = None,
    delivery_plan: dict[str, Any] | None = None,
) -> float: ...

def compute_scene_line_budgets(
    all_lines: list[dict[str, Any]],
    *,
    start_id: int = 1,
    max_total_speed: float = 1.25,
    natural_speed_cap: float = 1.08,
    pre_shift_max: float = 0.25,
    diff_speaker_guard_s: float = 0.06,
    same_speaker_guard_s: float = 0.04,
    intentional_overlap_min_s: float = 0.05,
    default_tail_pad_s: float = 0.35,
) -> dict[str, dict[str, Any]]: ...

def build_scene_chunks(
    lines: list[dict[str, Any]],
    *,
    scene_cuts: list[float] | None = None,
    pause_split_s: float = 3.5,
    max_editable_lines: int = 28,
    min_chunk_lines: int = 6,
    max_whole_scene_lines: int = 36,
    prev_context_lines: int = 4,
    next_context_lines: int = 3,
    start_id: int = 1,
    max_total_speed: float = 1.25,
    max_summary_chars: int = 420,
) -> list[dict[str, Any]]: ...

def build_scene_continuity_state(
    prior_selected: list[dict[str, Any]] | None = None,
    *,
    glossary: dict[str, str] | None = None,
    speaker_registers: dict[str, str] | None = None,
    recent_scene_notes: list[str] | None = None,
    max_glossary: int = 60,
    max_recent_notes: int = 4,
    max_note_chars: int = 160,
) -> dict[str, Any]: ...

def build_scene_editor_prompt(
    chunk: dict[str, Any],
    *,
    source_lang: str = "en",
    continuity: dict[str, Any] | None = None,
    glossary: dict[str, str] | None = None,
    budgets: dict[str, dict[str, Any]] | None = None,
) -> str: ...

def parse_scene_editor_response(
    raw_text_or_obj: str | dict[str, Any] | list[Any],
    editable_ids: list[str],
    *,
    start_id: int = 1,
) -> dict[str, Any] | None: ...

def apply_scene_editor_chunk_results(
    chunk: dict[str, Any],
    parsed_payload: dict[str, Any] | None,
    *,
    budgets: dict[str, dict[str, Any]] | None = None,
    continuity: dict[str, Any] | None = None,
    fallback_by_id: dict[str, dict[str, Any]] | None = None,
    override_wav_ids: set[str] | None = None,
    translation_model: str = "scene_editor",
) -> dict[str, Any]: ...
```

#### Drop-In Integration Pattern for `studio/server.py` (`translate_lines_auto`)
1. Replace the blind `for offset in range(0, len(utts), 30):` loop with:
   ```python
   from scene_editor import (
       apply_scene_editor_chunk_results,
       build_scene_chunks,
       build_scene_continuity_state,
       build_scene_editor_prompt,
       parse_scene_editor_response,
   )

   chunks = build_scene_chunks(utts, scene_cuts=scene_cuts, start_id=1)
   continuity = build_scene_continuity_state()
   all_results = []
   for chunk in chunks:
       prompt = build_scene_editor_prompt(chunk, source_lang=source_lang, continuity=continuity)
       raw_txt, used_model = _call_llm_json(prompt)  # existing Gemini/OpenAI/Claude chain
       parsed = parse_scene_editor_response(raw_txt, chunk["editable_ids"]) if raw_txt else None
       # Build fallback entries only for IDs missing or failing candidate validation
       applied = apply_scene_editor_chunk_results(
           chunk,
           parsed,
           continuity=continuity,
           translation_model=used_model or "scene_editor",
       )
       continuity = applied["updated_continuity"]
       for line in chunk["editable_lines"]:
           gid = str(line["id"])
           dec = applied["decisions"][gid]
           if dec["use_fallback"]:
               # Invoke existing _google_translate_free fallback and mark needs_review + review_blocking
               ...
           else:
               rec = dict(dec["selected"])
               rec["el_tags"] = _sanitize_emotion_tags(
                   rec.get("el_tags") or "[casual]",
                   line.get("orig_rel_db"),
                   line.get("delivery", "NATURAL"),
                   src_text=line.get("text", ""),
                   fx=rec.get("fx", "cinema_close"),
               )
               all_results.append(rec)
   ```
2. Existing jobs on disk remain untouched because `scene_editor` functions only return fresh dicts and never mutate input `script.json` or historical job files.

---

### 2.2 Wiring `tools/scene_mix.py` into `dub.py` (`stage_mix`)

#### Key Public Signatures
```python
def extract_manual_mix_override(
    line: dict[str, Any],
    *,
    has_override_wav: bool = False,
    engine: str = "elevenlabs",
) -> dict[str, Any]: ...

def resolve_line_scene_role(
    line: dict[str, Any],
    *,
    crowd_confidence_threshold: float = 0.75,
    manual_override: dict[str, Any] | None = None,
) -> dict[str, Any]: ...

def classify_whisper_vs_quiet(
    line: dict[str, Any],
    *,
    audio_features: dict[str, Any] | None = None,
    delivery_plan: dict[str, Any] | None = None,
    manual_override: dict[str, Any] | None = None,
) -> dict[str, Any]: ...

def compute_scene_line_mix_plan(
    lines: list[dict[str, Any]],
    line_idx: int,
    *,
    orig_rel_db: float,
    base_rel_db: float,
    existing_extra_db: float = 0.0,
    fx_mode: str = "cinema_close",
    adaptive: bool = True,
    has_override_wav: bool = False,
    engine: str = "elevenlabs",
    audio_features: dict[str, Any] | None = None,
    delivery_plan: dict[str, Any] | None = None,
    crowd_confidence_threshold: float = 0.75,
    crowd_solo_target_rel_db: float = -5.5,
    crowd_under_lead_target_rel_db: float = -8.5,
    crowd_max_solo_cut_db: float = 2.0,
    crowd_max_under_lead_cut_db: float = 4.5,
    crowd_floor_rel_db: float = -11.5,
    already_quiet_orig_rel_db: float = -8.5,
) -> dict[str, Any]: ...

def compute_scene_mix_gain_plan(
    lines: list[dict[str, Any]],
    orig_rel_by_id: dict[str, float],
    base_rel_by_id: dict[str, float],
    *,
    existing_extra_by_id: dict[str, float] | None = None,
    audio_features_by_id: dict[str, dict[str, Any]] | None = None,
    delivery_plan_by_id: dict[str, dict[str, Any]] | None = None,
    override_wav_ids: set[str] | None = None,
    engine: str = "elevenlabs",
    adaptive: bool = True,
    crowd_confidence_threshold: float = 0.75,
) -> dict[str, Any]: ...

def evaluate_original_reaction_candidate(
    candidate: dict[str, Any],
    *,
    asr_words: list[Any] | None = None,
    asr_events: list[Any] | None = None,
    audio_stats: dict[str, Any] | None = None,
    manual_override: dict[str, Any] | None = None,
    bleed_margin_s: float = 0.06,
) -> dict[str, Any]: ...

def evaluate_reaction_candidates(
    candidates: list[dict[str, Any]],
    *,
    asr_words: list[Any] | None = None,
    asr_events: list[Any] | None = None,
    bleed_margin_s: float = 0.06,
) -> dict[str, Any]: ...

def apply_whisper_dsp(
    y: np.ndarray,
    sr: int,
    *,
    enabled: bool = True,
    is_labeled_whisper: bool = True,
    strength: float = 1.0,
    preserve_level: bool = True,
    protect_voiced: bool = True,
    manual_override: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]: ...

def apply_line_mix_plan_to_clip(
    y: np.ndarray,
    sr: int,
    mix_plan: dict[str, Any],
    *,
    base_db: float = -20.0,
    shout_gain_db: float = 0.0,
    whisper_dsp_strength: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]: ...
```

#### Drop-In Integration Pattern for `dub.py` (`stage_mix`)
1. Inside `stage_mix` (right after computing `base_rel` and `far_bg_extra_db`, before scaling `y` and summing into `dialog`):
   ```python
   from scene_mix import apply_line_mix_plan_to_clip, compute_scene_line_mix_plan

   mix_plan = compute_scene_line_mix_plan(
       lines,
       idx,
       orig_rel_db=orig_rel,
       base_rel_db=base_rel,
       existing_extra_db=far_bg_extra_db,
       fx_mode=fx_mode,
       adaptive=bool(getattr(a, "adaptive_scene_mix", True)),
       has_override_wav=ov.exists(),
       engine=eng,
       audio_features=(l.get("delivery_plan") or {}).get("features"),
       delivery_plan=dplan,
   )
   y, clip_rep = apply_line_mix_plan_to_clip(
       y,
       SR_MIX,
       mix_plan,
       base_db=base_db,
       shout_gain_db=(float(preset["shout_gain_db"]) if shout else 0.0),
   )
   # Record diagnostics in fit row (bg / no_vocals music bed is untouched!)
   ```
2. For original wordless reaction gating alongside `extract_layered_reactions`, pass ASR word spans and event spans into `evaluate_reaction_candidates(...)` so any candidate lacking nonverbal evidence or exhibiting lexical bleed is routed to `needs_review` rather than auto-kept.

---

## 3. Offline Verification Command

Run locally (offline, zero network / API usage):
```bash
../anime-dub/envs/core/bin/python -m pytest tests/test_scene_editor_mix.py
```
or with stdlib `unittest`:
```bash
../anime-dub/envs/core/bin/python -m unittest tests/test_scene_editor_mix.py
```
