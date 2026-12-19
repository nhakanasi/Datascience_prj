# Pipeline deep-dive

This is the detail layer behind README.md: what each diagram node actually does, which
module implements it, where its code came from, and every non-obvious gotcha worth knowing
before you touch it. See `synthesis.drawio.png` for the diagram itself.

## Diagram → code map

```
Non-vocal sound (VocalSound)  ──┐
                                 ├─► SeedVC v1 ──► Splice ──► Para recording ──┐
Speech recording ───────────────┘                                              ├─► new dataset
Transcription ──► Qwen/Gemini (add tag) ──────────────────────► new transcript ┘
                        ▲
     "random matching tag" feedback arrow (Para recording → Non-vocal sound)
```

| Diagram node | Module | Notes |
|---|---|---|
| Non-vocal sound (VocalSound dataset) | `para_synth/vocalsound.py` | download, class taxonomy, tag→class mapping |
| (which clip of that class — implicit) | `para_synth/selection.py` | matches the axes Seed-VC does *not* regenerate; see "Clip selection" below |
| Speech recording | `para_synth/dataset.py` | `data/raw/audio/{id}.wav`, or a row of the JSONL manifest `paths.manifest` names |
| Transcription | `para_synth/dataset.py`, `para_synth/asr.py` | `data/raw/transcripts/{id}.txt`; `asr.py` fills gaps for audio-only input |
| (candidate positions — implicit) | `para_synth/slots.py`, `para_synth/vad.py` | the pauses each recording offers, as positions in its transcript; see "Slot-constrained tag placement" below |
| Qwen/Gemini (add tag) | `para_synth/tagging.py` | writes `data/tagged/transcripts/{id}.txt`, choosing one of those positions |
| SeedVC v1 | `para_synth/seedvc.py` | re-voices the VocalSound clip into the speaker's timbre |
| (alignment — implicit, needed for "Splice" to be more than a guess) | `para_synth/align/` | qwen3 → mms → proportional, first success wins |
| Splice | `para_synth/audio_utils.py: splice()` | inserts the re-voiced clip at the aligned timestamp |
| (quality filtering — implicit) | `para_synth/nisqa.py`, `audio_utils.py: splice_boundary_activity()` | NISQA MOS on the finished recording, plus how far into speech the event was inserted; see "Quality filtering" below |
| Para recording + new transcript → new dataset | `para_synth/pipeline.py` | writes `metadata_synth.jsonl`, then `metadata_filtered.jsonl` |
| "random matching tag" feedback arrow | `para_synth/vocalsound.py: match_vs_class()` | random `VS_CLASSES` pick when a tag can't be matched to a class |

## Staged execution

`para-synth run` is a chain of independently runnable stages, not one monolithic pass. Each
stage persists what it produced, keyed by row id, and on the next invocation skips rows that
artifact already covers — so re-tuning something cheap never re-pays for something expensive
upstream. That matters here because the stages differ in cost by orders of magnitude:
alignment is one forward pass per row, synthesis is 50 diffusion steps per row (~30s on a
5070 Ti, ~9 min on CPU), and filtering is under a second per row.

| stage | command | reads | writes |
|---|---|---|---|
| asr *(optional)* | `para-synth transcribe` | `data/raw/audio/` | `data/raw/transcripts/{id}.txt` |
| slots | `para-synth slots` | raw transcripts + audio | `stages/slots.jsonl` — `{id, candidates: [{i, time_s, pause_s, char_offset, before, after}]}` |
| tag | `para-synth tag-transcripts` | `slots.jsonl` + audio | `data/tagged/transcripts/{id}.txt` + `stages/tagged.jsonl` — `{id, tag, slot_i, insert_at_s, pause_s}` |
| align | `para-synth align` | tagged manifest, `tagged.jsonl` | `data/work/stages/align.jsonl` — `{id, insert_at_s, insert_stage}` |
| synth | `para-synth synth` | `align.jsonl` | `para_{id}.wav` + `metadata_synth.jsonl` |
| filter | `para-synth filter` | `metadata_synth.jsonl` | `stages/quality.jsonl` + `metadata_filtered.jsonl` |
| export | `para-synth export` | `metadata_filtered.jsonl` | `manifest.jsonl` — the passing rows in the caller's own JSONL shape |

`slots` and `tag` apply to untagged input, from a transcript directory or from a JSONL
manifest whose `text` carries no `[tag]` — the tagged transcript lands in
`paths.tagged_transcript_dir` as `{id}.txt` either way, and for the manifest case
`dataset.overlay_tagged_text()` folds it back over the inline text so `align` onwards see the
tag. A manifest that arrives already tagged skips both and starts at `align`. `para-synth run` runs align → synth → filter, skipping filter when it has no criteria
configured at all (`quality.nisqa.enabled: false` *and* `quality.max_boundary_activity:
null`). The first two stages take `--limit N`; all of them take `--force` to redo rows
they've already done.

Resume is keyed on evidence, not just on a row id being present:

- **synth** treats a row as done only when its metadata entry *and* its `para_*.wav` both
  exist, so deleting an output file is enough to make it rebuild exactly that row.
- **filter** caches its two measures against different evidence, because they depend on
  different things. The NISQA scores are stored against the size+mtime of the file they
  scored, so a row that `synth --force` re-rendered gets re-scored while everything else
  stays cached. (Seed-VC's diffusion is stochastic and this repo doesn't seed its
  subprocess, so a forced re-render really is a different take, not a byte-identical one.)
  The splice-boundary measure is stored against the row's `splice_at_s`, since that and the
  source recording are all it depends on.
- Stage artifacts accumulate rather than being truncated: running a stage with `--limit 5`
  after a full run leaves the other 15 rows' entries in place.

The tagged transcripts and the raw audio are the pipeline's inputs, so `align` and `synth`
both re-read the manifest; nothing caches the manifest itself.

## Notebook provenance

`reference/notebook45ee5319ae.ipynb` is the original Kaggle notebook this repo was built
from. Its own cell-by-cell markdown is worth reading directly for the reasoning behind each
piece; this table is just the map from cell to module:

| Notebook cell(s) | Module |
|---|---|
| 2 (clone seed-vc, pip install) | `seedvc.py: setup_seedvc()` |
| 3 (protobuf/transformers/peft/uroman fixes) | `env_check.py`, gotchas below |
| 5–7 (config, VS_PAT, VS_DIR discovery) | `config.py`, `vocalsound.py` |
| 9 (shared audio utils) | `audio_utils.py` — verbatim port |
| 11–13 (dataset discovery, metadata load, tag extraction) | `dataset.py` — generalized to local `audio/`+`transcripts/` folders, with the notebook's `metadata (1).jsonl` shape kept as an alternative input (`paths.manifest`) and as the export format |
| 15 (tag → VocalSound class mapping) | `vocalsound.py: match_vs_class()` |
| 17 (speaker-similarity QC) | `quality.py` — WavLM in the notebook; CAM++ added, see below |
| 8, 19 (MMS_FA + proportional fallback) | `align/mms.py`, `align/proportional.py` |
| 9-10, 21, 23 (MFA conda bootstrap, batch align, TextGrid parsing) | *not ported — see "Alignment stage order"* |
| 25 (pick clip, run seed-vc, splice, write dataset) | `seedvc.py: run_seedvc()`, `pipeline.py` |
| 27 (listen & inspect) | `cli.py: cmd_inspect` |
| *not in the notebook* — the diagram's Qwen/Gemini tagging box | `tagging.py` — new code; the notebook's own cell 11 markdown says tagging happened upstream of it |
| *not in the notebook* — audio-only input | `asr.py` — new code, Qwen3-ASR |
| *not in the notebook* — Qwen3-ForcedAligner | `align/qwen3.py` — new code, added as the preferred alignment stage |
| *not in the notebook* — adaptive splice boundary conditioning | `audio_utils.py: adaptive_splice()` — new code, `splice.mode: adaptive` |
| *not in the notebook* — tempo-matched splice | `audio_utils.py: tempo_splice()` — new code, `splice.mode: tempo` (the default) |

## Splicing: fixed vs. adaptive vs. tempo

Selected by `splice.mode` in config. **`tempo` is the default** — see the measurements below
for why the other two aren't.

`splice()` (`mode: fixed`, the notebook's original) always applies the same fixed `fade_ms`
envelope to the insert and the same fixed `pad_ms` silence on both sides, regardless of
what's actually at the cut point. Two things went wrong with it on the first real batch:

- It **never fades the speech at all** — it concatenates `speech[:cut]` directly. Since the
  cut comes from forced alignment rather than a silence heuristic, it lands mid-phonation:
  measured at **20/20 rows** of the first batch, every one a hard waveform discontinuity.
- Its `fade_ms` envelope applies only to the insert, and the insert arrives from Seed-VC
  with **~140ms of leading/trailing silence** (`_finalize_clip` zero-pads short clips to
  ≥1s for Seed-VC's chunker, and Seed-VC returns that padding). So the fade was spent
  entirely on silence while the event still began at full amplitude. `pipeline.py` now
  re-trims the *converted* audio (`trim_event(..., pad_s=0.0)`) before any mode splices it —
  the silence around an event has to be one the splice chose, not one inherited from the
  chunker.

`adaptive_splice()` (`mode: adaptive`) inspects each of the *two* junctions (speech→insert,
insert→speech) independently: it measures the boundary's RMS against that segment's own
overall level (`boundary_is_active()`), and only pays for a cosine fade + a wider
`max_gap_ms` bridge where the boundary actually needs it. Sound in principle, but the
conditional turned out to buy nothing in practice — the boundary is active essentially
always, so the test only adds a way to be wrong.

`tempo_splice()` (`mode: tempo`, the default) drops the conditional and fixes the gap
length, which neither other mode addresses:

- **Exponential fades at both junctions**, unconditionally — speech faded out into the
  event, event faded in, and symmetrically at the resume (cutting mid-word means the
  resumed speech also *starts* mid-word). Exponential rather than cosine because it damps
  fast and, mirrored, reaches 50% in the first 14% of the fade — preserving the attack of
  laughter/cough/sneeze, which a symmetric fade audibly muffles.
- **A gap sized to the speaker's own tempo.** `speech_pause_s()` takes the median gap
  between voiced runs in that utterance. Measured across the first batch these span
  **40–400ms per speaker** (median ~130ms), against the fixed `pad_ms: 10` — shorter than
  any real pause, so an event dropped in with one reads as spliced no matter how clean the
  fades are. Self-calibrating for the same reason `speaker_energy_score` is, and clamped so
  a pause-free recording can't collapse the gap and one dramatic silence can't stretch it.

Measured A/B over all 20 rows (max sample-to-sample step at the junction, lower = less
audible as a cut): mean **0.04065 → 0.00067, a 61x reduction**, improving on every row.

**Re-measured after slots, the budget and the gap shaping** (`scripts/measure_splice.py
--run <dir>`, 16 rows): the step *across* the cut is mean **0.00163 → 0.00012, 13.7x**,
better on 15/16 rows, and on 10 of them the faded arm's step is below one PCM_16 code — i.e.
it does not exist in the file that gets written. The ratio fell because the naive arm
improved, not because this one got worse: slot-constrained placement puts the cut in real
silence, so `splice()`'s mean dropped 0.04065 → 0.00163 and there is far less discontinuity
left to remove. Once both arms are near zero the ratio stops being the interesting number and
the absolute step is what to read. The script also prints the largest step in a ±5ms window,
where the tempo arm reads *higher* (0.00295 → 0.00719) — that window contains the fade and
the event's attack, and `level_insert` puts the event at the context RMS rather than well
under the speech peak `splice()` aims at. A loud event is not a click.

Both bridges are `matched_room_tone()` — the recording's own floor (`quietest_window()`), not
true digital silence, since a hard zero between two segments that both have real background
noise reads as an artificial mute.

### Three later corrections to `tempo_splice`

The three above were measured against the *pre-slots* pipeline, where the cut landed
mid-phonation on 20/20 rows. Slot-constrained placement changed the premise — the cut is now
in real silence by construction — and that exposed three things the original got wrong:

- **The gap was additive, not a budget.** `slots.Slot.time_s` is the midpoint of a VAD pause,
  so each side of the cut already carries `pause_s/2 + vad.edge_margin_s` of silence, and a
  full tempo gap was then added on top of it. `existing_silence_s()` measures what each side
  already has and only the shortfall is inserted, clamped at zero (silence already in the
  recording is the speaker's own audio and is never shortened). Measured on a synthetic take
  with a 600ms pause: total silence around the event **1389ms → 857ms**; with a 150ms pause,
  **233ms → 140ms**. It is measured rather than read off `Slot.pause_s` so it also covers the
  paths with no slot (a pre-tagged manifest, `vad.on_no_pause: keep`) and doesn't assume the
  VAD midpoint is the *acoustic* midpoint. Its first implementation used
  `split_nonsilent()`'s interval edges and was replaced: that detector frames at 2048 samples
  and pads run edges by `frame_length // 2` (~46ms), so a cut 50ms inside a genuine 600ms
  pause came back as 0ms of silence on both sides. A 10ms analysis window resolves it to
  within one frame.
- **One symmetric gap can be right on at most one side.** The respiratory state an event
  *ends* in is not the one it starts in: a laugh ends on depleted lungs and needs a trailing
  beat plus an intake before speech resumes, a sniff ends ready to phonate.
  `vocalsound.GAP_SHAPE` supplies `(pre_scale, post_scale)` per class, multiplying the
  speaker's own measured pause — relative terms on a per-speaker base, never absolute
  milliseconds. **These are priors, not measurements from this corpus**, unlike everything
  else on this page; the physical claim behind their direction is sound, the magnitudes want
  tuning by ear. `splice.gap_shape` overrides them without a code change.

  **Measured, the shaping is nearly inert at `gap_scale: 1.0`** (`scripts/measure_splice.py`,
  16 rows): the budget binds on the pre side on **1/16** rows and on the post side on 7/16.
  The two interact by construction — a slot cut is the midpoint of a VAD pause, so each side
  arrives with `pause_s/2 + vad.edge_margin_s` of silence, measured 0.30–0.53s per side,
  against a target of `median_pause × scale` where the median pause is 0.07–0.40s. The
  shortfall is therefore usually zero and the class prior changes nothing. Because the budget
  never *shortens* existing silence, `pre_scale < 1` can only ever be inert on this path;
  only `post_scale > 1` (laughter 1.4, sneeze 1.3, sigh 1.2) has any room to act, which is
  why the post side binds seven times more often. Raising `gap_scale` is what makes the
  shaping observable at all: the median row needs `gap_scale` **1.46** before its post side
  binds and **4.99** before its pre side does, the latter far past anything these recordings'
  own rhythm would justify (at 2.0 the split is 10/16 post against 2/16 pre).
  So: tune `gap_scale` first and by ear, then `GAP_SHAPE`, and check `add_pre`/`add_post` in
  that script before concluding a prior is wrong — a prior with no output is not evidence
  against itself.
- **The bridge was white noise.** `matched_room_tone()` synthesized Gaussian noise matched to
  the floor's RMS but not to its *spectrum*, and real noise floors are strongly
  low-frequency-tilted — a denoised or band-limited corpus has almost no HF floor at all.
  Measured on a synthetic take whose floor carries 1.5% of its energy above 2kHz, the
  synthesized bridge carried **82%**: a short puff of hiss appearing exactly where the edit
  is, i.e. *more* audible than the silence it replaced. It now tiles `quietest_window()`'s
  real samples (seam-crossfaded by `_loopable`, start phase from the run's RNG), which
  carries the true spectrum by construction — measured 1.3% against the floor's 1.5%. The
  synthesized path survives only as a fallback for a reference too short to tile.

Two smaller fixes alongside them. `matched_room_tone()` drew from numpy's **global** RNG, so
`seed:` never actually reproduced the bridge; it now takes the run's `Config.rng(row.id)`.
And the event's level was set from `max(|speech|)` over the whole utterance, so one plosive
or stray click anywhere in a 20-second take set it — measured, a single 0.99 sample moved the
event **+10.4 dB**. `level_insert()` with `splice.level_ref: context_rms` references the RMS
of the `selection.context_s` seconds before the cut instead (**+0.00 dB** under the same
click), which also removes a real inconsistency: `selection.speaker_energy_score` already
matches clip intensity against that same local window, so the two stages had been referenced
to different things. Per-class `vocalsound.LEVEL_OFFSET_DB` then moves each class off that
baseline — a laugh sits above conversational RMS and a sniff below, so one target is wrong
for both in opposite directions. `context_gain_db` is a separate config field from
`para_gain_db` on purpose: they are different quantities (dB vs. local RMS, versus dB under
the global peak) and one field meaning either depending on a neighbouring field is a trap.

Deliberately *not* implemented: full mel-spectrogram + neural-vocoder (e.g. HiFi-GAN)
resynthesis of the stitched waveform. That approach regenerates the *entire* recording's
phase through a vocoder, not just the two junctions — this pipeline's whole purpose is
augmenting real recordings with a real re-voiced event while leaving the rest of the speaker's
audio untouched, so full resynthesis works against that goal (timbre/naturalness drift across
audio that should stay byte-for-byte original) for a problem the two-junction fade +
tempo-matched gap already solves without an extra model dependency.

## Alignment stage order

`para_synth/align/__init__.py: AlignmentPipeline.find_insert_time()` tries, first success
wins:

1. **qwen3** (`align/qwen3.py`) — Qwen3-ForcedAligner-0.6B. No pronunciation dictionary
   needed, handles Vietnamese natively. Resolves every row in practice (20/20 on each real
   batch run so far), so the stages below are backstops, not a rotation.
2. **mms** (`align/mms.py`) — torchaudio's built-in `MMS_FA` bundle. No extra download.
3. **proportional** (`align/proportional.py`) — no acoustic info at all: assumes constant
   speaking rate, places the tag at the same word-fraction through the audio, then snaps to
   the nearest real silence. Last resort only.

A real alignment result (stages 1–2) is trusted as the *word boundary* it reports — no
silence-snapping inside the aligner — since the tag is a post-hoc LLM annotation and there's
no guarantee of a genuine pause where it belongs. Only stage 3 snaps to a nearby quiet spot
internally, since it has no acoustic grounding to begin with. What every stage's output then
passes through is the VAD pause check below.

## Slot-constrained tag placement

`para_synth/slots.py` and the `slots` stage, for input that arrives untagged.

Where the tag goes in the transcript and where the cut goes in the audio are the same
decision, so the pipeline makes it once. `slots` runs pause detection (`vad.pause_intervals`)
and the forced aligner's word table over the *untagged* transcript, keeps the pauses that fall
in a gap between two aligned words, and writes them out as numbered candidate positions. The
tagger then shows the model the transcript with `<1>`, `<2>` … at exactly those positions,
plays it the recording, and accepts only `{"slot": N, "tag": "..."}`; the tagged text is built
locally by inserting `[tag]` at that slot's character offset, never echoed back by the model.
`align` reads the chosen slot's time straight out of `stages/tagged.jsonl` — the aligner does
not run a second time, and no snapping is needed, because the cut sits in a measured pause by
construction.

This is SynParaSpeech's ordering (arXiv:2509.14946), which segments with VAD first and has the
LLM insert the tag "at the boundary of relevant text segments" — and is why that paper needs
no crossfade or smoothing anywhere.

Measured on the 20-row batch: 16 rows offer at least one position (47 in total, median 2 per
row, pause widths 0.20–1.20s) and 4 offer none. Those 4 are **skipped** rather than tagged
freely, which is the whole point — every delivered row is then spliced into real silence, at a
~20% yield cost on a corpus of near-continuous podcast speech. Set
`tagging.slot_constrained: false` for the old free-placement behaviour.

Two things fail closed, because a wrong character offset would put the tag between different
words than the audio cut falls between:

- The aligner tokenizes internally and drops tokens that clean to nothing. These Vietnamese
  transcripts contain standalone `,` tokens, so the aligner's word index is *not* the
  transcript's token index. `map_words_to_tokens()` walks both and returns `None` the moment a
  real word fails to line up; the row then offers no slots and is skipped.
- Only the qwen3 backend produces a word table. MMS returns a single boundary and the
  proportional fallback has no acoustic grounding, so both yield no slots at all.

## VAD pause snapping

`para_synth/vad.py: snap_insert_time()`, applied to every aligned time in the `align` stage.
This is the *repair* path, and it now runs only for input that arrives pre-tagged, where the
tag's position was decided upstream and the slot stage above has nothing to constrain. Rows
that came through `slots` skip it entirely.

A word boundary is not a pause. In connected speech the join between two words is usually
continuous phonation, so the aligned cut lands mid-voice routinely — measured worst-junction
activity on the first real 20-row batch spanned 0.04–1.76 with a **median of 0.85**, i.e. the
typical cut fell on speech nearly as loud as the segment average. `quality.max_boundary_activity`
catches that in `filter` and rejects the row; this stage tries to *prevent* it by moving the
cut onto a real pause first.

Backends (`vad.backend`): `silero` (a trained speech/non-speech classifier — robust exactly
where an energy threshold misfires, since a breath reads as "not silent" to RMS but "not
speech" to a VAD, and breaths live in the gaps between utterances; weights ship inside the pip
package so it stays offline) and `energy` (`split_nonsilent`'s frame RMS — no extra dependency,
the automatic fallback, but it smears speech ~one 128ms analysis frame into adjacent silence
and so under-measures pause width by about that much).

Outcomes recorded per row in `stages/align.jsonl` as `vad_status`, alongside the pre-snap
`insert_at_aligned_s`, so a moved or dropped row is explainable without re-running the aligner:
`in_pause` (already inside a pause; moved to its midpoint, the furthest point from either
speech edge), `snapped`, `no_pause`, `disabled`.

### Why the shift budget is small, and why `on_no_pause` defaults to `keep`

`vad.max_shift_s` is a **semantic** bound, not an acoustic one: the aligner placed the tag
between two specific words, and moving the event far from there inserts it between *different*
words than the transcript claims.

That bound collides with what the corpus actually looks like. Measured on the same 20-row
batch: distance from the aligned position to the nearest qualifying pause was **median 2.02s**
(min 0.28, max 13.65), and **3 of 20 recordings had no qualifying pause at all** — these are
15–20s of near-continuous Vietnamese speech with only 0–7 pauses each. Yield by budget:

| `max_shift_s` | rows that snap |
|---|---|
| 0.3 | 1/17 |
| 0.5 (default) | 1/17 |
| 1.0 | 4/17 |
| 2.0 | 7/17 |

So a budget big enough to reach a pause on most rows is well past the point where placement
stops matching the transcript. With `on_no_pause: skip`, the defaults would have dropped
**19 of 20 rows** on that batch — which is why the default is `keep`: snapping is a strict
improvement where a pause exists nearby (the one row that snapped went from 0.16 boundary
activity to 0.01) and a no-op where one doesn't, with `quality.max_boundary_activity` still
judging the rows that stayed put. Set `skip` only when a mid-utterance splice is unacceptable
and yield doesn't matter — check the `no_pause` count in the align summary first.

A full run with VAD enabled confirmed the arithmetic: `no_pause=19, snapped=1`, and the one
row that snapped landed back on the time the aligner had already chosen — a net effect of zero
on all 20 rows. The fix isn't a bigger shift budget, it's choosing the tag's *position in the
transcript* to coincide with a pause in the first place instead of placing it from text and
then dragging the audio edit toward silence. That is what "Slot-constrained tag placement"
above does, and why this section applies only to pre-tagged input.

### Why Montreal Forced Aligner was removed

MFA sat between qwen3 and mms (ported from notebook cells 9-10, 21, 23) and was deleted along
with `align/mfa.py`, `para-synth setup-mfa`, `prepare.sh --with-mfa`, and the
`alignment.use_mfa` / `mfa_*` / `conda_dir` config keys. Three reasons, in order of weight:

1. **It never ran.** qwen3 is tried first and returned a timestamp for every row of every
   real batch, so MFA's result was computed and then discarded — while still paying its full
   setup cost up front, since `prepare_mfa_batch()` had to run before the first row.
2. **Its dictionary is wrong for this task specifically.** `vietnamese_mfa` marks
   out-of-vocabulary words `spn` ("speech noise"), which covers exactly the colloquial
   fillers and particles (à, ha, thì, …) that a paralinguistic tag gets spliced next to. An
   OOV word still gets *an* interval, so a naive word-count check won't catch it, but its
   timing is a guess rather than an alignment — this is the bug the source notebook's cell 22
   was diagnosing (splices landing mid-word). `align/mfa.py` handled it by rejecting any
   boundary touching an `spn` word and falling through, i.e. by not being used.
3. **It was the single heaviest dependency in the repo.** MFA's Kaldi binaries only ship via
   conda-forge, so `MFAAligner.setup()` had to bootstrap Miniforge (a `curl` of a *Linux*
   installer, which 404s on Windows on every single run), create a separate `aligner` conda
   env, and download an acoustic model plus dictionary — multi-minute, and nothing else in
   the pipeline uses conda at all.

MMS_FA stays as the acoustic backstop: it ships inside torchaudio, needs no dictionary, and
costs nothing to keep. If qwen3 ever has to be dropped, `align/mfa.py` is recoverable from
git history — but re-read point 2 before reviving it.


1. **numpy 1.x vs 2.x**: Seed-VC's `requirements.txt` downgrades numpy to 1.x, but many ML
   base images ship a scipy built against numpy 2.x — importing librosa then dies with
   `No module named numpy.strings`. `audio_utils.py` deliberately avoids
   librosa/scipy entirely: `split_nonsilent()` is a from-scratch numpy port of
   `librosa.effects.split`, verified sample-identical.

2. **transformers probing for tensorflow**: `Wav2Vec2FeatureExtractor.pad()` (used inside
   `quality.py`) can probe `is_tf_tensor()`, which imports tensorflow — and tensorflow often
   needs a newer protobuf than Seed-VC's `<4.0.0` pin, crashing with `cannot import name
   'runtime_version' from 'google.protobuf'`. `quality.py` sets `USE_TF=0` (and clears any
   already-imported `transformers`/`tensorflow` modules) before its first `transformers`
   import to skip the probe. Must happen before *any* `import transformers` in that process —
   Seed-VC's own `inference.py` runs as a separate subprocess, so it isn't affected either way.

3. **peft crashing on import even though nothing uses it**: WavLM's TDNN layer
   conditionally imports `peft` at call time via `is_peft_available()`, which can crash on an
   old `peft` even though `quality.py` doesn't use LoRA/peft at all. If speaker-similarity
   scoring fails on import, `pip uninstall peft` — nothing here needs it. `env_check.py`
   flags this.

4. **uroman for Vietnamese romanization**: the MMS_FA fallback aligner (`align/mms.py`) was
   trained on romanized text. `uroman` isn't always installable; `align/_text.py:
   deaccent_vi()` is a dependency-free approximate fallback (NFD-decompose to peel off
   diacritics, handle `đ`/`Đ` by hand since Unicode gives it no canonical decomposition).

5. **Seed-VC output detection uses mtime, not a before/after set-difference**: Seed-VC's
   output filenames are deterministic (`vc_{source_stem}_{target_stem}_..._.wav`). If a
   same-named file from an earlier run already exists in the output dir, a naive
   before/after set-difference can't see this run's (correctly rewritten) file and reports
   "no output" even though Seed-VC succeeded. `seedvc.py: run_seedvc()` instead looks for
   files with `mtime >= call_start_time`.

6. **"without alter the meaning" is checked mechanically, not trusted**: `tagging.py` verifies
   an LLM's tagged output has *exactly one* bracketed tag, that the tag is in `VS_CLASSES`,
   and that stripping the tag back out reproduces the original transcript exactly — retrying
   on any of those three failing rather than accepting a paraphrased or otherwise-altered
   transcript.

7. **The three pip installs must land in this order: para-synth, Seed-VC, `qwen-asr`.**
   Every one of them pins `transformers` and pip is last-write-wins. `qwen-asr` wants
   `4.57.6` and actually needs it — Qwen3-ForcedAligner-0.6B's `config.json` declares
   `model_type: qwen3_asr`, which older releases can't build (`from_pretrained` fails
   outright, so the align chain silently drops to MMS). Seed-VC works on 4.57.6, so the
   aligner's newer pin wins. `scripts/prepare.sh` steps 2, 3, 3b encode this order.

8. **WavLM speaker-sim needs safetensors, because of gotcha 7.** `microsoft/wavlm-base-plus-sv`
   ships only `pytorch_model.bin`, transformers ≥4.56 refuses `torch.load` unless
   torch ≥2.6 (CVE-2025-32434), and Seed-VC pins torch 2.4 — so `quality.py` dies at model
   load with "we now require users to upgrade torch to at least v2.6". safetensors is
   exempt from that check, and SFconvertbot already published a safetensors conversion as
   the repo's `refs/pr/8`, so `models.speaker_id_revision` pins that commit
   (`1bfd64ec…`). `scripts/download_models.sh` fetches it without the `.bin`.

## Model weights

All model weights live in the global Hugging Face cache (`HF_HOME` / `HF_HUB_CACHE`) and
are loaded by Hub id from the `models` config section — nothing is stored in the repo.
Each model downloads on first use; `scripts/download_models.sh` pre-fetches them for
offline runs. The exceptions manage their own downloads: Seed-VC keeps its checkpoints in
its own checkout (`third_party/seed-vc/checkpoints/`), and the MMS_FA fallback aligner uses
torchaudio's bundled pipeline cache.

### Speaker-similarity QC: CAM++ vs. WavLM

`quality.speaker_embedder` picks which encoder scores each conversion.

**`campplus`** (the default) is not a second opinion — it is *the same* encoder Seed-VC v1's
`inference.py` runs the reference audio through to build the style vector it conditions the
conversion on (`funasr/campplus`, `campplus_cn_common.bin`). `CampPlusSimilarity` imports
seed-vc's own vendored `modules.campplus.DTDNN` and mirrors its feature extraction exactly
(80-bin kaldi fbank at 16k, `dither=0`, mean-normalised over time) rather than
reimplementing it, precisely so the two can't drift apart; the price is that this backend
needs `seedvc.repo_dir` on disk.

**`wavlm`** (`microsoft/wavlm-base-plus-sv`, the notebook's original) needs no seed-vc
checkout, so it stays the dataclass default and the fallback. But it judges the conversion
from outside the space the conversion was optimised for, and on this data it produced
actively misleading verdicts: on the first real batch it flagged several rows as failures
because `sim_converted <= sim_raw_baseline` — i.e. it scored an *unconverted* VocalSound
laugh as more like the speaker than the re-voiced one. Same row, both encoders:

| encoder | `sim_converted` | `sim_raw_baseline` |
|---|---|---|
| wavlm | 0.410 | 0.539 (wrong: above `sim_converted`) |
| campplus | 0.314 | 0.114 (right) |

Across all 20 rows CAM++ gives a median `sim_raw_baseline` of 0.030 (correctly: a stranger's
laughter is unrelated to this speaker) against a median `sim_converted` of 0.400, and zero
rows where the conversion fails to beat its baseline. Read the absolute numbers as modest
either way — these are 1-3s non-speech events, not utterances — and keep treating a low
score as "listen to this one", not an automatic reject.

### Quality filtering: what came out, and where it went in

`sim_converted` answers "does this event sound like this speaker". It says nothing about
whether the delivered recording is pleasant to listen to — hiss inherited from the
VocalSound contributor's microphone, an audible step at a splice junction, and Seed-VC's own
timbral footprint are all invisible to a cosine between speaker embeddings. The `filter`
stage (`para_synth/nisqa.py`) closes that gap with NISQA v2.0, a no-reference model: it
predicts a listening panel's MOS from one recording alone, which is the only kind of measure
available here, since a Para recording has no "correct" version to diff against.

It returns five values, all 1-5 and all higher-is-better. Four of them carry a pair of
thresholds — an absolute floor `min_<dim>` and a cap on the fall from source to Para,
`max_<dim>_drop`: `mos` overall, plus `noisiness` (the dimension a mismatched microphone moves — what
`selection.clarity_weight` tries to prevent upstream), `discontinuity` (a bad splice
junction, the most specific signal in here for this pipeline), `coloration` (the conversion's
own footprint) and `loudness`. `loudness` has no threshold at all: `synthesize_row()`
peak-normalises every finished recording, so a loudness difference measures that
normalisation rather than anything the pipeline did to the speech.

**The load-bearing threshold is `max_mos_drop`, not `min_mos`,** which is why the stage
scores the source recording as well as the finished one. An absolute floor mostly measures
how clean the input corpus was — a property of the recordings the pipeline was handed, not
of anything it did — and its right value moves whenever the corpus does. The drop measures
what this pipeline did to this recording, and stays meaningful on a corpus that is uniformly
noisy or uniformly clean. Same self-calibrating-relative-measure reasoning as the selection
axes below, and the same reason the earlier fixed-constant selector had to be replaced.

Measured on the 20-row batch (source MOS 4.17-4.92, Para MOS 3.99-4.83): the drop ranges
from **-0.11 to +0.59**, median +0.15. Three rows come out *better* than their source, which
is real — the spliced event is clean, converted audio and it dilutes whatever the source's
own worst stretch was. The default `max_mos_drop: 0.5` rejects 1 row of 20; `0.3` rejects 5.
Absolute MOS reads high across the board (nothing near a 2.5 floor), so `min_mos` ships as
`null`: on this corpus it would only ever be dead config.

`max_discontinuity_drop` is the same idea aimed at the splice specifically, and ships
much tighter, at **0.22**. Measured discontinuity drops span -0.28 to +0.43, median +0.11,
so unlike the MOS threshold this one cuts well into the distribution rather than trimming an
outlier — deliberately, because this is the dimension that scores a seam at the splice, so
it is the one worth being strict on, and 0.22 is where the batch stopped being acceptable by
ear. It rejects 8 rows of 20 on its own.

Note it lands on a knife edge: `tXO46Ys-7Qc_00028` measures +0.2231 and the next row down is
+0.1681, so anything in 0.17-0.22 filters identically, and 0.23 keeps that row. The
remaining floors and drops ship as `null`.

**Re-measured after the gap budget, on 16 rows**, the knife edge is gone and the threshold
rejects far less: drops span -0.28 to +0.45 with 14 of 16 at or below +0.098, then a gap to
the only two above it (+0.239, +0.454). Anything from 0.10 to 0.23 now filters identically,
so 0.22 sits in the middle of a wide plateau rather than between two adjacent rows, and it
rejects **2 of 16** on its own instead of 8 of 20. That is the budgeted, shaped gap doing
what it was supposed to: the event sits closer to the speech and reads as less of an
interruption, not more. The whole `filter` stage now keeps 13/16 (the other rejection is
`max_mos_drop`). Worth re-checking after any change to `gap_scale` or `GAP_SHAPE` — this is
the criterion most sensitive to them.

**The NISQA drops are not reproducible across runs, and the spread is comparable to the
threshold.** A full from-scratch re-run of the same 20 rows, same seed, reproduced every
alignment time, clip pick and splice time exactly — and moved the measured discontinuity
drops by up to 0.25 (`Rk_d1RT4KHs_00087` +0.43 to +0.20, `Dxra61hzE20_00017` +0.32 to +0.10,
`ALPlmChny4A_00101` +0.23 to +0.48), changing the kept count from 10/20 to 13/20. That is
Seed-VC's stochastic diffusion, which `seed` does not control (it seeds clip selection, not
the conversion subprocess), so each re-render is genuinely a different take. Treat a NISQA
rejection as "this take was bad", not "this row is bad": `synth --force` on a rejected row
draws again. The boundary measure has no such variance — it is computed from the source
recording, and reproduced to the last decimal on every row.

#### What NISQA structurally cannot see: `max_boundary_activity`

NISQA scores the *finished* recording. By the time that file is written, `tempo_splice` has
already fade-damped both junctions and separated them with a room-tone gap — so an event
that interrupts the speaker in the middle of a vowel still reads as a clean signal, because
by then it *is* one. The badness is not in the waveform; it is in where the event was put,
and NISQA has no opinion about that. Nor does anything else in the pipeline: alignment
reports a time, not a judgement about it.

`quality.max_boundary_activity` measures that directly, from the source recording rather
than the Para one. `audio_utils.splice_boundary_activity()` takes a 50ms slice at the cut on
each side and divides its RMS by that side's own overall RMS: 0 means the cut fell in
silence, ~1 means it fell on speech as loud as the segment's average, i.e. squarely
mid-phonation. A row is judged on the louder of its two junctions. It is relative for the
same reason `speech_pause_s` is — a quiet speaker's mid-vowel is louder in absolute terms
than a loud speaker's pause, so an absolute threshold would sort recordings by their gain
staging instead of by where the cut landed.

This reuses the measure `adaptive_splice` already had (`boundary_is_active`, "active" above
0.2), but for a different decision: 0.2 is the point at which a junction is worth *damping*,
which is far below the point at which a row is worth rejecting. Measured worst-junction
activity on the 20-row batch spans **0.04 to 1.76**, median **0.85** — forced alignment
lands mid-phonation as the normal case, not the exception, which is exactly why
`tempo_splice` is the default splice mode. A threshold of 1.2 rejects 3 rows of 20, 1.0
rejects 7, 0.8 rejects 11. It ships at **1.2**, picked by listening to the batch grouped
into those bands rather than derived from the distribution — there is no outlier to trim
here, since landing mid-phonation is the normal case, so the threshold is a judgement about
what is acceptable and has to be re-made on a different corpus.

The two criteria are genuinely independent: of the 3 rows 1.2 rejects, 2 pass every NISQA
threshold, and the row `max_mos_drop` rejects has a boundary activity of 0.29. Together the
shipped thresholds keep **10 of 20** rows — 8 rejected on `max_discontinuity_drop`, 3 on
`max_boundary_activity`, 1 on `max_mos_drop`, overlapping.

It costs no model: the filter stage already loads the source recording, and the measure is
an RMS ratio on top of it. So it works with `quality.nisqa.enabled: false`, and the filter
stage runs whenever *either* criterion is configured.

#### Caching

Nothing is deleted. Failing rows stay in `metadata_synth.jsonl` and their audio stays on
disk; `metadata_filtered.jsonl` is the passing subset, each row carrying its
`boundary_activity` and (when NISQA ran) its `nisqa_source` and `nisqa_para` scores.
Everything measured is cached in `data/work/stages/quality.jsonl` — named for the stage
rather than for NISQA, since it also holds the model-free boundary measure — so re-tuning
any threshold is a ~2s re-read with no model load. Measure first, pick the threshold from
the distribution you actually got.

**Licence**: torchmetrics downloads the upstream NISQA weights (`nisqa.tar` from
`gabrielmittag/NISQA`), which are **CC BY-NC-SA 4.0 — non-commercial**. The torchmetrics
code itself is Apache-2.0; the weights are not. Fine for research and internal dataset
triage, not for shipping in a product. `quality.nisqa.enabled: false` means they are never
downloaded, and `torchmetrics` stays an optional extra (`pip install -e ".[nisqa]"`) rather
than a core dependency for exactly that reason.

## Deliberately not implemented

A few DSP/selection ideas were considered and rejected — noted here so they don't get
re-proposed or "fixed in" without re-litigating the reasoning:

- **Mel-spectrogram + neural-vocoder (HiFi-GAN) resynthesis of the stitched waveform** at
  the splice step — see "Splicing: fixed vs. adaptive vs. tempo" above. Regenerates the entire
  recording's phase, not just the two junctions; works against the goal of leaving the
  speaker's real audio untouched outside the inserted event.
- **Time-stretching the VocalSound clip to match the speaker's speech tempo** — cough,
  sneeze, throat-clearing, and sniff are reflexive/mechanical events whose duration is set
  by airway mechanics, not speaking rate, so there's no real perceptual link to stretch
  toward. They're also broadband/transient/noise-like, and phase-vocoder/WSOLA time-stretch
  algorithms (built for quasi-periodic content) tend to smear or add metallic artifacts on
  that kind of signal. If a class's duration ever needs adjusting, `seedvc.length_adjust`
  (already wired through `run_seedvc()`) lets Seed-VC's own conversion generate a
  naturally longer/shorter take instead of stretching a fixed recording after the fact.
  Note this rejects *stretching* a clip, not `selection.tempo_weight`, which picks a clip
  whose native rate already fits and never touches a waveform — and which is restricted to
  laughter for exactly the reflex argument above (`selection.TEMPO_MATCHED_CLASSES`).
- **Pitch-shifting, formant-warping (VTLN) or spectral-tilt-shaping the donor clip to fit
  the host speaker's anatomy** — the standard advice for splicing a "big" laugh into a
  "small" voice, and wrong for *this* pipeline specifically, because it assumes the donor's
  own acoustics reach the output. They don't: Seed-VC re-renders the event from the target
  speaker's CAM++ style vector, so timbre, formant structure and pitch register are already
  the host's. Pre-shifting would spend DSP artifacts on properties the conversion is about to
  discard, and `librosa.effects.pitch_shift`-class processing on breathy/transient
  vocalisations smears them (the same argument that rejects time-stretching above). The one
  reading of that advice that survives is the *selection* one, and it is measured below.
- **Selecting clips by pitch (F0), or by F0 contour shape** — measured and rejected: with
  `seedvc.f0_condition: false` Seed-VC v1 regenerates the event's pitch from the target
  speaker, so the source clip's F0 contributes essentially nothing (regression coefficient
  +0.04, contour correlation +0.14). See the table in "Clip selection" below. Re-measure with
  `scripts/measure_selection_axes.py` before reviving this if `f0_condition` is turned on.
- **Effective bandwidth as a second clarity term** — measured and dropped, because neither
  formulation carries channel information on this data. A 95%-energy spectral rolloff mostly
  reports *content* (clip median 3953 Hz vs. speech median ~1500 Hz: voiced speech is
  low-frequency-dominated, vocalisations are breathier, and that gap swamps any channel
  difference), while a noise-floor-referenced "highest band above the floor" measure
  saturates (clips p10..p90 = 7656..8000 Hz, speech 7127..7989 Hz — both corpora are simply
  full-band). Clarity is dB SNR alone.
- **Deriving the intensity target only from the speech** — kept, but no longer as a *point*
  estimate. `speaker_energy_score` reads the speaker's loudness rank at the splice point, and
  aiming every row at it assumes a person's laugh scales with how loudly they were speaking.
  A quiet, slow speaker with a loud laugh is a real and common person that a point target can
  only reach through the sampling weight's tail. `selection.intensity_spread` draws the
  target per row around the speaker's rank instead, so the correlation survives on average
  while genuine mismatches occur at a rate that was chosen. Lowering `energy_weight` is not
  the same fix and is not a substitute: that makes the axis sloppy in both directions rather
  than aiming it somewhere honest.
- **Hard-filtering VocalSound clips by the speaker's vocal register** (e.g. a soft-spoken
  speaker may *only* receive soft laughs) — a real person's laugh/cough doesn't reliably
  scale with how loud or soft they speak, so a hard filter encodes a stereotype that's
  often false and deletes exactly the acoustic variance a downstream Para-TTS model
  benefits from seeing. The *soft* version of this idea is implemented instead — see
  "Clip selection" below.

## Tagging: one locally served audio model

The diagram's "Qwen/Gemini" box is a single backend: **Qwen3-Omni served by vLLM behind its
OpenAI-compatible endpoint**, on the same host the pipeline runs on. `tagging.py` POSTs
`/v1/chat/completions` with `requests` and nothing else — no SDK, no hosted API, and **no API
key anywhere in this pipeline**. The hosted DashScope and Gemini backends that used to live
here were removed along with their `tagging-qwen` / `tagging-gemini` extras.

The recording is attached as an `audio_url` part whose URL is a **`file://` URI**, and vLLM
opens that path off its own disk. Nothing is uploaded and nothing is base64-encoded, which
is only sound because the two processes share a filesystem — so the server must be started
with `--allowed-local-media-path` covering both the speech corpus and the VocalSound
directory:

```bash
vllm serve /path/to/models/Qwen3-Omni-30B-A3B-Instruct \
  --allowed-local-media-path /path/to/data
```

`tagging.model` is that **path**, not a hub id: vLLM serves a model under the name it was
launched with. A mismatch is a 404 from the server, not a local error.

The instructions ride as a **text part of the user message**, not as a system message. That
is `scripts/call_omni.py`'s shape — the only configuration known to work against this server
and this model — and it is the one thing here that cannot be checked without a GPU round
trip. If the model answers with prose instead of the slot JSON, `_parse_slot_choice` already
tolerates a fenced or wrapped object and the retry loop asks again; a *persistent* failure is
the signal to move the prompt to a system role.

Since the audio path only resolves on the server, `para-synth tag-transcripts --dry-run`
builds every request — marked transcript, resolved `file://` URI, full JSON payload — and
sends none of them. That exercises the manifest reader, the row-id scheme, the slot renderer
and the payload builder in one pass, which is everything except the model's answer.

Placement comes in two modes. **Free placement** lets the model return the whole transcript
with a `[tag]` inserted wherever it likes. **Slot-constrained** placement
(`tagging.slot_constrained: true`, the default) offers it only the pause positions the
`slots` stage found and takes back just an index — see "Slot-constrained tag placement"
above. Either way the model hears the recording, which is what a numbered position needs to
be meaningful and what separates a breath worth filling from a hesitation.

Free placement puts the output through a mechanical check (`_extract_single_tag`): exactly one
bracketed tag, drawn from `VS_CLASSES`, and stripping it back out must reproduce the input
transcript exactly. Audio conditioning changes *which* tag is chosen, never the guarantee that
nothing else was altered. Slot-constrained placement doesn't need that check — the model never
returns text, so `insert_tag_at()` makes the same guarantee structurally.

### Class balancing

Left to itself the model settles on a few favourite tags — 10 sighs in 20 rows is typical —
and most of `VS_CLASSES` barely appears in the output. `TagBalancer` (`tagging.py`) keeps a
running count of every tag handed out, seeded from `stages/tagged.jsonl` so it spans runs
(minus rows being re-tagged with `--overwrite`), and leaves a tag out of the list the model is
offered while it holds more than `tagging.max_tag_share` of the tags so far. The retirement is
temporary: once other tags catch up the share drops back under the cap and the tag returns.

The share is taken over at least `tagging.tag_share_warmup` tags, so the first pick of a run
(100% of one) doesn't retire its tag outright; with 0.25 / 20 a tag is first retired on its
6th pick in the first 20 rows. A reply that names a retired tag anyway fails the same
"tag not offered" check as one outside the vocabulary and is re-asked. `max_tag_share: 1.0`
disables balancing, and a value below `1/len(VS_CLASSES)` is refused, since it could retire
every tag at once.

## Clip selection: match what Seed-VC leaves behind

`pick_vocalsound_clip()` (`para_synth/selection.py`) biases — never restricts — which clip a
row gets. With every `selection.*_weight` at 0 it's uniform random over the matched class.
Above zero it loads `selection.candidate_pool` clips of the class, measures each, and samples
with weight `exp(-Σ weight_axis · distance_axis)`. Closer matches get more probability; every
usable candidate keeps nonzero probability, so a big laugh from a soft-spoken speaker still
occurs — just less often than uniform sampling would produce it.

The design question is *which* axes deserve weight. Seed-VC is a conversion model: whatever
it regenerates from the target speaker is already handled, and selecting on it double-counts.
So the axes are chosen by measurement — `scripts/measure_selection_axes.py` compares each
source clip against its own converted output on a finished run, and an axis earns a weight
only if the property survives conversion:

| property | survives Seed-VC? | measured | axis? |
|---|---|---|---|
| speaker identity / timbre | no — rebuilt from the CAM++ style vector | (that *is* the conversion) | no — handled downstream |
| **pitch (F0 level)** | **no** | `log2(conv) = +0.04·log2(src) + 0.84·log2(speaker) + 1.17` — source coefficient ≈ 0; dropping the source term moves the residual 0.229 → 0.239 oct | no — regenerated |
| **pitch contour** | **no** | source/converted F0 shape correlation **+0.14** | no — regenerated |
| **channel / clarity** | **yes** | source hiss is reconstructed faithfully; clip SNR spans p10..p90 = 33..60 dB vs 42-55 dB for the recordings | yes — `clarity_weight` |
| **tempo** | **yes** | envelope rate median &#124;log2(conv/src)&#124; = **0.147 oct** at `length_adjust: 1.0` | yes — `tempo_weight` (laughter only) |
| **intensity** | **yes** | crest factor median &#124;log2(conv/src)&#124; = **0.06 oct** | yes — `energy_weight` |
| **envelope tilt** | **yes** | a loudness *trend* is an envelope property, and Seed-VC converts timbre, not the shape of the amplitude contour | yes — `tilt_weight` (see below) |

Pitch is the one that surprises people, and it is the reason this section exists: matching a
laugh's F0 to the speaker's is the most intuitive idea available and it is measurably
pointless here — Seed-VC v1 re-pitches the event from the target speaker regardless of what
the source clip's pitch was. **This holds for `seedvc.f0_condition: false` only.** Turning
that on makes Seed-VC track the source's pitch with RMVPE, at which point F0 becomes residual
and the table above needs re-measuring before it can be trusted.

Two different comparison scales are used, on purpose:

- **Intensity is a percentile rank.** `clip_features()` returns raw crest factor and
  duration, *not* absolute loudness — clips get peak-normalised by `_finalize_clip()` and
  re-levelled by the splice anyway, so raw amplitude only tells you about VocalSound's
  crowdsourced recording gain. Those raw features become percentile ranks *within the
  candidate pool*, and `speaker_energy_score()` is the matching percentile rank of the
  pre-splice window's RMS among all same-length windows of that utterance — i.e. "is this a
  loud or quiet moment *for this speaker*", invariant to mic and recording gain.
- **Clarity and tempo are absolute.** dB SNR and envelope rate in Hz are already
  ratios/rates on perceptually meaningful scales, so a clip and a recording can be compared
  directly, scaled by `SNR_TOLERANCE_DB` / `TEMPO_TOLERANCE_OCT` into the same distance
  units as the percentile axis. Percentile-ranking them would be *worse*: it needs a
  reference population, and the only one available for the speaker side is the other rows of
  the batch, which manufactures spread when every recording in the batch is equally clean.

The percentile framing on the intensity axis is load-bearing, not stylistic. An earlier
version used fixed reference constants (crest ÷ 0.5, duration ÷ 2s) and was badly
miscalibrated against real VocalSound audio: measured crest factors cluster near 0.11 and the
median clip runs ~2.7s, saturating the duration term, so nearly every clip scored ~0.58 and
weighting had no signal to act on — measured mean picked intensity was identical (0.568 vs
0.563) for soft vs. loud speakers. With percentile ranks the same test tracks the speaker
properly (0.41 / 0.48 / 0.58 mean rank for speaker scores 0.15 / 0.50 / 0.85).

Measured effect of the whole thing, 400 draws per row over the 20-row sample batch, weighted
sampling vs. uniform (`selection` defaults, mean distance of the chosen clip):

| axis | weighted | uniform | reduction |
|---|---|---|---|
| clarity | 0.577 | 0.926 | **-38%** |
| tempo | 0.495 | 0.766 | **-35%** |
| intensity | 0.247 | 0.260 | -5% |

Intensity moves least because it had least room: its uniform-baseline mismatch is already
small in these units, so the exponential spends its weight where the real spread is. That is
the intended behaviour, not a bug — but if you change a feature, re-run
`scripts/measure_selection_axes.py` rather than assuming a new proxy has usable spread.

`selection.max_clipping` is the one hard gate, because clipping is bad in only one direction:
a clipped source is distortion Seed-VC reconstructs faithfully, not a mismatch that some
recording would be "close to". It is dropped rather than allowed to empty the pool, so it can
never fail a row on its own. (On the 200-clip sample measured here, 0% of VocalSound clips
tripped it — cheap insurance, not an active filter.)

Note that `splice.para_gain_db` and `seedvc.length_adjust` are *not* substitutes here: gain
only rescales the mix level and Seed-VC converts timbre, so neither turns an acoustically
boisterous laugh into a gentle one. Selection is the layer where that distinction is made.

### Precomputed clip features

`scripts/build_clip_features.py` measures the whole corpus once into a JSON manifest that
`selection.feature_manifest` points at. Without it the selector decodes `candidate_pool` (48)
random clips per row, which caps the candidate set at ~1.4% of a ~3,500-clip class and does
it across three or four axes *simultaneously* — best-of-48 on a joint match is a long way
from best-available. With it the candidate set is the whole class, only the winning clip is
ever decoded, and the intensity percentile ranks become corpus-wide rather than draw-wide
(ranked inside 48 resampled clips, the same clip scores differently on different rows and the
extremes saturate: in-pool rank 1.0 only means "loudest of those 48").

It stores **raw physical measurements only** — never ranks, distances or scores. Ranks depend
on the population and distances depend on the target recording and the axis weights, so
storing either would make re-weighting an axis or re-scaling a tolerance require a full
re-extraction. As stored, all of that is free; only changing an *extractor* costs a rebuild
(~2 minutes for 21k clips), and `selection.FEATURE_VERSION` turns a stale manifest into a
warning plus a fallback to per-row sampling, never a silently wrong run. Same
cache-the-measurement / re-tune-the-threshold policy the NISQA stage uses.

A built manifest should hold **20,648** clips (3,426–3,453 per class) out of the 20,985 the
Zenodo mirror extracts — the rest are skipped as unusable by `_usable_clip`. Check those
numbers before pointing `selection.feature_manifest` at a manifest: a *partial* one is worse
than none, because the selector will happily treat a truncated class as the whole population
and rank intensity percentiles inside it. Note also that the mirror is 39 clips short of the
official 21,024 release, which is why `vocalsound.py` checks the count as a fraction rather
than an equality — see `MIN_CLIP_FRACTION` there.

### Restricting the pool to VocalSound's own splits

`selection.clip_index` names one or more of VocalSound's split manifests (`testset.jsonl`,
`valset.jsonl`) and makes the candidate pool exactly the clips they list, instead of
everything in `paths.vocalsound_dir`. That is how the synthetic set is kept clear of the
clips a downstream classifier trains on. Test + val is **5,446** clips — laughter 909, sigh
907, cough 907, throatclearing 907, sneeze 907, sniff 909 — against ~3,440 per class for the
whole corpus, which is still ample for a selector that samples with a soft weight. The two
splits are speaker-disjoint (574 vs 300 speakers, no overlap).

Only the **filename** is taken from each row. `answer` and `spk_id` are checked against it
and a mismatch raises, because that is the signature of an index pointing at a different
corpus than `vocalsound_dir` holds — but they carry no information the pipeline needs: all
5,446 rows derive both from the filename with zero mismatches. `duration` is deliberately
ignored: it is the **raw** file duration, while `build_clip_features.py`'s `duration` is
measured after the energy trim, so the two are not interchangeable.

`scripts/build_clip_features.py` reads the same key, so **rebuild the feature manifest
whenever the index changes**. A pool clip the feature manifest has no measurements for is
dropped from candidacy by `_candidates_from_manifest` without a word — the pool shrinks
invisibly rather than failing.

### Axis authority is not the same as axis weight

The three tolerance constants exist so that a distance of ~1.0 means "clearly audible
mismatch" on every axis and the weights are therefore comparable. Intensity was the exception:
it had no tolerance at all, i.e. an implicit one of 1.0 — the entire range of a percentile
difference. **Measured** at the shipped `energy_weight: 1.0`, the axis moved the realised
intensity only ~7% of the way from uniform toward its target (aim 0.33 → realised 0.47), and
its p10..p90 weighted span was 0.45 nats against clarity's 1.54 and tempo's 1.14 — about a
third of the authority the same number bought elsewhere. `INTENSITY_TOLERANCE_RANK = 0.35`
restores the intended calibration on the same "≈ a third of the usable spread" basis the
other two use. `intensity_spread` was measurably inert before this fix and works after it
(realised sd 0.179 → 0.221 as spread goes 0.0 → 0.4, against 0.222 → 0.222 before).

The general lesson is worth keeping: a weight only means something relative to the range its
axis's distance actually spans on real data. Check the `selection_axes` audit trail in
`metadata_synth.jsonl` for the realised p10/p90 per axis before trusting a weight.

`scripts/measure_selection_axes.py` now does that check rather than leaving it as advice:
its third pass reads `selection_axes` out of a finished run and prints, per axis, the weight,
the realised p10/median/p90 distance and their product — the authority that weight actually
bought, in nats. Measured on the current defaults (16 rows):

| axis | weight | distance p10..p90 | weighted span |
|---|---|---|---|
| clarity | 1.5 | 0.029 .. 0.781 | **1.13** nats |
| intensity | 1.0 | 0.044 .. 1.344 | **1.30** nats |
| tempo | 1.0 | 0.381 .. 1.585 | **1.20** nats |
| tilt | 0.5 | 0.089 .. 1.310 | **0.61** nats |

The three calibrated axes land within 15% of each other, which is what the tolerance
constants are for. `INTENSITY_TOLERANCE_RANK = 0.35` is confirmed rather than adjusted by
this: the realised rank difference spans 0.455 p10..p90, so tolerance ÷ span = 0.77, against
SNR's 0.76 and rate's 0.58. Tilt sits at half the others deliberately — see below.

### The tilt axis, and why its context window is trimmed

`envelope_tilt_db()` fits a line to the log-envelope: how much a signal is trailing off or
building up. The premise is that a speaker winding down should be continued by an event that
decays, and a speaker building up by one that does not. Unlike the other three axes that
premise has **not** been confirmed by ear, which is why `tilt_weight` ships at **0.5** rather
than at the others' 1.0 — audible in an A/B without letting an untested idea outvote two
tested ones.

`TILT_TOLERANCE_DB = 18.0` is measured, not assumed: over the full corpus against
`profile_speaker` at the splice points of a real run, `|clip_tilt - profile_tilt|` spans
26.5 dB p10..p90, and 0.67 × 26.5 = 18 puts it on the same tolerance-over-span footing as SNR
(0.76) and rate (0.58). The 12.0 it replaced was a prior and would have given tilt *more*
authority than either axis that had actually been calibrated.

That number is only meaningful because `profile_speaker()` now measures rate and tilt on the
**trimmed** context window. `measure_clip()` measures the clip side on `trim_event`'d audio,
and a distance between the two means nothing unless both sides got the same treatment. The
window ends at a splice point, which on the slot-constrained path is the middle of a VAD
pause by construction, so it arrives with real silence on the end — a median 0.38s of the
2.5s window on this corpus. Left in, that silence is not information about the speaker, it is
a constant subtracted from everybody: it dragged the log-domain tilt fit down a median 8.8 dB
(-9.7 → -20.2) against a clip population centred at -3.8, turning the axis from "match the
speaker's trend" into "prefer whichever clip decays hardest" — saturated in one direction and
unable to express the rising half of its own premise. Rate moves too, by a median 0.141
octaves, small enough not to disturb `TEMPO_TOLERANCE_OCT`'s calibration but the same bug.
Calibrating the tolerance against the untrimmed profile would have given 21.6 dB, a constant
encoding the bug.
