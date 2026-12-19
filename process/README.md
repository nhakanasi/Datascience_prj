# para-synth

Synthesizes "Para recording + tagged transcript" training data: take a Vietnamese speech
recording, take a paralinguistic clip from the [VocalSound](https://github.com/YuanGongND/vocalsound)
dataset (laughter / sigh / cough / throat-clearing / sneeze / sniff), re-voice the clip into
that speaker's own timbre with [Seed-VC](https://github.com/Plachtaa/seed-vc), splice it back
into the recording at the point the transcript's `[tag]` actually denotes (via forced
alignment, not a silence heuristic), and carry a tagged transcript through — producing a new
dataset row per `docs/synthesis.drawio.png`.

Extracted and generalized from `reference/notebook45ee5319ae.ipynb` (a Kaggle notebook) into
a modular, locally-runnable package. See **`docs/METHOD.md`** for the dataset construction
method — what a row is, how each step decides, the pilot numbers and known limitations — and
**`docs/PIPELINE.md`** for the full diagram-to-code map, notebook provenance, and every
non-obvious environment gotcha — read that before making changes.

```
VocalSound clip  ──►  source  ─┐
                                ├─►  Seed-VC  ──►  event in speaker's voice ──┐
Speech recording ──►  target  ─┘                                              ├─► Para recording
       └──────────────────────────────────────────────────────────────────────┘

Transcript ──► pauses (VAD) ──► LLM picks one pause + one [tag] ──► tagged transcript ──► new dataset row
```

---

## 1. Install

One command does the whole setup — dependencies, Seed-VC, model weights, VocalSound, and
the `.gitignore`/`.env` scaffolding:

```bash
./scripts/prepare.sh
```

Requires Python ≥ 3.10 and downloads ~6.5GB. Every step is idempotent and independently
skippable, so it's safe to re-run after a partial or failed setup:

```bash
./scripts/prepare.sh --venv            # create and use ./.venv
./scripts/prepare.sh --skip-dataset    # skip the ~2.9GB VocalSound download
./scripts/prepare.sh --help            # all flags
```

Then check the environment:

```bash
para-synth doctor      # checks for the dependency landmines listed in docs/PIPELINE.md
```

<details>
<summary>Or run the setup steps individually</summary>

```bash
pip install -e ".[audio-extra,mms,nisqa]"
./scripts/download_vocalsound.sh       # ~2.9GB, VocalSound audio
./scripts/download_models.sh           # ~4GB into the HF cache: Qwen3 ASR + aligner, WavLM
para-synth setup-seedvc                # git clone + pip install seed-vc
pip install -e ".[qwen3]"              # AFTER seed-vc — see the install-order note below
para-synth doctor
```

Install order matters, and pip resolves last-write-wins:

- Seed-VC's `requirements.txt` pins `numpy<2` and an older `transformers`, so install it
  *after* this package.
- `qwen-asr` (the `[qwen3]` extra) pins `transformers==4.57.6`, and it genuinely needs
  something that new — Qwen3-ForcedAligner-0.6B's config declares `model_type: qwen3_asr`,
  an architecture older releases can't build. So it goes *after* Seed-VC, which runs fine
  on 4.57.6.
- That combination is also why the WavLM speaker-sim model is pinned to its safetensors
  conversion (`models.speaker_id_revision`): upstream ships only `pytorch_model.bin`, and
  transformers ≥4.56 refuses `torch.load` unless torch ≥2.6 (CVE-2025-32434) while Seed-VC
  pins torch 2.4.

`prepare.sh` already does all of that in the right order.
</details>

No API key is needed — `tag-transcripts` talks to a Qwen3-Omni you serve yourself with
vLLM, configured under `tagging:` in `configs/default.yaml`. `prepare.sh` still creates
`.env` from `.env.example`, which now only holds optional Hugging Face settings.

GPU is optional but strongly recommended — Seed-VC, Qwen3-ASR/ForcedAligner, and the WavLM
speaker-similarity check are all much faster on one. NISQA and the MMS fallback aligner run
on CPU regardless.

---

## 2. Put your data in

```
data/
├── raw/
│   ├── audio/            put your raw speech recordings here: {id}.wav
│   └── transcripts/      matching plain transcripts: {id}.txt (no [tag] yet)
├── tagged/
│   └── transcripts/      output of `para-synth tag-transcripts`: {id}.txt (has [tag])
├── vocalsound/           offline VocalSound copy (from download_vocalsound.sh)
├── work/                 scratch: intermediate Seed-VC outputs, converted clips
│   └── stages/           per-stage resume artifacts: slots.jsonl, tagged.jsonl,
│                         align.jsonl, quality.jsonl
└── output/<run_name>/    para_{id}.wav + metadata_synth.jsonl (every row, with
                          diagnostics), metadata_filtered.jsonl (the rows that passed the
                          quality gate) and manifest.jsonl (those rows as a deliverable)
```

Audio and transcript are paired by **filename stem** — `data/raw/audio/{id}.wav` with
`data/raw/transcripts/{id}.txt` (see `para_synth/dataset.py: build_manifest()`). Only the
two `data/raw/` directories are yours to fill; everything else is generated. If you have
audio but no transcripts, `para-synth transcribe` writes them for you with Qwen3-ASR.

### Or: start from a JSONL manifest

If your corpus already ships a manifest — one JSON object per line, audio paths relative to
the manifest's own directory — point `paths.manifest` at it and the directory layout above
is bypassed entirely:

```json
{"audio_filepath": "wavs/Dxra61hzE20_00017.wav", "text": "... phương pháp tự nhiên là [laughter] ít có dùng thuốc ...", "duration": 15.0025, "lang": "vi", "dataset_name": "SpeechCake_PODCAST"}
{"audio": "/data/vivoice_processed/VIVOICE_000000/audio_0.wav", "text": "Và mọi chuyện thì chưa dừng lại ở đó.", "ref_audio": "/data/vivoice_processed/VIVOICE_000000/audio_0.wav", "language": "Vietnamese"}
```

Three keys are read. The audio path under **either** `audio_filepath` or `audio` (first one
present wins, so both this pipeline's own exports and a corpus like ViVoice load); `text`;
and optionally `ref_audio`, the recording Seed-VC clones the target voice from when it isn't
the row's own — everything measured still uses the row's own recording. Every other column is
carried through untouched and written back out by `para-synth export`. A manifest like this
normally already has its `[tag]` inline, in which case `transcribe` and `tag-transcripts`
have nothing to do and the run is just align → synth → filter → export.

Row ids are `<parent dir>__<stem>` — `VIVOICE_000000__audio_0`. A corpus laid out one
directory per session repeats `audio_0.wav` in every one of them, and every stage artifact
and output file keys on the id, so a bare stem would let one finished row silently overwrite
another. An id that still collides after the prefix raises rather than being tolerated.

---

## 3. Run it

```bash
para-synth transcribe                 # optional: fill data/raw/transcripts/ via Qwen3-ASR
para-synth slots                      # find the pauses each recording offers
para-synth tag-transcripts            # LLM: pick one pause and one paralinguistic [tag] per row
para-synth build-manifest --tagged    # sanity-check the audio <-> transcript pairing
para-synth run --limit 5              # synthesize a small batch first
para-synth inspect                    # review the worst-scoring rows of that batch
para-synth run                        # drop --limit once the small batch looks right
```

`scripts/run_pipeline.sh` is the same sequence as a script.

`slots` and `tag-transcripts` are one decision split in two: `slots` detects where the speaker
actually pauses and turns each pause into a numbered position in the transcript, then
`tag-transcripts` plays the recording to the LLM and takes back one position plus one tag. The
splice therefore lands in real silence by construction, rather than being placed from text and
repaired afterwards — see "Slot-constrained tag placement" in `docs/PIPELINE.md` for why that
ordering matters. A row whose recording offers no pause is **skipped** (4 of 20 on the first
real batch). Both stages run on whichever input source `paths.manifest` selects: when it names
a JSONL manifest whose `text` is untagged (ViVoice, for instance), the tagged transcript is
written to `paths.tagged_transcript_dir` and folded back over the manifest's inline text for
every later stage. A manifest that already carries its `[tag]` inline has nothing for these two
stages to do and starts at `align`.

`run` chains three stages, which also run individually:

```bash
para-synth align      # stage 1: where in time each [tag] belongs
para-synth synth      # stage 2: pick a clip, Seed-VC it, splice it -> para_*.wav
para-synth filter     # stage 3: quality gate -> metadata_filtered.jsonl
```

| stage | reads | writes |
|---|---|---|
| `slots` | raw transcripts + audio | `data/work/stages/slots.jsonl` |
| `tag-transcripts` | `slots.jsonl` + audio | `data/tagged/transcripts/{id}.txt` + `stages/tagged.jsonl` |
| `align` | the tagged manifest | `data/work/stages/align.jsonl` |
| `synth` | `align.jsonl` | `para_{id}.wav` + `metadata_synth.jsonl` in the output dir |
| `filter` | `metadata_synth.jsonl` | `data/work/stages/quality.jsonl` + `metadata_filtered.jsonl` |
| `export` | `metadata_filtered.jsonl` | `manifest.jsonl` — the deliverable |

Each stage **skips rows it has already done**, so changing a splice or quality setting never
re-pays for the stage before it — re-splicing costs no alignment, re-filtering costs no
diffusion. Add `--force` to redo rows anyway; `slots`, `tag-transcripts`, `align`, `synth` and
`run` also take `--limit N`. The artifact contracts and resume rules are in "Staged execution" in
`docs/PIPELINE.md`.

Nothing is ever deleted. Rows that fail the quality gate stay in `metadata_synth.jsonl` with
their audio on disk; `metadata_filtered.jsonl` is just the passing subset.

Finally, to hand the result on:

```bash
para-synth export                     # -> <output_dir>/manifest.jsonl
para-synth export --out somewhere/manifest.jsonl
```

That writes the rows that **passed** the filter, in the same JSONL shape described in
section 2, so the result drops straight back into whatever consumes the input corpus.
`audio_filepath` points at the Para recording and is relative to the manifest's own
directory, so the folder stays portable; `duration` is remeasured, because splicing an event
in is exactly what changed it; extra columns from the input manifest (`lang`,
`dataset_name`, …) are carried through. Use this rather than `metadata_synth.jsonl`, which
is an internal artifact holding absolute paths and per-row diagnostics.

Every subcommand takes `--config path/to.yaml` to use a config other than
`configs/default.yaml`. Copying the default and editing the copy is the usual way to try a
setting without touching the shipped one.

---

## 4. Configuring: `configs/default.yaml`

Every tunable lives in one file. The comments in it are the authoritative version of what
follows; this section is the map. Values quoted below are the shipped defaults.

### `seed`

```yaml
seed: 0        # null -> a different random clip pick every run
```

Fixes which VocalSound clip each row draws. With a seed set, re-running the pipeline
reproduces the same picks and splice times, which is what makes a from-scratch re-run
comparable to the previous one. Note it does **not** make Seed-VC deterministic: its
diffusion is stochastic and this repo does not seed its subprocess, so a forced re-render is
genuinely a different take.

### `seedvc` — the voice conversion

```yaml
seedvc:
  repo_dir: third_party/seed-vc
  diffusion_steps: 50      # 30-50 = best quality; lower is faster and grainier
  length_adjust: 1.0       # 1.0 keeps the event's original timing
  cfg_rate: 0.7            # classifier-free guidance strength
  f0_condition: false      # RMVPE pitch conditioning
```

`f0_condition` is the one to be careful with. RMVPE pitch tracking is built for sung or
spoken pitch and produces garbage on coughs, sniffs and throat-clearing — only turn it on
for a laughter-only run.

### `splice` — how the event is joined to the speech

```yaml
splice:
  mode: tempo              # tempo | adaptive | fixed
  placement: gap           # legacy fallback: gap | before | after
  para_gain_db: -3.0       # event level relative to the speech peak
  fade_ms: 50              # fade length at the junctions
  pad_ms: 10               # "fixed" only: silence either side of the insert
  min_pad_ms: 10           # "adaptive" only: bridge at an already-quiet boundary
  max_gap_ms: 70           # "adaptive" only: bridge at a boundary that needed damping
  gap_scale: 1.0           # "tempo" only: multiplier on the speaker's median pause
  fade_k: 5.0              # "tempo" only: fade curvature; higher damps faster
```

The three `mode`s differ in what they assume about where the cut landed:

- **`tempo`** (default) — exponential fades at both junctions plus a room-tone gap sized to
  this speaker's *own* median pause. The default because forced alignment lands mid-phonation
  in practice (20 rows of 20 in the first real batch), which the other modes handle worse.
- **`adaptive`** — measures the boundary RMS and only fades/widens a junction where the cut
  actually landed on active phonation.
- **`fixed`** — the original notebook behaviour: a fixed fade on the insert and a fixed pad,
  regardless of context. It never fades the *speech*, so a mid-vowel cut stays a hard step.

`placement` is only consulted if alignment fails completely — both the aligner and the
proportional fallback returning nothing.

### `selection` — which VocalSound clip a row gets

```yaml
selection:
  energy_weight: 1.0       # intensity match
  clarity_weight: 1.5      # channel match (SNR + bandwidth)
  tempo_weight: 1.0        # envelope rate — LAUGHTER ONLY
  tilt_weight: 0.5         # envelope tilt: does the event continue the speaker's trend
  intensity_spread: 0.2    # sd of the per-row jitter on the intensity target
  context_s: 2.5           # seconds of speech before the splice used as the reference
  candidate_pool: 48       # clips loaded and measured per row (ignored with a manifest)
  feature_manifest: data/vocalsound/clip_features.json   # null = sample a pool per row
  clip_index: data/vocalsound/vocalsound_all.jsonl  # combined clip index; null = the whole VocalSound dir
  max_clipping: 0.01       # hard gate: drop candidates this clipped
```

Within the VocalSound class the tag maps to, clips are matched on the axes Seed-VC does
*not* normalise away. Speaker timbre is deliberately excluded — conversion already handles
that. Each axis distance is scaled so ~1.0 is a clearly audible mismatch, and the weighted
sum becomes a sampling weight `exp(-distance)`.

This is a **soft bias, never a filter**: every usable clip keeps nonzero probability, so a
loud laugh from a soft-spoken speaker still happens sometimes — real people do that, and the
dataset keeps acoustic variance a Para-TTS model benefits from. Set every weight to `0.0`
for pure random selection.

`clarity_weight` is highest because VocalSound's crowdsourced microphones vary far more than
its speakers' energy does, and Seed-VC reconstructs source hiss and band-limiting faithfully.
`tempo_weight` is ignored for cough/sneeze/throat-clearing/sniff, which are reflexes whose
rate has no link to speaking rate. `tilt_weight` is half the others because its premise —
that a trailing-off speaker wants a decaying event — is the one axis nobody has yet confirmed
by ear, even though its tolerance is measured like the rest.

`intensity_spread` makes the intensity *target* a distribution around the speaker's energy
rank instead of a point estimate, because a quiet speaker with a loud laugh is a real and
common person; `0.0` reproduces the point-target behaviour. `feature_manifest` replaces the
per-row `candidate_pool` sample with the whole class — build it with
`python scripts/build_clip_features.py` and check it holds ~20,648 clips before pointing at
it, since a partial manifest is worse than none.

`clip_index` names the clip index the pool is restricted to: JSONL rows in VocalSound's
split-manifest format, `{"audio": <path>, "answer": <class>, …}`. `audio` is where the clip
lives, so each dataset stays in its own directory, and `answer` is its class — which is how
the classes beyond VocalSound's six (`yawn`, `moan`, `pant`, `crying`, `screaming`,
`breathing`, `gasp`, `snoring`; see `VS_CLASSES` in `para_synth/vocalsound.py`) get clips.
`scripts/build_clip_index.py` writes the one combined file from VocalSound plus the other
corpora (Deeply, FSD50K, or any extractor's VocalSound-format JSONL such as VocalSoundExtend's
`nvs38k.jsonl`). On the server it seeds VocalSound from `testset.jsonl` + `valset.jsonl` only
— the way to keep the synthetic set clear of the clips a downstream classifier trains on.
Test + val is 5,446 clips, ~907 per class, and the two splits are speaker-disjoint. Paths are
absolute, so build the index on the machine that runs the pipeline. **Rebuild
`feature_manifest` over the same list** — `scripts/build_clip_features.py` reads this key,
and a pool clip the feature manifest lacks is dropped from candidacy without a word.

### `sample_rate`

```yaml
sample_rate: 22050       # Seed-VC's base vocoder rate; everything is resampled to this
```

### `alignment` — where the `[tag]` goes in time

```yaml
alignment:
  use_qwen3: true
```

Backends are tried in order and the first success wins: **qwen3**
(Qwen3-ForcedAligner-0.6B — needs no pronunciation dictionary, so it avoids the OOV problem
Vietnamese colloquial fillers cause; resolves every row in practice), then **mms**
(torchaudio MMS_FA, an acoustic backstop), then **proportional** (word-fraction estimate
snapped to the nearest silence). Setting `use_qwen3: false` starts at MMS. Montreal Forced
Aligner was removed — see "Alignment stage order" in `docs/PIPELINE.md`.

### `models` — which weights to load

```yaml
models:
  qwen3_asr_hub_id: Qwen/Qwen3-ASR-0.6B
  qwen3_forced_aligner_hub_id: Qwen/Qwen3-ForcedAligner-0.6B
  speaker_id_hub_id: microsoft/wavlm-base-plus-sv
  speaker_id_revision: 1bfd64eca136543feb28c5ffaf05381c6af33121  # safetensors conversion
```

Weights live in the global Hugging Face cache (`HF_HOME` / `HF_HUB_CACHE`, default
`~/.cache/huggingface/hub`), shared with every other project on the machine. Each model
downloads on first use, so `scripts/download_models.sh` is only needed to pre-fetch for an
offline run (`HF_HUB_OFFLINE=1`). Seed-VC manages its own checkpoints inside its own
checkout, so it has no entry here.

### `quality` — the speaker check and the `filter` stage

```yaml
quality:
  speaker_embedder: campplus       # campplus | wavlm
  max_boundary_activity: 1.2
  nisqa:
    enabled: true
    min_mos: null
    max_mos_drop: 0.5
    min_noisiness: null
    max_noisiness_drop: null
    min_discontinuity: null
    max_discontinuity_drop: 0.22
    min_coloration: null
    max_coloration_drop: null
```

**`speaker_embedder`** picks which encoder scores each conversion into the row's
`sim_converted`. `campplus` is the same CAM++ encoder Seed-VC builds its style vector from,
so it measures the conversion in the space it was actually conditioned on (and needs
`seedvc.repo_dir` to exist). `wavlm` is an independent verifier that needs no Seed-VC
checkout, but judges the clone from outside the space it was optimised for, so a faithful
conversion can still score modestly. This is a score, not a gate — the `filter` stage does
not threshold it.

The rest of the block is the `filter` stage, which applies **two independent kinds of
check**:

**`max_boundary_activity`** asks *where the event was put*. It measures the source recording
at the insertion time: the energy right at the cut divided by the surrounding speech's own
level, where 0 means the cut fell in silence and ~1 means it fell on speech as loud as the
segment average. A row is judged on the louder of its two junctions. This is the check NISQA
structurally cannot make — by the time the finished file exists, the splice has already
faded both junctions and separated them with a room-tone gap, so an event that interrupts
the speaker mid-vowel reads as clean audio, because by then it is. Needs no model.

**`nisqa`** asks *how the audio came out*. NISQA v2.0 predicts what a listening panel would
score the finished recording with no reference signal, returning five values, all 1–5 and
all higher-is-better: `mos` overall, `noisiness` (hiss — a mismatched VocalSound microphone),
`discontinuity` (isolated interruptions — the dimension a bad splice moves), `coloration`
(timbral distortion — Seed-VC's own footprint), and `loudness`. Four of them carry two
optional criteria each:

- `min_<dim>` — an absolute floor on the finished recording.
- `max_<dim>_drop` — a cap on how far it fell below the *source* recording it was built from.

A row passes when every criterion that is set passes; `null` means not checked. `loudness`
has no threshold at all, because the pipeline peak-normalises its output, so a loudness
difference measures that normalisation rather than the splice.

**The drops are the load-bearing criteria, and that is the design.** An absolute floor mostly
measures how clean your input corpus was; the drop measures what this pipeline did to it,
which is the question worth asking and the one that survives a uniformly noisy or uniformly
clean corpus. Same relative-measure reasoning as the `selection` axes above.

**The shipped thresholds are calibrated on 20 rows, and two of the three were picked by ear.**
Measured on that batch: MOS drop −0.11 to +0.59 (median +0.15), discontinuity drop −0.28 to
+0.43 (median +0.11), worst-junction boundary activity 0.04 to 1.76 (median 0.85). Together
they keep 10 rows of 20. `max_mos_drop: 0.5` trims a clear outlier and anything from 0.40 to
0.55 filters identically. `max_discontinuity_drop: 0.22` deliberately cuts *into* the
distribution instead, because discontinuity is the dimension that scores a seam at the splice
specifically. `max_boundary_activity: 1.2` has no outlier to trim — landing mid-phonation is
the normal case — so it is purely a judgement about what was acceptable by ear; 1.0 would
reject 7 rows and 0.8 would reject 11. **Re-listen before reusing any of them on a different
corpus.**

One more caveat, and it is the important one: **the NISQA drops are not reproducible.**
Seed-VC's diffusion is stochastic and `seed` does not reach its subprocess, so re-rendering a
row gives a genuinely different take. A from-scratch re-run of the same 20 rows reproduced
every insert time, clip pick and splice time exactly, and every boundary-activity value — and
still moved individual discontinuity drops by up to 0.25, taking the kept count from 10/20 to
13/20. So read a NISQA rejection as "this take was bad", not "this row is bad" — `para-synth
synth --force` on a rejected row draws again — and don't tighten these thresholds on the
evidence of a single batch.

Re-tuning is cheap by design: everything measured is cached in
`data/work/stages/quality.jsonl`, so changing a threshold and re-running `para-synth filter`
is a seconds-long re-read that never loads a model. Measure first, then pick thresholds from
the distribution you actually got.

> **Licence:** torchmetrics downloads the upstream NISQA weights, which are
> **CC BY-NC-SA 4.0 — non-commercial**. Fine for research and internal dataset triage; do not
> ship them in a product. `enabled: false` means they are never downloaded, and the boundary
> check still runs without them. If *both* `nisqa.enabled: false` and
> `max_boundary_activity: null`, the filter stage has no criteria at all: `para-synth run`
> skips it and `para-synth filter` refuses rather than passing every row silently.

### `paths`

```yaml
paths:
  manifest: null                  # a JSONL manifest to read rows from, or null
  raw_audio_dir: data/raw/audio
  raw_transcript_dir: data/raw/transcripts
  tagged_transcript_dir: data/tagged/transcripts
  vocalsound_dir: data/vocalsound/audio_16k
  work_dir: data/work
  keep_intermediates: false       # keep vs_*.wav + output_vc/ after synth
  stage_dir: data/work/stages
  output_dir: data/output/default_run
```

`manifest` selects the input source: set it and rows come from that JSONL file, leave it
`null` and they come from pairing `raw_audio_dir` with `tagged_transcript_dir`. The two are
mutually exclusive, and `id` is the audio filename stem either way — so a corpus can be
switched between them without invalidating any stage cache.

`output_dir` is the one to change per experiment — point it at
`data/output/<something>` and that run's Para recordings and metadata land there, leaving
previous runs intact. `work_dir` and `stage_dir` are scratch and safe to delete; deleting
`stage_dir` just means the next run re-aligns and re-measures.

`synth` deletes each row's picked clip (`vs_{id}.wav`) and its Seed-VC output
(`output_vc/vc_vs_{id}_*.wav`) as soon as the row has loaded them, so `work_dir` doesn't grow
with the dataset. Set `keep_intermediates: true` to keep them — `scripts/measure_splice.py`
and `scripts/measure_selection_axes.py` read them back and skip rows whose files are gone.

### `asr`

```yaml
asr:
  language: Vietnamese     # null -> auto-detect
```

Used only by `para-synth transcribe`, for recordings with no transcript yet.

### `tagging` — the LLM that inserts the `[tag]`

```yaml
tagging:
  slot_constrained: true                # offer only the pauses `slots` found
  max_tag_share: 0.25                   # retire a tag while it holds >25% of tags so far
  tag_share_warmup: 20                  # ...measured over at least 20 tags
  server_url: http://localhost:8000
  model: /path/to/models/Qwen3-Omni-30B-A3B-Instruct
  timeout_s: 600
```

Tagging talks to **one Qwen3-Omni served by vLLM on your own machine**, over its
OpenAI-compatible endpoint. There is no hosted API and **no API key anywhere in this
pipeline**. `model` is the **path the vLLM process was launched with**, not a hub id — vLLM
serves a model under that name, and a mismatch is a 404.

The recording goes as a `file://` URI, so vLLM reads it off its own disk rather than
receiving an upload. That requires the server to see the same paths the pipeline does:

```bash
vllm serve /path/to/models/Qwen3-Omni-30B-A3B-Instruct \
  --allowed-local-media-path /path/to/data
```

Check the whole request path without spending a GPU round trip:

```bash
para-synth tag-transcripts --limit 2 --dry-run   # builds each payload, sends nothing
```

`slot_constrained` decides what the model is allowed to answer. Left `true`, it sees the
transcript with `<1>`, `<2>` … marking the pauses `para-synth slots` detected and returns
only one of those numbers plus a tag; the `[tag]` is then inserted by code, and the splice
time is that pause. Set it `false` for the older behaviour — the model inserts the tag
anywhere in the text and `align` works out afterwards what time that corresponds to. The
model hears the recording either way.

`max_tag_share` keeps the model from handing most rows the same tag. `tag-transcripts`
counts the tags written so far (earlier runs included) and leaves any tag holding more than
that share out of the model's list until the others catch up — see "Class balancing" in
docs/PIPELINE.md. `1.0` turns it off.

---

## Repo layout

```
para_synth/            installable package — see docs/PIPELINE.md for what each module does
  align/                 alignment backends: qwen3, mms, proportional
  audio_utils.py         shared DSP (load/resample/split/splice/envelope) + the splice-
                         boundary measure the filter stage thresholds
  asr.py                 Qwen3-ASR wrapper (audio-only input)
  cli.py                 `para-synth` subcommands
  config.py              typed config loaded from configs/*.yaml
  dataset.py             row sources (directory pairing or JSONL manifest), manifest
                         export, and JSONL artifact I/O
  env_check.py           dependency-landmine doctor
  nisqa.py               NISQA quality scoring for the `filter` stage
  pipeline.py            orchestrates the stages (align -> synth -> filter)
  quality.py             WavLM/CAM++ speaker-similarity QC
  seedvc.py              Seed-VC setup + inference wrapper
  selection.py           which VocalSound clip each row gets
  slots.py               pauses -> numbered candidate positions in the transcript
  tagging.py             LLM transcript tagging (Qwen/Gemini)
  vad.py                 pause detection (silero | energy) + the pre-tagged snap path
  vocalsound.py          VocalSound download, indexing, tag->class mapping
configs/default.yaml     all tunables (section 4 above)
docs/                    METHOD.md (dataset method) + PIPELINE.md (deep-dive) +
                         synthesis.drawio.png (diagram)
reference/               original Kaggle notebook, kept for provenance
scripts/prepare.sh       one-shot environment setup (deps, models, dataset, gitignore)
scripts/                 offline-download and example-run shell scripts
  build_clip_index.py        combine VocalSound and other corpora into one clip index
  build_clip_features.py     precompute the whole-corpus feature manifest
  measure_selection_axes.py  axis spread, realised axis authority, residual-vs-regenerated
  measure_splice.py          junction-step A/B, plus what the gap budget actually inserted
  patch_seedvc.py            reconcile the cloned seed-vc with a current huggingface_hub
third_party/             gitignored: cloned seed-vc (model weights live in the HF cache)
data/                    gitignored: see section 2 above
```
