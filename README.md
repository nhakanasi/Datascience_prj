# Non-verbal Vocalizations in Vietnamese TTS: Synthetic Training Data and Initial Models

Code for the Group 4 data science project (HUST). The project builds **VC7**, a Vietnamese TTS
dataset in which each non-verbal sound (breathing, laughter, sigh, cough, throat clearing, sneeze,
sniff) is labelled with an inline tag at the exact point where it is heard. It then fine-tunes
OmniVoice and CosyVoice 2 on that dataset and measures how often they render the tags.

Each VC7 row is a real viVoice recording. A recorded non-verbal clip is converted into the speaker's
voice with Seed-VC and inserted into one of the speaker's natural pauses, and the matching tag is
written into the transcript at the same point:

```
... khi mà mình [laughter] không trả lời được câu chuyện ...
```

This repository holds the code and a text-only release of VC7 ([`data/`](data/)): the list of source
viVoice rows to download, plus each row's tags, clip, insertion point and split. No audio, model
weights or results are included.

## Repository layout

| Folder | Stage | What it does |
|---|---|---|
| [`crawl/`](crawl/) | Crawl | Builds the clip pool: cuts non-verbal events out of FSD50K and NonVerbalSpeech-38K, locates them in time (FlexSED, Qwen3-ForcedAligner), and keeps only clean, isolated events. |
| [`process/`](process/) | Crawl + process | The data pipeline (`para_synth`). Also holds the scripts that fetch the source data: `scripts/fetch_vivoice_rows.py` (viVoice rows from Hugging Face), `scripts/download_vocalsound.sh` and `scripts/extract_nonspeech7k.py`. |
| [`data/`](data/) | Release | VC7 without audio: `vivoice_rows.jsonl` (source rows, input to `fetch_vivoice_rows.py --export`) and `vc7_recipe.jsonl` (how each row was made). `data/README.md` explains how to rebuild. |
| [`train_eval/`](train_eval/) | Dataset build, training, evaluation | Builds VC7 and VC7-raw, fine-tunes both models and scores them. |
| [`vivoice_para/report_vc7/`](vivoice_para/report_vc7/) | EDA | The exploratory data analysis of VC7 behind the report's data chapter. |

## Pipeline

```
viVoice rows -> pause detection -> tag selection -> clip selection -> voice conversion -> splicing -> filtering -> VC7
                                                         ^
                       clip pool (VocalSound, FSD50K, NonVerbalSpeech-38K)  <- crawl/
```

1. **Crawl.**
   - `process/scripts/fetch_vivoice_rows.py` downloads only the viVoice recordings the pipeline needs.
   - `process/scripts/download_vocalsound.sh` fetches VocalSound.
   - `crawl/` extracts breathing and the other extra classes from FSD50K and NonVerbalSpeech-38K
     (`crawl/README.md`).
   - `process/scripts/build_clip_index.py` and `build_clip_features.py` index the pool and measure each
     clip for clip selection.
2. **Process.** `para-synth` (installed from `process/`) runs the stages:
   - **Pause detection:** Silero VAD finds the pauses, Qwen3-ForcedAligner the word boundaries.
   - **Tag selection:** Qwen3-Omni listens to the recording and picks a pause and a tag; a tag balancer
     keeps the classes even.
   - **Clip selection:** a clip is drawn with weights favouring matched intensity, noise, tempo and
     loudness trend.
   - **Voice conversion:** Seed-VC converts the clip into the speaker's voice.
   - **Splicing:** the clip goes into the pause with a per-class level, exponential fades and room tone.
   - **Filtering:** a boundary check and a tag position check decide which rows are kept.

   The configs used for VC7 are `process/configs/vivoice_para_vs*.yaml` and `vivoice_para_breath*.yaml`;
   the `_raw` configs build the as-recorded twin, VC7-raw. `process/docs/METHOD.md` describes each step.
3. **Dataset build.** `train_eval/vc7_build.sh` and `vc7_build.py` rerun the tag position check,
   balance the seven classes and write `omnivoice/{vc7,vc7raw}/{train,dev}.jsonl`.
   `train_eval/export_vc7_release.py` writes the text release in `data/`.
4. **EDA.** `vivoice_para/report_vc7/generate_report.py` and `dataset_metrics.py` compute the corpus
   statistics, audio quality, WER against the source, tag positions, clip reuse and gender match;
   `plot_hours_pie.py` draws the class pie.
5. **Train and evaluate.** `train_eval/train_eval_vc7.sh` fine-tunes OmniVoice with LoRA
   (`omnivoice_finetune.sh`) and the CosyVoice 2 language model (`cosyvoice_finetune.sh`) on each set.
   It then synthesizes both test sets and scores every system with `eval.py`. Each `eval.py` subcommand
   runs one step: `make-test-vn7`, `synth-cosy`, `omni-time`, `score`, `calib`, `check`, `compare`,
   `results`, `stock-fail`.

## Setup

- **Python.** Use Python 3.11 or newer with a CUDA build of PyTorch. Install the pipeline with
  `pip install -e process/`; `process/scripts/prepare.sh` sets up Seed-VC, the model weights and
  VocalSound. `crawl/requirements.txt` lists the crawler's dependencies.
- **Tag selection.** It needs a Qwen3-Omni-30B-A3B-Instruct server (vLLM), configured under
  `tagging:` in the config.
- **Paths.** Paths to models and data in the configs are placeholders (`/path/to/...`) or point to
  the authors' machines. Set them before running.
- **OmniVoice and CosyVoice 2.** The training and evaluation scripts expect separate checkouts of
  both, with their own environments. The paths are at the top of each script.
- **Evaluation imports.** `eval.py` imports the task's scorer modules (`nvv_tags.py`,
  `omnivoice_eval.py`). They are not part of this repository.

## Main results

The table shows NVPA: the share of tags rendered as the right sound at the right place.

| System | public_test_A | test-VN |
|---|---|---|
| OmniVoice, released | 0.26 | 0.19 |
| OmniVoice + VC7-raw | 0.68 | 0.64 |
| OmniVoice + VC7 | 0.60 | 0.58 |
| CosyVoice 2, released | 0.06 | 0.02 |
| CosyVoice 2 + VC7-raw | 0.57 | 0.55 |
| CosyVoice 2 + VC7 | 0.62 | 0.69 |

All scores come from an automatic detector, which confirms only 72–78% of tags even on correct
audio.

## Data licences

The pipeline uses public data:
- viVoice;
- VocalSound;
- FSD50K (licence per clip);
- NonVerbalSpeech-38K (CC BY-NC 4.0).

Check each source's licence before redistributing anything built from it.
