# VocalSoundExtend: non-verbal clips VocalSound lacks

Cuts breathing, burp, crying, gasp, grunt, moan, pant, screaming, snoring, yawn and yell clips out
of two sources into VocalSound format. The VocalSound classes (laughter, sigh, cough, throat clearing,
sneeze, sniff) are skipped, and so is any clip that FlexSED scores higher for one of them.

| Source | How events are located | Classes |
|---|---|---|
| [NonVerbalSpeech-38K](https://huggingface.co/datasets/nonverbalspeech/nonverbalspeech38k) (CC BY-NC 4.0) | the dataset's detected `non_verbal_region`, confirmed against the caption's tag position by Qwen3-ForcedAligner | breathing, crying, gasp, snoring, yawn |
| [FSD50K](https://zenodo.org/records/4060432) (CC licences per clip) | FlexSED's posterior track for the clip's collection label | all eleven |

Every located event is then cut and checked the same way (`nvv/pipeline.py`): energy-tightened
edges, padding and fade, a FlexSED score for the class, no stronger FlexSED score for a VocalSound
class, no lexical words in a Qwen3-ASR transcript, per-class length limits, SNR and clipping.

## Setup

1. Install dependencies (Python 3.11 or newer, 3.12 recommended by qwen-asr; install the torch
   build for the server's CUDA first): `pip install -r requirements.txt`. The Qwen3 models load
   through the `qwen-asr` package, as in Para, which pins `transformers==4.57.6`.
2. Put the model weights in local directories (commands below).
3. Edit `config.toml`:
   - `[paths]`: the data and output locations. Relative paths resolve against the config
     file's directory.
   - `[models]`: each model as a local directory (a file for `flexsed_ckpt`), which loads
     offline, or a Hugging Face id, which downloads into `HF_HOME` on first use. A local path
     that does not exist stops the run at startup.

| `[models]` key | Weights | Size |
|---|---|---|
| `aligner` | Qwen/Qwen3-ForcedAligner-0.6B | 1.8 GB |
| `asr` | Qwen/Qwen3-ASR-1.7B (or Qwen/Qwen3-ASR-0.6B, faster) | 4.7 GB |
| `flexsed_ckpt` | `flexsed_as.pt` from huggingface.co/Higobeatz/FlexSED | 0.4 GB |

Use the original Qwen repos, not their `-hf` versions: `qwen-asr` loads the original layout. To
fetch the weights on a machine with internet access (then copy `/models` over if the server is
offline):

```bash
hf download Qwen/Qwen3-ForcedAligner-0.6B --local-dir /models/Qwen3-ForcedAligner-0.6B
hf download Qwen/Qwen3-ASR-1.7B --local-dir /models/Qwen3-ASR-1.7B
hf download Higobeatz/FlexSED ckpts/flexsed_as.pt --local-dir /models/flexsed   # -> /models/flexsed/ckpts/flexsed_as.pt
```

`third_party/FlexSED` holds the part of [FlexSED](https://github.com/JHU-LCAP/FlexSED) (MIT, commit
89aac33) that runs the model: `src/models`, `src/utils`, `src/configs` and `src/clap_embedding`
(the CLAP embeddings of its training labels). Empty `__init__.py` files are added so no other
`src` package on the path can shadow it.

No CLAP model is needed at run time. Every FlexSED prompt uses a precomputed CLAP text embedding:
FlexSED's own for its 456 training labels, and `nvv/clap_embedding/` for the rest (19 FSD50K
labels such as Flute or Chatter). After adding a class or labels that FlexSED has no embedding
for, run `python precompute_clap.py --clap laion/clap-htsat-unfused` once; it writes only the
missing ones. Extraction stops with an error naming any prompt that still lacks an embedding.

## Running

The server bundle (`vocalsoundextend-server.zip`) carries only the NVS-38K source; it has no
`nvv/fsd50k.py` or `download.py`.

NVS-38K is read from a local copy in `nvs38k_dir` and is never downloaded. The copy can be the
dataset repo's `.parquet` shards, or the `.arrow` files that `datasets` writes with
`save_to_disk` or into its cache.

```bash
python extract.py nvs38k            # every shard under nvs38k_dir
python download.py                  # FSD50K metadata + candidate clips into fsd50k_dir
python extract.py fsd50k
```

To split NVS-38K across GPUs, start one process per GPU on different shards:

```bash
CUDA_VISIBLE_DEVICES=0 python extract.py nvs38k /data/nvs38k/data/train-000[0-2]*.parquet
CUDA_VISIBLE_DEVICES=1 python extract.py nvs38k /data/nvs38k/data/train-000[3-4]*.parquet
```

Each process rebuilds `<source>.jsonl` from all the `qc/<source>/` files when it finishes, so
the last one to finish writes the complete file. If a run is interrupted, re-running it resumes
where it stopped. To re-score a source with new thresholds, delete `metadata_dir/qc/<source>/`.

## Outputs

| Path | Content |
|---|---|
| `audio_dir/u<spk>_<take>_<class>.wav` | accepted clips, 16 kHz mono PCM16 |
| `metadata_dir/<source>.jsonl` | accepted clips as VocalSound split rows: `{"audio", "spk_id", "answer", "age_group", "duration"}` |
| `metadata_dir/qc/<source>/*.jsonl` | every event with its metrics, `status` and reject `reasons` |
| `rejected_dir/` | rejected clips, written only with `--keep-rejected` |

Speaker ids and `age_group`:
- NVS-38K has no speaker labels. Each clip gets its own pseudo-speaker,
  `u100000` + shard × 1000 + row, with take 0.
- FSD50K speakers are the Freesound uploaders, `u200000` + the uploader's index. The take is
  the FSD50K file id × 100 + the event's index in the clip.
- `age_group` is `null` for both sources.
