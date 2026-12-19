"""Cut non-verbal vocalisations that VocalSound lacks out of NVS-38K or FSD50K, in VocalSound format.

Each source locates its tagged events (nvv/nvs38k.py, nvv/fsd50k.py); every event is then cut and
checked the same way (nvv/pipeline.py).

Inputs, models and outputs are located by config.toml. Outputs:
  audio_dir/u<spk>_<take>_<class>.wav   accepted clips, 16 kHz mono PCM16
  metadata_dir/<source>.jsonl           accepted clips as VocalSound split rows
                                        {"audio", "spk_id", "answer", "age_group", "duration"}
  metadata_dir/qc/<source>/*.jsonl      every event with its metrics and reject reasons

Re-running skips items already in qc/, so an interrupted run resumes; delete qc/<source>/ to
re-score with new thresholds.

    python extract.py nvs38k                       # every shard in nvs38k_dir
    python extract.py nvs38k data/raw/data/train-00000-of-00046.parquet --limit 20 --keep-rejected
    python extract.py fsd50k
"""
import argparse
from pathlib import Path

import torch

from nvv.config import load_config
from nvv.pipeline import Models, write_vocalsound_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["nvs38k", "fsd50k"])
    ap.add_argument("shards", nargs="*", type=Path, help="nvs38k shard files, .parquet or .arrow (default: every shard in nvs38k_dir)")
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--keep-rejected", action="store_true", help="also write rejected clips, for threshold tuning")
    ap.add_argument("--limit", type=int, help="process at most N new items (per nvs38k shard), for smoke tests")
    args = ap.parse_args()
    if args.shards and args.source != "nvs38k":
        ap.error("shards are only for nvs38k")

    config = load_config(args.config)
    models = Models(args.device, config)
    # Each source is imported only when used, so a bundle may ship just one of them.
    if args.source == "nvs38k":
        from nvv import nvs38k

        nvs38k.run(config.paths, models, args.shards, args.keep_rejected, args.limit)
    else:
        from nvv import fsd50k

        fsd50k.run(config.paths, models, args.keep_rejected, args.limit)
    write_vocalsound_jsonl(config.paths.metadata_dir, args.source)


if __name__ == "__main__":
    main()
