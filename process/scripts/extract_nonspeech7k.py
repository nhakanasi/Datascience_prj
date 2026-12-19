#!/usr/bin/env python
"""Unpack Nonspeech7k (huggingface.co/datasets/W4ng1204/Nonspeech7k) and add it to the clip
pool the config's selection draws from, in one step.

1. Extract: the audio ships inside train.parquet / test.parquet, so each kept clip is written
   out as a wav under --out/clips/, and every row is listed in --out/nonspeech7k.jsonl in
   VocalSound's split-manifest format with `audio` as an absolute real path. That file is
   also what `scripts/build_clip_index.py --jsonl` takes on a full rebuild.
2. Append to the index named by `selection.clip_index` (or --index). Clips already in it are
   skipped by file name, so re-running adds nothing twice; a class outside VS_CLASSES is
   skipped and counted.
3. Measure the clips `selection.feature_manifest` lacks into it. A pool clip the manifest
   has no measurements for is silently never picked, and without this step adding ~4k clips
   would mean re-measuring the whole corpus with build_clip_features.py.

Classes map as breath -> breathing, crying, screaming, yawn (the test split spells it
"yawm"), laugh -> laughter, cough, sneeze. Classes in --skip — by default VocalSound's own
six, which VocalSound already covers — are left out, and so are augmented copies.

    python scripts/extract_nonspeech7k.py --config configs/server.yaml \\
        /data/Nonspeech7k/train.parquet /data/Nonspeech7k/test.parquet --out /data/Nonspeech7k_clips

The dataset card states no license. Rows carry license "" until it is confirmed, so
build_clip_index --no-nc does not filter them out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from para_synth.audio_utils import load_mono  # noqa: E402
from para_synth.config import load_config  # noqa: E402
from para_synth.dataset import read_jsonl  # noqa: E402
from para_synth.selection import FEATURE_VERSION, measure_clip  # noqa: E402
from para_synth.vocalsound import VS_CLASSES  # noqa: E402

CLASS_MAP = {
    "breath": "breathing", "crying": "crying", "screaming": "screaming", "yawn": "yawn",
    "yawm": "yawn",  # the test split's spelling
    "laugh": "laughter", "cough": "cough", "sneeze": "sneeze",
}
VOCALSOUND_OWN = ["laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
COLUMNS = ["filename", "classname", "augmentation_id", "source", "audio"]


def extract(parquets: list[Path], out: Path, skip: list[str]) -> list[dict]:
    """Write the kept clips under out/clips and out/nonspeech7k.jsonl; return the rows."""
    clips_dir = (out / "clips").resolve()
    clips_dir.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], Counter()
    for path in parquets:
        split = path.stem
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=COLUMNS):
            for r in batch.to_pylist():
                vs_class = CLASS_MAP.get(r["classname"])
                if r["augmentation_id"] != 0:
                    skipped["augmented"] += 1
                    continue
                if vs_class is None or vs_class in skip:
                    skipped[r["classname"]] += 1
                    continue
                clip = clips_dir / f"ns7k_{split}_{r['filename']}"
                clip.write_bytes(r["audio"]["bytes"])
                rows.append({
                    "audio": clip.as_posix(),
                    # Filenames are <recording>-<segment>_..: segments of one recording share a voice.
                    "spk_id": "ns7k:" + r["filename"].split("-")[0].split("_")[0],
                    "answer": vs_class,
                    "source": "nonspeech7k",
                    "license": "",
                    "origin": r["source"],
                })

    manifest = out / "nonspeech7k.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for vs_class, n in sorted(Counter(r["answer"] for r in rows).items()):
        print(f"  {vs_class:12} {n}")
    print(f"  skipped: {dict(skipped)}")
    print(f"extracted {len(rows)} clips -> {manifest}")
    return rows


def append_to_index(rows: list[dict], index: Path) -> None:
    """Append the rows the index does not already hold."""
    if not index.is_file():
        raise SystemExit(f"clip index {index} not found — build it with scripts/build_clip_index.py first")
    by_name = {Path(str(r["audio"])).name: str(r["audio"]) for r in read_jsonl(index)}
    new, skipped = [], Counter()
    for r in rows:
        name = Path(r["audio"]).name
        if r["answer"] not in VS_CLASSES:
            skipped[f"class {r['answer']} not in VS_CLASSES"] += 1
        elif name in by_name:
            if by_name[name] != r["audio"]:
                raise SystemExit(f"{index} already has a different clip named {name}: {by_name[name]} "
                                 "— the feature manifest keys clips by filename")
            skipped["already in the index"] += 1
        else:
            by_name[name] = r["audio"]
            new.append(r)
    with open(index, "a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"appended {len(new)} clips -> {index} ({len(by_name)} total)"
          + (f"; skipped {dict(skipped)}" if skipped else ""))


def add_features(rows: list[dict], feature_path: Path) -> None:
    """Measure the given clips into the feature manifest, the way build_clip_features.py does."""
    if not feature_path.is_file():
        print(f"no feature manifest at {feature_path} — run scripts/build_clip_features.py")
        return
    data = json.loads(feature_path.read_text(encoding="utf-8"))
    if data.get("feature_version") != FEATURE_VERSION:
        print(f"{feature_path} is feature version {data.get('feature_version')}, the code expects "
              f"{FEATURE_VERSION} — rebuild it with scripts/build_clip_features.py")
        return
    clips = data["clips"]
    added = unusable = 0
    for i, r in enumerate(rows, 1):
        name = Path(r["audio"]).name
        if name in clips:
            continue
        raw, sr = load_mono(r["audio"])
        m = measure_clip(raw, sr)
        if m is None:  # too quiet or too short to ever be picked
            unusable += 1
        else:
            clips[name] = {k: round(float(v), 6) for k, v in m.items()}
            added += 1
        if i % 500 == 0:
            print(f"   measured {i}/{len(rows)}")
    if added:
        data["n_clips"] = len(clips)
        tmp = feature_path.with_name(feature_path.name + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, feature_path)
    print(f"measured {added} new clips into {feature_path}"
          + (f" ({unusable} too quiet/short for selection, never picked)" if unusable else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parquet", nargs="+", type=Path, help="train.parquet and/or test.parquet")
    ap.add_argument("--out", type=Path, required=True, help="folder for clips/ and nonspeech7k.jsonl")
    ap.add_argument("--config", default=None, help="config yaml (default: configs/default.yaml)")
    ap.add_argument("--index", type=Path, default=None,
                    help="clip index to append to (default: the config's selection.clip_index)")
    ap.add_argument("--skip", nargs="*", default=VOCALSOUND_OWN,
                    help="our class names to leave out (default: VocalSound's own six)")
    a = ap.parse_args()

    cfg = load_config(a.config) if a.config else load_config()
    index = a.index
    if index is None:
        configured = cfg.selection.clip_index or []
        if len(configured) != 1:
            ap.error(f"selection.clip_index names {len(configured)} files; pass --index")
        index = Path(configured[0])

    rows = extract(a.parquet, a.out, a.skip)
    append_to_index(rows, index)
    if cfg.selection.feature_manifest:
        # Every pool clip the manifest lacks, not just this run's appends: a run that died
        # between the two steps leaves clips indexed but unmeasured.
        add_features([r for r in rows if r["answer"] in VS_CLASSES], Path(cfg.selection.feature_manifest))


if __name__ == "__main__":
    main()
