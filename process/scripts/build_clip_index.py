#!/usr/bin/env python
"""Build the combined clip index selection draws from: VocalSound plus other corpora, each
left where it lives.

Writes one JSONL in VocalSound's split-manifest format — `{"audio", "spk_id", "answer",
"source", "license"}` per clip, `audio` an absolute path — for `selection.clip_index` to point
at. Nothing is copied, converted or renamed: selection decodes, resamples and trims every clip
itself, and takes the class from `answer`.

Rows, in order:
  VocalSound   the rows of the --seed split manifests (on the server testset.jsonl +
               valset.jsonl, keeping the split a downstream classifier trains on out of the
               pool), or without --seed every clip in paths.vocalsound_dir
  --deeply     Deeply Nonverbal Vocalization, the dataset/ folder of the GitHub release
  --jsonl      rows already in VocalSound format from another extractor (VocalSoundExtend's
               per-corpus manifests, e.g. nvs38k.jsonl), relative `audio` paths resolved
               against that file

Only classes in VS_CLASSES (para_synth/vocalsound.py) are written, and clips whose file is
missing are skipped with a count. The output defaults to the config's `selection.clip_index`
when that names exactly one file. The index is rebuilt from scratch each run; rebuild the
feature manifest after it:

    python scripts/build_clip_index.py --deeply /data/Nonverbal-Vocalization-Dataset/dataset \\
        --jsonl /data/VocalSoundExtend/out/metadata/*.jsonl
    python scripts/build_clip_features.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from para_synth.config import load_config  # noqa: E402
from para_synth.dataset import read_jsonl  # noqa: E402
from para_synth.vocalsound import VS_CLASSES, VS_PAT  # noqa: E402

VOCALSOUND_LICENSE = "CC BY-SA 4.0"

# Deeply folder -> class. Non-vocal Deeply classes (teeth-*, lip-*, tongue-clicking,
# nose-blowing) are intentionally left out.
DEEPLY_MAP = {
    "laughing": "laughter", "sighing": "sigh", "coughing": "cough",
    "throat-clearing": "throatclearing", "sneezing": "sneeze", "yawning": "yawn",
    "moaning": "moan", "panting": "pant", "crying": "crying", "screaming": "screaming",
}
DEEPLY_LICENSE = "CC BY-NC-ND 4.0"


def _row(audio: Path, vs_class: str, spk_id: str, source: str, license: str) -> dict:
    return {"audio": audio.resolve().as_posix(), "spk_id": spk_id, "answer": vs_class,
            "source": source, "license": license}


def vocalsound_rows(vs_dir: Path, seed_files: list[Path] | None) -> list[dict]:
    """VocalSound's own clips: the rows of the given split manifests, or every clip in the dir."""
    if not seed_files:
        return [
            _row(f, m.group(4), m.group(1) + m.group(2), "vocalsound", VOCALSOUND_LICENSE)
            for f in sorted(vs_dir.iterdir()) if (m := VS_PAT.match(f.name))
        ]
    rows = []
    for seed in seed_files:
        if not seed.is_file():
            raise SystemExit(f"--seed file not found: {seed}")
        for r in read_jsonl(seed):
            audio = Path(str(r["audio"]))
            audio = audio if audio.is_absolute() else seed.parent / audio
            vs_class = str(r["answer"]).replace(" ", "").lower()
            rows.append(_row(audio, vs_class, str(r.get("spk_id", "")), "vocalsound", VOCALSOUND_LICENSE))
    return rows


def deeply_rows(root: Path) -> list[dict]:
    """Deeply filenames are {speaker}_{class}_{trial}_{sex}_{age}_{location}_{quality}_{noise}.wav."""
    files = sorted(root.glob("*/*.wav"))
    if not files:
        raise SystemExit(f"no Deeply clips under {root} (expected <class folder>/<clip>.wav)")
    return [
        _row(p, DEEPLY_MAP[p.parent.name], "deeply:" + p.name.split("_")[0], "deeply", DEEPLY_LICENSE)
        for p in files if p.parent.name in DEEPLY_MAP
    ]


def jsonl_rows(path: Path) -> list[dict]:
    """Rows of a VocalSound-format manifest from another extractor, source named after the file."""
    if not path.is_file():
        raise SystemExit(f"--jsonl file not found: {path}")
    rows = []
    for r in read_jsonl(path):
        audio = Path(str(r["audio"]))
        audio = audio if audio.is_absolute() else path.parent / audio
        vs_class = str(r["answer"]).replace(" ", "").lower()
        rows.append(_row(audio, vs_class, str(r.get("spk_id", "")), r.get("source", path.stem),
                         r.get("license", "")))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config yaml (default: configs/default.yaml)")
    ap.add_argument("--out", type=Path, default=None,
                    help="index to write (default: the config's selection.clip_index, if it names one file)")
    ap.add_argument("--seed", nargs="+", type=Path, default=None,
                    help="VocalSound split manifests to take VocalSound from (default: every clip in the dir)")
    ap.add_argument("--deeply", type=Path, help="Deeply Nonverbal Vocalization dataset/ folder")
    ap.add_argument("--jsonl", nargs="+", type=Path, default=[], help="VocalSound-format manifests from other extractors")
    ap.add_argument("--no-nc", action="store_true", help="skip non-commercially licensed clips")
    a = ap.parse_args()

    cfg = load_config(a.config) if a.config else load_config()
    out = a.out
    if out is None:
        configured = cfg.selection.clip_index or []
        if len(configured) != 1:
            ap.error(f"selection.clip_index names {len(configured)} files; pass --out")
        out = Path(configured[0])
    inputs = [*(a.seed or []), *a.jsonl]
    if any(out.resolve() == p.resolve() for p in inputs):
        ap.error(f"--out {out} is also an input; write the combined index somewhere else")

    rows = vocalsound_rows(cfg.paths.vocalsound_dir, a.seed)
    if a.deeply:
        rows += deeply_rows(a.deeply)
    for path in a.jsonl:
        rows += jsonl_rows(path)

    skipped = Counter()
    kept, by_name = [], {}
    for r in rows:
        if r["answer"] not in VS_CLASSES:
            skipped[f"class {r['answer']}"] += 1
        elif a.no_nc and "nc" in r["license"].lower():
            skipped["non-commercial"] += 1
        elif not Path(r["audio"]).is_file():
            skipped[f"missing file ({r['source']})"] += 1
        else:
            name = Path(r["audio"]).name
            if name in by_name and by_name[name] != r["audio"]:
                raise SystemExit(f"two clips named {name}: {by_name[name]} and {r['audio']} — "
                                 "the feature manifest keys clips by filename")
            if name not in by_name:
                by_name[name] = r["audio"]
                kept.append(r)

    if not kept:
        raise SystemExit("no clips to write")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)

    counts = Counter((r["answer"], r["source"]) for r in kept)
    for vs_class in VS_CLASSES:
        parts = [f"{src} {n}" for (c, src), n in sorted(counts.items()) if c == vs_class]
        print(f"  {vs_class:15} {', '.join(parts) or '-- no clips --'}")
    if skipped:
        print(f"  skipped: {dict(skipped)}")
    print(f"{len(kept)} clips -> {out}")
    print("rebuild the feature manifest over it: python scripts/build_clip_features.py")


if __name__ == "__main__":
    main()
