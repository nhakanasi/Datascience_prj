#!/usr/bin/env python
"""Add rows with one tag to a subset written by scripts/retag_to_vocalsound.py.

The VocalSound-only subset has no [breathing]: VocalSound has no breathing clips, so the retag step
moved every breathing row onto one of its six classes. This takes rows of the folder's manifest.jsonl
that the subset does not use, tags each with --tag (the row's own tag replaced in place, as
retag_to_vocalsound.py does, so the stage files' splice times still apply) and writes them next to it:

  tagged_<tag>/<id>.txt        the rows' tagged transcripts
  manifest_<tag>.jsonl         the rows, for paths.manifest of a synth run whose clip index holds
                               only <tag> clips
  retag_map_<tag>.jsonl        {"id", "from", "to"} for each replaced tag

Rows whose own tag already is --tag are taken first (the model chose it for the sentence), the rest
in a seeded random order. --rows defaults to the mean row count of the subset's tags, so the new tag
ends up as common as the others.

    python scripts/add_tag_rows.py D:/Code/Datascience/vivoice_para --tag breathing
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

TAG_RE = re.compile(r"\[([^\[\]]+)\]")


def row_id(line: str) -> str:
    audio = Path(json.loads(line)["audio"])
    return f"{audio.parent.name}__{audio.stem}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder with manifest.jsonl, tagged/ and the subset")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--subset", default="vocalsound", help="the subset's suffix: manifest_<subset>.jsonl, "
                    "tagged_<subset>/ (default vocalsound)")
    ap.add_argument("--rows", type=int, default=None, help="rows to add (default: mean rows per tag of the subset)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    used = {row_id(l) for l in open(a.folder / f"manifest_{a.subset}.jsonl", encoding="utf-8") if l.strip()}
    subset_tags = Counter(TAG_RE.search(p.read_text(encoding="utf-8")).group(1)
                          for p in (a.folder / f"tagged_{a.subset}").glob("*.txt"))
    n = a.rows or round(sum(subset_tags.values()) / len(subset_tags))

    rows = []
    for line in open(a.folder / "manifest.jsonl", encoding="utf-8"):
        if not line.strip() or (rid := row_id(line)) in used:
            continue
        tagged = (a.folder / "tagged" / f"{rid}.txt").read_text(encoding="utf-8")
        rows.append({"id": rid, "line": line if line.endswith("\n") else line + "\n", "tagged": tagged,
                     "tag": TAG_RE.search(tagged).group(1)})
    rng = random.Random(a.seed)
    native = [r for r in rows if r["tag"] == a.tag]
    others = [r for r in rows if r["tag"] != a.tag]
    rng.shuffle(native)
    rng.shuffle(others)
    chosen = (native + others)[:n]
    if len(chosen) < n:
        print(f"only {len(chosen)} unused rows, fewer than the {n} asked for")

    out_dir = a.folder / f"tagged_{a.tag}"
    if out_dir.exists():
        for f in out_dir.glob("*.txt"):  # a previous, larger run's files would still be read
            f.unlink()
    out_dir.mkdir(exist_ok=True)
    chosen.sort(key=lambda r: r["id"])
    with open(a.folder / f"manifest_{a.tag}.jsonl", "w", encoding="utf-8") as man, \
         open(a.folder / f"retag_map_{a.tag}.jsonl", "w", encoding="utf-8") as log:
        for r in chosen:
            tagged = r["tagged"]
            if r["tag"] != a.tag:
                tagged = tagged.replace(f"[{r['tag']}]", f"[{a.tag}]", 1)
                log.write(json.dumps({"id": r["id"], "from": r["tag"], "to": a.tag}) + "\n")
            (out_dir / f"{r['id']}.txt").write_text(tagged, encoding="utf-8")
            man.write(r["line"])
    n_native = sum(r["tag"] == a.tag for r in chosen)
    print(f"subset rows per tag: {dict(subset_tags)}")
    print(f"{len(chosen):,} [{a.tag}] rows from {len(rows):,} unused ({n_native:,} with their own [{a.tag}], "
          f"{len(chosen) - n_native:,} re-tagged) -> {a.folder / f'manifest_{a.tag}.jsonl'}")


if __name__ == "__main__":
    main()
