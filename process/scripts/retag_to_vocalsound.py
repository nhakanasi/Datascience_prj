#!/usr/bin/env python
"""Re-tag rows whose tag VocalSound has no clips for, so every row can be synthesized from a
VocalSound-only clip pool.

Reads a folder written by scripts/fetch_vivoice_rows.py (manifest.jsonl + tagged/<id>.txt) and
writes, next to them:
  tagged_vocalsound/<id>.txt   every row's tagged transcript; a tag outside VocalSound's six
                               classes is replaced in place, so the text keeps its position
                               and the stage files' splice times still apply
  manifest_vocalsound.jsonl    every row, for paths.manifest
  retag_map.jsonl              {"id", "from", "to"} for each replaced tag

A replacement is not drawn uniformly: each row gets the class with the fewest rows so far
(ties broken by a seeded draw), so the six classes end up even. Note what is lost: the model
chose the original tag to suit the sentence, and a reassigned one no longer does.

--max-hours caps the subset by estimated finished audio (source length plus --added-s per
row for the inserted event and its gap). Rows whose own tag is a VocalSound class are taken
first, since their tag was chosen for the sentence; re-tagged rows fill the rest of the budget
in a seeded random order. Only chosen rows are written.

    python scripts/retag_to_vocalsound.py D:/Code/Datascience/vivoice_para --max-hours 100
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

VS6 = ["laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
TAG_RE = re.compile(r"\[([^\[\]]+)\]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder with manifest.jsonl and tagged/")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="cap the subset at this many hours of finished audio (default: every row)")
    ap.add_argument("--added-s", type=float, default=1.7,
                    help="seconds synthesis adds per row (event + gap), for --max-hours (default 1.7)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = []
    for line in open(a.folder / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        audio = Path(r["audio"])
        rid = f"{audio.parent.name}__{audio.stem}"
        tagged = (a.folder / "tagged" / f"{rid}.txt").read_text(encoding="utf-8")
        rows.append({"id": rid, "line": line if line.endswith("\n") else line + "\n", "tagged": tagged,
                     "tag": TAG_RE.search(tagged).group(1), "audio": str(a.folder / r["audio"])})
    with ThreadPoolExecutor(32) as pool:
        for r, d in zip(rows, pool.map(lambda r: sf.info(r["audio"]).duration, rows)):
            r["secs"] = d

    # Rows whose model-chosen tag is already a VocalSound class go first; re-tagged rows fill
    # the rest of the budget in a seeded random order.
    rng = random.Random(a.seed)
    native = [r for r in rows if r["tag"] in VS6]
    others = [r for r in rows if r["tag"] not in VS6]
    rng.shuffle(native)
    rng.shuffle(others)
    budget = a.max_hours * 3600 if a.max_hours else float("inf")
    chosen, used = [], 0.0
    for r in native + others:
        cost = r["secs"] + a.added_s
        if used + cost > budget:
            break
        chosen.append(r)
        used += cost

    counts = Counter(r["tag"] for r in chosen if r["tag"] in VS6)
    for r in chosen:
        if r["tag"] in VS6:
            r["new"] = r["tag"]
            continue
        low = min(counts[c] for c in VS6)
        r["new"] = rng.choice([c for c in VS6 if counts[c] == low])
        counts[r["new"]] += 1

    out_dir = a.folder / "tagged_vocalsound"
    if out_dir.exists():
        for f in out_dir.glob("*.txt"):  # a previous, larger subset's files would still be read
            f.unlink()
    out_dir.mkdir(exist_ok=True)
    chosen.sort(key=lambda r: r["id"])
    with open(a.folder / "manifest_vocalsound.jsonl", "w", encoding="utf-8") as man, \
         open(a.folder / "retag_map.jsonl", "w", encoding="utf-8") as log:
        for r in chosen:
            tagged = r["tagged"]
            if r["new"] != r["tag"]:
                tagged = tagged.replace(f"[{r['tag']}]", f"[{r['new']}]", 1)
                log.write(json.dumps({"id": r["id"], "from": r["tag"], "to": r["new"]}) + "\n")
            (out_dir / f"{r['id']}.txt").write_text(tagged, encoding="utf-8")
            man.write(r["line"])

    n_retag = sum(r["new"] != r["tag"] for r in chosen)
    print(f"{len(chosen):,} of {len(rows):,} rows chosen ({len(chosen) - n_retag:,} with their own VocalSound "
          f"tag, {n_retag:,} re-tagged)")
    print(f"{'class':16}{'rows':>8}{'src h':>8}{'est. out h':>12}")
    for c in VS6:
        sub = [r for r in chosen if r["new"] == c]
        src = sum(r["secs"] for r in sub) / 3600
        print(f"{c:16}{len(sub):>8,}{src:>8.1f}{src + len(sub) * a.added_s / 3600:>12.1f}")
    src = sum(r["secs"] for r in chosen) / 3600
    print(f"{'total':16}{len(chosen):>8,}{src:>8.1f}{used / 3600:>12.1f}")


if __name__ == "__main__":
    main()
