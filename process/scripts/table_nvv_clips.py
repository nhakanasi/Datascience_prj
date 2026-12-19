#!/usr/bin/env python
"""Numbers for the paper's NVV clip-pool table (VDT_GD2/tables/nvv_clips.tex, Table tab:nvv).

Reads the clip index selection draws from (selection.clip_index, VocalSound split-manifest
format: one {"audio", "answer", "source", ...} row per clip) and prints, per tag, the clip
count and summed clip duration in hours, the clips per source, and the LaTeX rows for the
table: VocalSound's own six classes first in their usual order, then the rest by clip count.

Durations are read from the file headers (soundfile.info), so nothing is decoded.

    python scripts/table_nvv_clips.py data/vocalsound/vocalsound_all.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

VOCALSOUND_OWN = ["laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
SOURCES = {  # index `source` -> (abbreviation, name as the paper writes it)
    "vocalsound": ("VS", "VocalSound"), "deeply": ("DNV", "Deeply Nonverbal Vocalization"),
    "fsd50k": ("FSD", "FSD50K"), "nvs38k": ("NVS", "NVS-38K"), "nonspeech7k": ("NS7K", "Nonspeech7k"),
}


def duration(path: str) -> float | None:
    try:
        return sf.info(path).duration
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", type=Path, help="the clip index jsonl (selection.clip_index)")
    ap.add_argument("--workers", type=int, default=16, help="threads reading file headers")
    a = ap.parse_args()

    rows = []
    with open(a.index, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                audio = Path(str(r["audio"]))
                audio = audio if audio.is_absolute() else a.index.parent / audio
                tag = str(r["answer"]).replace(" ", "").lower()
                rows.append((tag, str(r.get("source", "?")), str(audio)))

    with ThreadPoolExecutor(a.workers) as pool:
        durs = list(pool.map(duration, (p for _, _, p in rows)))

    clips, secs, by_source = Counter(), Counter(), defaultdict(Counter)
    srates, missing = Counter(), 0
    for (tag, source, _), d in zip(rows, durs):
        if d is None:
            missing += 1
            continue
        clips[tag] += 1
        secs[tag] += d
        by_source[tag][source] += 1

    order = [t for t in VOCALSOUND_OWN if clips[t]] + sorted(
        (t for t in clips if t not in VOCALSOUND_OWN), key=lambda t: -clips[t])

    print(f"index: {a.index}  ({len(rows)} rows, {missing} unreadable/missing files)\n")
    print(f"{'tag':16}{'clips':>8}{'hours':>8}   per source")
    for t in order:
        src = ", ".join(f"{s} {n:,}" for s, n in by_source[t].most_common())
        print(f"{t:16}{clips[t]:>8,}{secs[t] / 3600:>8.2f}   {src}")
    total_c, total_h = sum(clips.values()), sum(secs.values()) / 3600
    print(f"{'TOTAL':16}{total_c:>8,}{total_h:>8.2f}")
    print("\nclips per source:", dict(Counter(s for _, s, _ in rows)))

    print("\n% ---- LaTeX rows for tables/nvv_clips.tex ----")
    present = {s for t in order for s in by_source[t]}
    print("% Clips per source (" + ", ".join(f"{SOURCES[s][0]} = {SOURCES[s][1]}" for s in SOURCES if s in present) + "):")
    print("% " + "; ".join(
        f"{t} " + " ".join(f"{SOURCES.get(s, (s,))[0]} {n:,}" for s, n in by_source[t].most_common())
        for t in order))
    for i, t in enumerate(order):
        if i == len([x for x in VOCALSOUND_OWN if clips[x]]) and i:
            print("\\midrule")
        print(f"\\texttt{{{t}}}".ljust(24) + f"& {clips[t]:,}".ljust(9) + f"& {secs[t] / 3600:.2f} \\\\")
    print("\\midrule")
    print("Total".ljust(24) + f"& {total_c:,} & {total_h:.2f} \\\\")


if __name__ == "__main__":
    main()
