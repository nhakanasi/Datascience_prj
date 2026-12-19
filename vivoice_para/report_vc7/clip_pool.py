"""Clip pool of VC7 against the clips its rows use, and the median duration of the used clips per class
-> clip_pool.md. Reads Para's clip indexes and report_vc7/rows.csv (generate_report.py). Para env.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
POOL = Path("C:/Users/Admin/Documents/Code/Para/data/vocalsound")
CLASSES = ["breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]


def read_jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


vs = read_jsonl(POOL / "vocalsound_only.jsonl")
br = read_jsonl(POOL / "breathing_only.jsonl")
pool = {}  # clip file name -> (class, source, path)
for r in vs:
    name = Path(r["audio"]).name
    pool[name] = (r["answer"].lower().replace(" ", "").replace("_", ""), "VocalSound", r["audio"])
for r in br:
    pool[Path(r["audio"]).name] = ("breathing", {"fsd50k": "FSD50K", "nvs38k": "NonVerbalSpeech-38K"}[r["source"]], r["audio"])

rows = list(csv.DictReader((HERE / "rows.csv").open(encoding="utf-8-sig")))
used = defaultdict(set)
for r in rows:
    used[r["inserted_tag"]].add(r["clip"])

lines = ["# VC7 clip pool", "", f"VocalSound index: {len(vs):,} clips; breathing index: {len(br):,} clips", "",
         "| class | pool clips | pool by source | used clips | used by source | used clip duration s, median (p10-p90) | missing from index |",
         "|---|---:|---|---:|---|---|---:|"]
for c in CLASSES:
    in_pool = {k: v for k, v in pool.items() if v[0] == c}
    u = used[c]
    missing = [k for k in u if k not in pool]
    durs = [sf.info(pool[k][2]).duration for k in u if k in pool]
    src_pool = Counter(v[1] for v in in_pool.values())
    src_used = Counter(pool[k][1] for k in u if k in pool)
    lines.append(f"| {c} | {len(in_pool):,} | {dict(src_pool)} | {len(u):,} | {dict(src_used)} | "
                 f"{np.median(durs):.2f} ({np.percentile(durs, 10):.2f}-{np.percentile(durs, 90):.2f}) | {len(missing)} |")
vs_classes = Counter(v[0] for v in pool.values() if v[1] == "VocalSound")
lines += ["", f"VocalSound pool by class: {dict(vs_classes)}",
          f"VocalSound clips used: {sum(len(used[c]) for c in CLASSES if c != 'breathing'):,}"]
(HERE / "clip_pool.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
