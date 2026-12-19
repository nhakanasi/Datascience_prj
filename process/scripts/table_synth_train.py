#!/usr/bin/env python
"""Numbers for the paper's synthetic training-set table (VDT_GD2/tables/synth_train.tex,
Table tab:synth) and the "Data" paragraph around it.

Reads OmniVoice-format training manifests — JSONL, one {"id", "audio_path", "text",
"language_id"} row per utterance (`audio` is accepted for `audio_path`; relative paths resolve
against the manifest's folder) — and prints, per inline [tag], the utterance count and hours,
then the untagged utterances, the tagged:untagged mix, the sample rates and language ids,
and the LaTeX body of the two-block table.

Durations come from a row's `duration` field when it has one, else from the file header
(soundfile.info), so nothing is decoded. Pass the synthetic manifest alone for the table;
pass every manifest of the training mix to get the mix ratio as well — per-file totals are
printed for each.

    python scripts/table_synth_train.py /path/to/omnivoice_synth/train.jsonl
    python scripts/table_synth_train.py synth/train.jsonl vivoice/train.jsonl   # with the mix
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

TAG_RE = re.compile(r"\[([^\[\]]+)\]")
VOCALSOUND_OWN = ["laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]


def probe(item: tuple[str, float | None]) -> tuple[float | None, int | None]:
    """(duration in seconds, sample rate) — the row's own duration if it carries one."""
    path, given = item
    try:
        info = sf.info(path)
        return (given if given is not None else info.duration), info.samplerate
    except Exception:
        return given, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+", type=Path, help="OmniVoice-format train jsonl file(s)")
    ap.add_argument("--workers", type=int, default=32, help="threads reading file headers")
    a = ap.parse_args()

    rows = []  # (manifest, tags, audio path, given duration, language)
    for m in a.manifests:
        with open(m, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                audio = Path(str(r.get("audio_path") or r.get("audio")))
                audio = audio if audio.is_absolute() else m.parent / audio
                tags = [t.strip().lower() for t in TAG_RE.findall(str(r.get("text", "")))]
                given = float(r["duration"]) if r.get("duration") is not None else None
                rows.append((m, tags, str(audio), given, str(r.get("language_id", "?"))))

    with ThreadPoolExecutor(a.workers) as pool:
        probed = list(pool.map(probe, ((p, g) for _, _, p, g, _ in rows)))

    utts, secs = Counter(), Counter()
    per_file = {m: Counter() for m in a.manifests}
    multi, srates, langs = Counter(), Counter(), Counter()
    missing = 0
    for (m, tags, _, _, lang), (dur, sr) in zip(rows, probed):
        langs[lang] += 1
        if dur is None:
            missing += 1
            continue
        if sr:
            srates[sr] += 1
        if len(tags) > 1:
            multi[" + ".join(tags)] += 1
        key = tags[0] if len(tags) == 1 else ("<untagged>" if not tags else "<multi>")
        utts[key] += 1
        secs[key] += dur
        per_file[m]["tagged" if tags else "untagged"] += 1
        per_file[m]["tagged_s" if tags else "untagged_s"] += dur

    single = [t for t in utts if not t.startswith("<")]
    order = [t for t in VOCALSOUND_OWN if t in single] + sorted(
        (t for t in single if t not in VOCALSOUND_OWN), key=lambda t: -utts[t])

    print(f"{len(rows)} rows from {len(a.manifests)} manifest(s), {missing} unreadable/missing audio\n")
    for m, c in per_file.items():
        print(f"{m}: tagged {c['tagged']:,} ({c['tagged_s'] / 3600:.2f} h), "
              f"untagged {c['untagged']:,} ({c['untagged_s'] / 3600:.2f} h)")

    print(f"\n{'tag':16}{'utterances':>11}{'hours':>8}")
    for t in order:
        print(f"{t:16}{utts[t]:>11,}{secs[t] / 3600:>8.2f}")
    tagged_n = sum(utts[t] for t in order)
    tagged_h = sum(secs[t] for t in order) / 3600
    print(f"{'TAGGED (1 tag)':16}{tagged_n:>11,}{tagged_h:>8.2f}")
    if utts["<multi>"]:
        print(f"{'more than 1 tag':16}{utts['<multi>']:>11,}{secs['<multi>'] / 3600:>8.2f}   {dict(multi.most_common(10))}")
    untagged_n, untagged_h = utts["<untagged>"], secs["<untagged>"] / 3600
    print(f"{'untagged':16}{untagged_n:>11,}{untagged_h:>8.2f}")
    if tagged_n and untagged_n:
        print(f"\nmix tagged:untagged  utterances {tagged_n:,}:{untagged_n:,} (= 1:{untagged_n / tagged_n:.2f})"
              f"  hours {tagged_h:.2f}:{untagged_h:.2f} (= 1:{untagged_h / tagged_h:.2f})")
    print(f"sample rates: {dict(srates.most_common())}")
    print(f"language_id: {dict(langs.most_common())}")

    half = math.ceil(len(order) / 2)
    left, right = order[:half], order[half:]
    print("\n% ---- LaTeX rows for tables/synth_train.tex ----")
    cell = lambda t: (f"\\texttt{{{t}}}".ljust(24) + f"& {utts[t]:,} & {secs[t] / 3600:.2f}") if t else " & &"
    for i in range(half):
        print(cell(left[i]) + " & " + cell(right[i] if i < len(right) else None).lstrip() + " \\\\")
    print("\\midrule")
    print(f"\\multicolumn{{4}}{{l}}{{Total}} & {tagged_n:,} & {tagged_h:.2f} \\\\")


if __name__ == "__main__":
    main()
