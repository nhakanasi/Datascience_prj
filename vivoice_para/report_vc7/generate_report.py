"""Descriptive report of VC7, the final Para training set (copy of report/generate_report.py, adapted).

VC7 holds the Para rows of seven classes (breathing, laughter, sigh, cough, throat clearing, sneeze, sniff) with
the inserted clip converted into the host voice by Seed-VC, kept only if they passed Para's boundary check and
VLSP's tag position check: para_tts/omnivoice/vc7/{train,dev}.jsonl. Each row is joined to Para's Seed-VC synth
metadata (vivoice_para/output_{vocalsound,breathing}/metadata_synth.jsonl: inserted clip, splice point, host
recording) and to the re-tag maps (rows whose class was re-assigned to one of the seven).

viVoice ships no per-clip gender, so the host speaker's gender is estimated from the median pitch of the host
recording before the insert; the inserted clip's gender comes from its VocalSound filename. Pitch is cached in
host_pitch.csv; the cache is seeded from the Para-raw report's cache (same host recordings, same ids).

Run from any directory: <para python> vivoice_para/report_vc7/generate_report.py
Writes figures/ here and copies the ones the report uses to para_tts/report/figures/ as vc7_<name>.png.
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import librosa
import matplotlib.pyplot as plt
import numpy as np
import regex
import soundfile as sf


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # D:/Code/Datascience
FIGURES = HERE / "figures"
REPORT_FIGURES = ROOT / "para_tts" / "report" / "figures"
REPORT_COPY = ("duration_histogram.png", "top_tokens.png", "tag_position.png", "host_pitch_histogram.png",
               "gender_host_vs_clip.png")
OMNI = ROOT / "para_tts" / "omnivoice"
SPLITS = {"train": OMNI / "vc7" / "train.jsonl", "dev": OMNI / "vc7" / "dev.jsonl"}
VP = ROOT / "vivoice_para"
META = {"VocalSound": VP / "output_vocalsound" / "metadata_synth.jsonl",
        "breathing": VP / "output_breathing" / "metadata_synth.jsonl"}
RETAG = {"VocalSound": VP / "retag_map.jsonl", "breathing": VP / "retag_map_breathing.jsonl"}
BREATH_CLIPS = Path("C:/Users/Admin/Documents/Code/Para/data/vocalsound/breathing_only.jsonl")
PITCH_CACHE = HERE / "host_pitch.csv"
PITCH_SEED = HERE / "host_pitch_seed_para_raw.csv"

WORD = regex.compile(r"\p{L}+(?:['’]\p{L}+)?")
TAG = re.compile(r"\[([a-z_]+)\]")
CLASSES = ("breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff")
LABEL = {"breathing": "Breathing", "laughter": "Laughter", "sigh": "Sigh", "cough": "Cough",
         "throatclearing": "Throat clearing", "sneeze": "Sneeze", "sniff": "Sniff"}
SOURCE_NAME = {"fsd50k": "FSD50K", "nvs38k": "NonVerbalSpeech-38K"}
CLIP_GENDER = {"f": "female", "m": "male", "o": "other", "u": "not labelled"}
VIVOICE_MALE = "61.3% ± 3.02%"  # viVoice dataset card: manual estimate from 1,000 samples
MALE_BELOW_HZ = 165.0
AMBIGUOUS_HZ = (145.0, 185.0)
F0_RANGE = (60.0, 400.0)
PYIN_SAMPLE = 200

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9a9a9a"
INK, MUTED = "#1f1f1e", "#5f5e5a"

plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.dpi": 140,
    }
)


def percentile(values, q: float) -> float:
    return float(np.percentile(values, q))


def save_figure(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
    plt.close()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_rows() -> list[dict]:
    synth = {}
    for name, path in META.items():
        for item in read_jsonl(path):
            synth[item["id"]] = {**item, "set": name}
    retag = {}
    for name, path in RETAG.items():
        for item in read_jsonl(path):
            retag[item["id"]] = item
    breath_sources = {Path(r["audio"]).name: SOURCE_NAME.get(r.get("source"), "unknown") for r in read_jsonl(BREATH_CLIPS)}

    rows = []
    seen = set()
    for split, path in SPLITS.items():
        for item in read_jsonl(path):
            row_id = item["id"].removeprefix("vivoice_")
            if row_id in seen:
                raise ValueError(f"Duplicate row {row_id}")
            seen.add(row_id)
            meta = synth[row_id]
            if Path(meta["para_audio"]).resolve() != Path(item["audio_path"]).resolve():
                raise ValueError(f"{row_id}: manifest audio {item['audio_path']} is not Para's {meta['para_audio']}")
            clip = meta["vs_clip"]
            para_text = unicodedata.normalize("NFC", meta["transcript"])
            tag = TAG.search(para_text)
            if tag is None or len(TAG.findall(para_text)) != 1:
                raise ValueError(f"Para transcript without exactly one tag: {row_id}")
            text = unicodedata.normalize("NFC", item["text"])
            tags = TAG.findall(text)
            if meta["vs_class"] not in tags:
                raise ValueError(f"{row_id}: inserted [{meta['vs_class']}] not in the row's text")
            extra = Counter(tags)
            extra[meta["vs_class"]] -= 1
            before = WORD.findall(para_text[:tag.start()].casefold())
            words = WORD.findall(TAG.sub(" ", para_text).casefold())
            info = sf.info(item["audio_path"])
            rows.append({
                "id": row_id,
                "split": split,
                "set": meta["set"],
                "inserted": meta["vs_class"],
                "retagged_from": retag[row_id]["from"] if row_id in retag else "",
                "clip": clip,
                "clip_gender": clip[0] if meta["set"] == "VocalSound" else "u",
                "clip_speaker": clip.split("_", 1)[0],
                "clip_source": "VocalSound" if meta["set"] == "VocalSound" else breath_sources.get(clip, "unknown"),
                "insert_stage": meta["insert_stage"],
                "sim_converted": meta.get("sim_converted"),
                "sim_raw": meta.get("sim_raw_baseline"),
                "text": text,
                "tags": tags,
                "host_tags": +extra,
                "words": words,
                "word_before_tag": before[-1] if before else "",
                "tag_position": len(before) / len(words) if words else 0.0,
                "after_punctuation": para_text[:tag.start()].rstrip()[-1:] in ",.;:!?…",
                "duration": info.duration,
                "format": (info.samplerate, info.channels, info.subtype),
                "host_audio": meta["source_audio"],
            })
    return rows


def yin_median(y: np.ndarray, sr: int) -> tuple[float, int]:
    frame, hop = 2048, sr // 50
    f0 = librosa.yin(y, fmin=F0_RANGE[0], fmax=F0_RANGE[1], sr=sr, frame_length=frame, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0][: len(f0)]
    keep = (rms >= np.median(rms)) & (f0 > F0_RANGE[0] * 1.05) & (f0 < F0_RANGE[1] * 0.95)
    return (float(np.median(f0[keep])) if keep.sum() >= 10 else float("nan")), int(keep.sum())


def pyin_median(y: np.ndarray, sr: int) -> float:
    f0, voiced, _ = librosa.pyin(y, fmin=F0_RANGE[0], fmax=F0_RANGE[1], sr=sr, frame_length=2048,
                                 hop_length=sr // 50)
    return float(np.nanmedian(f0[voiced])) if voiced.sum() >= 10 else float("nan")


def read_pitch(path: Path) -> dict[str, dict]:
    cache = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            for r in csv.DictReader(file):
                cache[r["id"]] = {"yin_hz": float(r["yin_hz"]), "frames": int(r["frames"]),
                                  "pyin_hz": float(r["pyin_hz"]) if r["pyin_hz"] else None}
    return cache


def write_pitch(cache: dict[str, dict]) -> None:
    with PITCH_CACHE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "yin_hz", "frames", "pyin_hz"])
        for row_id, p in sorted(cache.items()):
            writer.writerow([row_id, f"{p['yin_hz']:.2f}", p["frames"],
                             "" if p["pyin_hz"] is None else f"{p['pyin_hz']:.2f}"])


def host_pitch(rows: list[dict]) -> dict[str, dict]:
    cache = read_pitch(PITCH_CACHE)
    if not cache:  # seed from the Para-raw cache: the same host recordings under the same ids (YIN only)
        cache = {k: {**v, "pyin_hz": None} for k, v in read_pitch(PITCH_SEED).items()}
    sample = set(random.Random(0).sample(sorted(r["id"] for r in rows), PYIN_SAMPLE))
    todo = [r for r in rows if r["id"] not in cache or (r["id"] in sample and cache[r["id"]]["pyin_hz"] is None)]
    for i, row in enumerate(todo, 1):
        y, sr = sf.read(row["host_audio"], dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if row["id"] not in cache:
            hz, frames = yin_median(y, sr)
            cache[row["id"]] = {"yin_hz": hz, "frames": frames, "pyin_hz": None}
        if row["id"] in sample:
            cache[row["id"]]["pyin_hz"] = pyin_median(y, sr)
        if i % 1000 == 0 or i == len(todo):
            print(f"pitch {i}/{len(todo)}", flush=True)
            write_pitch(cache)
    if not todo:
        write_pitch(cache)
    return cache


def gender_from_hz(hz: float | None) -> str:
    if hz is None or np.isnan(hz):
        return "unknown"
    return "male" if hz < MALE_BELOW_HZ else "female"


def write_tables(rows: list[dict], tokens: Counter[str]) -> None:
    with (HERE / "token_frequency.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rank", "token", "occurrences", "rows_containing"])
        rows_with = Counter(token for r in rows for token in set(r["words"]))
        for rank, (token, count) in enumerate(tokens.most_common(), 1):
            writer.writerow([rank, token, count, rows_with[token]])
    with (HERE / "rows.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "split", "set", "inserted_tag", "retagged_from", "tags_in_text", "clip", "clip_gender",
                         "clip_source", "host_median_f0_hz", "host_gender_estimate", "duration_s",
                         "tag_position", "insert_stage", "sim_converted", "sim_raw_baseline"])
        for r in rows:
            writer.writerow([r["id"], r["split"], r["set"], r["inserted"], r["retagged_from"], " ".join(r["tags"]),
                             r["clip"], CLIP_GENDER[r["clip_gender"]], r["clip_source"],
                             "" if np.isnan(r["host_hz"]) else f"{r['host_hz']:.1f}", r["host_gender"],
                             f"{r['duration']:.3f}", f"{r['tag_position']:.3f}", r["insert_stage"],
                             "" if r["sim_converted"] is None else f"{r['sim_converted']:.4f}",
                             "" if r["sim_raw"] is None else f"{r['sim_raw']:.4f}"])


def plots(rows: list[dict], tokens: Counter[str]) -> None:
    FIGURES.mkdir(exist_ok=True)
    times = np.array([r["duration"] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(times, bins=np.arange(0, np.ceil(times.max()) + 1, 0.5), color=BLUE, edgecolor="white")
    ax.axvline(np.median(times), color=ORANGE, lw=2, label=f"Median {np.median(times):.1f} s")
    ax.set(xlabel="Row duration, with the inserted sound (seconds)", ylabel="Rows", title="Duration of VC7 rows")
    ax.legend(frameon=False)
    save_figure("duration_histogram.png")

    inserted = Counter(r["inserted"] for r in rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hours = [sum(r["duration"] for r in rows if r["inserted"] == c) / 3600 for c in CLASSES]
    bars = ax.bar([LABEL[c] for c in CLASSES], [inserted[c] for c in CLASSES], color=BLUE)
    ax.bar_label(bars, labels=[f"{inserted[c]:,}\n{h:.1f} h" for c, h in zip(CLASSES, hours)], padding=2)
    ax.set_ylim(0, max(inserted.values()) * 1.2)
    ax.set(ylabel="Rows", xlabel="Inserted sound", title="Rows by inserted sound")
    save_figure("rows_by_inserted_tag.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    words, counts = zip(*reversed(tokens.most_common(15)))
    ax.barh(words, counts, color=BLUE)
    ax.set(xlabel="Occurrences in transcripts (tags removed)", title="Fifteen most frequent letter tokens")
    save_figure("top_tokens.png")

    # Seven classes do not separate as overlaid lines: one small panel per class, the same scale, plus all rows.
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True)
    bins = np.linspace(0, 1, 21)
    for ax, c in zip(axes.flat, CLASSES + ("all",)):
        pos = [r["tag_position"] for r in rows if c in ("all", r["inserted"])]
        ax.hist(pos, bins=bins, color=GRAY if c == "all" else BLUE, edgecolor="white", density=True)
        ax.axvline(np.median(pos), color=ORANGE, lw=1.5)
        ax.set_title("All rows" if c == "all" else LABEL[c], fontsize=10, color=INK)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Position (0 = start, 1 = end)")
    fig.suptitle("Where in the sentence the sound is inserted (orange: median)", fontsize=11, color=INK)
    save_figure("tag_position.png")

    hz = np.array([r["host_hz"] for r in rows if not np.isnan(r["host_hz"])])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(hz, bins=np.arange(F0_RANGE[0], 330, 5), color=BLUE, edgecolor="white")
    ax.axvline(MALE_BELOW_HZ, color=ORANGE, lw=2, label=f"{MALE_BELOW_HZ:.0f} Hz: male below, female above")
    ax.axvspan(*AMBIGUOUS_HZ, color=ORANGE, alpha=0.12, label=f"{AMBIGUOUS_HZ[0]:.0f}-{AMBIGUOUS_HZ[1]:.0f} Hz: overlap")
    ax.set(xlabel="Median pitch of the host recording (Hz)", ylabel="Rows", title="Host speaker pitch")
    ax.legend(frameon=False)
    save_figure("host_pitch_histogram.png")

    vs_rows = [r for r in rows if r["set"] == "VocalSound"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    hosts = tuple(h for h in ("male", "female", "unknown") if any(r["host_gender"] == h for r in vs_rows))
    bottom = np.zeros(len(hosts))
    for g, color in zip("mfo", (BLUE, ORANGE, GRAY)):
        values = np.array([sum(r["host_gender"] == h and r["clip_gender"] == g for r in vs_rows) for h in hosts])
        ax.bar(hosts, values, bottom=bottom, color=color, edgecolor="white", linewidth=1.5,
               label=f"original clip: {CLIP_GENDER[g]}")
        bottom += values
    ax.set(xlabel="Host speaker, estimated from pitch", ylabel="Rows",
           title="Host vs original clip gender (VocalSound rows)")
    ax.legend(frameon=False)
    save_figure("gender_host_vs_clip.png")

    REPORT_FIGURES.mkdir(exist_ok=True)
    for name in REPORT_COPY:
        shutil.copyfile(FIGURES / name, REPORT_FIGURES / f"vc7_{name}")


def table(header: list[str], align: str, body: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in body]
    return "\n".join(lines)


def report(rows: list[dict], tokens: Counter[str]) -> str:
    n = len(rows)
    times = [r["duration"] for r in rows]
    splits = Counter(r["split"] for r in rows)
    tag_counts = Counter(t for r in rows for t in r["tags"])
    host_tags = Counter()
    for r in rows:
        host_tags.update(r["host_tags"])
    tags_per_row = Counter(len(r["tags"]) for r in rows)
    formats = Counter(r["format"] for r in rows)
    stages = Counter(r["insert_stage"] for r in rows)
    word_counts = [len(r["words"]) for r in rows]
    total_words = sum(word_counts)
    date = datetime.now().astimezone().strftime("%Y-%m-%d %Z")

    class_rows = []
    for c in CLASSES:
        sub = [r for r in rows if r["inserted"] == c]
        d = [r["duration"] for r in sub]
        class_rows.append([f"[{c}]", f"{len(sub):,}", f"{sum(r['split'] == 'dev' for r in sub):,}",
                           f"{sum(d) / 3600:.2f}", f"{np.mean(d):.2f}", f"{percentile(d, 50):.2f}",
                           f"{tag_counts[c]:,}", f"{host_tags[c]:,}",
                           f"{sum(bool(r['retagged_from']) for r in sub):,}"])
    class_rows.append(["**all**", f"**{n:,}**", f"**{splits['dev']:,}**", f"**{sum(times) / 3600:.2f}**",
                       f"**{np.mean(times):.2f}**", f"**{percentile(times, 50):.2f}**",
                       f"**{sum(tag_counts[c] for c in CLASSES):,}**", f"**{sum(host_tags.values()):,}**",
                       f"**{sum(bool(r['retagged_from']) for r in rows):,}**"])
    other_tags = {t: k for t, k in tag_counts.items() if t not in CLASSES}

    top_rows = [[i, token, f"{count:,}", f"{count / total_words:.2%}"]
                for i, (token, count) in enumerate(tokens.most_common(20), 1)]
    top20 = sum(count for _, count in tokens.most_common(20)) / total_words
    before = Counter(r["word_before_tag"] for r in rows if r["word_before_tag"])
    before_rows = [[i, token, f"{count:,}", f"{count / n:.1%}"] for i, (token, count) in enumerate(before.most_common(10), 1)]
    position_rows = []
    for c in CLASSES + ("all",):
        sub = [r for r in rows if c in ("all", r["inserted"])]
        position_rows.append([f"[{c}]", f"{percentile([r['tag_position'] for r in sub], 50):.2f}",
                              f"{sum(r['after_punctuation'] for r in sub) / len(sub):.1%}"])

    clip_rows = []
    for c in CLASSES:
        sub = [r for r in rows if r["inserted"] == c]
        genders = Counter(r["clip_gender"] for r in sub)
        uses = Counter(r["clip"] for r in sub)
        sources = Counter(r["clip_source"] for r in sub)
        clip_rows.append([f"[{c}]", ", ".join(f"{s} {k:,}" for s, k in sources.most_common()),
                          f"{len(uses):,}", f"{len({r['clip_speaker'] for r in sub}):,}",
                          f"{percentile(list(uses.values()), 50):.0f} / {max(uses.values()):,}",
                          ", ".join(f"{CLIP_GENDER[g]} {genders[g]:,}" for g in "fmou" if genders[g])])
    all_uses = Counter(r["clip"] for r in rows)
    breath_uses = Counter(r["clip"] for r in rows if r["inserted"] == "breathing")
    breath_rows = sum(breath_uses.values())
    breath_top10 = sum(count for _, count in breath_uses.most_common(10))
    breath_clip_sources = Counter()
    seen_clip = set()
    for r in rows:
        if r["inserted"] == "breathing" and r["clip"] not in seen_clip:
            seen_clip.add(r["clip"])
            breath_clip_sources[r["clip_source"]] += 1
    vs_clips = len({r["clip"] for r in rows if r["set"] == "VocalSound"})
    vs_speakers = len({r["clip_speaker"] for r in rows if r["set"] == "VocalSound"})
    breath_speakers = len({r["clip_speaker"] for r in rows if r["set"] == "breathing"})

    hosts = Counter(r["host_gender"] for r in rows)
    measured = [r for r in rows if r["host_gender"] != "unknown"]
    ambiguous = sum(AMBIGUOUS_HZ[0] <= r["host_hz"] < AMBIGUOUS_HZ[1] for r in measured)
    host_rows = []
    for c in CLASSES:
        sub = [r for r in rows if r["inserted"] == c]
        known = [r for r in sub if r["host_gender"] != "unknown"]
        host_rows.append([c] + [f"{sum(r['host_gender'] == h for r in sub):,}" for h in ("male", "female", "unknown")]
                         + [f"{sum(r['host_gender'] == 'male' for r in known) / max(1, len(known)):.1%}"])
    host_rows.append(["**all**"] + [f"**{hosts[h]:,}**" for h in ("male", "female", "unknown")]
                     + [f"**{hosts['male'] / len(measured):.1%}**"])
    vs_all = [r for r in rows if r["set"] == "VocalSound"]
    vs_known = [r for r in vs_all if r["host_gender"] != "unknown" and r["clip_gender"] in "fm"]
    same = sum((r["host_gender"] == "male") == (r["clip_gender"] == "m") for r in vs_known)
    cross_rows = [[f"host {h}"] + [f"{sum(r['host_gender'] == h and r['clip_gender'] == g for r in vs_all):,}"
                                   for g in "fmo"] for h in ("male", "female", "unknown")]
    sampled = [r for r in rows if r["pyin_hz"] is not None]
    agree = sum(gender_from_hz(r["pyin_hz"]) == r["host_gender"] for r in sampled)
    hz_diff = [abs(r["pyin_hz"] - r["host_hz"]) for r in sampled
               if not (np.isnan(r["pyin_hz"]) or np.isnan(r["host_hz"]))]

    sim_rows = []
    for c in CLASSES + ("all",):
        sub = [r for r in rows if c in ("all", r["inserted"]) and r["sim_converted"] is not None and r["sim_raw"] is not None]
        if not sub:
            continue
        sc = [r["sim_converted"] for r in sub]
        sr_ = [r["sim_raw"] for r in sub]
        sim_rows.append([c, f"{len(sub):,}", f"{np.median(sr_):.3f}", f"{np.median(sc):.3f}",
                         f"{np.mean([a > b for a, b in zip(sc, sr_)]):.1%}"])

    split_text = ", ".join(f"{name}: {count:,}" for name, count in splits.most_common())
    format_text = ", ".join(f"{rate:,} Hz / {ch} channel / {sub}: {count:,}" for (rate, ch, sub), count in formats.most_common())
    stage_text = ", ".join(f"{name}: {count:,}" for name, count in stages.most_common())
    tags_text = ", ".join(f"{k} tag{'s' if k > 1 else ''}: {v:,}" for k, v in sorted(tags_per_row.items()))
    host_text = ", ".join(f"[{name}] {count:,}" for name, count in host_tags.most_common())

    return f"""# VC7: descriptive report

Generated {date} from `para_tts/omnivoice/vc7/{{train,dev}}.jsonl`, Para's Seed-VC synth metadata (`vivoice_para/output_{{vocalsound,breathing}}/metadata_synth.jsonl`), the re-tag maps and the host recordings (`vivoice_para/audio/`).

## Scope

**{n:,} rows**. Each row is a viVoice recording with one non-verbal sound, converted into the host voice with Seed-VC, spliced into a pause; its transcript carries the matching `[tag]` there, plus tags for the host's own sounds that the tag position check placed. Host gender is a pitch estimate; clip gender is VocalSound's filename label of the original (unconverted) clip.

## Rows

| Measure | Value |
|---|---:|
| Rows | {n:,} |
| Split | {split_text} |
| Total audio | {sum(times) / 3600:.2f} hours |
| Mean / median row duration | {np.mean(times):.2f} / {percentile(times, 50):.2f} s |
| 25th / 75th percentile | {percentile(times, 25):.2f} / {percentile(times, 75):.2f} s |
| 95th / 99th percentile | {percentile(times, 95):.2f} / {percentile(times, 99):.2f} s |
| Minimum / maximum | {min(times):.2f} / {max(times):.2f} s |
| WAV formats | {format_text} |
| Splice point found by | {stage_text} |
| Tags in all transcripts | {sum(tag_counts.values()):,} ({n:,} inserted + {sum(host_tags.values()):,} host sounds) |
| Tags outside the seven classes | {other_tags or 'none'} |

![Histogram of row durations](figures/duration_histogram.png)

### Rows by inserted sound

{table(["Inserted tag", "Rows", "In dev", "Hours", "Mean s", "Median s", "Tags of this class in transcripts", "of which host sounds", "Rows re-tagged to this class"], ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], class_rows)}

![Rows by inserted sound](figures/rows_by_inserted_tag.png)

Rows by the number of tags in the transcript: {tags_text}. Host sounds tagged: {host_text}.

## Transcript text

| Measure | Value |
|---|---:|
| Letter-token occurrences | {total_words:,} |
| Distinct letter tokens | {len(tokens):,} |
| Letter tokens per row, median / 95th percentile | {percentile(word_counts, 50):.0f} / {percentile(word_counts, 95):.0f} |
| Tokens seen once | {sum(1 for c in tokens.values() if c == 1):,} |
| Share of the 20 most frequent tokens | {top20:.1%} |

{table(["Rank", "Token", "Occurrences", "Share of tokens"], ["---:", "---", "---:", "---:"], top_rows)}

![Most frequent letter tokens](figures/top_tokens.png)

### Where the sound is inserted

{table(["Inserted tag", "Median position in sentence", "Tag right after punctuation"], ["---", "---:", "---:"], position_rows)}

![Position of the inserted tag](figures/tag_position.png)

{table(["Rank", "Token right before the inserted tag", "Rows", "Share"], ["---:", "---", "---:", "---:"], before_rows)}

## Inserted clips

{table(["Inserted tag", "Clip corpus (rows)", "Distinct clips", "Distinct clip speakers", "Rows per clip, median / max", "Original clip gender (rows)"], ["---", "---", "---:", "---:", "---:", "---"], clip_rows)}

Distinct clips over all rows: {len(all_uses):,} (VocalSound {vs_clips:,} from {vs_speakers:,} speakers; breathing {len(breath_uses):,} from {breath_speakers:,} sources/speakers, by corpus {dict(breath_clip_sources)}). The ten most used breathing clips are in {breath_top10:,} of the {breath_rows:,} breathing rows ({breath_top10 / breath_rows:.1%}), the most used alone in {breath_uses.most_common(1)[0][1]:,} ({breath_uses.most_common(1)[0][1] / breath_rows:.1%}).

### Seed-VC speaker similarity of the inserted clip to the host

{table(["Inserted tag", "Rows", "Original clip, median", "Converted clip, median", "Converted closer to host"], ["---", "---:", "---:", "---:", "---:"], sim_rows)}

From Para's synth metadata: `sim_raw_baseline` (original clip vs host recording) and `sim_converted` (converted clip vs host recording).

## Host speakers (estimated from pitch)

{table(["Inserted tag", "Male", "Female", "Unknown", "Male share of known"], ["---", "---:", "---:", "---:", "---:"], host_rows)}

![Median pitch of the host recordings](figures/host_pitch_histogram.png)

YIN ({F0_RANGE[0]:.0f}-{F0_RANGE[1]:.0f} Hz, 20 ms frames) on the host recording before the insert, median of the louder half of the frames, below {MALE_BELOW_HZ:.0f} Hz = male. {ambiguous:,} rows ({ambiguous / len(measured):.1%} of those measured) fall in the {AMBIGUOUS_HZ[0]:.0f}-{AMBIGUOUS_HZ[1]:.0f} Hz overlap. Probabilistic YIN on a random {len(sampled):,} rows gave the same call for {agree:,} ({agree / len(sampled):.1%}), median difference {percentile(hz_diff, 50):.1f} Hz. viVoice dataset card: **{VIVOICE_MALE} male**.

### Host vs original clip (VocalSound rows)

{table(["", "Clip female", "Clip male", "Clip other"], ["---", "---:", "---:", "---:"], cross_rows)}

![Host vs original clip gender](figures/gender_host_vs_clip.png)

Where both are known, the original clip's gender matches the host's estimated gender in {same:,} of {len(vs_known):,} VocalSound rows ({same / len(vs_known):.1%}).

## Metadata coverage

| Field | Coverage |
|---|---:|
| Transcript with tags, duration, format, inserted clip and class | {n:,} / {n:,} |
| Original clip gender | {sum(r['clip_gender'] in 'fmo' for r in rows):,} / {n:,} |
| Host gender (pitch estimate) | {len(measured):,} / {n:,} |
| Host speaker identity | 0 / {n:,} |
"""


def main() -> None:
    rows = load_rows()
    pitch = host_pitch(rows)
    for r in rows:
        p = pitch[r["id"]]
        r["host_hz"] = p["yin_hz"]
        r["pyin_hz"] = p["pyin_hz"]
        r["host_gender"] = gender_from_hz(p["yin_hz"])
    tokens: Counter[str] = Counter(token for r in rows for token in r["words"])
    write_tables(rows, tokens)
    plots(rows, tokens)
    output = HERE / "vc7_report.md"
    output.write_text(report(rows, tokens), encoding="utf-8")
    print(f"Wrote {output} for {len(rows)} rows")


if __name__ == "__main__":
    main()
