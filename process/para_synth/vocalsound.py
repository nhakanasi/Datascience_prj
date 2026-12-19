"""VocalSound dataset: offline download, local indexing, and tag->class mapping.

Diagram node: "Non vocal sound (VocalSound dataset)" + the "random matching tag" feedback
arrow from Para recording back up to it.

Source dataset: Gong, Yu & Glass, "VocalSound: A Dataset for Improving Human Vocal Sounds
Recognition" (ICASSP 2022) — https://github.com/YuanGongND/vocalsound. The notebook consumed
this via a Kaggle mount (`currenredman/vocal-sound`) and had to sniff out the mount path
(`find_vocalsound_dir` in cell 7) since Kaggle's mount convention varies. Locally there's no
mount-path guessing needed — `download()` puts it at a known path and everything else just
reads `Config.paths.vocalsound_dir` directly.
"""
from __future__ import annotations

import io
import random
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import NamedTuple, Optional

import requests

# The tag vocabulary: the tagger offers every class here and validates its answer against
# them, and `match_vs_class` maps a transcript's English tag onto them. The first six are
# VocalSound's own; the rest come from other corpora listed alongside it in the combined clip
# index (scripts/build_clip_index.py). Only list a class the clip pool actually holds — a
# tagged row whose class has no clips fails at selection.
VS_CLASSES = [
    "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff",
    "yawn", "moan", "pant", "crying", "screaming", "breathing", "gasp", "snoring", "yell", "burp", "grunt"
]

# ── Per-class respiratory profile ────────────────────────────────────────────────────
# Two tables describing how each class differs from "a generic sound inserted into speech".
# Both are applied by `tempo_splice` as *relative* terms on top of a per-speaker measurement,
# never as absolute milliseconds or dB — the speaker's own pause tempo and own local speech
# level stay the base, so these carry only what is specific to the event class.
#
# HONEST PROVENANCE: unlike selection.py's tolerances, these are priors, not measurements
# from this corpus. They encode one physical claim — the respiratory state an event *ends*
# in differs from the one it starts in, so the silence before and after it is not the same
# length — and the direction of each entry follows from that claim. The magnitudes are a
# starting point to be tuned by ear against a real batch; `splice.gap_shape` and
# `splice.level_offsets_db` in the config override any of them without a code change.

# (pre_scale, post_scale) multiplying the speaker's median pause. Events that end on
# depleted lungs (laughter, sigh) need a long trailing beat plus room for an intake before
# speech resumes, so post > pre. Events that end ready to phonate (sniff, throat-clearing)
# need very little after.
GAP_SHAPE = {
    "laughter": (0.6, 1.4),        # deep exhalation; audible intake before resuming
    "sigh": (0.5, 1.2),            # empty lungs, tapering tail
    "cough": (0.7, 1.0),           # closed glottis, resumes on a clean onset
    "throatclearing": (0.7, 1.0),  # same, and usually deliberate — short either side
    "sneeze": (0.8, 1.3),          # sharp, involuntary; a real beat afterwards
    "sniff": (0.5, 0.7),           # brief intake, speech resumes almost immediately
}

# dB applied to the event's RMS relative to the speaker's local speech RMS, when
# `splice.level_ref` is "context_rms". A laugh really is louder than conversational speech
# and a sniff really is quieter; levelling every class to the same target is wrong for both
# in opposite directions.
LEVEL_OFFSET_DB = {
    "laughter": 3.0,
    "sigh": -4.0,
    "cough": 2.0,
    "throatclearing": -2.0,
    "sneeze": 4.0,
    "sniff": -5.0,
}


def gap_shape(vs_class: str, overrides: dict | None = None) -> tuple[float, float]:
    """(pre_scale, post_scale) for a class, with a config override taking precedence."""
    if overrides and vs_class in overrides:
        pre, post = overrides[vs_class]
        return float(pre), float(post)
    return GAP_SHAPE.get(vs_class, (1.0, 1.0))


def level_offset_db(vs_class: str, overrides: dict | None = None) -> float:
    """Per-class dB offset, with a config override taking precedence."""
    if overrides and vs_class in overrides:
        return float(overrides[vs_class])
    return float(LEVEL_OFFSET_DB.get(vs_class, 0.0))


# VocalSound filenames look like: f0003_0_laughter.wav  (gender, speaker id, take, class).
# The gender letter is f/m/o — "o" is the corpus's third category, 13 speakers who gave
# neither, i.e. 78 clips. An earlier `[fm]` here dropped all of them: they were invisible to
# `list_clips`, so they never entered a candidate pool or the precomputed feature manifest,
# and they were the reason `download()`'s completeness check could never be satisfied.
VS_PAT = re.compile(r"^([fmo])(\d+)_(\d+)_(" + "|".join(VS_CLASSES) + r")\.wav$")

# The official release (github.com/YuanGongND/vocalsound) is a Dropbox-hosted zip that's
# frequently rate-limited ("Link Temporarily Disabled") since this is a popular research
# dataset — confirmed dead when this repo was built. The Zenodo mirror below re-packages the
# same 16kHz audio (same filenames, same VS_PAT convention) as WebDataset tar shards on
# stable, DOI-backed hosting, so it's the default source here.
VOCALSOUND_ZENODO_RECORD = "14650192"
VOCALSOUND_ZENODO_FILES_API = f"https://zenodo.org/api/records/{VOCALSOUND_ZENODO_RECORD}/files"
# Legacy official source, kept as an alternative in case Dropbox's rate limit has cleared —
# see `download(..., source="dropbox")`.
VOCALSOUND_16K_DROPBOX_URL = "https://www.dropbox.com/s/c5ace70qh1vbyzb/vs_release_16k.zip?dl=1"
EXPECTED_CLIP_COUNT = 21024
# The Zenodo mirror's 60 shards yield 20,985 clips — 39 short of the official release, and
# not a failed transfer: measured with all 60 shards fetched without a single retry. Treat
# the count as a "did this basically work" check rather than an equality, or a re-package
# that is 0.2% shy turns a complete download into a hard failure *after* the 2.9GB has
# already been extracted, and makes the idempotence check re-fetch the whole corpus forever.
# Deliberately tight: a truncated download loses whole 350-clip shards, so anything that
# actually went wrong lands far below this.
MIN_CLIP_FRACTION = 0.99

# Tag vocabulary a downstream transcript's inline `[tag]` gets mapped onto. Keyword lists
# cover common Vietnamese + English spellings, matched against the tag with its brackets
# stripped (tags look like "[cười]", "[ho]", etc). Extend these tuples if a new dataset's
# tag value_counts show vocabulary not covered here.
TAG_TO_VS = {
    "laughter": ["cười", "cuoi", "laugh"],
    "sigh": ["thở dài", "tho dai", "thở phào", "sigh"],
    "cough": ["ho", "cough"],
    "throatclearing": ["hắng giọng", "hang giong", "đằng hắng", "dang hang", "clear"],
    "sneeze": ["hắt hơi", "hat hoi", "sneeze"],
    "sniff": ["hít mũi", "hit mui", "khịt mũi", "khit mui", "sniff"],
}

# word-boundary match, not substring — plain "in" would match "ho" (cough) inside unrelated
# words like "hoa" or "học", since Vietnamese doesn't use ASCII \b cues.
_TAG_PATTERNS = {
    vs_cls: [re.compile(r"(?<!\w)" + re.escape(k) + r"(?!\w)", re.UNICODE) for k in keys]
    for vs_cls, keys in TAG_TO_VS.items()
}


def _download_stream(url: str, dest: Path, timeout: int = 60) -> None:
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        written = 0
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                written += len(chunk)
                if total:
                    pct = 100 * written / total
                    print(f"\r   {written / 1e6:.0f}/{total / 1e6:.0f} MB ({pct:.1f}%)", end="", flush=True)
    print()


def _download_from_zenodo(audio_dir: Path) -> None:
    """Download every WebDataset tar shard from the Zenodo mirror (train/valid/test, ~2.9GB
    total) and extract just the .wav members (original VS_PAT filenames preserved) into
    `audio_dir`. Each shard also carries a .json per clip (just `{"label": ...}`) — redundant
    with the filename's own class field, so those aren't extracted."""
    resp = requests.get(VOCALSOUND_ZENODO_FILES_API, timeout=30)
    resp.raise_for_status()
    entries = resp.json()["entries"]
    print(f"Downloading VocalSound from Zenodo record {VOCALSOUND_ZENODO_RECORD} "
          f"({len(entries)} shards, ~{sum(e['size'] for e in entries) / 1e9:.1f}GB)")

    audio_dir.mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(entries, 1):
        shard_url = entry["links"]["content"]
        print(f"[{i}/{len(entries)}] {entry['key']}")
        buf = io.BytesIO()
        with requests.get(shard_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=1 << 20):
                buf.write(chunk)
        buf.seek(0)
        with tarfile.open(fileobj=buf) as tf:
            for member in tf.getmembers():
                if member.name.endswith(".wav"):
                    member.name = Path(member.name).name  # flatten any internal path
                    tf.extract(member, path=audio_dir)


def _download_from_dropbox(dest_dir: Path, audio_dir: Path, url: str, keep_zip: bool) -> None:
    """The official release zip. Frequently rate-limited ("Link Temporarily Disabled") —
    kept as an opt-in alternative to the Zenodo mirror, not the default."""
    import shutil
    import zipfile

    zip_path = dest_dir / "vs_release_16k.zip"
    print(f"Downloading VocalSound 16kHz release (~1.7GB) from {url}")
    _download_stream(url, zip_path)
    print("Download complete, extracting…")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)

    if not audio_dir.is_dir():
        nested = next(dest_dir.glob("**/audio_16k"), None)
        if nested is None:
            raise RuntimeError(f"Extracted {zip_path} but found no audio_16k/ folder under {dest_dir}")
        if nested.parent != dest_dir:
            for item in nested.parent.iterdir():
                shutil.move(str(item), str(dest_dir / item.name))
            shutil.rmtree(nested.parent, ignore_errors=True)

    if not keep_zip:
        zip_path.unlink(missing_ok=True)


def download(
    dest_dir: Path,
    source: str = "zenodo",
    dropbox_url: str = VOCALSOUND_16K_DROPBOX_URL,
    keep_zip: bool = False,
) -> Path:
    """Download + extract VocalSound into `dest_dir`. `source`: "zenodo" (default, stable
    mirror) or "dropbox" (official release, often rate-limited).

    Idempotent: skips the download if `dest_dir/audio_16k` already has the expected file
    count. Returns the path to the extracted `audio_16k` directory.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = dest_dir / "audio_16k"

    floor = int(EXPECTED_CLIP_COUNT * MIN_CLIP_FRACTION)

    if audio_dir.is_dir():
        n = sum(1 for f in audio_dir.iterdir() if VS_PAT.match(f.name))
        if n >= floor:
            print(f"VocalSound already present: {audio_dir} ({n} clips)")
            return audio_dir
        print(f"warning: {audio_dir} exists but only has {n}/{EXPECTED_CLIP_COUNT} clips — re-downloading")

    if source == "zenodo":
        _download_from_zenodo(audio_dir)
    elif source == "dropbox":
        _download_from_dropbox(dest_dir, audio_dir, dropbox_url, keep_zip)
    else:
        raise ValueError(f"unknown source {source!r} — use 'zenodo' or 'dropbox'")

    n = sum(1 for f in audio_dir.iterdir() if VS_PAT.match(f.name))
    if n < floor:
        raise RuntimeError(f"Extracted only {n}/{EXPECTED_CLIP_COUNT} expected clips into {audio_dir}")
    if n < EXPECTED_CLIP_COUNT:
        print(f"warning: {n}/{EXPECTED_CLIP_COUNT} clips — this mirror is known to be a few short")
    print(f"VocalSound ready: {audio_dir} ({n} clips)")

    return audio_dir


def _strip_tag_brackets(tag_value: str) -> str:
    """ "[cười]" -> "cười" — tags in the source transcripts are wrapped in brackets."""
    return str(tag_value).strip().strip("[]").strip().lower()


def match_vs_class(tag_value: str, rng: Optional[random.Random] = None) -> str:
    """Exact match against VS_CLASSES first (a transcript's tag may already BE the English
    class name — "[laughter]", "[sniff]", etc — which the word-boundary keyword matcher
    below can't catch: "laugh" as a keyword can't match inside "laughter" without failing
    its own trailing boundary check). Falls through to fuzzy Vietnamese/English keyword
    matching, then — the diagram's "random matching tag" feedback arrow — a random class.
    """
    rng = rng or random
    t = _strip_tag_brackets(tag_value)
    if t in VS_CLASSES:
        return t
    for vs_cls, patterns in _TAG_PATTERNS.items():
        if any(p.search(t) for p in patterns):
            return vs_cls
    return rng.choice(VS_CLASSES)


class IndexedClip(NamedTuple):
    path: Path
    vs_class: str


def load_clip_index(paths) -> dict[str, IndexedClip]:
    """Every clip listed by one or more clip index files — the pool `list_clips` draws from
    when the config names an index — keyed by basename.

    A row is VocalSound's split-manifest format, `{"audio": "/home/…/VocalSound/audio/
    f2750_0_cough.wav", "spk_id": "f2750", "answer": "Cough", …}`: VocalSound's own
    `testset.jsonl`/`valset.jsonl`, or the combined index scripts/build_clip_index.py writes
    over VocalSound plus other corpora. `audio` is where the clip lives (absolute, or relative
    to the index file), so each dataset stays in its own directory. `answer` is the class.
    Other keys are ignored; `duration` in particular is the *raw* file duration, while
    everything downstream measures after an energy trim.

    For a VocalSound-named file, `answer` and `spk_id` must agree with the filename — a
    mismatch is the signature of a manifest pointing at a different corpus. A row whose class
    is not in VS_CLASSES is skipped, so a class can be switched off without rebuilding the
    index. Basenames must be unique, since the feature manifest and a run's audit trail
    (`vs_clip`) name clips by basename, and every file must exist, so an index built for
    another machine fails here rather than on the first row that picks a missing clip.

    Restricting the pool to VocalSound's test ∪ val splits is what keeps the synthetic set
    from drawing events out of the split a downstream model trains on (~907 clips per class,
    ample for selection).
    """
    from para_synth.dataset import read_jsonl

    paths = [paths] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]

    clips: dict[str, IndexedClip] = {}
    bad: list[str] = []
    off = Counter()
    for index_path in map(Path, paths):
        if not index_path.is_file():
            raise FileNotFoundError(
                f"clip index {index_path} not found — build it with scripts/build_clip_index.py")
        for row in read_jsonl(index_path):
            audio = Path(str(row["audio"]))
            audio = audio if audio.is_absolute() else index_path.parent / audio
            name = audio.name
            vs_class = str(row.get("answer", "")).replace(" ", "").lower()
            m = VS_PAT.match(name)
            if m:
                spk_id = f"{m.group(1)}{m.group(2)}"
                if "spk_id" in row and str(row["spk_id"]) != spk_id:
                    bad.append(f"{name}: spk_id={row['spk_id']}, filename says {spk_id}")
                    continue
                if "answer" in row and vs_class != m.group(4):
                    bad.append(f"{name}: answer={row['answer']!r}, filename says {m.group(4)}")
                    continue
                vs_class = m.group(4)
            if vs_class not in VS_CLASSES:
                off[vs_class or "<no answer>"] += 1
                continue
            if name in clips:
                if clips[name].path != audio:
                    bad.append(f"{name}: listed twice, at {clips[name].path} and {audio}")
                continue
            if not audio.is_file():
                bad.append(f"{name}: no file at {audio}")
                continue
            clips[name] = IndexedClip(audio, vs_class)

    if bad:
        listed = "\n     ".join(bad[:10])
        more = f"\n     … +{len(bad) - 10} more" if len(bad) > 10 else ""
        raise ValueError(f"{len(bad)} unusable row(s) in the clip index:\n     {listed}{more}")
    if off:
        print(f"   skipped rows of classes not in VS_CLASSES: {dict(off)}")
    print(f"{len(clips)} clips in the selection pool from {len(paths)} index file(s)")
    return clips


def list_clips(vs_dir: Path, vs_class: str, index: dict[str, IndexedClip] | None = None) -> list[Path]:
    """Paths of every clip of one class in the candidate pool.

    Default pool is the VocalSound clips in `vs_dir`. `index` replaces it with the clips a
    clip index lists, wherever they live — see `load_clip_index` — so the pool is decided by
    the manifest rather than by what happens to be in one directory.
    """
    if index is not None:
        return [c.path for c in index.values() if c.vs_class == vs_class]
    vs_dir = Path(vs_dir)
    return [f for f in vs_dir.iterdir() if (m := VS_PAT.match(f.name)) and m.group(4) == vs_class]
