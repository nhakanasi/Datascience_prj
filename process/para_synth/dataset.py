"""Where the pipeline's rows come from, and what the finished ones are written back as.

Diagram nodes: "Speech recording" + "Transcription". Two input sources, both producing the
same `ManifestRow`:

- `build_manifest()` pairs `data/raw/audio/{id}.wav` with `data/raw/transcripts/{id}.txt`
  by filename stem — a plain local layout the user controls directly, and the default.
- `read_manifest_jsonl()` reads a JSONL manifest (`{audio | audio_filepath, text, ...}`),
  the shape the notebook's `find_sample_dataset()` loading expected (cells 11-13, built
  around one specific Kaggle dataset's `metadata (1).jsonl`) and the shape the ViVoice
  corpus arrives in. Set `paths.manifest` to use it. This is the format a corpus normally
  arrives in and the format `write_manifest_jsonl()` exports the passing rows back to, so
  the pipeline is a transformation of the caller's dataset rather than a different dataset
  that happens to be derived from it.

Each row produced here has the same shape (`id`, `audio_filepath`, `text`) that
para_synth.vocalsound / para_synth.align / para_synth.pipeline consume, so the rest of the
pipeline doesn't care whether `text` came from `data/raw/transcripts` (pre-tag) or
`data/tagged/transcripts` (post-tag, has `[tag]` inserted by para_synth.tagging).
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")

# The keys this pipeline reads out of a JSONL manifest row, and writes back into one.
# Everything else in the row is carried through untouched — see ManifestRow.extra.
#
# Two spellings of the audio key are accepted, first one present wins: `audio_filepath` is
# what `write_manifest_jsonl` emits and what the notebook's Kaggle manifest used, `audio` is
# what the ViVoice manifests on the training server use. Reading both means a corpus and
# this pipeline's own export round-trip through the same function.
MANIFEST_AUDIO_KEYS = ("audio_filepath", "audio")
MANIFEST_AUDIO_KEY = MANIFEST_AUDIO_KEYS[0]  # what we write
MANIFEST_TEXT_KEY = "text"
# Seed-VC's conversion target — the voice the VocalSound clip is re-voiced into. Normally
# the row's own recording, so this is absent or identical; a corpus that names a separate
# reference take gets it honoured. See `synthesize_row` in para_synth/pipeline.py.
MANIFEST_REF_AUDIO_KEY = "ref_audio"

# A transcript's inline para tag, e.g. "... [cười]" or "... [laughter]".
TAG_RE = re.compile(r"\[([^\[\]]+)\]")


@dataclass
class ManifestRow:
    id: str
    audio_filepath: Path
    text: str
    # Columns a JSONL manifest carried that this pipeline doesn't interpret — `lang`,
    # `dataset_name`, anything else the caller's schema has. Kept verbatim so
    # `write_manifest_jsonl` can hand them back on the way out: a dataset that arrives with
    # five columns should not leave with three because the pipeline only reads two of them.
    extra: dict = field(default_factory=dict)
    # The recording Seed-VC clones the target voice from, when the manifest names one that
    # isn't `audio_filepath`. None = use the row's own recording, which is what every stage
    # other than the conversion itself measures regardless.
    ref_audio: Path | None = None


def build_manifest(audio_dir: Path, transcript_dir: Path) -> list[ManifestRow]:
    """Pair every audio file in `audio_dir` with the transcript of the same stem in
    `transcript_dir`. Audio files with no matching transcript are skipped (and reported)
    rather than silently dropped."""
    audio_dir, transcript_dir = Path(audio_dir), Path(transcript_dir)
    audio_files = sorted(
        f for f in audio_dir.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS
    )

    rows: list[ManifestRow] = []
    missing: list[str] = []
    for audio_path in audio_files:
        transcript_path = transcript_dir / f"{audio_path.stem}.txt"
        if not transcript_path.is_file():
            missing.append(audio_path.name)
            continue
        text = transcript_path.read_text(encoding="utf-8").strip()
        rows.append(ManifestRow(id=audio_path.stem, audio_filepath=audio_path, text=text))

    if missing:
        print(f"{len(missing)} audio file(s) skipped — no matching transcript in {transcript_dir}:")
        for name in missing[:10]:
            print(f"     {name}")
        if len(missing) > 10:
            print(f"     … +{len(missing) - 10} more")

    print(f"{len(rows)} paired rows from {audio_dir} + {transcript_dir}")
    return rows


def overlay_tagged_text(rows: Iterable[ManifestRow], tagged_dir: Path) -> list[ManifestRow]:
    """Return `rows` with each row's text replaced by `tagged_dir/{id}.txt` where that exists.

    A JSONL manifest carries its transcript inline, so `tag_batch()` has nowhere to put the
    tagged version except the same per-id text files the directory layout uses. This folds
    them back in, which is what makes `slots` -> `tag-transcripts` -> `align` work on a
    manifest corpus that arrived untagged. Rows with no file are returned unchanged: a
    manifest that was already tagged upstream needs no overlay, and a row the tagger skipped
    should stay untagged so `tagged_rows()` drops it.
    """
    return list(iter_overlay_tagged_text(rows, tagged_dir))


def iter_overlay_tagged_text(rows: Iterable[ManifestRow], tagged_dir: Path) -> Iterator[ManifestRow]:
    """`overlay_tagged_text` as a stream, so it composes with `iter_manifest_jsonl`."""
    tagged_dir = Path(tagged_dir)
    n = 0
    for row in rows:
        path = tagged_dir / f"{row.id}.txt"
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text and text != row.text:
                row = replace(row, text=text)
                n += 1
        yield row
    if n:
        print(f"{n} row(s) took their tagged transcript from {tagged_dir}")


def _manifest_audio_key(raw: dict) -> str:
    """Whichever of `MANIFEST_AUDIO_KEYS` this row spells its audio path with."""
    for key in MANIFEST_AUDIO_KEYS:
        if key in raw:
            return key
    raise KeyError(
        f"manifest row names its audio under none of {MANIFEST_AUDIO_KEYS}: {sorted(raw)}"
    )


def manifest_row_id(audio: Path) -> str:
    """`VIVOICE_000000__audio_0` — the audio file's stem, qualified by its parent directory.

    A stem alone is not unique in a corpus laid out one directory per recording session:
    ViVoice numbers its files `audio_0.wav`, `audio_1.wav` … *inside* every `VIVOICE_*`
    directory, so hundreds of rows would share the id `audio_0`. Every stage artifact, work
    file and output recording keys on this id, so a collision does not fail — it silently
    overwrites a finished row with a different one. The parent directory is what
    distinguishes them, and it reads well in a filename besides.
    """
    return f"{audio.parent.name}__{audio.stem}"


def read_manifest_jsonl(path: Path) -> list[ManifestRow]:
    """Rows of a JSONL manifest: one object per line carrying at least an audio path (under
    `audio_filepath` or `audio`) and `text` — the shape the notebook's original
    `metadata (1).jsonl` had, and the shape the ViVoice manifests use.

    Paths are resolved relative to the manifest's own directory when they aren't absolute,
    which is what makes such a manifest portable — the same file works on any machine the
    dataset is copied to. Row `id` comes from `manifest_row_id()`; `build_manifest()`'s
    directory layout is flat and keys on the bare stem, so the two sources do not share a
    cache and switching between them re-runs the stages.

    A manifest like this usually arrives already tagged (its `text` has the `[laughter]`
    inline), in which case `transcribe` and `tag-transcripts` have nothing left to do.
    """
    return list(iter_manifest_jsonl(path))


def iter_manifest_jsonl(path: Path, check_collisions: bool = True) -> Iterator[ManifestRow]:
    """`read_manifest_jsonl` as a stream: one ManifestRow at a time, constant memory.

    Use this over `read_manifest_jsonl` for the real corpus. A ManifestRow carries two Path
    objects and an `extra` dict of every column this pipeline doesn't interpret, so a few
    million of them is gigabytes; yielding them lets a caller take `--limit` rows, or one
    `chunked()` slice, without paying for the rest of the file -- including the per-row
    `is_file()` stat, which on a network filesystem is the slowest part of this function.

    `check_collisions` keeps a set of the ids seen so far, which is the one thing here that
    still grows with the file (roughly 100MB per million rows). It buys the guarantee below,
    so leave it on unless the ids are known-unique and the memory matters.
    """
    path = Path(path)
    missing: list[str] = []
    seen: set[str] = set()
    collisions: list[str] = []

    def _resolve(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else path.parent / p

    kept = 0
    for raw in iter_jsonl(path):
        audio_key = _manifest_audio_key(raw)
        audio = _resolve(raw[audio_key])
        if not audio.is_file():
            if len(missing) < 10_000:  # bounded: only the head is ever reported
                missing.append(raw[audio_key])
            continue
        row_id = manifest_row_id(audio)
        if check_collisions:
            if row_id in seen:
                collisions.append(f"{row_id}: {audio}")
                continue
            seen.add(row_id)
        ref_raw = raw.get(MANIFEST_REF_AUDIO_KEY)
        ref_audio = _resolve(ref_raw) if ref_raw else None
        kept += 1
        yield ManifestRow(
            id=row_id,
            audio_filepath=audio,
            text=raw[MANIFEST_TEXT_KEY],
            ref_audio=ref_audio if ref_audio != audio else None,
            extra={
                k: v for k, v in raw.items()
                if k not in (audio_key, MANIFEST_TEXT_KEY, MANIFEST_REF_AUDIO_KEY)
            },
        )

    if collisions:
        # Refuse rather than warn: the rows are indistinguishable downstream, so continuing
        # means later ones overwrite earlier ones' stage entries and output audio.
        listed = "\n     ".join(collisions[:10])
        more = f"\n     … +{len(collisions) - 10} more" if len(collisions) > 10 else ""
        raise ValueError(
            f"{len(collisions)} row(s) in {path} collapse onto an id an earlier row already "
            f"has:\n     {listed}{more}\n"
            f"   Row ids are '<parent dir>__<stem>' — give the colliding files distinct "
            f"parent directories or distinct names."
        )

    if missing:
        print(f"{len(missing)} row(s) skipped — audio not found under {path.parent}:")
        for name in missing[:10]:
            print(f"     {name}")
        if len(missing) > 10:
            print(f"     … +{len(missing) - 10} more")

    print(f"{kept} rows from {path}")


def manifest_extras(path: Path) -> dict[str, dict]:
    """Map row id to just the `extra` columns of an input manifest.

    What `write_manifest_jsonl` actually needs to carry columns through, and a small
    fraction of what the whole `ManifestRow` map costs: no Path objects, no transcripts,
    and nothing at all for a manifest that carries no extra columns.
    """
    extras: dict[str, dict] = {}
    path = Path(path)
    for raw in iter_jsonl(path):
        audio_key = _manifest_audio_key(raw)
        audio = Path(raw[audio_key])
        if not audio.is_absolute():
            audio = path.parent / audio
        extra = {k: v for k, v in raw.items()
                 if k not in (audio_key, MANIFEST_TEXT_KEY, MANIFEST_REF_AUDIO_KEY)}
        if extra:
            extras[manifest_row_id(audio)] = extra
    return extras


def write_manifest_jsonl(
    path: Path, rows: Iterable[dict], source_extras: dict[str, dict] | None = None
) -> None:
    """Write finished Para recordings out as a JSONL manifest in the same shape
    `read_manifest_jsonl` reads, so the result drops straight back into whatever consumes
    the input corpus.

    `rows` are `metadata_filtered.jsonl` rows — the ones that passed the quality gate, and
    may be a stream. `source_extras` maps id to the input manifest's uninterpreted columns
    (see `manifest_extras`), which are carried through.

    Two fields are deliberately not copied from the input: `audio_filepath` points at the
    Para recording and is written relative to this manifest's own directory rather than
    absolute, since this file is the deliverable and has to survive being moved; and
    `duration` is remeasured, because splicing an event in is precisely what changed it.
    """
    import soundfile as sf

    path = Path(path)
    source_extras = source_extras or {}
    path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    # Written as it goes rather than collected first: this is the deliverable, and it is as
    # long as the corpus.
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            para = Path(row["para_audio"])
            try:
                audio_path = para.relative_to(path.parent)
            except ValueError:
                # The recording doesn't live under the manifest — an absolute path is then
                # the only one that still resolves, at the cost of portability for that row.
                audio_path = para
            entry = {
                MANIFEST_AUDIO_KEY: audio_path.as_posix(),
                MANIFEST_TEXT_KEY: row["transcript"],
                "duration": round(sf.info(para).duration, 4),
            }
            extra = source_extras.get(row["id"])
            if extra is not None:
                entry |= {k: v for k, v in extra.items() if k not in entry}
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            n += 1

    print(f"{n} rows -> {path}")


def extract_tag(text: str) -> str | None:
    """Pull the inline `[tag]` back out of a tagged transcript, or None if it has none."""
    m = TAG_RE.search(str(text))
    return f"[{m.group(1)}]" if m else None


def tagged_rows(rows: Iterable[ManifestRow]) -> list[ManifestRow]:
    """Rows whose `text` carries an inline tag — the ones the pipeline can actually
    synthesize a Para recording for."""
    return list(iter_tagged_rows(rows))


def iter_tagged_rows(rows: Iterable[ManifestRow]) -> Iterator[ManifestRow]:
    """`tagged_rows` as a stream. Filtering before the rows are collected is what lets a
    `--limit` run stop early instead of tagging its way through the whole manifest."""
    return (r for r in rows if extract_tag(r.text) is not None)


# ── Stage artifacts ──────────────────────────────────────────────────────────────────
# Every pipeline stage (align / synth / filter) persists what it produced as a JSONL file
# keyed by row id, then reads it back on the next invocation to skip work it already did.
# That's what makes the stages independently re-runnable: see "Staged execution" in
# docs/PIPELINE.md.


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Stream a JSONL file one object at a time, or nothing if it doesn't exist yet.

    Reads line by line and holds exactly one row at a time, which is what makes a manifest
    with millions of entries loadable at all: the obvious `read_text().splitlines()` peaks
    at several times the file size (the whole file as one str, then again as a list of
    lines, then again as parsed dicts) and dies on a multi-GB input long before any audio
    is touched.

    A missing artifact means "nothing done yet", never an error.
    """
    path = Path(path)
    if not path.is_file():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                # Name the line: on a million-row file "Expecting value: line 1" from a
                # bare loads() is useless for finding the row that actually broke.
                raise ValueError(f"{path}:{lineno} is not valid JSON: {e}") from None


def chunked(rows: Iterable, size: int) -> Iterator[list]:
    """Batch any iterable into lists of `size` (the last one may be shorter).

    Lets a caller work through a streamed manifest in bounded slices — process a chunk,
    flush its results, drop it — instead of materialising every row before starting.
    """
    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    batch: list = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def read_jsonl(path: Path) -> list[dict]:
    """Every row of a stage artifact at once. `iter_jsonl` where the file may be large."""
    return list(iter_jsonl(path))


def jsonl_ids(path: Path) -> set[str]:
    """Just the `id` column of an artifact.

    What the stages actually need from their cache when deciding what is already done, and
    a set of ids is a small fraction of the memory the parsed rows would take.
    """
    return {row["id"] for row in iter_jsonl(path) if "id" in row}


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def jsonl_offsets(path: Path) -> dict[str, int]:
    """Map each row `id` to the byte offset of its *last* occurrence in the file.

    The index is what makes an append-only artifact usable without loading it: offsets are
    ints, so a million-row stage file costs a dict of ids instead of a dict of rows. Rows
    with no `id` are not indexed — every stage artifact in this pipeline is keyed by one.
    """
    path = Path(path)
    offsets: dict[str, int] = {}
    if not path.is_file():
        return offsets
    with open(path, "rb") as fh:
        offset = 0
        for line in fh:
            if line.strip():
                try:
                    row_id = json.loads(line).get("id")
                except json.JSONDecodeError:
                    row_id = None
                if row_id is not None:
                    offsets[row_id] = offset
            offset += len(line)
    return offsets


class JsonlIndex:
    """Read rows of a JSONL artifact by id without holding the artifact in memory.

    Replaces the `{r["id"]: r for r in read_jsonl(path)}` lookups the stages used to build:
    those materialise every row of a file that is as long as the corpus, purely to answer
    "what did the previous stage decide for this id?". This keeps the offsets and seeks.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._offsets = jsonl_offsets(self.path)
        self._fh = None

    def __contains__(self, row_id: str) -> bool:
        return row_id in self._offsets

    def __len__(self) -> int:
        return len(self._offsets)

    def ids(self):
        return self._offsets.keys()

    def get(self, row_id: str, default=None):
        offset = self._offsets.get(row_id)
        if offset is None:
            return default
        if self._fh is None:
            self._fh = open(self.path, "rb")
        self._fh.seek(offset)
        return json.loads(self._fh.readline())

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def compact_jsonl(path: Path, sort_by_id: bool = True) -> int:
    """Collapse an append-only artifact to one row per id, keeping the last one written.

    Appending during a run is what keeps finished work on disk, but a re-run with `--force`
    writes a second row for an id the file already had. Compacting at the end restores the
    "one row per id, sorted by id" shape `merge_by_id` used to produce, in one streaming
    pass plus an index — never the whole file in memory. Returns the surviving row count.

    The rewrite goes through a temp file and `os.replace`, so an interruption leaves the
    original intact rather than a half-written artifact.
    """
    path = Path(path)
    if not path.is_file():
        return 0
    offsets = jsonl_offsets(path)
    if not offsets:
        return 0
    keys = sorted(offsets) if sort_by_id else list(offsets)
    tmp = path.with_name(path.name + ".compacting")
    try:
        with open(path, "rb") as src, open(tmp, "wb") as dst:
            for key in keys:
                src.seek(offsets[key])
                dst.write(src.readline())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return len(keys)


class JsonlAppender:
    """Append rows one at a time, each one durable before the next is started.

    A stage's real output is on disk the moment the row finishes -- `para_*.wav` is written
    inside `synthesize_row` -- but a row only counts as *done* when its metadata entry
    exists, because that is what the resume scan reads. Batching those entries per chunk
    meant a crash at row 499 of 500 left 499 finished recordings that the next run would
    convert all over again.

    So: one open handle for the stage, `flush()` after every row. The flush hands the line
    to the OS, which is what survives the process dying (a crash, an OOM kill, a Ctrl-C);
    surviving machine power loss would need `fsync` per row, which is a real cost for a
    failure mode that loses the GPU's work anyway. Holding the handle open keeps this to a
    write per row rather than an open/write/close.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None
        self.n = 0

    def write(self, row: dict) -> None:
        if self._fh is None:
            self._fh = open(self.path, "a", encoding="utf-8")
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._fh.flush()
        self.n += 1

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def append_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Add rows to an artifact without rewriting it.

    A whole-file rewrite per chunk is quadratic over a long run, and a crash mid-rewrite
    loses the rows already computed. Appending keeps finished work on disk as it is made.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_by_id(cached: list[dict], fresh: list[dict]) -> list[dict]:
    """Freshly computed rows layered over cached ones, sorted by id.

    Rows the current invocation didn't touch (a `--limit` subset, or ids that failed this
    time) are kept from the cache rather than dropped, so a stage artifact accumulates
    across partial runs instead of being truncated to whatever the last one covered.
    """
    by_id = {row["id"]: row for row in cached}
    by_id.update({row["id"]: row for row in fresh})
    return [by_id[key] for key in sorted(by_id)]
