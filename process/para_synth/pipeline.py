"""Orchestrates the full diagram: pick a VocalSound clip -> Seed-VC it into the speaker's
voice -> score the conversion -> align the transcript's [tag] in time -> splice -> filter on
predicted quality -> write the new "Para recording + tagged transcript" dataset row.

Ported/generalized from notebook45ee5319ae.ipynb cell 25's batch loop, then split into
stages: `align_batch()` -> `synthesize_batch()` -> `filter_batch()`, each persisting what it
produced and skipping rows it has already done. The split exists because the three stages
differ in cost by orders of magnitude — alignment is a forward pass, synthesis is 50 steps of
diffusion per row, filtering is about a second per row — so re-tuning a splice or a quality
threshold shouldn't have to re-pay for the stage before it. See "Staged execution" in
docs/PIPELINE.md for the artifact contracts.
"""
from __future__ import annotations

import functools
import json
import random
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from para_synth.align import AlignmentPipeline
from para_synth.audio_utils import (
    adaptive_splice,
    load_mono,
    splice,
    splice_boundary_activity,
    tempo_splice,
    trim_event,
)
from para_synth.config import Config
from para_synth.dataset import (
    JsonlAppender, JsonlIndex, ManifestRow, compact_jsonl, extract_tag, jsonl_offsets,
    merge_by_id, read_jsonl, write_jsonl,
)
from para_synth.quality import SpeakerSimilarity, build_speaker_similarity
from para_synth.seedvc import SeedVCEngine
from para_synth.selection import pick_vocalsound_clip, profile_speaker
from para_synth.vad import snap_insert_time
from para_synth.vocalsound import gap_shape, level_offset_db, match_vs_class


@dataclass
class SynthesisResult:
    id: str
    source_audio: str
    para_audio: str
    vs_source_audio: str
    converted_audio: str
    vs_class: str
    nv_tag: str
    transcript: str
    splice_at_s: float
    insert_stage: str
    sim_converted: float
    sim_raw_baseline: float
    # Selection audit trail — lets a finished run be checked for whether each selection
    # axis actually tracked the target recording, and how much spread survived in the
    # dataset. `selection_axes` is {axis: {target…, clip…, distance}} from
    # selection.pick_vocalsound_clip(); empty when all axis weights are off (uniform pick).
    vs_clip: str
    speaker_score: float
    clip_intensity: float
    selection_axes: dict



@functools.lru_cache(maxsize=4)
def _pinned_clips(path: str) -> dict[str, str]:
    return {r["id"]: r["vs_clip"] for r in _iter_rows(Path(path)) if r.get("vs_clip")}


def pinned_clip(cfg: Config, row_id: str) -> str | None:
    """The clip `selection.pin_clips` assigns this row, or None (no pin file, or the row is not in it)."""
    return _pinned_clips(cfg.selection.pin_clips).get(row_id) if cfg.selection.pin_clips else None


def synthesize_row(
    row: ManifestRow,
    cfg: Config,
    speaker_sim: SpeakerSimilarity,
    engine: SeedVCEngine | None,
    insert_at_s: float,
    insert_stage: str,
) -> SynthesisResult:
    rng = cfg.rng(row.id)  # per-row keys — see Config.rng(); a bare rng() repeats per row
    nv_tag = extract_tag(row.text)
    if nv_tag is None:
        raise ValueError(f"row {row.id!r} has no [tag] in its transcript — run tagging first")
    vs_class = match_vs_class(nv_tag, rng)

    speech_arr, speech_sr = load_mono(row.audio_filepath, cfg.sample_rate)
    # Measure the target on the axes Seed-VC won't fix (intensity, channel clarity, tempo)
    # — not on identity/timbre, which the CAM++ style vector already handles downstream.
    profile = profile_speaker(speech_arr, speech_sr, insert_at_s, cfg.selection.context_s)

    pick = pick_vocalsound_clip(
        cfg.paths.vocalsound_dir, vs_class, rng, cfg.selection, profile=profile,
        pin=pinned_clip(cfg, row.id),
    )
    vs_name, vs_clip, vs_sr = pick.name, pick.audio, pick.sr
    vs_src_path = cfg.paths.work_dir / f"vs_{row.id}.wav"
    sf.write(vs_src_path, vs_clip, vs_sr, subtype="PCM_16")

    # `ref_audio` is Seed-VC's timbre target, and the only place it is used: a manifest that
    # names a separate reference take means "clone the voice from this", while everything
    # measured — the speaker profile above, both similarity scores below — stays on the
    # recording actually being spliced.
    vc_reference = row.ref_audio or row.audio_filepath
    converted = None
    try:
        # No engine (seedvc.enabled false): the clip is spliced as recorded, so "converted" is the source.
        converted = engine.convert(vs_src_path, vc_reference, cfg.paths.work_dir / "output_vc") if engine else vs_src_path
        conv_arr, conv_sr = load_mono(converted, cfg.sample_rate)
    finally:
        # Both files are scratch: the clip and its conversion are held in memory from here
        # on. Removed per row, by exact path, because parallel workers share work_dir.
        if not cfg.paths.keep_intermediates:
            for p in (vs_src_path, converted):
                if p is not None:
                    Path(p).unlink(missing_ok=True)
    # Re-trim after conversion, not just before it: `_finalize_clip` zero-pads short clips
    # to >=1s for Seed-VC's chunker, and Seed-VC returns that padding, so the converted
    # event arrives with dead air at both ends (~140ms measured). Splicing it in unchanged
    # means the fade at each junction is spent on padding while the event itself still
    # starts at full amplitude — the silence around the event has to be one the splice
    # chose, not one inherited from the chunker.
    conv_arr = trim_event(conv_arr, conv_sr, pad_s=0.0)

    sim_converted = speaker_sim.similarity(speech_arr, speech_sr, conv_arr, conv_sr)
    sim_raw_baseline = speaker_sim.similarity(speech_arr, speech_sr, vs_clip, vs_sr)
    if sim_converted <= sim_raw_baseline:
        print(f"   warning: {row.id}: conversion didn't clearly beat the raw-clip baseline "
              f"({sim_converted:.3f} <= {sim_raw_baseline:.3f})")

    if cfg.splice.mode == "tempo":
        # The event class sets how the silence is shaped and how loud the event sits, both
        # as relative terms on top of per-speaker measurements — see vocalsound.GAP_SHAPE
        # and LEVEL_OFFSET_DB. `rng` seeds the room-tone bridges so a run reproduces.
        pre_scale, post_scale = gap_shape(vs_class, cfg.splice.gap_shape)
        final, at = tempo_splice(
            speech_arr, conv_arr, cfg.sample_rate, cfg.splice.gain_db(),
            cfg.splice.fade_ms, at_s=insert_at_s,
            gap_scale=cfg.splice.gap_scale, fade_k=cfg.splice.fade_k,
            pre_scale=pre_scale, post_scale=post_scale,
            level_ref=cfg.splice.level_ref, context_s=cfg.selection.context_s,
            level_offset_db=level_offset_db(vs_class, cfg.splice.level_offsets_db),
            rng=rng,
        )
    elif cfg.splice.mode == "adaptive":
        final, at = adaptive_splice(
            speech_arr, conv_arr, cfg.sample_rate, cfg.splice.para_gain_db,
            cfg.splice.min_pad_ms, cfg.splice.max_gap_ms, cfg.splice.fade_ms,
            at_s=insert_at_s, rng=rng,
        )
    else:
        final, at = splice(
            speech_arr, conv_arr, cfg.sample_rate,
            cfg.splice.placement, cfg.splice.para_gain_db, cfg.splice.pad_ms, cfg.splice.fade_ms,
            at_s=insert_at_s,
        )
    final = final / (np.max(np.abs(final)) + 1e-9) * 0.95

    para_path = cfg.paths.output_dir / f"para_{row.id}.wav"
    sf.write(para_path, final, cfg.sample_rate, subtype="PCM_16")

    return SynthesisResult(
        id=row.id,
        source_audio=str(row.audio_filepath),
        para_audio=str(para_path),
        vs_source_audio=str(vs_src_path),
        converted_audio=str(converted),
        vs_class=vs_class,
        nv_tag=nv_tag,
        transcript=row.text,
        splice_at_s=at,
        insert_stage=insert_stage,
        sim_converted=sim_converted,
        sim_raw_baseline=sim_raw_baseline,
        vs_clip=vs_name,
        speaker_score=profile.energy_rank,
        clip_intensity=pick.intensity,
        selection_axes=pick.axes,
    )


def _file_stamp(path) -> list | None:
    """[size, mtime_ns] for a file, or None if it's gone (or unrecorded) — how a cached
    stage artifact tells whether the audio it describes is still the audio on disk."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    st = p.stat()
    return [st.st_size, st.st_mtime_ns]


def _measurement_is_current(cached: dict, row: dict, need_nisqa: bool) -> bool:
    """Whether a cached `filter`-stage measurement still describes this synthesized row.

    Two independent halves, because the two measures depend on different things:

    * the splice-boundary activity is a function of the source recording and the insertion
      time, so it is current while the cached `splice_at_s` matches the row's;
    * the NISQA scores describe one particular rendering of `para_*.wav`, which
      `synth --force` overwrites in place — the id alone can't tell them apart, so the
      size+mtime stamp is what makes a re-synthesized row get re-scored rather than inherit
      the previous take's numbers. A cached entry with no stamp at all is stale by
      definition, not a match against a missing file's `None`.
    """
    if cached.get("splice_at_s") != row.get("splice_at_s"):
        return False
    if not need_nisqa:
        return True
    stamp = cached.get("para_stat")
    return stamp is not None and stamp == _file_stamp(cached.get("para_audio"))


def slots_path(cfg: Config) -> Path:
    return cfg.paths.stage_dir / "slots.jsonl"


def tagged_path(cfg: Config) -> Path:
    """Which pause each row's tag was placed in. Distinct from the tagged transcripts
    themselves (`data/tagged/transcripts/`, the human-readable artifact) because the time is
    what `align_batch()` needs and re-deriving it from the text would put us back to
    guessing at a position that was already decided."""
    return cfg.paths.stage_dir / "tagged.jsonl"


def align_path(cfg: Config) -> Path:
    return cfg.paths.stage_dir / "align.jsonl"


def synth_path(cfg: Config) -> Path:
    return cfg.paths.output_dir / "metadata_synth.jsonl"


def quality_path(cfg: Config) -> Path:
    """The `filter` stage's measurement cache. Named for the stage rather than for NISQA
    because it also holds the splice-boundary measure, which needs no model."""
    return cfg.paths.stage_dir / "quality.jsonl"


def filter_is_configured(cfg: Config) -> bool:
    """Whether the `filter` stage has any criterion to apply. Both of its measures are
    independently switchable, so with NISQA disabled and no boundary threshold set there is
    nothing to filter on and the stage would only copy its input."""
    return cfg.quality.nisqa.enabled or cfg.quality.max_boundary_activity is not None


def filtered_path(cfg: Config) -> Path:
    return cfg.paths.output_dir / "metadata_filtered.jsonl"


# ── Shards and resume ────────────────────────────────────────────────────────────────
# `para-synth <stage> --workers N` (cli._run_workers) starts N processes with `--shard i/N`.
# Each worker takes only the rows `row_shard` assigns it and appends its results to its own
# shard file next to the stage artifact, so workers share nothing but read-only inputs;
# `merge_shards` then folds the shard files into the artifact. Every stage appends a row the
# moment it finishes (dataset.JsonlAppender), so a killed run loses at most the row in
# flight, and the next run skips whatever the artifact or a leftover shard file already has.

Shard = tuple[int, int]


def row_shard(rows: Iterable[ManifestRow], shard: Shard | None) -> Iterator[ManifestRow]:
    """The rows worker `shard = (index, count)` owns; every row when `shard` is None.

    Assigned by a stable hash of the row id, not by position, so the split does not depend
    on stream order or `--limit`, and a row lands in the same shard on every run with the
    same worker count. (Python's own hash() is salted per process, so workers would
    disagree about it.)
    """
    if shard is None:
        yield from rows
        return
    index, count = shard
    for row in rows:
        if zlib.crc32(row.id.encode("utf-8")) % count == index:
            yield row


def shard_path(main_path: Path, shard: Shard) -> Path:
    index, count = shard
    return main_path.with_name(f"{main_path.stem}.shard-{index}-of-{count}{main_path.suffix}")


def _shard_files(main_path: Path) -> list[Path]:
    return sorted(main_path.parent.glob(f"{main_path.stem}.shard-*-of-*{main_path.suffix}"))


def merge_shards(main_path: Path, n_workers: int | None = None) -> int:
    """Fold every shard file of `main_path` into it, delete them, and compact the result.

    Takes every shard file present rather than just the `n_workers` this run started: one
    left by an earlier run that was killed before its merge, or that ran with a different
    worker count, holds finished work too. Returns the artifact's row count.
    """
    main_path = Path(main_path)
    shards = _shard_files(main_path)
    if shards:
        main_path.parent.mkdir(parents=True, exist_ok=True)
        with open(main_path, "a", encoding="utf-8") as out:
            for part in shards:
                with open(part, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            # A worker killed mid-write leaves a torn last line; keep it on a
                            # line of its own so compaction drops it without eating the next.
                            out.write(line if line.endswith("\n") else line + "\n")
        for part in shards:
            part.unlink()
    return compact_jsonl(main_path)


def absorb_leftover_shards(*paths: Path) -> None:
    """Merge shard files a killed run left next to these artifacts.

    A stage reads the previous stage's artifact only, so rows stranded in its shard files
    (the run was killed before its merge) would look unprocessed downstream. Single-process
    only: called before workers start, or by a stage running without a shard.
    """
    for path in paths:
        if _shard_files(path):
            print(f"merged leftover shard files -> {path} ({merge_shards(path)} rows)", flush=True)


def _iter_rows(path: Path) -> Iterator[dict]:
    """Rows of an append-only artifact, skipping a torn line a killed writer left behind."""
    path = Path(path)
    if not path.is_file():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "id" in row:
                yield row


def _stage_target(main_path: Path, shard: Shard | None) -> tuple[Path, list[Path]]:
    """(the file this invocation appends to, every file whose rows count as done).

    A single-process run folds in shard files a killed worker run left behind first, so
    their rows count as done and the artifact it compacts at the end is whole.
    """
    if shard is None:
        if _shard_files(main_path):
            merge_shards(main_path)
        return main_path, [main_path]
    out = shard_path(main_path, shard)
    return out, [main_path, out]


def _done_ids(paths: list[Path]) -> set[str]:
    return {row_id for p in paths for row_id in jsonl_offsets(p)}


def _finish(main_path: Path, shard: Shard | None) -> int | None:
    """Compact the artifact after a single-process run; a worker leaves that to the merge."""
    return compact_jsonl(main_path) if shard is None else None


def _where(out_path: Path, total: int | None) -> str:
    return f"{out_path}" + (f" ({total} rows total)" if total is not None else "")


def slots_batch(
    rows: Iterable[ManifestRow],
    cfg: Config,
    language: str | None = "Vietnamese",
    force: bool = False,
    shard: Shard | None = None,
) -> int | None:
    """Stage 0a: the pauses each recording offers as insertion positions.

    Runs VAD and forced alignment over *untagged* transcripts and writes the intersection —
    every pause that falls in a gap between two aligned words, with the character offset in
    the transcript it corresponds to — to `stages/slots.jsonl`. See para_synth/slots.py for
    why the pipeline finds positions before choosing one rather than the other way round.

    A row with no qualifying pause gets an empty candidate list rather than being omitted:
    "measured, and there is nowhere to put it" is a different fact from "not measured yet",
    and only the first should survive a re-run without `--force`.
    """
    from para_synth.slots import candidate_slots
    from para_synth.vad import pause_intervals

    cfg.ensure_dirs()
    main = slots_path(cfg)
    out_path, done_in = _stage_target(main, shard)
    done = set() if force else _done_ids(done_in)

    align_pipeline = None
    n_seen = n_tried = n_new = n_empty = n_slots = n_align_failed = 0
    with JsonlAppender(out_path) as out:
        for row in row_shard(rows, shard):
            n_seen += 1
            if row.id in done:
                continue
            if align_pipeline is None:
                align_pipeline = AlignmentPipeline(cfg.alignment, cfg.models)
                # Without word times there are no positions at all. Stop here rather than
                # record every row as "no pause": those rows would count as done, and a
                # re-run after fixing the aligner would skip them all.
                if not align_pipeline.word_aligner_available():
                    raise RuntimeError(
                        "`slots` needs the Qwen3 forced aligner and it is not available "
                        "(alignment.use_qwen3 is off, or it failed to load — the reason is "
                        "printed above). Nothing was recorded for this run."
                    )
            n_tried += 1
            print(f"\n[{n_tried}] {row.id}")
            try:
                wav, sr = load_mono(row.audio_filepath)
                pauses = pause_intervals(
                    wav, sr,
                    backend=cfg.vad.backend,
                    merge_gap_s=cfg.vad.merge_gap_s,
                    min_pause_s=cfg.vad.min_pause_s,
                    edge_margin_s=cfg.vad.edge_margin_s,
                )
                words = align_pipeline.word_times(row.audio_filepath, row.text, language=language)
                if not words:
                    # A failure on this row, not a finding about it: left unrecorded so the
                    # next run retries it.
                    n_align_failed += 1
                    print("   alignment failed for this row — not recorded, a re-run retries it")
                    continue
                slots = candidate_slots(row.text, words, pauses)
                if not slots:
                    n_empty += 1
                    print(f"   no candidate positions ({len(pauses)} pause(s), none between two words)")
                else:
                    print(f"   {len(slots)} candidate position(s): "
                          + ", ".join(f"<{s.i}> {s.before}|{s.after} @{s.time_s:.2f}s ({s.pause_s:.2f}s)"
                                      for s in slots[:6])
                          + (" …" if len(slots) > 6 else ""))
                out.write({"id": row.id, "candidates": [asdict(s) for s in slots]})
                n_new += 1
                n_slots += len(slots)
            except Exception as e:
                print(f"   warning: skipped {row.id}: {type(e).__name__}: {e}")

    total = _finish(main, shard)
    if not n_tried:
        print(f"all {n_seen} rows already have candidate slots -> {_where(main, total)}")
        return total
    print(f"\n{n_new}/{n_tried} rows measured, {n_slots} candidate positions -> {_where(out_path, total)}")
    if n_empty:
        print(f"   {n_empty} row(s) have no pause to insert into and will be skipped by "
              f"`tag-transcripts` — lower vad.min_pause_s to offer more, at the cost of "
              f"offering stop closures as if they were pauses")
    if n_align_failed:
        print(f"   {n_align_failed} row(s) failed alignment (reasons above) and were not recorded "
              f"— re-run `slots` to retry them")
    return total


def _tag_balancer(cfg: Config, prior_tags: Iterable[str]):
    """A TagBalancer seeded with the tags earlier runs already wrote, so balancing spans the
    whole dataset rather than restarting at every `tag-transcripts` invocation."""
    from para_synth.tagging import TagBalancer
    from para_synth.vocalsound import VS_CLASSES

    balancer = TagBalancer(cfg.tagging.max_tag_share, cfg.tagging.tag_share_warmup,
                           cfg.tagging.tags or VS_CLASSES)
    for tag in prior_tags:
        balancer.record(tag)
    return balancer


def tag_dry_run(rows: Iterable[ManifestRow], cfg: Config) -> None:
    """Print the request each row would POST, and send nothing.

    The tagging server runs on the GPU host and reads audio off its own disk, so the wiring
    that can go wrong — which manifest key the audio came from, what the row id resolved to,
    whether the `file://` URI points at something that exists on *this* machine, what the
    slot markers rendered as — is all decidable without a round trip. This is the check for
    it, and it exercises the same `preview_request` code path the real call builds with.
    """
    from para_synth.slots import slot_from_dict
    from para_synth.tagging import preview_request

    absorb_leftover_shards(slots_path(cfg), tagged_path(cfg))
    rows = list(rows)  # read twice below; a dry run is a --limit-sized sanity check
    ids = {r.id for r in rows}
    balancer = _tag_balancer(cfg, (r["tag"] for r in _iter_rows(tagged_path(cfg)) if r["id"] not in ids))
    if balancer.retired():
        print(f"retired for now (over {cfg.tagging.max_tag_share:.0%} of tags so far): "
              f"{', '.join(balancer.retired())}")

    with JsonlIndex(slots_path(cfg)) as slots_by_id:
        if cfg.tagging.slot_constrained and not len(slots_by_id):
            print(f"warning: no candidate positions at {slots_path(cfg)} — run `para-synth slots` "
                  f"first; showing free-placement payloads instead")
        for i, row in enumerate(rows, 1):
            slots = (
                [slot_from_dict(s) for s in (slots_by_id.get(row.id) or {}).get("candidates", [])]
                if cfg.tagging.slot_constrained else None
            )
            print(f"\n[{i}/{len(rows)}] {row.id}  ->  POST {cfg.tagging.server_url}/v1/chat/completions")
            if cfg.tagging.slot_constrained and not slots:
                print("   no candidate position — this row would be skipped")
                continue
            try:
                payload = preview_request(
                    row.text, model=cfg.tagging.model,
                    audio_path=row.audio_filepath, slots=slots, tags=balancer.available(),
                )
            except Exception as e:  # a missing recording is the expected failure off the server
                print(f"   warning: cannot build request: {type(e).__name__}: {e}")
                continue
            print(json.dumps(payload, ensure_ascii=False, indent=2))

    print(f"\n{len(rows)} request(s) built, none sent")


def tag_batch(
    rows: Iterable[ManifestRow],
    cfg: Config,
    force: bool = False,
    shard: Shard | None = None,
) -> int | None:
    """Stage 0b: choose one position and one tag per row, and write the tagged transcript.

    Slot-constrained (`tagging.slot_constrained`, the default): the model hears the recording,
    sees only the pause positions `slots_batch()` found, and answers with a slot number and a
    tag. The transcript is then written locally by `slots.insert_tag_at()`, so the text and
    the eventual splice time are the same decision rather than two that have to be
    reconciled. Rows with no candidate position are skipped.

    Free (`slot_constrained: false`): the historical path, where the model returns the
    transcript with a tag woven in wherever it chose. Kept because it needs no VAD, no
    aligner and no audio-capable model — but its position is unconstrained, which is what
    `quality.max_boundary_activity` then spends its time rejecting.

    The balancer is seeded from every tag already written (the artifact plus this worker's
    shard file). Workers do not see each other's picks while running, so each balances its
    own share of the rows — which balances their union too.
    """
    from para_synth.slots import slot_from_dict
    from para_synth.tagging import NoSuitableSlot, TaggingError, choose_slot, insert_para_tag

    cfg.ensure_dirs()
    tagged_dir = cfg.paths.tagged_transcript_dir
    tagged_dir.mkdir(parents=True, exist_ok=True)
    main = tagged_path(cfg)
    if shard is None:
        absorb_leftover_shards(slots_path(cfg))
    out_path, done_in = _stage_target(main, shard)

    # id -> tag for everything already tagged; a row counts as done only while its
    # transcript file still exists.
    prior = {r["id"]: r["tag"] for p in done_in for r in _iter_rows(p)}
    balancer = _tag_balancer(cfg, prior.values())

    slots_by_id = JsonlIndex(slots_path(cfg))
    if cfg.tagging.slot_constrained and not len(slots_by_id):
        raise FileNotFoundError(
            f"no candidate positions at {slots_path(cfg)} — run `para-synth slots` first, or "
            f"set tagging.slot_constrained: false to let the model place the tag freely"
        )

    retired: list[str] = []
    n_seen = n_tried = n_new = n_no_slot = n_no_pause = n_unmeasured = 0
    with JsonlAppender(out_path) as out, slots_by_id:
        for row in row_shard(rows, shard):
            n_seen += 1
            if not force and row.id in prior and (tagged_dir / f"{row.id}.txt").is_file():
                continue
            slots = None
            if cfg.tagging.slot_constrained:
                # Settled before any request: a row `slots` never measured, and one it measured
                # and found no pause in, both have nothing to offer the model.
                measured = slots_by_id.get(row.id)
                if measured is None:
                    n_unmeasured += 1
                    continue
                slots = [slot_from_dict(s) for s in measured.get("candidates", [])]
                if not slots:
                    n_no_pause += 1
                    continue
            n_tried += 1
            print(f"\n[{n_tried}] {row.id}")
            if balancer.retired() != retired:
                retired = balancer.retired()
                print(f"   retired for now (over {cfg.tagging.max_tag_share:.0%} of tags so far): "
                      f"{', '.join(retired) or 'none'}")
            tags = balancer.available()
            try:
                if cfg.tagging.slot_constrained:
                    result = choose_slot(
                        row.text, slots, row.audio_filepath,
                        server_url=cfg.tagging.server_url,
                        model=cfg.tagging.model,
                        timeout=cfg.tagging.timeout_s,
                        tags=tags,
                        vocabulary=list(balancer.counts),
                    )
                    slot = slots[result.slot_i - 1]
                    entry = {
                        "id": row.id,
                        "tag": result.tag,
                        "slot_i": result.slot_i,
                        "insert_at_s": slot.time_s,
                        "pause_s": slot.pause_s,
                    }
                    print(f"   {result.tag} at <{result.slot_i}> {slot.before}|{slot.after} "
                          f"@{slot.time_s:.2f}s (pause {slot.pause_s:.2f}s)")
                else:
                    result = insert_para_tag(
                        row.text,
                        server_url=cfg.tagging.server_url,
                        model=cfg.tagging.model,
                        audio_path=row.audio_filepath,
                        timeout=cfg.tagging.timeout_s,
                        tags=tags,
                    )
                    entry = {"id": row.id, "tag": result.tag, "slot_i": None, "insert_at_s": None}
                    print(f"   {result.tag} (free placement)")

                (tagged_dir / f"{row.id}.txt").write_text(result.text, encoding="utf-8")
                out.write(entry)
                n_new += 1
                if row.id in prior:  # a re-tag: its old tag no longer stands
                    balancer.forget(prior[row.id])
                balancer.record(result.tag)
                prior[row.id] = result.tag
            except NoSuitableSlot as e:
                n_no_slot += 1
                print(f"   skipped: {e}")
            except TaggingError as e:
                print(f"   warning: tagging failed: {e}")

    total = _finish(main, shard)
    if n_tried:
        print(f"\n{n_new}/{n_tried} rows tagged -> {_where(out_path, total)}")
        print("   tag counts: " + ", ".join(f"{t} {n}" for t, n in Counter(prior.values()).most_common()))
    elif not (n_unmeasured or n_no_pause):
        print(f"all {n_seen} rows already tagged -> {tagged_dir}")
    if n_unmeasured:
        print(f"   {n_unmeasured} row(s) have no entry in {slots_path(cfg)} — run `para-synth slots` "
              f"over them first (same --limit as here, or none); `run` does not include it")
    if n_no_pause:
        print(f"   {n_no_pause} row(s) were measured by `slots` with no pause between two words — "
              f"they carry no tag and drop out here rather than being spliced mid-utterance")
    if n_no_slot:
        print(f"   {n_no_slot} row(s) the model judged to have no position fit for any tag")
    return total


def align_batch(
    rows: Iterable[ManifestRow],
    cfg: Config,
    language: str | None = "Vietnamese",
    force: bool = False,
    shard: Shard | None = None,
) -> int | None:
    """Stage 1: where in each recording the transcript's `[tag]` belongs.

    Writes `{id, insert_at_s, insert_stage}` per row to `stages/align.jsonl`. Rows already
    in that file are skipped unless `force`, which is what makes re-running the rest of the
    pipeline free of the aligner's model load.

    Two ways a row gets its time. If `tag_batch()` placed the tag into a pause it chose, that
    time is already known exactly and is used as-is — no model runs, and no search can move
    the splice away from the position the transcript describes. Otherwise the tag arrived
    from somewhere this pipeline didn't control (a pre-tagged JSONL manifest), so its time
    has to be recovered by forced alignment and then nudged toward a pause if one is close
    enough; that is the older path, and `vad.max_shift_s` / `vad.on_no_pause` govern only it.
    The aligner is loaded on the first row that needs it, so a run of slot-tagged rows never
    loads it at all.
    """
    cfg.ensure_dirs()
    main = align_path(cfg)
    if shard is None:
        absorb_leftover_shards(tagged_path(cfg))
    out_path, done_in = _stage_target(main, shard)
    done = set() if force else _done_ids(done_in)

    align_pipeline = None
    vad_counts: dict[str, int] = {}
    n_seen = n_tried = n_new = n_prechosen = dropped_no_pause = 0
    with JsonlAppender(out_path) as out, JsonlIndex(tagged_path(cfg)) as chosen:
        for row in row_shard(rows, shard):
            n_seen += 1
            if row.id in done:
                continue
            tagged = chosen.get(row.id)
            if tagged and tagged.get("insert_at_s") is not None:
                out.write({
                    "id": row.id,
                    "insert_at_s": tagged["insert_at_s"],
                    "insert_stage": "vad_slot",
                    "insert_at_aligned_s": tagged["insert_at_s"],
                    "vad_status": "slot",
                    "vad_shift_s": 0.0,
                    "vad_pause_s": tagged.get("pause_s", 0.0),
                })
                n_prechosen += 1
                continue

            if align_pipeline is None:
                align_pipeline = AlignmentPipeline(cfg.alignment, cfg.models)
            n_tried += 1
            print(f"\n[{n_tried}] {row.id}")
            try:
                wav, sr = load_mono(row.audio_filepath)
                insert_at_s, insert_stage = align_pipeline.find_insert_time(row, wav, sr, language=language)
                print(f"   insertion time estimate: {insert_at_s:.2f}s (stage={insert_stage})")

                # A word boundary is not a pause — move the cut onto one, so the event lands in
                # silence between utterances instead of slicing a vowel. See para_synth/vad.py.
                snap = snap_insert_time(wav, sr, insert_at_s, cfg.vad)
                vad_counts[snap.status] = vad_counts.get(snap.status, 0) + 1
                if snap.status == "no_pause" and cfg.vad.enabled:
                    if cfg.vad.on_no_pause == "skip":
                        print(f"   skipped: no VAD pause within {cfg.vad.max_shift_s:.2f}s of "
                              f"{insert_at_s:.2f}s (vad.on_no_pause: skip)")
                        dropped_no_pause += 1
                        continue
                    print(f"   warning: no VAD pause within {cfg.vad.max_shift_s:.2f}s — splicing at the "
                          f"unsnapped time (vad.on_no_pause: keep)")
                elif snap.status in ("in_pause", "snapped"):
                    print(f"   {snap.status}: {insert_at_s:.2f}s -> {snap.time_s:.2f}s "
                          f"({snap.shift_s:+.2f}s, pause {snap.pause_s:.2f}s)")

                out.write({
                    "id": row.id,
                    "insert_at_s": snap.time_s,
                    "insert_stage": insert_stage,
                    # Keep the pre-snap time and the VAD verdict: they explain why a row moved
                    # (or was dropped) without re-running the aligner to find out.
                    "insert_at_aligned_s": insert_at_s,
                    "vad_status": snap.status,
                    "vad_shift_s": snap.shift_s,
                    "vad_pause_s": snap.pause_s,
                })
                n_new += 1
            except Exception as e:
                print(f"   warning: skipped {row.id}: {type(e).__name__}: {e}")

    total = _finish(main, shard)
    if not (n_tried or n_prechosen):
        print(f"all {n_seen} rows already aligned -> {_where(main, total)}")
        return total
    if n_prechosen:
        print(f"{n_prechosen} row(s) were tagged into a pause chosen by `tag-transcripts` — "
              f"used those times directly, no alignment needed")
    print(f"\n{n_new + n_prechosen} rows resolved ({n_new}/{n_tried} by alignment) -> {_where(out_path, total)}")
    if cfg.vad.enabled and vad_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(vad_counts.items()))
        print(f"   VAD pause snapping ({cfg.vad.backend}): {summary}")
        if dropped_no_pause:
            print(f"   {dropped_no_pause} row(s) dropped for having no pause within "
                  f"{cfg.vad.max_shift_s:.2f}s — raise vad.max_shift_s, lower vad.min_pause_s, "
                  f"or set vad.on_no_pause: keep to include them")
    return total


def synthesize_batch(
    rows: Iterable[ManifestRow],
    cfg: Config,
    force: bool = False,
    shard: Shard | None = None,
) -> int | None:
    """Stage 2: convert, splice, and write one Para recording per row.

    Reads the insertion times from `stages/align.jsonl` (run `align_batch()` first — a row
    with no alignment is skipped rather than guessed at), and appends to
    `metadata_synth.jsonl` in cfg.paths.output_dir, the diagram's "new dataset".

    A row counts as done only when its metadata entry *and* its `para_*.wav` both exist, so
    deleting an output file is enough to make this stage rebuild it. The speaker embedder
    and Seed-VC are loaded on the first row that needs converting, outside the per-row
    `try`: a bad checkout, config or GPU fails the run once rather than skipping every row
    with the same error, and a fully cached run never loads them.
    """
    cfg.ensure_dirs()
    if shard is None:
        absorb_leftover_shards(align_path(cfg))
    alignments = JsonlIndex(align_path(cfg))
    if not len(alignments):
        alignments.close()
        raise FileNotFoundError(
            f"no alignments at {align_path(cfg)} — run `para-synth align` (or `para-synth run`) first"
        )

    main = synth_path(cfg)
    out_path, done_in = _stage_target(main, shard)
    done = set() if force else {
        r["id"] for p in done_in for r in _iter_rows(p) if Path(r.get("para_audio", "")).is_file()
    }

    speaker_sim = engine = None
    unaligned: list[str] = []
    n_seen = n_tried = n_new = 0
    with JsonlAppender(out_path) as out, alignments:
        for row in row_shard(rows, shard):
            n_seen += 1
            align = alignments.get(row.id)
            if align is None:
                unaligned.append(row.id)
                continue
            if row.id in done:
                continue
            if speaker_sim is None:
                speaker_sim = build_speaker_similarity(cfg)
                if cfg.seedvc.enabled:
                    engine = SeedVCEngine(cfg.seedvc)
                    engine.load()
            n_tried += 1
            print(f"\n[{n_tried}] {row.id}")
            try:
                result = synthesize_row(row, cfg, speaker_sim, engine, align["insert_at_s"], align["insert_stage"])
                out.write(asdict(result))
                n_new += 1
                print(f"   sim_converted={result.sim_converted:.3f} sim_raw_baseline={result.sim_raw_baseline:.3f} "
                      f"spliced@{result.splice_at_s:.2f}s")
            except Exception as e:
                print(f"   warning: skipped {row.id}: {type(e).__name__}: {e}")

    total = _finish(main, shard)
    if unaligned:
        print(f"warning: {len(unaligned)} row(s) have no alignment and were skipped: {', '.join(unaligned[:5])}"
              + (f" … +{len(unaligned) - 5} more" if len(unaligned) > 5 else ""))
    if not n_tried:
        print(f"all {n_seen - len(unaligned)} aligned rows already synthesized -> {_where(main, total)}")
        return total
    print(f"\n{n_new}/{n_tried} rows synthesized -> {cfg.paths.output_dir}")
    print(f"   metadata: {_where(out_path, total)}")
    return total


def filter_batch(cfg: Config, force: bool = False) -> list[dict]:
    """Stage 3: measure every finished row and keep the ones that pass.

    Two measures, deliberately independent because they answer different questions:

    * **NISQA** scores the source recording *and* the Para recording, all five dimensions,
      unconditionally — thresholds are applied afterwards. It hears hiss, coloration and
      audible seams in the delivered file.
    * **Splice-boundary activity** measures the source recording at the insertion time. It
      is what NISQA structurally cannot see: by the time the file is written both junctions
      have been fade-damped and separated by a room-tone gap, so a cut taken from the middle
      of a vowel still scores as a clean signal even though the event interrupts the speaker
      mid-word. Costs no model — it is read off audio the stage already loads.

    Everything measured lands in `stages/quality.jsonl`; the passing subset of
    `metadata_synth.jsonl` goes to `metadata_filtered.jsonl` carrying its measurements.
    Nothing is deleted and no row is measured twice, so re-tuning a threshold re-reads the
    cache and never loads the model. See para_synth/nisqa.py.
    """
    from para_synth.nisqa import NisqaScorer, failed_criteria

    if not filter_is_configured(cfg):
        raise RuntimeError(
            "the filter stage has no criteria: quality.nisqa.enabled is false and "
            "quality.max_boundary_activity is null, so every row would pass. Enable one of "
            "them, or drop the stage from your run."
        )

    cfg.ensure_dirs()
    absorb_leftover_shards(synth_path(cfg))
    rows = read_jsonl(synth_path(cfg))
    if not rows:
        raise FileNotFoundError(
            f"no synthesized rows at {synth_path(cfg)} — run `para-synth synth` (or `para-synth run`) first"
        )

    need_nisqa = cfg.quality.nisqa.enabled
    cache_path = quality_path(cfg)
    cached = read_jsonl(cache_path)
    by_id = {r["id"]: r for r in cached}
    measured = (
        {}
        if force
        else {
            row["id"]: by_id[row["id"]]
            for row in rows
            if row["id"] in by_id and _measurement_is_current(by_id[row["id"]], row, need_nisqa)
        }
    )
    todo = [r for r in rows if r["id"] not in measured]

    if todo:
        # Only pay for the model when something actually needs scoring — a threshold change
        # alone leaves `todo` empty and this whole branch is skipped.
        scorer = NisqaScorer() if need_nisqa else None
        for i, row in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {row['id']}", end=" ")
            try:
                source_wav, source_sr = load_mono(Path(row["source_audio"]), cfg.sample_rate)
                before, after = splice_boundary_activity(source_wav, source_sr, row["splice_at_s"])
                entry = {
                    "id": row["id"],
                    "para_audio": row["para_audio"],
                    "para_stat": _file_stamp(row["para_audio"]),
                    "splice_at_s": row["splice_at_s"],
                    "boundary_activity": {"before": before, "after": after},
                }
                report = f"boundary {before:.2f}/{after:.2f}"
                if scorer is not None:
                    para_wav, para_sr = load_mono(Path(row["para_audio"]), cfg.sample_rate)
                    entry["source"] = scorer.score(source_wav, source_sr)
                    entry["para"] = scorer.score(para_wav, para_sr)
                    report = (f"mos {entry['source']['mos']:.2f} -> {entry['para']['mos']:.2f} "
                              f"(drop {entry['source']['mos'] - entry['para']['mos']:+.2f}) " + report)
                prior = by_id.get(row["id"])
                if scorer is None and prior and prior.get("para_stat") == entry["para_stat"]:
                    # Re-measuring with NISQA switched off would otherwise drop scores that
                    # are still valid for this exact file — expensive output, thrown away by
                    # a run that simply wasn't asking about it.
                    entry |= {k: prior[k] for k in ("source", "para") if k in prior}
                measured[row["id"]] = entry
                print(report)
            except Exception as e:
                print(f"warning: measuring failed: {type(e).__name__}: {e}")
        write_jsonl(cache_path, merge_by_id(cached, list(measured.values())))
    else:
        print(f"reusing cached quality measurements for {len(rows)} rows -> {cache_path}")

    limit = cfg.quality.max_boundary_activity
    kept, rejected = [], []
    for row in rows:
        entry = measured.get(row["id"])
        if entry is None:  # measuring failed for this row — it can't be judged, so keep it
            kept.append(row)
            continue

        failures = failed_criteria(entry, cfg.quality.nisqa) if need_nisqa else []
        boundary = entry["boundary_activity"]
        # Judged on the louder junction: one clean side doesn't excuse an event that starts
        # mid-syllable, and the two junctions are independent places for that to happen.
        worst = max(boundary["before"], boundary["after"])
        if limit is not None and worst > limit:
            side = "before" if boundary["before"] >= boundary["after"] else "after"
            failures.append(f"boundary_activity {worst:.2f} ({side}) > {limit}")

        enriched = {**row, "boundary_activity": boundary}
        if need_nisqa:
            enriched |= {"nisqa_source": entry["source"], "nisqa_para": entry["para"]}
        if failures:
            rejected.append((row["id"], failures))
        else:
            kept.append(enriched)

    out_path = filtered_path(cfg)
    write_jsonl(out_path, kept)
    print(f"\nquality filter: {len(kept)}/{len(rows)} rows kept -> {out_path}")
    for row_id, failures in rejected:
        print(f"   rejected {row_id}: {'; '.join(failures)}")
    return kept
