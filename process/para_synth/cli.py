"""`para-synth` command-line entry points. One subcommand per pipeline stage — see
README.md for the recommended run order and docs/PIPELINE.md for what each stage does.
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import chain, islice
from pathlib import Path

from para_synth.config import REPO_ROOT, Config, load_config


def cmd_doctor(args, cfg: Config) -> None:
    from para_synth.env_check import run_doctor

    run_doctor(cfg)


def cmd_download_vocalsound(args, cfg: Config) -> None:
    from para_synth.vocalsound import download

    download(cfg.paths.vocalsound_dir.parent, source=args.source)


def cmd_transcribe(args, cfg: Config) -> None:
    from para_synth.asr import Qwen3ASR, transcribe_missing

    asr = Qwen3ASR(cfg.models.qwen3_asr_source())
    transcribe_missing(cfg.paths.raw_audio_dir, cfg.paths.raw_transcript_dir, asr,
                        language=cfg.asr.language, overwrite=args.overwrite)


def _take(rows, limit):
    """Cap a row stream at `limit`, staying a stream — the stages consume it in chunks."""
    return islice(rows, limit) if limit else rows


def _require_rows(rows, on_empty):
    """Fail fast on an empty stream without materialising it: peek one row and put it back."""
    it = iter(rows)
    try:
        first = next(it)
    except StopIteration:
        on_empty()
        sys.exit(1)
    return chain([first], it)


def _untagged_rows(args, cfg: Config):
    """The plain, untagged rows the pre-synthesis stages work on, honouring --limit.

    Same source as every other stage — `paths.manifest` when set, the raw transcript
    directory otherwise — but never overlaid with the tagged text, because `slots` and
    `tag-transcripts` exist to *produce* that. A manifest whose `text` already carries an
    inline tag simply has nothing for these two stages to do; one that doesn't (ViVoice and
    friends) gets tagged here and picks the result up in `_manifest_rows`.
    """
    from para_synth.dataset import build_manifest, iter_manifest_jsonl

    limit = getattr(args, "limit", None)
    if cfg.paths.manifest:
        # Take --limit off the stream. Slicing a materialised list would already have
        # parsed and stat'd every row behind it, so a 10-row sanity check on a
        # million-row manifest would cost the same as the full run.
        return _take(iter_manifest_jsonl(cfg.paths.manifest), limit)
    rows = iter(build_manifest(cfg.paths.raw_audio_dir, cfg.paths.raw_transcript_dir))
    return _take(rows, limit)


def cmd_slots(args, cfg: Config) -> None:
    from para_synth.pipeline import slots_batch

    _sharded(args, cfg, "slots", lambda shard: slots_batch(
        _untagged_rows(args, cfg), cfg, language=cfg.asr.language,
        force=args.force, shard=shard))


def cmd_tag_transcripts(args, cfg: Config) -> None:
    from para_synth.pipeline import tag_batch, tag_dry_run

    if args.dry_run:
        tag_dry_run(_untagged_rows(args, cfg), cfg)
        return
    # Tagging is HTTP to the vLLM server, not local GPU work, so it parallelises further
    # than the model stages do — the server batches the concurrent requests itself.
    _sharded(args, cfg, "tag-transcripts", lambda shard: tag_batch(
        _untagged_rows(args, cfg), cfg, force=args.overwrite, shard=shard))


def _manifest_rows(cfg: Config, tagged: bool = True):
    """Every row the pipeline can see, from whichever input source the config selects.

    `paths.manifest` wins when it's set: a corpus that ships its own JSONL manifest carries
    the transcript inside it, so there is no separate transcript directory to choose
    between. `tagged` then selects whether `tag_batch()`'s output is folded over that inline
    text — a manifest that arrived untagged has no tag anywhere else.
    """
    from para_synth.dataset import (
        build_manifest, iter_manifest_jsonl, iter_overlay_tagged_text,
    )

    if cfg.paths.manifest:
        rows = iter_manifest_jsonl(cfg.paths.manifest)
        return iter_overlay_tagged_text(rows, cfg.paths.tagged_transcript_dir) if tagged else rows
    transcript_dir = cfg.paths.tagged_transcript_dir if tagged else cfg.paths.raw_transcript_dir
    return iter(build_manifest(cfg.paths.raw_audio_dir, transcript_dir))


def cmd_build_manifest(args, cfg: Config) -> None:
    from para_synth.dataset import tagged_rows

    rows = list(_manifest_rows(cfg, tagged=args.tagged))
    if args.tagged or cfg.paths.manifest:
        rows = tagged_rows(rows)
        print(f"{len(rows)} rows carry an inline tag")


def cmd_export(args, cfg: Config) -> None:
    from para_synth.dataset import iter_jsonl, manifest_extras, write_manifest_jsonl

    src = cfg.paths.output_dir / "metadata_filtered.jsonl"
    rows = _require_rows(
        iter_jsonl(src),
        lambda: print(f"no rows in {src} — run `para-synth filter` first"),
    )

    # Only consulted for the columns this pipeline doesn't interpret (`lang`,
    # `dataset_name`, …); without an input manifest there are none to carry through.
    # The join needs a map keyed by arbitrary id, so something has to be held — but only
    # the columns this pipeline doesn't interpret, not the manifest rows themselves.
    extras = manifest_extras(cfg.paths.manifest) if cfg.paths.manifest else {}
    out = Path(args.out) if args.out else cfg.paths.output_dir / "manifest.jsonl"
    write_manifest_jsonl(out, rows, extras)


def _tagged_manifest(args, cfg: Config):
    """The tagged rows the synthesis stages operate on, honouring --limit."""
    from para_synth.dataset import iter_tagged_rows

    # Filter, then limit, then collect — so a --limit run reads only as far into the
    # manifest as it needs to find that many tagged rows.
    def _empty():
        if cfg.paths.manifest:
            print(f"no rows in {cfg.paths.manifest} carry an inline [tag] in their "
                f"`text`, and none had a tagged transcript in "
                f"{cfg.paths.tagged_transcript_dir} — run `para-synth slots` then "
                f"`para-synth tag-transcripts` first.")
        else:
            print("no tagged rows to synthesize — run `para-synth tag-transcripts` first")

    return _require_rows(_take(iter_tagged_rows(_manifest_rows(cfg)), args.limit), _empty)


def cmd_align(args, cfg: Config) -> None:
    from para_synth.pipeline import align_batch

    _sharded(args, cfg, "align", lambda shard: align_batch(
        _tagged_manifest(args, cfg), cfg, language=cfg.asr.language,
        force=args.force, shard=shard))


def _parse_shard(value: str) -> tuple[int, int]:
    """`"3/8"` -> `(3, 8)`."""
    try:
        index, count = (int(part) for part in value.split("/", 1))
    except ValueError:
        raise SystemExit(f"--shard must look like I/N (e.g. 3/8), got {value!r}")
    if not 0 <= index < count:
        raise SystemExit(f"--shard index must be in 0..{count - 1}, got {index}")
    return index, count


# Which artifact each shardable stage merges into when its workers finish.
SHARDED_STAGES = {
    "slots": "slots_path",
    "tag-transcripts": "tagged_path",
    "align": "align_path",
    "synth": "synth_path",
}
# The artifact each stage reads from the stage before it.
UPSTREAM_STAGE = {
    "tag-transcripts": "slots_path",
    "align": "tagged_path",
    "synth": "align_path",
}


def _run_workers(args, cfg: Config, n_workers: int, stage: str, extra: list[str] = ()) -> None:
    """Run `stage` as `n_workers` processes, then merge what they wrote.

    Separate processes rather than threads: the GPU stages each want their own CUDA
    context, and the GIL would serialise the numpy work anyway. Each worker owns a disjoint
    set of rows (`pipeline.row_shard`) and writes its own shard file, so nothing is shared
    but the read-only inputs — no locking, and a worker dying takes only its own shard down.
    """
    import os
    import signal
    import subprocess
    import time as _time

    import para_synth.pipeline as pl

    main_path = getattr(pl, SHARDED_STAGES[stage])(cfg)
    # Before any worker starts, while this is the only process touching them: rows a killed
    # earlier run left in shard files of this stage or the one it reads from.
    upstream = [getattr(pl, UPSTREAM_STAGE[stage])(cfg)] if stage in UPSTREAM_STAGE else []
    pl.absorb_leftover_shards(main_path, *upstream)

    base = [sys.executable, "-m", "para_synth.cli"]
    if args.config:
        base += ["--config", str(args.config)]
    base += [stage]
    if getattr(args, "force", False):
        base += ["--force"]
    if getattr(args, "overwrite", False):
        base += ["--overwrite"]
    if getattr(args, "limit", None):
        base += ["--limit", str(args.limit)]
    base += list(extra)

    print(f"{stage}: {n_workers} worker process(es)")
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    procs = []
    interrupted = False
    try:
        for i in range(n_workers):
            procs.append(subprocess.Popen(base + ["--shard", f"{i}/{n_workers}"], env=env))
    except KeyboardInterrupt:
        interrupted = True
        for cp in procs:
            try:
                cp.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    alive = list(procs)
    while alive:
        try:
            _time.sleep(0.5)
        except KeyboardInterrupt:
            interrupted = True
            for cp in procs:
                try:
                    cp.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
        alive = [cp for cp in alive if cp.poll() is None]

    total = pl.merge_shards(main_path, n_workers)
    print(f"\nmerged {n_workers} shard(s) -> {main_path} ({total} rows total)")
    if interrupted:
        print("interrupted by user — partial results merged, continuing to next stage")
        return
    failed = [i for i, p in enumerate(procs) if p.returncode != 0]
    if failed:
        raise SystemExit(
            f"{stage}: worker(s) {', '.join(map(str, failed))} exited non-zero. What they had "
            f"already finished is merged; re-run `{stage}` to pick up the rest."
        )


def _sharded(args, cfg: Config, stage: str, run_single, extra: list[str] = ()) -> None:
    """Dispatch a stage to workers, or run it here with the shard it was given."""
    workers = getattr(args, "workers", None)
    if workers and workers > 1:
        if args.shard:
            raise SystemExit("--workers and --shard are mutually exclusive")
        if stage == "tag-transcripts":
            cap = cfg.tagging.max_concurrent_requests
            if workers > cap:
                print(f"tag-transcripts: --workers {workers} clamped to "
                    f"tagging.max_concurrent_requests ({cap})")
                workers = cap
        _run_workers(args, cfg, workers, stage, extra)
        return
    run_single(_parse_shard(args.shard) if args.shard else None)


def cmd_synth(args, cfg: Config) -> None:
    from para_synth.pipeline import synthesize_batch

    _sharded(args, cfg, "synth", lambda shard: synthesize_batch(
        _tagged_manifest(args, cfg), cfg, force=args.force, shard=shard))


def cmd_filter(args, cfg: Config) -> None:
    from para_synth.pipeline import filter_batch

    filter_batch(cfg, force=args.force)


def cmd_run(args, cfg: Config) -> None:
    from para_synth.pipeline import (
        align_batch, filter_batch, filter_is_configured, slots_batch,
        synthesize_batch, tag_batch,
    )

    # _sharded(args, cfg, "slots", lambda shard: slots_batch(
    #     _untagged_rows(args, cfg), cfg, language=cfg.asr.language,
    #     force=args.force, shard=shard))
    _sharded(args, cfg, "tag-transcripts", lambda shard: tag_batch(
        _untagged_rows(args, cfg), cfg, force=args.overwrite, shard=shard))
    _sharded(args, cfg, "align", lambda shard: align_batch(
        _tagged_manifest(args, cfg), cfg, language=cfg.asr.language,
        force=args.force, shard=shard))
    _sharded(args, cfg, "synth", lambda shard: synthesize_batch(
        _tagged_manifest(args, cfg), cfg, force=args.force, shard=shard))
    if filter_is_configured(cfg):
        filter_batch(cfg, force=args.force)
    else:
        print("skipping the filter stage: quality.nisqa.enabled is false and "
            "quality.max_boundary_activity is null, so there is nothing to filter on")


def cmd_inspect(args, cfg: Config) -> None:
    import json

    meta_path = cfg.paths.output_dir / "metadata_synth.jsonl"
    if not meta_path.is_file():
        print(f"{meta_path} not found — run `para-synth run` first")
        sys.exit(1)
    rows = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line]
    rows.sort(key=lambda r: r["sim_converted"])
    for r in rows[: args.limit]:
        print(r["transcript"])
        print(f"tag={r['nv_tag']!r} vs_class={r['vs_class']!r} inserted@{r['splice_at_s']:.2f}s "
            f"({r['insert_stage']})")
        print(f"   sim_converted={r['sim_converted']:.3f} sim_raw_baseline={r['sim_raw_baseline']:.3f}")
        print(f"   source: {r['source_audio']}")
        print(f"   para:   {r['para_audio']}")
        print("—" * 60)


def _add_worker_args(p) -> None:
    """The two flags every shardable stage shares."""
    p.add_argument("--workers", type=int, default=None,
                help="run with N processes over disjoint rows, merged when they finish")
    p.add_argument("--shard", default=None, metavar="I/N",
                help="process only shard I of N (what --workers spawns; usable directly "
                        "to split a run across machines)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="para-synth", description=__doc__)
    p.add_argument("--config", default=None, help="path to a config YAML (default: configs/default.yaml)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check for known dependency landmines").set_defaults(func=cmd_doctor)

    dl = sub.add_parser("download-vocalsound", help="download VocalSound for offline use")
    dl.add_argument("--source", choices=["zenodo", "dropbox"], default="zenodo")
    dl.set_defaults(func=cmd_download_vocalsound)


    tr = sub.add_parser("transcribe", help="Qwen3-ASR any raw audio missing a transcript")
    tr.add_argument("--overwrite", action="store_true")
    tr.set_defaults(func=cmd_transcribe)

    sl = sub.add_parser("slots", help="stage 0a: find the pauses each recording offers -> stages/slots.jsonl")
    sl.add_argument("--limit", type=int, default=None, help="only process the first N rows (sanity-check)")
    sl.add_argument("--force", action="store_true", help="redo rows this stage has already done")
    _add_worker_args(sl)
    sl.set_defaults(func=cmd_slots)

    tag = sub.add_parser("tag-transcripts", help="stage 0b: LLM picks one pause and one [tag] per row")
    tag.add_argument("--limit", type=int, default=None, help="only process the first N rows (sanity-check)")
    tag.add_argument("--overwrite", action="store_true", help="re-tag rows already tagged")
    tag.add_argument("--dry-run", action="store_true",
                    help="print the request each row would send to the vLLM server, send nothing")
    _add_worker_args(tag)
    tag.set_defaults(func=cmd_tag_transcripts)

    mf = sub.add_parser("build-manifest", help="preview the audio<->transcript pairing")
    mf.add_argument("--tagged", action="store_true", help="use data/tagged/transcripts instead of data/raw/transcripts")
    mf.set_defaults(func=cmd_build_manifest)

    ex = sub.add_parser("export", help="write the rows that passed the filter as a JSONL manifest")
    ex.add_argument("--out", default=None, help="output path (default: <output_dir>/manifest.jsonl)")
    ex.set_defaults(func=cmd_export)

    # The synthesis stages, in order. Each one persists what it produced and skips rows it
    # has already done, so they can be run individually and re-run cheaply; `run` chains
    # all three. See "Staged execution" in docs/PIPELINE.md.
    for name, help_text, func, takes_limit in (
        ("align", "stage 1: find each transcript tag's insertion time -> stages/align.jsonl", cmd_align, True),
        ("synth", "stage 2: convert + splice each row -> metadata_synth.jsonl", cmd_synth, True),
        # `filter` reads metadata_synth.jsonl rather than the manifest, so it has no --limit:
        # what it covers is whatever `synth` has produced so far.
        ("filter", "stage 3: quality-check the finished recordings -> metadata_filtered.jsonl", cmd_filter, False),
        ("run", "run all three synthesis stages over tagged rows", cmd_run, True),
    ):
        sp = sub.add_parser(name, help=help_text)
        if takes_limit:
            sp.add_argument("--limit", type=int, default=None, help="only process the first N rows (sanity-check)")
        sp.add_argument("--force", action="store_true", help="redo rows this stage has already done")
        if name in SHARDED_STAGES or name == "run":
            _add_worker_args(sp)
        sp.set_defaults(func=func)

    insp = sub.add_parser("inspect", help="print the worst-scoring rows from the last run")
    insp.add_argument("--limit", type=int, default=5)
    insp.set_defaults(func=cmd_inspect)

    return p


def _load_dotenv() -> None:
    """Read repo-root .env into the environment, without adding a dependency.

    Nothing in the pipeline needs an API key any more — tagging talks to a vLLM server named
    in the config, and every model besides is local. This stays because `scripts/prepare.sh`
    still creates .env, and a HF_TOKEN or an HF_HOME set there is the ordinary way to point
    the model downloads somewhere. Values already in the environment win, so an explicit
    export still overrides the file.
    """
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    args.func(args, cfg)


if __name__ == "__main__":
    main()
