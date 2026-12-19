#!/usr/bin/env python
"""Rebuild server rows from a public copy of viVoice, under the server's own row ids,
downloading only the audio that is actually needed.

Rows come from one of
  --omnivoice   an OmniVoice training manifest ({"id", "audio_path", "text", "language_id"},
                the [tag] inline in text), whose ids are the server's row ids;
  --tagged-dir  the server's tagged transcripts (data/tagged/transcripts/<id>.txt);
  In both, the [tag] is removed to get back the original transcript. Or
  --export      the text-only jsonl scripts/export_row_text.py writes, which also carries each
                server recording's duration.

The public side is a viVoice release: parquet shards on disk, or a Hugging Face dataset read
remotely with --hf (e.g. vlinhd11/viVoice-v1-eval, or the gated capleaf/viVoice with an
HF_TOKEN whose account has access). It is read in two passes: first only the text column of
every row group (a few KB each), then the audio of just the row groups holding a match — so
a remote corpus is never downloaded whole unless most of it matches.

A public clip is a candidate for a row when its transcript is the row's, compared case-,
space- and punctuation-blind. Candidates are then checked against what the server knows:
with --export, the length must be within --tolerance seconds; with --align (default
data/work/stages/align.jsonl when it exists), the clip must be longer than the row's splice
time, since the stage files' times are positions in the server's recording. One candidate
left is a match; several identical-length copies of one clip count as one; anything else is
reported as ambiguous rather than guessed.

Each match is written as <out>/audio/<folder>/<stem>.wav for server id <folder>__<stem>, so
the pipeline derives exactly that id and the copied stage files apply unchanged. Also:
  <out>/manifest.jsonl      {"audio", "text"} per match — set paths.manifest to it
  <out>/tagged/<id>.txt     the tagged transcript — set paths.tagged_transcript_dir to it
  <out>/match_report.jsonl  per row: matched, or why not

    python scripts/fetch_vivoice_rows.py --tagged-dir server_tagged/ --hf vlinhd11/viVoice-v1-eval \\
        --out D:/Code/Datascience/vivoice_eval
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

TAG_RE = re.compile(r"\[[^\[\]]+\]")


def text_key(text: str) -> str:
    """NFC, lowercase, letters and digits only: what two copies of one transcript share."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFC", str(text)).lower())


def _from_tagged(row_id: str, tagged: str) -> dict:
    tagged = tagged.strip()
    return {"id": row_id, "text": re.sub(r"\s+", " ", TAG_RE.sub(" ", tagged)).strip(),
            "tagged_text": tagged, "duration": None}


def load_rows(a) -> list[dict]:
    if a.export:
        return [json.loads(l) for l in open(a.export, encoding="utf-8") if l.strip()]
    if a.omnivoice:
        return [_from_tagged(r["id"], r["text"]) for r in map(json.loads, open(a.omnivoice, encoding="utf-8"))]
    return [_from_tagged(f.stem, f.read_text(encoding="utf-8")) for f in sorted(Path(a.tagged_dir).glob("*.txt"))]


class Shards:
    """Parquet shards on disk or in Hugging Face dataset repos, opened one handle per call.

    Each shard's text column is cached as a TSV under `index_dir` (key, row group, row) the
    first time it is read, so a corpus is scanned once — a re-run, or a run killed half way
    through the 354 shards of the full viVoice, picks up from the cache.
    """

    def __init__(self, local: list[Path], repos: list[str], pattern: str, index_dir: Path):
        self.fs = None
        self.where: dict[str, Path] = {}  # shard name -> its cached text index
        for p in local:
            self.where[str(p)] = index_dir / "local" / f"{p.stem}.tsv"
        if repos:
            from huggingface_hub import HfFileSystem

            self.fs = HfFileSystem()
        for repo in repos:
            listing = self.fs.glob(f"datasets/{repo}/**/*.parquet")
            names = sorted(n for n in listing if fnmatch.fnmatch(n.split(f"datasets/{repo}/", 1)[1], pattern))
            if not names:
                raise SystemExit(f"no shards matching {pattern!r} in {repo}")
            for n in names:
                self.where[n] = index_dir / repo.replace("/", "__") / f"{Path(n).stem}.tsv"
        if not self.where:
            raise SystemExit("no parquet shards found")
        self.names = list(self.where)

    def open(self, name: str):
        return self.fs.open(name, "rb", block_size=1 << 20) if name.startswith("datasets/") else open(name, "rb")

    def text_index(self, name: str) -> Path:
        """The shard's cached (key, row group, row) TSV, built on first use."""
        cache = self.where[name]
        if not cache.is_file():
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".part")
            with self.open(name) as f, open(tmp, "w", encoding="utf-8") as out:
                pf = pq.ParquetFile(f)
                for g in range(pf.metadata.num_row_groups):
                    for i, text in enumerate(pf.read_row_group(g, columns=["text"]).column("text").to_pylist()):
                        out.write(f"{text_key(text)}\t{g}\t{i}\n")
            tmp.replace(cache)
        return cache


def scan_text(shards: Shards, name: str, wanted: set[str]) -> list[tuple[str, int, int, str]]:
    """(shard, row group, row in group, key) for every public row whose transcript is wanted."""
    hits = []
    with open(shards.text_index(name), encoding="utf-8") as f:
        for line in f:
            k, g, i = line.rstrip("\n").split("\t")
            if k in wanted:
                hits.append((name, int(g), int(i), k))
    return hits


def fetch_audio(shards: Shards, name: str, groups: dict[int, list[int]], cand_dir: Path) -> list[tuple]:
    """Write the wanted rows' audio as candidate files; return (shard, group, row, file, length).

    A row group whose candidates are all on disk from an earlier, interrupted run is not read
    again; each file is written whole under a temporary name first, so a file that exists is
    complete.
    """
    out = []
    with shards.open(name) as f:
        pf = None
        for g, rows in groups.items():
            cands = {i: cand_dir / f"{Path(name).stem}_{g}_{i}.wav" for i in rows}
            if all(c.is_file() for c in cands.values()):
                out += [(name, g, i, c, sf.info(str(c)).duration) for i, c in cands.items()]
                continue
            pf = pf or pq.ParquetFile(f)
            audio = pf.read_row_group(g, columns=["audio"]).column("audio")
            for i, cand in cands.items():
                data = audio[i].as_py()["bytes"]
                tmp = cand.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(cand)
                out.append((name, g, i, cand, sf.info(io.BytesIO(data)).duration))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--tagged-dir", type=Path, help="the server's tagged transcripts, <id>.txt")
    src.add_argument("--export", type=Path, help="jsonl from scripts/export_row_text.py")
    src.add_argument("--omnivoice", type=Path,
                     help="an OmniVoice training manifest ({\"id\", \"text\"} with the [tag] in text)")
    ap.add_argument("parquet", nargs="*", type=Path, help="public viVoice parquet shards on disk")
    ap.add_argument("--hf", action="append", default=[],
                    help="read shards remotely from this Hugging Face dataset repo (repeatable)")
    ap.add_argument("--hf-pattern", default="data/*.parquet", help="shards to read from --hf (glob)")
    ap.add_argument("--pool", type=Path, default=Path("data/vocalsound/vocalsound_all.jsonl"),
                    help="clip index; rows whose tag has no clip in it are dropped (skipped when missing)")
    ap.add_argument("--align", type=Path, default=Path("data/work/stages/align.jsonl"),
                    help="stage file with each row's splice time (skipped when missing)")
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="largest length difference accepted with --export, seconds")
    ap.add_argument("--index-dir", type=Path, default=Path("data/vivoice_text_index"),
                    help="cache of each shard's text column (default data/vivoice_text_index)")
    ap.add_argument("--index-only", action="store_true",
                    help="only build the text index of the given shards, then stop")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8, help="shards read in parallel")
    a = ap.parse_args()
    if not (a.parquet or a.hf):
        ap.error("give parquet shards on disk or --hf <repo>")
    shards = Shards(a.parquet, a.hf, a.hf_pattern, a.index_dir)
    if a.index_only:
        done = 0
        with ThreadPoolExecutor(a.workers) as pool:
            for _ in pool.map(shards.text_index, shards.names):
                done += 1
                if done % 10 == 0 or done == len(shards.names):
                    print(f"   text index: {done}/{len(shards.names)} shards", flush=True)
        print(f"text index of {len(shards.names)} shard(s) -> {a.index_dir}")
        return
    if not (a.tagged_dir or a.export or a.omnivoice) or a.out is None:
        ap.error("--tagged-dir, --export or --omnivoice, and --out, are required unless --index-only")

    rows = load_rows(a)
    if a.pool and a.pool.is_file():
        # A row whose tag has no clip to insert can't be synthesized, so its audio isn't worth fetching.
        have = {str(r["answer"]).replace(" ", "").lower() for r in map(json.loads, open(a.pool, encoding="utf-8"))}
        dropped = Counter(t for r in rows for t in TAG_RE.findall(r.get("tagged_text") or "")
                          if t.strip("[]").lower() not in have)
        rows = [r for r in rows
                if all(t.strip("[]").lower() in have for t in TAG_RE.findall(r.get("tagged_text") or ""))]
        if dropped:
            print(f"dropped rows whose tag has no clip in {a.pool}: {dict(dropped)}")
    by_key = defaultdict(list)
    for r in rows:
        by_key[text_key(r["text"])].append(r)
    splice = {}
    if a.align and a.align.is_file():
        splice = {r["id"]: r["insert_at_s"] for r in map(json.loads, open(a.align, encoding="utf-8"))
                  if r.get("insert_at_s") is not None}
    print(f"{len(rows)} rows, {len(by_key)} distinct transcripts; splice times for {len(splice)}")

    wanted = set(by_key)
    with ThreadPoolExecutor(a.workers) as pool:
        hits = [h for part in pool.map(lambda n: scan_text(shards, n, wanted), shards.names) for h in part]
    print(f"pass 1: {len(hits)} public clips carry a wanted transcript, in {len(shards.names)} shard(s)")

    need = defaultdict(lambda: defaultdict(list))
    for name, g, i, _ in hits:
        need[name][g].append(i)
    cand_dir = a.out / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    fetched = []
    with ThreadPoolExecutor(a.workers) as pool:
        for k, part in enumerate(pool.map(lambda n: fetch_audio(shards, n, need[n], cand_dir), need), 1):
            fetched += part
            if k % 10 == 0 or k == len(need):
                print(f"   audio: {k}/{len(need)} shards, {len(fetched)} clips", flush=True)
    length = {(n, g, i): (f, d) for n, g, i, f, d in fetched}
    print(f"pass 2: fetched audio for {len(fetched)} candidate clips")

    candidates = defaultdict(list)
    for name, g, i, k in hits:
        candidates[k].append(length[(name, g, i)])

    decided = []  # (row, report entry, chosen candidate file or None)
    for r in rows:
        rid, cands = r["id"], candidates.get(text_key(r["text"]), [])
        fits = cands
        if r.get("duration") is not None:
            fits = [c for c in fits if abs(c[1] - r["duration"]) <= a.tolerance]
        if rid in splice:
            fits = [c for c in fits if c[1] > splice[rid]]
        lengths = {round(c[1], 3) for c in fits}
        cand = None
        if not cands:
            result = {"status": "text_not_found"}
        elif not fits:
            result = {"status": "no_clip_fits", "lengths": sorted(round(c[1], 3) for c in cands),
                      "server_duration": r.get("duration"), "splice_at_s": splice.get(rid)}
        elif len(lengths) > 1:
            result = {"status": "ambiguous", "lengths": sorted(lengths)}
        else:
            cand = min(fits, key=lambda c: abs(c[1] - (r.get("duration") or c[1])))
            result = {"status": "matched", "length_s": round(cand[1], 3)}
        decided.append((r, result, cand[0] if cand else None))

    # A candidate file used by one row is moved, not copied, so the clips are never on disk twice.
    uses = Counter(f for _, _, f in decided if f is not None)
    audio_root, tagged_dir = a.out / "audio", a.out / "tagged"
    tagged_dir.mkdir(parents=True, exist_ok=True)
    status = Counter()
    with open(a.out / "manifest.jsonl", "w", encoding="utf-8") as man, \
         open(a.out / "match_report.jsonl", "w", encoding="utf-8") as rep:
        for r, result, src_file in decided:
            rid = r["id"]
            if src_file is not None:
                folder, stem = rid.split("__", 1)
                target = audio_root / folder / f"{stem}.wav"
                target.parent.mkdir(parents=True, exist_ok=True)
                uses[src_file] -= 1
                (shutil.move if uses[src_file] == 0 else shutil.copyfile)(src_file, target)
                man.write(json.dumps({"audio": f"audio/{folder}/{stem}.wav", "text": r["text"]},
                                     ensure_ascii=False) + "\n")
                if r.get("tagged_text"):
                    (tagged_dir / f"{rid}.txt").write_text(r["tagged_text"], encoding="utf-8")
            status[result["status"]] += 1
            rep.write(json.dumps({"id": rid, **result}, ensure_ascii=False) + "\n")
    shutil.rmtree(cand_dir, ignore_errors=True)

    print(f"\n{len(rows)} rows: " + ", ".join(f"{k} {v}" for k, v in status.most_common()))
    print(f"manifest: {a.out / 'manifest.jsonl'}   tagged: {tagged_dir}   report: {a.out / 'match_report.jsonl'}")


if __name__ == "__main__":
    main()
