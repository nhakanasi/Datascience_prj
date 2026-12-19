#!/usr/bin/env python
"""Export the text side of the rows the stage files describe — no audio — so they can be
rebuilt off the server against a public copy of the corpus.

For every row id in a stage artifact (default `stages/align.jsonl`), writes one JSON line:

    {"id", "text", "tagged_text", "duration", "samplerate"}

`text` is the manifest's transcript, `tagged_text` the tagged transcript `tag-transcripts`
wrote (data/tagged/transcripts/<id>.txt; null when there is none), and `duration` the source
recording's length from its file header. Duration is what lets
scripts/fetch_vivoice_rows.py tell repeated sentences apart and refuse a public clip cut
differently from the server's, whose splice times would then not fit it.

    python scripts/export_row_text.py --config configs/server.yaml --out vivoice_rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from para_synth.config import load_config  # noqa: E402
from para_synth.dataset import iter_jsonl, iter_manifest_jsonl  # noqa: E402


def header(path: Path) -> tuple[float | None, int | None]:
    try:
        info = sf.info(str(path))
        return round(info.duration, 4), info.samplerate
    except Exception:
        return None, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config yaml (default: configs/default.yaml)")
    ap.add_argument("--out", type=Path, required=True, help="jsonl to write")
    ap.add_argument("--ids-from", type=Path, default=None,
                    help="stage artifact whose row ids to export (default: <stage_dir>/align.jsonl)")
    ap.add_argument("--workers", type=int, default=32, help="threads reading file headers")
    a = ap.parse_args()

    cfg = load_config(a.config) if a.config else load_config()
    if not cfg.paths.manifest:
        raise SystemExit("paths.manifest is not set — this exports manifest rows")
    ids_from = a.ids_from or cfg.paths.stage_dir / "align.jsonl"
    want = {r["id"] for r in iter_jsonl(ids_from) if "id" in r}
    if not want:
        raise SystemExit(f"no row ids in {ids_from}")

    rows = [r for r in iter_manifest_jsonl(cfg.paths.manifest) if r.id in want]
    with ThreadPoolExecutor(a.workers) as pool:
        headers = list(pool.map(header, (r.audio_filepath for r in rows)))

    tagged_dir = cfg.paths.tagged_transcript_dir
    n_tagged = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r, (dur, sr) in zip(rows, headers):
            tagged_file = tagged_dir / f"{r.id}.txt"
            tagged = tagged_file.read_text(encoding="utf-8") if tagged_file.is_file() else None
            n_tagged += tagged is not None
            f.write(json.dumps({"id": r.id, "text": r.text, "tagged_text": tagged,
                                "duration": dur, "samplerate": sr}, ensure_ascii=False) + "\n")

    print(f"{len(rows)}/{len(want)} ids of {ids_from} found in {cfg.paths.manifest}; "
          f"{n_tagged} with a tagged transcript -> {a.out}")


if __name__ == "__main__":
    main()
