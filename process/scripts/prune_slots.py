#!/usr/bin/env python
"""Drop the rows of stages/slots.jsonl that have no candidate position.

A row with `"candidates": []` counts as measured, so `para-synth slots` skips it on every
later run. That is right when VAD and the aligner really found no pause between two words,
and wrong when the row came out empty because the aligner was unavailable. Removing those
rows makes the next plain `para-synth slots` (no --force) measure exactly them again, while
every row that has candidates is kept as it is.

Shard files a killed worker run left next to the artifact (slots.shard-I-of-N.jsonl) are
pruned the same way. Each file that changes is first copied to `<name>.bak`, and the new
version replaces it atomically. Unreadable (torn) lines are dropped and counted.

    python scripts/prune_slots.py --config configs/server.yaml --dry-run
    python scripts/prune_slots.py --config configs/server.yaml
    python scripts/prune_slots.py data/work/stages/slots.jsonl      # a file named directly
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def prune(path: Path, dry_run: bool) -> tuple[int, int, int]:
    """(rows kept, rows without candidates removed, unreadable lines dropped) for one file."""
    kept_lines: list[str] = []
    removed = torn = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                torn += 1
                continue
            if row.get("candidates"):
                kept_lines.append(line if line.endswith("\n") else line + "\n")
            else:
                removed += 1

    if not dry_run and (removed or torn):
        shutil.copy2(path, path.with_name(path.name + ".bak"))
        tmp = path.with_name(path.name + ".pruning")
        with open(tmp, "w", encoding="utf-8") as out:
            out.writelines(kept_lines)
        os.replace(tmp, path)
    return len(kept_lines), removed, torn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", type=Path, default=None,
                    help="slots.jsonl to prune (default: <paths.stage_dir>/slots.jsonl from the config)")
    ap.add_argument("--config", default=None, help="config yaml (default: configs/default.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="report what would be removed, change nothing")
    a = ap.parse_args()

    if a.path is None:
        from para_synth.config import load_config

        cfg = load_config(a.config) if a.config else load_config()
        main_path = cfg.paths.stage_dir / "slots.jsonl"
    else:
        main_path = a.path
    shards = sorted(main_path.parent.glob(f"{main_path.stem}.shard-*-of-*{main_path.suffix}"))
    files = [p for p in [main_path, *shards] if p.is_file()]
    if not files:
        raise SystemExit(f"no slots file at {main_path}")

    total_kept = total_removed = 0
    for path in files:
        kept, removed, torn = prune(path, a.dry_run)
        total_kept += kept
        total_removed += removed
        extra = f", {torn} unreadable line(s) dropped" if torn else ""
        print(f"{path}: kept {kept}, removed {removed} without candidates{extra}")

    if a.dry_run:
        print(f"\n(dry run) would remove {total_removed} row(s), keep {total_kept}")
    elif total_removed:
        print(f"\nremoved {total_removed} row(s), kept {total_kept}; originals saved as *.bak")
        print("re-measure them with a plain `para-synth slots` (no --force)")
    else:
        print("\nnothing to remove")


if __name__ == "__main__":
    main()
