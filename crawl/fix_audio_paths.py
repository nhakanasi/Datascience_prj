"""Point the "audio" field of a VocalSound-format JSONL at where the clips really are.

Each row's audio becomes <audio-dir>/<file name>, as an absolute path; rows without "audio" (rejected
events in a QC file) are kept as they are. Every referenced clip must exist, or nothing is written.
The JSONL is rewritten in place, after its original is saved once as <name>.bak.

    python fix_audio_paths.py fsd50k_vocalsound/fsd50k.jsonl
    python fix_audio_paths.py fsd50k_vocalsound/fsd50k.jsonl --audio-dir /path/to/datasets/VocalSound/audio
    python fix_audio_paths.py fsd50k_vocalsound/qc_fsd50k.jsonl
"""
import argparse
import json
import shutil
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--audio-dir", type=Path, help="directory holding the clips (default: audio_16k/ next to the JSONL)")
    args = ap.parse_args()

    audio_dir = (args.audio_dir or args.jsonl.parent / "audio_16k").resolve()
    rows = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = []
    for row in rows:
        if "audio" in row:
            # The old path may be relative or come from another OS; only its file name is kept.
            name = PureWindowsPath(row["audio"]).name if "\\" in row["audio"] else PurePosixPath(row["audio"]).name
            path = audio_dir / name
            if not path.is_file():
                missing.append(str(path))
            row["audio"] = path.as_posix()
    if missing:
        sys.exit(f"{len(missing)} clip(s) not found, nothing written; e.g. {missing[0]}")

    backup = args.jsonl.with_name(args.jsonl.name + ".bak")
    if not backup.exists():
        shutil.copy2(args.jsonl, backup)
    tmp = args.jsonl.with_name(args.jsonl.name + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(args.jsonl)
    n = sum("audio" in row for row in rows)
    print(f"{args.jsonl}: {n} audio path(s) now under {audio_dir} (original kept as {backup.name})")


if __name__ == "__main__":
    main()
