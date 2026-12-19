"""Training manifests for OmniVoice (LoRA) and CosyVoice 2 from a Para synth output, or from existing
OmniVoice manifests.

--synth: reads Para's synth output (metadata_synth.jsonl: para_audio + transcript with one tag) and holds out
--dev rows, drawn with a fixed seed, as the dev set both models stop on. Writes, under omnivoice/<set> and
cosyvoice/data/<set> (no <set> for the default: the VocalSound-only subset):

  omnivoice[/<set>]/{train,dev}.jsonl        OmniVoice input JSONL (id, audio_path, text, language_id)
  cosyvoice/data[/<set>]/{train,dev}/        Kaldi-style dirs for CosyVoice's recipe: wav.scp, text, utt2spk,
                                             spk2utt (one speaker per utterance: viVoice has no speaker
                                             labels, and CosyVoice 2's LLM does not use the speaker embedding)

--tags (with --synth): of the same train/dev split, keep only --per_tag train rows and --dev_per_tag dev rows
of each of these tags.

--rows FILE...: OmniVoice JSONL rows instead of a synth output (rows that passed the tag position
check, the host speech's own sounds tagged), split as --synth's.

--omnivoice DIR: takes DIR/{train,dev}.jsonl (OmniVoice JSONL, splits as they are) and writes only the
CosyVoice dirs; OmniVoice trains on DIR's own tokens.

    python prepare.py                                          # VocalSound-only subset, 400 dev rows
    python prepare.py --set breathing --dev 67 \\
        --synth D:/Code/Datascience/vivoice_para/output_breathing/metadata_synth.jsonl
    python prepare.py --set raw --rows omnivoice/raw_vs_import/train.jsonl omnivoice/raw_breath_import/train.jsonl
"""
import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYNTH = Path("D:/Code/Datascience/vivoice_para/output_vocalsound/metadata_synth.jsonl")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", type=Path, default=SYNTH)
    ap.add_argument("--omnivoice", type=Path, help="existing OmniVoice manifests {train,dev}.jsonl, instead of --synth")
    ap.add_argument("--rows", type=Path, nargs="+", help="OmniVoice JSONL rows to split as --synth's (para_import.py output)")
    ap.add_argument("--set", default="", help="subfolder for these rows (default: none, the VocalSound subset)")
    ap.add_argument("--dev", type=int, default=400, help="rows held out for early stopping")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tags", nargs="+", help="keep only rows with these tags (--synth)")
    ap.add_argument("--per_tag", type=int, default=400, help="--tags: train rows of each tag")
    ap.add_argument("--dev_per_tag", type=int, default=50, help="--tags: dev rows of each tag")
    args = ap.parse_args()

    if args.omnivoice:
        splits = {split: [{"id": r["id"], "audio_path": r["audio_path"], "text": r["text"], "language_id": "vi"}
                          for r in read_jsonl(args.omnivoice / f"{split}.jsonl")] for split in ("dev", "train")}
    else:
        if args.rows:
            rows = [r for path in args.rows for r in read_jsonl(path)]
        else:
            rows = [{"id": r["id"], "audio_path": Path(r["para_audio"]).as_posix(), "text": r["transcript"],
                     "language_id": "vi"} for r in read_jsonl(args.synth)]
        rows.sort(key=lambda r: r["id"])
        random.Random(args.seed).shuffle(rows)
        splits = {"dev": rows[:args.dev], "train": rows[args.dev:]}
        if args.tags:  # rows are shuffled: the first n of a tag are a random draw
            quota = {"dev": args.dev_per_tag, "train": args.per_tag}
            tag = lambda r: re.search(r"\[([^\]]+)\]", r["text"]).group(1)  # noqa: E731
            splits = {split: [r for t in args.tags for r in [r for r in rs if tag(r) == t][:quota[split]]]
                      for split, rs in splits.items()}

    for split, rs in splits.items():
        if not args.omnivoice:
            omni = HERE / "omnivoice" / args.set
            omni.mkdir(parents=True, exist_ok=True)
            with (omni / f"{split}.jsonl").open("w", encoding="utf-8") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        kaldi = HERE / "cosyvoice" / "data" / args.set / split
        kaldi.mkdir(parents=True, exist_ok=True)
        files = {name: (kaldi / name).open("w", encoding="utf-8", newline="\n")
                 for name in ("wav.scp", "text", "utt2spk", "spk2utt")}
        for r in rs:
            files["wav.scp"].write(f"{r['id']} {r['audio_path']}\n")
            files["text"].write(f"{r['id']} {r['text']}\n")
            files["utt2spk"].write(f"{r['id']} {r['id']}\n")
            files["spk2utt"].write(f"{r['id']} {r['id']}\n")
        for f in files.values():
            f.close()
        print(f"{split}: {len(rs)} rows")


if __name__ == "__main__":
    main()
