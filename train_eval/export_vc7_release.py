"""Write the text-only release of VC7 (no audio) to data/:

  data/vivoice_rows.jsonl  one line per VC7 row: the source viVoice row to download
                           {"id", "text", "duration", "tagged_text"}; feed it to
                           process/scripts/fetch_vivoice_rows.py --export. tagged_text is the
                           pipeline's one-tag transcript, before host sounds were tagged
  data/vc7_recipe.jsonl    one line per VC7 row: how the row was made
                           {"id", "split", "class", "text_vc7", "text_vc7raw", "vs_clip", "clip_source",
                            "splice_at_s", "source_duration_s", "vc7_duration_s", "vc7raw_duration_s"}

Run with the Para conda env after vc7_build.py split:

    python export_vc7_release.py
"""
import json
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OMNI = REPO / "para_tts" / "omnivoice"
VP = REPO / "vivoice_para"
POOL = Path("C:/Users/Admin/Documents/Code/Para/data/vocalsound/vocalsound_all.jsonl")
OUT = REPO / "data"
META = [VP / "output_vocalsound" / "metadata_synth.jsonl", VP / "output_breathing" / "metadata_synth.jsonl"]


def jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def row_id(omni_id):
    return omni_id.removeprefix("vivoice_")


def main():
    text = {}
    for r in jsonl(VP / "manifest.jsonl"):
        folder, stem = Path(r["audio"]).parent.name, Path(r["audio"]).stem
        text[f"{folder}__{stem}"] = r["text"]
    length = {r["id"]: r["length_s"] for r in jsonl(VP / "match_report.jsonl") if r["status"] == "matched"}
    meta = {r["id"]: r for p in META for r in jsonl(p)}
    source = {Path(r["audio"]).name: r["source"] for r in jsonl(POOL)}

    raw = {}
    for split in ("train", "dev"):
        for r in jsonl(OMNI / "vc7raw" / f"{split}.jsonl"):
            raw[row_id(r["id"])] = r
    rows, recipe = [], []
    for split in ("train", "dev"):
        for r in jsonl(OMNI / "vc7" / f"{split}.jsonl"):
            rid = row_id(r["id"])
            m, w = meta[rid], raw[rid]
            rows.append({"id": rid, "text": text[rid], "duration": length[rid], "tagged_text": m["transcript"]})
            recipe.append({"id": rid, "split": split, "class": m["vs_class"], "text_vc7": r["text"],
                           "text_vc7raw": w["text"], "vs_clip": m["vs_clip"], "clip_source": source[m["vs_clip"]],
                           "splice_at_s": round(m["splice_at_s"], 3), "source_duration_s": length[rid],
                           "vc7_duration_s": round(sf.info(r["audio_path"]).duration, 3),
                           "vc7raw_duration_s": round(sf.info(w["audio_path"]).duration, 3)})
    OUT.mkdir(exist_ok=True)
    for name, data in (("vivoice_rows.jsonl", rows), ("vc7_recipe.jsonl", recipe)):
        with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "rows ->", OUT)


if __name__ == "__main__":
    main()
