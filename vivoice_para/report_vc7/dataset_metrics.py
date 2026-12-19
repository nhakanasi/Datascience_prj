"""Dataset measures of VC7 for the report (copy of report/dataset_metrics.py, adapted to VC7's seven classes).

    headers (every row, para env): source and row durations from the file headers -> the inserted span (sound plus
        the silence added around it) per class, and the speaking rate (syllables per second of the source).
    audio (a stratified random sample, --per_class rows per inserted class, VLSP's OmniVoice venv, run from the VLSP
        folder): on the finished row and on its source recording, DNSMOS P.835 (torchmetrics, not personalized) and
        the Zipformer ASR transcript (the task's ASR, as track_a.py official); on the row, the SNR (90th over 10th
        percentile of 20 ms frame RMS) and the loudest 50 ms frame of the inserted span relative to the speech level
        (90th percentile of 50 ms frame levels of the row).
    summary (para env): tables -> dataset_metrics.md

    <para python> dataset_metrics.py headers
    cd <VLSP>; .venv-omnivoice/Scripts/python.exe <this file> audio
    <para python> dataset_metrics.py summary
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
VP = HERE.parent
OMNI = Path("D:/Code/Datascience/para_tts/omnivoice/vc7")
ZIPFORMER = Path("C:/Users/Admin/Documents/Code/VLSP/ckpt/zipformer_vi_dl/sherpa-onnx-zipformer-vi-2025-04-20")
TAG_RE = re.compile(r"\[([a-z]+)\]")
CLASSES = ["breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]


def norm(text):
    """As VLSP's omnivoice_eval.norm: tags and punctuation removed, lower-case NFC, single spaces."""
    text = unicodedata.normalize("NFC", TAG_RE.sub(" ", text).lower())
    return " ".join("".join(c if unicodedata.category(c)[0] in "LN" else " " for c in text).split())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_rows():
    meta = {}
    for v in ("vocalsound", "breathing"):
        for r in read_jsonl(VP / f"output_{v}" / "metadata_synth.jsonl"):
            meta[r["id"]] = r
    rows = []
    for split in ("train", "dev"):
        for r in read_jsonl(OMNI / f"{split}.jsonl"):
            rid = r["id"].removeprefix("vivoice_")
            m = meta[rid]
            rows.append({"id": rid, "split": split, "tag": m["vs_class"], "text": r["text"],
                         "row_audio": r["audio_path"], "source_audio": m["source_audio"],
                         "splice_s": m["splice_at_s"]})
    return rows


def headers(args):
    out = []
    for k, r in enumerate(load_rows()):
        row_s, src_s = sf.info(r["row_audio"]).duration, sf.info(r["source_audio"]).duration
        out.append({"id": r["id"], "tag": r["tag"], "row_s": round(row_s, 3), "source_s": round(src_s, 3),
                    "insert_s": round(row_s - src_s, 3), "syllables": len(norm(r["text"]).split())})
        if (k + 1) % 5000 == 0:
            print(k + 1, flush=True)
    (HERE / "headers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    print(len(out), "rows -> headers.jsonl")


def frame_levels(x, sr, frame_s):
    n = int(frame_s * sr)
    f = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-8)


def audio(args):
    import psutil
    import sherpa_onnx
    import torch
    import torchaudio
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    asr = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(ZIPFORMER / "encoder-epoch-12-avg-8.onnx"), decoder=str(ZIPFORMER / "decoder-epoch-12-avg-8.onnx"),
        joiner=str(ZIPFORMER / "joiner-epoch-12-avg-8.onnx"), tokens=str(ZIPFORMER / "tokens.txt"), num_threads=2,
        sample_rate=16000, feature_dim=80, decoding_method="greedy_search")
    heads = {h["id"]: h for h in read_jsonl(HERE / "headers.jsonl")}
    rows = load_rows()
    rng = random.Random(args.seed)
    sample = []
    for c in CLASSES:
        cs = [r for r in rows if r["tag"] == c]
        sample += rng.sample(cs, min(args.per_class, len(cs)))
    path = HERE / "audio_metrics.jsonl"
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()

    def measure(p):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        x16 = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000)
        s = asr.create_stream()
        s.accept_waveform(16000, x16.numpy())
        asr.decode_stream(s)
        _, sig, bak, ovr = (float(v) for v in dnsmos(x16, 16000, personalized=False, device="cpu", num_threads=2))
        return x, sr, {"asr": s.result.text, "ovrl": round(ovr, 3), "sig": round(sig, 3), "bak": round(bak, 3)}

    with path.open("a", encoding="utf-8") as fh:
        for k, r in enumerate(sample):
            if r["id"] in done:
                continue
            x, sr, row = measure(r["row_audio"])
            _, _, src = measure(r["source_audio"])
            lv20 = frame_levels(x, sr, 0.02)
            snr = float(np.percentile(lv20, 90) - np.percentile(lv20, 10))
            lv50 = frame_levels(x, sr, 0.05)
            speech = float(np.percentile(lv50, 90))
            a = int(r["splice_s"] / 0.05)
            b = int((r["splice_s"] + heads[r["id"]]["insert_s"]) / 0.05)
            peak = float(lv50[a:b].max() - speech) if b > a else None
            fh.write(json.dumps({"id": r["id"], "tag": r["tag"], "ref": norm(r["text"]), "row": row, "source": src,
                                 "snr_db": round(snr, 2), "insert_peak_db": None if peak is None else round(peak, 2)},
                                ensure_ascii=False) + "\n")
            fh.flush()
            if (k + 1) % 100 == 0:
                print(k + 1, "/", len(sample), flush=True)


def summary(args):
    import jiwer

    heads = read_jsonl(HERE / "headers.jsonl")
    au = read_jsonl(HERE / "audio_metrics.jsonl")
    lines = ["# Dataset measures of VC7", "", "## Every row (file headers)", "",
             "| class | rows | inserted span s, median (p10-p90) | speaking rate syl/s, median (p10-p90) |",
             "|---|---|---|---|"]
    q = lambda v: f"{np.median(v):.2f} ({np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f})"
    for c in CLASSES + ["all"]:
        hs = [h for h in heads if c in ("all", h["tag"])]
        lines.append(f"| {c} | {len(hs)} | {q([h['insert_s'] for h in hs])} "
                     f"| {q([h['syllables'] / h['source_s'] for h in hs])} |")
    lines += ["", f"## Sample of {len(au)} rows (audio)", "",
              "| class | n | DNSMOS OVRL row / source | SIG row / source | BAK row / source | WER row / source % (no-digit rows) "
              "| CER row / source % | SNR dB median | inserted sound peak dB vs speech, median (p10-p90) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c in CLASSES + ["all"]:
        a = [r for r in au if c in ("all", r["tag"])]
        m = lambda who, k: np.mean([r[who][k] for r in a])
        # WER/CER on rows without digits: the transcripts write numbers as digits, the ASR as words
        t = [r for r in a if not re.search(r"\d", r["ref"])]
        ref = [r["ref"] for r in t]
        w = lambda who: 100 * jiwer.wer(ref, [norm(r[who]["asr"]) for r in t])
        ce = lambda who: 100 * jiwer.cer(ref, [norm(r[who]["asr"]) for r in t])
        pk = [r["insert_peak_db"] for r in a if r["insert_peak_db"] is not None]
        lines.append(f"| {c} | {len(a)} | {m('row', 'ovrl'):.2f} / {m('source', 'ovrl'):.2f} "
                     f"| {m('row', 'sig'):.2f} / {m('source', 'sig'):.2f} | {m('row', 'bak'):.2f} / {m('source', 'bak'):.2f} "
                     f"| {w('row'):.1f} / {w('source'):.1f} | {ce('row'):.1f} / {ce('source'):.1f} "
                     f"| {np.median([r['snr_db'] for r in a]):.1f} | {q(pk)} |")
    nd = sum(not re.search(r"\d", r["ref"]) for r in au)
    lines += ["", f"WER/CER over the {nd} sampled rows without digits."]
    d = np.array([r["row"]["ovrl"] - r["source"]["ovrl"] for r in au])
    src_ovrl = np.array([r["source"]["ovrl"] for r in au])
    lines += ["", f"DNSMOS OVRL change row - source: mean {d.mean():+.3f}, median {np.median(d):+.3f}, "
              f"rows dropping more than 0.3: {(d < -0.3).sum()} of {len(d)}",
              f"Source OVRL median {np.median(src_ovrl):.2f}; SNR median {np.median([r['snr_db'] for r in au]):.1f} dB "
              f"(p10 {np.percentile([r['snr_db'] for r in au], 10):.1f}, p90 {np.percentile([r['snr_db'] for r in au], 90):.1f})"]
    (HERE / "dataset_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["headers", "audio", "summary"])
    ap.add_argument("--per_class", type=int, default=145)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"headers": headers, "audio": audio, "summary": summary}[args.step](args)


if __name__ == "__main__":
    main()
