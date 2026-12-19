"""Evaluation of the VC7 / VC7-raw systems: every evaluation script of the report, as subcommands of one file.

    eval.py <command> [arguments]        eval.py <command> --help for a command's arguments

  command         does                                                    environment
  make-test-vn7   build test-VN (eval/test_vn7): sentences, voices, items  para env
  synth-cosy      synthesize a set's items with CosyVoice 2 models         CosyVoice venv
  omni-time       synthesize with OmniVoice, timed (RTF); tabulate         OmniVoice venv in VLSP (synth), para env (report)
  score           score a set: tags (CTC + FlexSED), WER, listen.html      para env, run in VLSP
  calib           detector thresholds of sigh/cough/sneeze, the GT rows    para env, run in VLSP
  check           the detector on correct audio (training, real tags)     para env, run in VLSP
  compare         FlexSED against FineLAP                                  para env, run in VLSP
  results         result tables -> eval/vc7_results.md; resume check      para env
  stock-fail      how the released models fail at a tag                    para env in VLSP (align), faster-whisper (whisper)

"run in VLSP": from the VLSP repository folder, whose nvv_tags.py / omnivoice_eval.py are imported. Heavy modules
(soundfile, torch, nvv_tags, omnivoice_eval) are imported on first use, so the one file runs in every environment.
Training and the order of the whole run: train_eval_vc7.sh. Each command's own notes are at the head of its section.
"""
import argparse
import datetime
import gc
import importlib
import json
import os
import random
import re
import sys
import tempfile
import time
import types
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class _Lazy:
    """A module imported on first use; `from_cwd` imports it from the current folder (the VLSP repository)."""

    def __init__(self, name, from_cwd=False):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_from_cwd", from_cwd)
        object.__setattr__(self, "_mod", None)

    def _load(self):
        if self._mod is None:
            if self._from_cwd and os.getcwd() not in sys.path:
                sys.path.insert(0, os.getcwd())
            object.__setattr__(self, "_mod", importlib.import_module(self._name))
        return self._mod

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __setattr__(self, attr, value):  # e.g. nt.HI = ...: set on the module itself
        setattr(self._load(), attr, value)


sf = _Lazy("soundfile")
torch = _Lazy("torch")
nt = _Lazy("nvv_tags", from_cwd=True)
oe = _Lazy("omnivoice_eval", from_cwd=True)

HERE = Path(__file__).resolve().parent
PARA = Path("D:/Code/Datascience/vivoice_para")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load(path):
    """A recording as mono at nvv_tags' sample rate."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return nt.resample(x.mean(axis=1), sr, nt.SR)


def below_normal_priority():
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS


# ====================================================================================================================
# Test-VN: build the seven-class test set: eval.py make-test-vn7   (para env)
#
# test-VN-7: the 7 VocalSound-style classes (breathing, laughter, sigh, cough, throatclearing, sneeze, sniff),
# in the same unseen voices as test-VN (voices(): the 7 Vietnamese voice prompts of OmniVoice's own
# test sets, 5 FLEURS + 2 MiniMax/Common Voice, copied to <out>/refs as 24 kHz wav).
#
# Sentences: the VDT NVV test set (Para/eval/nvv_test_vi.jsonl, 30 sentences per class with the tag placed
# where the content calls for it), --per_class per class, seeded: each class's quota is split over the tag
# positions (start / middle / end) in proportion to that class's 30 sentences (largest remainder), and within
# a position digit-free sentences are taken first (none of them is a voice prompt's own text). Texts go in
# as written; end-position tags are glued to the final punctuation ("... thương nhớ [sniff]."), which
# nvv_tags.parse splits off. Every sentence is spoken in every voice. Shaped like test-VN / public_test_A
# (items.jsonl for omnivoice_eval.py synth / eval.py synth-cosy; score with eval.py score, which turns on
# nvv_tags' sigh / cough / sneeze classes because the items ask for them).
#
#     <para env python> eval.py make-test-vn7 --out eval/test_vn7
# ====================================================================================================================

EVAL_DATA = Path("C:/Users/Admin/Documents/Code/VDT_GD2/download/tts_eval_datasets")


def voices(out):
    """{name: (wav path, text)} of the Vietnamese voice prompts of OmniVoice's test sets, copied to out/refs (24 kHz)."""
    import librosa
    found = {}
    for r in read_jsonl(EVAL_DATA / "fleurs_multilingual_102" / "fleurs_multilingual_102.jsonl"):
        if r["language_id"] == "vi":
            found[Path(r["ref_audio"]).stem] = (EVAL_DATA / "fleurs_multilingual_102" / "prompt" / Path(r["ref_audio"]).name,
                                               r["ref_text"])
    for r in read_jsonl(EVAL_DATA / "minimax_multilingual_24" / "minimax_multilingual_24.jsonl"):
        if r["language_id"] == "vi":
            rel = Path(r["ref_audio"]).relative_to("download/tts_eval_datasets/minimax_multilingual_24")
            found["minimax_" + rel.parent.name] = (EVAL_DATA / "minimax_multilingual_24" / rel, r["ref_text"])
    (out / "refs").mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, (src, text) in sorted(found.items()):
        x, sr = librosa.load(src, sr=24000, mono=True)
        dst = out / "refs" / f"{name}.wav"
        sf.write(dst, x, sr)
        refs[name] = (dst.as_posix(), text)
    return refs


VDT_TEST = Path("C:/Users/Admin/Documents/Code/Para/eval/nvv_test_vi.jsonl")
TESTVN_TAGS = ["breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
POSITIONS = ["start", "middle", "end"]


def quotas(counts, n):
    """`n` split over POSITIONS in proportion to `counts` (largest remainder; ties to the larger count)."""
    total = sum(counts.values())
    exact = {p: n * counts.get(p, 0) / total for p in POSITIONS}
    q = {p: int(exact[p]) for p in POSITIONS}
    for p in sorted(POSITIONS, key=lambda p: (-(exact[p] - q[p]), -counts.get(p, 0), POSITIONS.index(p))):
        if sum(q.values()) == n:
            break
        q[p] += 1
    return q


def sentences(per_class, prompt_texts, rng):
    rows = read_jsonl(VDT_TEST)
    picked = []
    for tag in TESTVN_TAGS:
        mine = [r for r in rows if r["tag"] == tag]
        q = quotas(Counter(r["position"] for r in mine), per_class)
        pool = [r for r in mine if r["text_plain"].strip() not in prompt_texts]
        rng.shuffle(pool)
        for pos in POSITIONS:
            cands = sorted((r for r in pool if r["position"] == pos), key=lambda r: bool(re.search(r"\d", r["text"])))
            assert len(cands) >= q[pos], (tag, pos, q[pos], len(cands))
            picked += sorted(cands[:q[pos]], key=lambda r: r["id"])
    return picked


def testvn_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per_class", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    args.out = args.out.resolve()  # the synthesizers run from other folders
    refs = voices(args.out)
    picked = sentences(args.per_class, {text.strip() for _, text in refs.values()}, rng)
    picked.sort(key=lambda r: (TESTVN_TAGS.index(r["tag"]), POSITIONS.index(r["position"]), r["id"]))
    items = [{"id": f"{voice}_s{k:02d}", "text": r["text"], "audio": None, "duration": None,
              "ref_audio": path, "ref_text": text}
             for voice, (path, text) in refs.items() for k, r in enumerate(picked, 1)]
    with (args.out / "sentences.jsonl").open("w", encoding="utf-8") as f:
        for k, r in enumerate(picked, 1):
            f.write(json.dumps({"k": k, "source": "nvv_test_vi", "origin": r["id"], "tag": r["tag"],
                                "position": r["position"], "text": r["text"], "text_plain": r["text_plain"],
                                "text_source": r["source"]}, ensure_ascii=False) + "\n")
    with (args.out / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(picked)} sentences x {len(refs)} voices {sorted(refs)} = {len(items)} items -> {args.out / 'items.jsonl'}")
    for tag in TESTVN_TAGS:
        mine = [r for r in picked if r["tag"] == tag]
        print(f"  {tag}: {len(mine)} {dict(Counter(r['position'] for r in mine))}, "
              f"with digits {sum(bool(re.search(r'[0-9]', r['text'])) for r in mine)}")


# ====================================================================================================================
# Synthesis with CosyVoice 2: eval.py synth-cosy   (CosyVoice venv)
#
# CosyVoice 2 systems for VLSP's evaluation: the synth step of VLSP's omnivoice_eval.py, for CosyVoice 2.
#
# Reads <out>/items.jsonl (id, text, ref_audio, ref_text: the dev picks of omnivoice_eval.py or the public_test_A
# items of track_a.py), voice-clones every item from its reference with CosyVoice 2 zero-shot, and writes
# <out>/<name>/<id>.wav, adding <name> to <out>/systems.json, so VLSP's scorers take it like an OmniVoice system:
#
#     omnivoice_eval.py score --out <out>    (para env: tags rendered, WER)
#     track_a.py extra / official / report --out <out>    (OmniVoice venv)
#
# Text goes in as written (text_frontend=False): CosyVoice's normalizer is for Chinese and English.
#
#     cosyvoice/.venv/Scripts/python.exe eval.py synth-cosy --out eval/dev \
#         --model cosy_base=cosyvoice/pretrained_models/CosyVoice2-0.5B \
#         --model cosy_para=cosyvoice/models/CosyVoice2-0.5B-para
# ====================================================================================================================

REPO = HERE / "cosyvoice" / "CosyVoice"


def cosy_main():
    sys.path[:0] = [str(REPO), str(REPO / "third_party" / "Matcha-TTS")]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=MODEL_DIR",
                    help="a CosyVoice 2 model dir to synthesize with, repeatable")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from cosyvoice.cli.cosyvoice import CosyVoice2

    items = [json.loads(line) for line in (args.out / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    systems_path = args.out / "systems.json"
    systems = json.loads(systems_path.read_text(encoding="utf-8")) if systems_path.exists() else []
    for spec in args.model:
        name, model_dir = spec.split("=", 1)
        if name not in systems:
            systems.append(name)
            systems_path.write_text(json.dumps(systems), encoding="utf-8")
        (args.out / name).mkdir(exist_ok=True)
        todo = [it for it in items if not (args.out / name / f"{it['id']}.wav").exists()]  # resume a stopped run
        if not todo:
            continue
        model = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=False)
        for _ in model.inference_zero_shot(todo[0]["text"], todo[0]["ref_text"], todo[0]["ref_audio"], stream=False,
                                           text_frontend=False):
            pass  # warm-up, untimed
        for k, it in enumerate(todo):
            torch.manual_seed(args.seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            chunks = [o["tts_speech"] for o in model.inference_zero_shot(
                it["text"], it["ref_text"], it["ref_audio"], stream=False, text_frontend=False)]
            audio = torch.cat(chunks, dim=1).squeeze(0).cpu().numpy()
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            sf.write(args.out / name / f"{it['id']}.wav", audio, model.sample_rate)
            with (args.out / "timing.jsonl").open("a", encoding="utf-8") as f:  # real-time factor: gen_s / out_s
                f.write(json.dumps({"id": it["id"], "system": name, "gen_s": round(gen_s, 3),
                                    "out_s": round(len(audio) / model.sample_rate, 2)}) + "\n")
            print(f"[{name} {k + 1}/{len(todo)}] {it['id']}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


# ====================================================================================================================
# Synthesis with OmniVoice, timed (real-time factor): eval.py omni-time   (OmniVoice venv, run in VLSP with PYTHONPATH=OmniVoice (synth); para env (report))
#
# Does more time for a tag stop OmniVoice dropping it? The public_test_A items with a tag of --tag (every item, for
# "all"), synthesized by each system with the duration OmniVoice estimates from the text (as eval_all.sh synthesizes)
# plus EXTRA seconds per such tag, every extra with the same seed, then scored as eval_all.sh scores them
# (eval.py score, track_a.py) and tabulated. Each generate() call and each voice prompt's encoding are timed (GPU
# synchronized, after one untimed warm-up call per model): the real-time factor is their sum over the output length,
# the mean over items.
#
#     cd <VLSP>; PYTHONPATH=OmniVoice .venv-omnivoice/Scripts/python.exe D:/Code/Datascience/para_tts/eval.py omni-time         synth --out D:/Code/Datascience/para_tts/eval/test_a_laugh --lora omni_raw=DIR --lora omni_raw_vlsp=DIR
#     cd <VLSP>; <para env python> D:/Code/Datascience/para_tts/eval.py score --out D:/Code/Datascience/para_tts/eval/test_a_laugh
#     <para env python> D:/Code/Datascience/para_tts/eval.py omni-time report --out D:/Code/Datascience/para_tts/eval/test_a_laugh
#
# --lora base= (no checkpoint) is the released OmniVoice. --tag all --out eval/test_a_dur: every tag class.
# ====================================================================================================================

TAG_RE = re.compile(r"\[([a-z]+)\]")


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def name(system, extra):
    return f"{system}_plus{extra:g}s"


def n_tags(text, tag):
    return sum(tag in ("all", t) for t in TAG_RE.findall(text))


def synth(args):
    import time

    import psutil
    import soundfile as sf
    import torch
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.lora import load_lora_adapter

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb * 2**30 / total), 0)
    items = [it for it in read_jsonl(args.items) if n_tags(it["text"], args.tag)]
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "items.jsonl", items)
    loras = [spec.split("=", 1) for spec in args.lora]
    (args.out / "systems.json").write_text(json.dumps([name(s, e) for s, _ in loras for e in args.extra]), encoding="utf-8")
    times = []
    for system, adapter in loras:
        model = OmniVoice.from_pretrained(str(args.ckpt), device_map="cuda", dtype=torch.float16)
        if adapter:
            model = load_lora_adapter(model, adapter)
        warm = model.create_voice_clone_prompt(items[0]["ref_audio"], items[0]["ref_text"])
        model.generate(text=items[0]["text"], language="vi", voice_clone_prompt=warm)
        for k, it in enumerate(items):
            torch.cuda.synchronize()
            start = time.perf_counter()
            prompt = model.create_voice_clone_prompt(it["ref_audio"], it["ref_text"])
            torch.cuda.synchronize()
            prompt_s = time.perf_counter() - start
            # What generate() would aim for without a duration (OmniVoice's text-length estimate), in seconds.
            est = model._estimate_target_tokens(it["text"], prompt.ref_text, prompt.ref_audio_tokens.size(-1))
            est_s = est / model.audio_tokenizer.config.frame_rate
            for extra in args.extra:
                d = args.out / name(system, extra)
                d.mkdir(exist_ok=True)
                torch.manual_seed(args.seed)
                target = est_s + extra * n_tags(it["text"], args.tag)
                torch.cuda.synchronize()
                start = time.perf_counter()
                audio = model.generate(text=it["text"], language="vi", voice_clone_prompt=prompt, duration=target)[0]
                torch.cuda.synchronize()
                gen_s = time.perf_counter() - start
                sf.write(d / f"{it['id']}.wav", audio.squeeze(), model.sampling_rate)
                times.append({"id": it["id"], "system": name(system, extra), "target_s": round(target, 2),
                              "out_s": round(audio.squeeze().shape[-1] / model.sampling_rate, 2),
                              "gen_s": round(gen_s, 3), "prompt_s": round(prompt_s, 3)})
            print(f"[{system} {k + 1}/{len(items)}] {it['id']} estimate {est_s:.2f} s", flush=True)
        del model
        torch.cuda.empty_cache()
    write_jsonl(args.out / "durations.jsonl", times)


def time_report(args):
    import jiwer

    rows = read_jsonl(args.out / "scores.jsonl")
    times = {(t["system"], t["id"]): t for t in read_jsonl(args.out / "durations.jsonl")}
    systems = json.loads((args.out / "systems.json").read_text(encoding="utf-8"))
    label = "tags" if args.tag == "all" else f"{args.tag} tags"
    lines = [f"| system | {label} | ok | one word off | heard another class | heard nothing | WER "
             "| mean target s | mean output s | RTF |", "|---|---|---|---|---|---|---|---|---|---|"]
    per_class = []
    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        tags = [t for r in rs for t in r["tags"] if args.tag in ("all", t["tag"])]
        st = Counter(t["status"] for t in tags)
        other = Counter(t.get("heard") for t in tags if t["status"] == "other_class")
        ts = [times[(s, r["id"])] for r in rs]
        rtf = (f"{sum((t['gen_s'] + t['prompt_s']) / t['out_s'] for t in ts) / len(ts):.3f}"
               if all("gen_s" in t for t in ts) else "-")
        lines.append(f"| {s} | {len(tags)} | {st['ok']} | {st['misplaced']} | {st['other_class']} "
                     f"{dict(other) if other else ''} | {st['unsupported']} "
                     f"| {jiwer.wer([r['ref'] for r in rs], [r['hyp'] for r in rs]):.3f} "
                     f"| {sum(t['target_s'] for t in ts) / len(ts):.2f} | {sum(t['out_s'] for t in ts) / len(ts):.2f} "
                     f"| {rtf} |")
        for tag in sorted({t["tag"] for t in tags}):
            c = Counter(t["status"] for t in tags if t["tag"] == tag)
            per_class.append(f"| {s} | {tag} | {sum(c.values())} | {c['ok']} | {c['misplaced']} | {c['other_class']} "
                             f"| {c['unsupported']} |")
    if args.tag == "all":
        lines += ["", "| system | class | tags | ok | one word off | heard another class | heard nothing |",
                  "|---|---|---|---|---|---|---|"] + per_class
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def time_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["synth", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--items", type=Path, default=HERE / "eval" / "test_a" / "items.jsonl")
    ap.add_argument("--lora", action="append", metavar="NAME=CHECKPOINT_DIR", help="NAME= for the released model")
    ap.add_argument("--tag", default="laughter", help="class of the items synthesized and of the tags given the extra "
                                                      "time, or all")
    ap.add_argument("--extra", type=float, nargs="+", default=[0.0, 0.5, 1.0], help="seconds added per such tag")
    ap.add_argument("--ckpt", type=Path, default=Path("C:/Users/Admin/Documents/Code/VLSP/ckpt/OmniVoice"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_vram_gb", type=float, default=4.0)
    args = ap.parse_args()
    {"synth": synth, "report": time_report}[args.step](args)


# ====================================================================================================================
# Scoring: tags (CTC alignment + FlexSED) and WER: eval.py score   (para env, run in VLSP)
#
# VLSP's omnivoice_eval.py score, for an --out on another drive than the audio it links to.
#
# omnivoice_eval.py writes listen.html with each <audio> src relative to --out (os.path.relpath), which
# raises on Windows when the recording or the voice reference sits on another drive (C: VLSP data, D: this
# eval). This makes such a link an absolute file: URI and runs the scorer unchanged; --html_only rebuilds
# listen.html from an existing scores.jsonl and summary.md instead of scoring again.
#
#     cd <VLSP>; <para env python> D:/Code/Datascience/para_tts/eval.py score --out D:/Code/Datascience/para_tts/eval/dev [--html_only]
# ====================================================================================================================

_relpath = os.path.relpath


def relpath_or_uri(path, start=os.curdir):
    try:
        return _relpath(path, start)
    except ValueError:  # different drives
        return Path(path).resolve().as_uri()


def score_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--html_only", action="store_true")
    args = ap.parse_args()
    oe.os.path.relpath = relpath_or_uri
    if not args.html_only:
        sys.argv = ["omnivoice_eval.py", "score", "--out", str(args.out)]
        return oe.main()
    read = lambda name: (args.out / name).read_text(encoding="utf-8")  # noqa: E731
    items = [json.loads(line) for line in read("items.jsonl").splitlines() if line.strip()]
    rows = [json.loads(line) for line in read("scores.jsonl").splitlines() if line.strip()]
    systems = ["real"] + json.loads(read("systems.json"))
    oe.write_html(items, rows, systems, args.out, read("summary.md").strip())
    print(f"-> {args.out / 'listen.html'}")


# ====================================================================================================================
# Detector thresholds for sigh, cough, sneeze and the GT rows: eval.py calib   (para env, run in VLSP)
#
# Event thresholds for nvv_tags' sigh, cough and sneeze classes, and the 7-class GT row, on audio whose tag is
# right by construction: Seed-VC rows of the Para dataset (output_vocalsound: laughter, sigh, cough, throatclearing,
# sneeze, sniff; output_breathing: breathing), each a ViVoice utterance with one VocalSound clip, voice-converted
# to its speaker, spliced in at splice_at_s and tagged at that word boundary (metadata_synth.jsonl). Like
# eval.py check, the inserted stretch is splice_at_s to splice_at_s + (para duration - source duration).
#
#   analyze  FlexSED posteriors of the 7 classes and the CTC word alignment of the transcript (nvv_tags.Analyzer)
#            for --n rows per class (+ --n_holdout more for sigh, cough, sneeze), digit-free transcripts only
#            (digits get no CTC span), seeded -> <out>/rows.jsonl, tracks.npz
#   report   offline, from those: per candidate threshold of each new class, how often the inserted tag is
#            confirmed ("ok": an event of its class with no word between) and how often a tag of that class
#            would be confirmed at an untagged pause (false alarm); then the scorer's verdicts on all rows with
#            the final thresholds (nvv_tags.HI): NVPA (ok) and NVMR (unsupported) per class, the GT row
#            -> <out>/summary.md, gt.jsonl
#
#     cd <VLSP>; <para env python> D:/Code/Datascience/para_tts/eval.py calib analyze --out D:/Code/Datascience/para_tts/eval/test_vn7/calib
#     cd <VLSP>; <para env python> D:/Code/Datascience/para_tts/eval.py calib report --out D:/Code/Datascience/para_tts/eval/test_vn7/calib
# ====================================================================================================================

META = {"output_vocalsound": PARA / "output_vocalsound" / "metadata_synth.jsonl",
        "output_breathing": PARA / "output_breathing" / "metadata_synth.jsonl"}
CLASSES = ["breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]  # nvv_tags.CLASS_ORDER
BASE = ["breathing", "laughter", "throatclearing", "sniff"]
NEW = ["sigh", "cough", "sneeze"]  # nvv_tags.EXTRA_TAG_PROMPT
GRID = [round(x, 2) for x in np.arange(0.25, 0.951, 0.05)]
CALIB_PAD_S = 0.1  # the stretch plus this either side (FlexSED frame jitter)
PAUSE_S = 0.2  # an untagged word gap at least this long is a pause


def analyze(args):
    nt.enable_extra_classes(["[sigh]"])  # FlexSED tracks of all 7 classes
    rng = random.Random(args.seed)
    by_tag = defaultdict(list)
    for path in META.values():
        for r in read_jsonl(path):
            if not re.search(r"\d", r["transcript"]):
                by_tag[r["vs_class"]].append(r)
    picks = []
    for tag in CLASSES:
        n = args.n + (args.n_holdout if tag in NEW else 0)
        for k, r in enumerate(rng.sample(by_tag[tag], n)):
            picks.append((tag, "calib" if k < args.n else "holdout", r))
    an = nt.Analyzer()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, tracks_out = [], {}
    for i, (tag, split, r) in enumerate(picks):
        wav = load(r["para_audio"])
        tracks, fs = an.tracks(wav)
        words = an.aligner.words(wav, [t["text"] for t in nt.parse(r["transcript"]) if t["word"]])
        t0 = float(r["splice_at_s"])
        t1 = t0 + sf.info(r["para_audio"]).duration - sf.info(r["source_audio"]).duration
        rows.append({"id": r["id"], "tag": tag, "split": split, "text": r["transcript"], "clip": r.get("vs_clip"),
                     "insert_stage": r.get("insert_stage"), "n_samples": len(wav), "fs": fs,
                     "stretch": nt.r3(t0, t1), "words": [list(w) for w in words]})
        tracks_out[r["id"]] = np.stack([tracks[c] for c in CLASSES]).astype(np.float32)
        print(f"[{i + 1}/{len(picks)}] {tag} {split} {r['id']}", flush=True)
    with (args.out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    np.savez_compressed(args.out / "tracks.npz", **tracks_out)
    print(f"{len(rows)} rows -> {args.out}")


class _Aligned:
    """Stands in for nvv_tags.Analyzer with the saved word alignment."""

    def __init__(self, words):
        self.aligner = SimpleNamespace(words=lambda wav, ws: [tuple(w) for w in words])


def run(row, tracks, classes, hi):
    """nvv_tags' analyze + match of the row, with event classes `classes` and thresholds `hi`."""
    nt.HI = hi
    res = nt.Analyzer.analyze(_Aligned(row["words"]), np.empty(row["n_samples"], np.int8), row["text"],
                              ({c: tracks[c] for c in classes}, row["fs"]))
    nt.match(res)
    return res


def on_stretch(ev, row):
    t0, t1 = row["stretch"]
    return nt.interval_gap(ev["start"], ev["end"], t0 - CALIB_PAD_S, t1 + CALIB_PAD_S) == 0


def false_alarms(row, tracks, c, thr):
    """At the row's untagged interior word gaps: (pauses, pauses where a [c] tag would be confirmed, gaps,
    gaps confirmed, class-c events off the inserted stretch). An event on the stretch is the inserted sound."""
    duration = row["n_samples"] / nt.SR
    words = [tuple(w) for w in row["words"]]
    bounds = nt.slot_windows(words, duration)
    tag_slot = next(t["slot"] for t in nt.parse(row["text"]) if t["tag"])
    nt.HI = {c: thr}
    events = [e for e in nt.detect({c: tracks[c]}, row["fs"], duration) if not on_stretch(e, row)]
    n_p = n_pc = n_g = n_gc = 0
    for k in range(1, len(words)):
        if k == tag_slot:
            continue
        hit = any(nt.words_between(e, k, words, bounds) == 0
                  and nt.interval_gap(e["start"], e["end"], *bounds[k]) <= nt.MAX_MOVE_S for e in events)
        pause = bounds[k][1] - bounds[k][0] >= PAUSE_S
        n_g, n_gc = n_g + 1, n_gc + hit
        n_p, n_pc = n_p + pause, n_pc + (pause and hit)
    return n_p, n_pc, n_g, n_gc, len(events)


def pause_peaks(row, tracks, c):
    """Class c's highest posterior inside each untagged interior pause."""
    duration = row["n_samples"] / nt.SR
    bounds = nt.slot_windows([tuple(w) for w in row["words"]], duration)
    tag_slot = next(t["slot"] for t in nt.parse(row["text"]) if t["tag"])
    fs, out = row["fs"], []
    for k in range(1, len(row["words"])):
        s, e = bounds[k]
        if k != tag_slot and e - s >= PAUSE_S:
            out.append(float(tracks[c][int(s / fs):int(np.ceil(e / fs)) + 1].max(initial=0)))
    return out


def stretch_peak(row, tracks, c):
    t0, t1 = row["stretch"]
    fs = row["fs"]
    return float(tracks[c][max(0, int((t0 - CALIB_PAD_S) / fs)):int((t1 + CALIB_PAD_S) / fs) + 1].max(initial=0))


def pct(a, b):
    return f"{a / b:.1%}" if b else "-"


def sweep(rows, tracks_of, c, hi, split="calib"):
    """Per threshold of class c: inserted [c] tags confirmed (ok / misplaced) on class-c rows, and false
    alarms over all rows of the split."""
    own = [r for r in rows if r["tag"] == c and r["split"] == split]
    every = [r for r in rows if r["split"] == split]
    out = []
    for thr in GRID:
        st = Counter(run(r, tracks_of[r["id"]], [c], hi | {c: thr})["tags"][0]["status"] for r in own)
        fa = np.sum([false_alarms(r, tracks_of[r["id"]], c, thr) for r in every], axis=0)
        minutes = sum(r["n_samples"] for r in every) / nt.SR / 60
        out.append({"thr": thr, "ok": st["ok"], "misplaced": st["misplaced"], "n": len(own),
                    "pauses": int(fa[0]), "pause_fa": int(fa[1]), "gaps": int(fa[2]), "gap_fa": int(fa[3]),
                    "events_off": int(fa[4]), "minutes": minutes})
    return out


def wrong_sound(rows, tracks_of, c, hi, split="calib"):
    """Per threshold of class c: share of each other class's rows where a [c] tag in place of the row's tag
    would be confirmed, i.e. another class's sound scored as c."""
    out = []
    for thr in GRID:
        rate = {}
        for d in CLASSES:
            if d == c:
                continue
            own = [r for r in rows if r["tag"] == d and r["split"] == split]
            ok = sum(run(r | {"text": nt.TAG_RE.sub(f"[{c}]", r["text"])}, tracks_of[r["id"]], [c],
                         hi | {c: thr})["tags"][0]["status"] == "ok" for r in own)
            rate[d] = ok / len(own)
        out.append({"thr": thr, "rate": rate})
    return out


def calib_report(args):
    rows = read_jsonl(args.out / "rows.jsonl")
    npz = np.load(args.out / "tracks.npz")
    tracks_of = {r["id"]: dict(zip(CLASSES, npz[r["id"]])) for r in rows}
    hi = dict(nt.HI)  # the final thresholds (nvv_tags.HI)
    calib = [r for r in rows if r["split"] == "calib"]
    lines = ["# sigh / cough / sneeze thresholds and the 7-class GT row", "",
             f"Seed-VC rows (sound inserted at the tag), digit-free transcripts, seed {args.seed}: "
             + ", ".join(f"{c} {sum(r['tag'] == c and r['split'] == 'calib' for r in rows)}" for c in CLASSES)
             + " (calibration); held out: " + ", ".join(f"{c} {sum(r['tag'] == c and r['split'] == 'holdout' for r in rows)}"
                                                       for c in NEW) + ".",
             f"Untagged pauses: interior word gaps (CTC alignment) of at least {PAUSE_S} s other than the tag's; a "
             "false alarm is a pause where a tag of the class would be confirmed (an event of the class, off the "
             f"inserted stretch +-{CALIB_PAD_S} s, with no word between), i.e. a silent pause scored as the sound.", ""]

    lines += ["## Posteriors", "", "Median / 90th percentile of each class's highest posterior on the inserted stretch "
              "(rows of the class) and its 95th / 99th percentile over untagged pauses (all calibration rows):", "",
              "| class | stretch median | stretch p10 | pause p95 | pause p99 | pause max |", "|---|---|---|---|---|---|"]
    for c in CLASSES:
        sp = [stretch_peak(r, tracks_of[r["id"]], c) for r in calib if r["tag"] == c]
        pp = [p for r in calib for p in pause_peaks(r, tracks_of[r["id"]], c)]
        lines.append(f"| {c} | {np.median(sp):.2f} | {np.percentile(sp, 10):.2f} | {np.percentile(pp, 95):.2f} "
                     f"| {np.percentile(pp, 99):.2f} | {max(pp):.2f} |")
    n_pauses = sum(len(pause_peaks(r, tracks_of[r["id"]], "sigh")) for r in calib)
    lines += ["", f"({n_pauses} untagged pauses in {len(calib)} calibration rows.)", ""]

    lines += ["## Threshold sweep (calibration rows)", "",
              "Tag confirmed: the inserted tag's verdict is ok. False alarms: untagged pauses (or any untagged word "
              "gap) where a tag of the class would be confirmed; events of the class off the inserted stretch per "
              "minute of audio. Wrong sound confirmed: share of another class's rows where a tag of this class in "
              "place of the row's tag would be ok (the other class's inserted sound scored as this one).", ""]
    for c in NEW + BASE:
        sw, wr = sweep(rows, tracks_of, c, hi), wrong_sound(rows, tracks_of, c, hi)
        others = [d for d in CLASSES if d != c]
        lines += [f"### {c} (final {hi[c]})", "",
                  "| HI | tag confirmed (ok) | one word off | false alarms at pauses | at any untagged gap "
                  "| events off the stretch per min | wrong sound confirmed: " + " | ".join(others) + " | mean |",
                  "|---|---|---|---|---|---|" + "---|" * (len(others) + 1)]
        for s, w in zip(sw, wr):
            mark = " **<-**" if abs(s["thr"] - hi[c]) < 1e-6 else ""
            lines.append(f"| {s['thr']:.2f}{mark} | {s['ok']}/{s['n']} ({pct(s['ok'], s['n'])}) | {s['misplaced']} "
                         f"| {s['pause_fa']}/{s['pauses']} ({pct(s['pause_fa'], s['pauses'])}) "
                         f"| {s['gap_fa']}/{s['gaps']} ({pct(s['gap_fa'], s['gaps'])}) "
                         f"| {s['events_off'] / s['minutes']:.2f} | "
                         + " | ".join(f"{w['rate'][d]:.0%}" for d in others) + f" | {np.mean(list(w['rate'].values())):.1%} |")
        lines.append("")

    if any(r["split"] == "holdout" for r in rows):
        lines += ["## Held-out rows (final thresholds)", "",
                  "| class | tag confirmed (ok) | false alarms at pauses (held-out rows of all three classes) |", "|---|---|---|"]
        hold = [r for r in rows if r["split"] == "holdout"]
        for c in NEW:
            own = [r for r in hold if r["tag"] == c]
            ok = sum(run(r, tracks_of[r["id"]], [c], hi)["tags"][0]["status"] == "ok" for r in own)
            fa = np.sum([false_alarms(r, tracks_of[r["id"]], c, hi[c]) for r in hold], axis=0)
            lines.append(f"| {c} (HI {hi[c]}) | {ok}/{len(own)} ({pct(ok, len(own))}) | {fa[1]}/{fa[0]} ({pct(fa[1], fa[0])}) |")
        lines.append("")

    lines += ["## Events on the inserted stretch (final thresholds)", "",
              "Rows: the inserted class; columns: share of its rows with an event of each class on the stretch.", "",
              "| inserted | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    nt.HI = hi
    for c in CLASSES:
        own = [r for r in calib if r["tag"] == c]
        cnt = Counter()
        for r in own:
            evs = nt.detect(tracks_of[r["id"]], r["fs"], r["n_samples"] / nt.SR)
            cnt.update({e["tag"] for e in evs if on_stretch(e, r)})
        lines.append(f"| {c} | " + " | ".join(f"{cnt[d] / len(own):.0%}" for d in CLASSES) + " |")
    lines.append("")

    gt, recs = {}, []
    for mode, classes in (("7", CLASSES), ("4", BASE)):
        for r in calib:
            if r["tag"] not in classes:
                continue
            t = run(r, tracks_of[r["id"]], classes, hi)["tags"][0]
            recs.append({"id": r["id"], "tag": r["tag"], "mode": mode, "status": t["status"], "heard": t.get("heard"),
                         "support": t["support"]})
        gt[mode] = {c: Counter(x["status"] for x in recs if x["mode"] == mode and x["tag"] == c) for c in classes}
    with (args.out / "gt.jsonl").open("w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x) + "\n")

    def row_of(mode, classes, key):
        vals = [gt[mode][c][key] / sum(gt[mode][c].values()) for c in classes]
        return vals, float(np.mean(vals))

    lines += ["## GT row: the scorer on the correct rows (final thresholds)", "",
              "7-class scoring (as test-VN-7 is scored). NVPA = tags ok, NVMR = tags unsupported (nothing at the tag), "
              f"{len(calib) // len(CLASSES)} rows per class; mean = unweighted mean over the classes.", "",
              "| | " + " | ".join(CLASSES) + " | mean (7) | mean (4 old) | mean (3 new) |", "|---|" + "---|" * (len(CLASSES) + 3)]
    for key, name in (("ok", "NVPA"), ("unsupported", "NVMR"), ("misplaced", "one word off"), ("other_class", "other class")):
        vals, mean = row_of("7", CLASSES, key)
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {mean:.3f} "
                     f"| {row_of('7', BASE, key)[1]:.3f} | {row_of('7', NEW, key)[1]:.3f} |")
    heard = defaultdict(Counter)
    for x in recs:
        if x["mode"] == "7" and x["status"] == "other_class":
            heard[x["tag"]][x["heard"]] += 1
    lines += ["", "Other class heard (7-class): " + "; ".join(f"{c}: {dict(heard[c])}" for c in CLASSES if heard[c]), "",
              "Same rows, 4-class scoring of the four old classes (as public_test_A is scored):", "",
              "| | " + " | ".join(BASE) + " | mean |", "|---|" + "---|" * (len(BASE) + 1)]
    for key, name in (("ok", "NVPA"), ("unsupported", "NVMR"), ("misplaced", "one word off"), ("other_class", "other class")):
        vals, mean = row_of("4", BASE, key)
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {mean:.3f} |")
    same = sum(a["status"] == b["status"] for a in recs if a["mode"] == "7" and a["tag"] in BASE
               for b in recs if b["mode"] == "4" and b["id"] == a["id"])
    ok_same = sum((a["status"] == "ok") == (b["status"] == "ok") for a in recs if a["mode"] == "7" and a["tag"] in BASE
                  for b in recs if b["mode"] == "4" and b["id"] == a["id"])
    lines += ["", f"4-class vs 7-class verdicts of the {len(BASE) * len(calib) // len(CLASSES)} old-class tags: ok the same "
              f"for {ok_same}, status the same for {same}.", "", f"Event thresholds (nvv_tags.HI): {hi}"]
    text = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def calib_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["analyze", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100, help="calibration rows per class")
    ap.add_argument("--n_holdout", type=int, default=100, help="further held-out rows per new class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    below_normal_priority()
    analyze(args) if args.step == "analyze" else calib_report(args)


# ====================================================================================================================
# Detector check on correct audio (training rows and real recordings): eval.py check   (para env, run in VLSP)
#
# Is a missed tag the model or the detector? FlexSED (VLSP's nvv_tags, the scorer of eval_all.sh) on
#   synthetic  Para training rows (omnivoice/raw), per inserted class: the inserted sound's stretch is known
#              (splice point + added duration), so besides the scorer's own verdict at the tag (ok / one word
#              off / other class / nothing, as public_test_A is scored) this records whether FlexSED finds an
#              event of the class on the stretch at all, and each class's highest posterior there. A class
#              FlexSED rarely finds on its training rows is weak or mislabelled data the model reproduces.
#   real       every human tag of VLSP's recordings as annotated (vinv-tts, train + dev), from VLSP's own
#              FlexSED run over them (vinv-tts-fixed/results.jsonl, `nvv_tags.py fix`), matched again for the
#              class heard: the scorer's verdict per tag. A class FlexSED rarely finds on real recordings is a
#              detector miss (or an annotation slip), part of the "nothing" column of every system. Not
#              data/omnivoice_clean: its tags were corrected with FlexSED, so FlexSED finds all of them.
# -> <out>/synthetic.jsonl, real.jsonl (one record per tag), summary.md
#
#     cd <VLSP>; <para env python> D:/Code/Datascience/para_tts/eval.py check --out D:/Code/Datascience/para_tts/eval/flexsed_check
# ====================================================================================================================

SYNTH = [PARA / "output_vocalsound_raw" / "metadata_synth.jsonl", PARA / "output_breathing_raw" / "metadata_synth.jsonl"]
VINV_RESULTS = Path("vinv-tts-fixed/results.jsonl")
CHECK_TAGS = ["breathing", "laughter", "throatclearing", "sniff"]  # nvv_tags.TAG_PROMPT
CHECK_PAD_S = 0.1  # the stretch plus this either side (FlexSED frame jitter)


def check_verdict(t):
    """What the scorer heard at a matched tag: its own class, another class, or nothing."""
    return {"ok": t["tag"], "misplaced": t["tag"], "unsupported": "nothing"}.get(t["status"], t.get("heard"))


def synthetic(an, n, rng):
    meta = {r["id"]: r for path in SYNTH for r in read_jsonl(path)}
    by_tag = defaultdict(list)
    for r in read_jsonl(HERE / "omnivoice" / "raw" / "train.jsonl"):
        m = meta[r["id"].removeprefix("vivoice_")]
        by_tag[m["nv_tag"].strip("[]")].append((r, m))
    out = []
    for tag in CHECK_TAGS:
        for r, m in rng.sample(by_tag[tag], min(n, len(by_tag[tag]))):
            wav = load(r["audio_path"])
            t0 = float(m["splice_at_s"])
            t1 = t0 + sf.info(m["para_audio"]).duration - sf.info(m["source_audio"]).duration
            tracks = an.tracks(wav)
            probs, fs = tracks
            lo, hi = max(0, int((t0 - CHECK_PAD_S) / fs)), int((t1 + CHECK_PAD_S) / fs) + 1
            res = an.analyze(wav, r["text"], tracks)
            nt.match(res)
            # The inserted tag: the one of its class whose slot lies nearest the stretch.
            ins = min((t for t in res["tags"] if t["tag"] == tag), key=lambda t: nt.interval_gap(*t["window"], t0, t1))
            events = [e["tag"] for e in res["events"] if nt.interval_gap(e["start"], e["end"], t0, t1) == 0]
            out.append({"id": r["id"], "tag": tag, "clip": m.get("vs_clip"), "stretch": nt.r3(t0, t1),
                        "status": ins["status"], "heard": check_verdict(ins), "events_on_stretch": sorted(set(events)),
                        "peak_on_stretch": {c: round(float(probs[c][lo:hi].max(initial=0)), 3) for c in CHECK_TAGS}})
            print(f"synthetic {tag} {len(out)}: {out[-1]['heard']} {out[-1]['events_on_stretch']}", flush=True)
    return out


def check_real():
    out = []
    for res in read_jsonl(VINV_RESULTS):
        nt.match(res)  # again: the saved statuses predate tag["heard"]
        out += [{"id": f"{res['split']}/{res['spk']}/{res['audio']}", "tag": t["tag"], "status": t["status"],
                 "heard": check_verdict(t), "support": t["support"]} for t in res["tags"]]
    return out


def table(records, title):
    lines = [f"\n### {title}\n", "| tag | tags | " + " | ".join(f"heard {c}" for c in CHECK_TAGS)
             + " | heard nothing | rendered (own class) |", "|---|---|" + "---|" * (len(CHECK_TAGS) + 2)]
    for tag in CHECK_TAGS:
        c = Counter(r["heard"] for r in records if r["tag"] == tag)
        n = sum(c.values())
        if n:
            lines.append(f"| {tag} | {n} | " + " | ".join(str(c[h]) for h in CHECK_TAGS)
                         + f" | {c['nothing']} | {c[tag] / n:.0%} |")
    return lines


def check_report(syn, rl):
    lines = ["# FlexSED on training and real tags", "",
             "Rows: the tag; columns: what the scorer (nvv_tags.match, as on public_test_A) heard at it.",
             *table(syn, "Para training rows (synthetic), scorer at the tag"),
             "", "Event of each class on the inserted stretch (splice point to splice point + added duration), "
             "whatever the slot, and the median of each class's highest posterior there:", "",
             "| tag | rows | event of its class | " + " | ".join(f"median peak {c}" for c in CHECK_TAGS) + " |",
             "|---|---|---|" + "---|" * len(CHECK_TAGS)]
    for tag in CHECK_TAGS:
        rs = [r for r in syn if r["tag"] == tag]
        if not rs:
            continue
        found = sum(tag in r["events_on_stretch"] for r in rs)
        med = [sorted(r["peak_on_stretch"][c] for r in rs)[len(rs) // 2] for c in CHECK_TAGS]
        lines.append(f"| {tag} | {len(rs)} | {found} ({found / len(rs):.0%}) | " + " | ".join(f"{m:.2f}" for m in med) + " |")
    lines += table(rl, "VLSP recordings with their human tags as annotated (real, vinv-tts), scorer at the tag")
    lines += ["", f"Event thresholds (nvv_tags.HI): {nt.HI}"]
    return "\n".join(lines) + "\n"


def check_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n_synthetic", type=int, default=100, help="Para training rows per inserted class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="read <out>/synthetic.jsonl instead of analysing again")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    syn = (read_jsonl(args.out / "synthetic.jsonl") if args.reuse
           else synthetic(nt.Analyzer(), args.n_synthetic, random.Random(args.seed)))
    rl = check_real()
    for name, recs in (("synthetic", syn), ("real", rl)):
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.out / "summary.md").write_text(check_report(syn, rl), encoding="utf-8")
    print(check_report(syn, rl))


# ====================================================================================================================
# FlexSED against FineLAP: eval.py compare   (para env, run in VLSP)
#
# FlexSED (the scorer of eval_all.sh, VLSP's nvv_tags) against FineLAP (frame-level language-audio model,
# AndreasXi/FineLAP) as the detector of the tag sounds.
#
# real: VLSP's recordings with their human tags as annotated (vinv-tts, word gaps from VLSP's own run over them,
# vinv-tts-fixed/results.jsonl). For every word gap of a sample of files, each detector's highest score of each
# class in the gap's window (the gap +-0.25 s, as nvv_tags computes a tag's support), the gap labelled with the
# human tags at it. Per class: ROC AUC against untagged gaps (finding the sound) and against gaps tagged with
# another class (telling the classes apart), and each detector's recall at the same false-alarm rate: FlexSED's
# at its event threshold (nvv_tags.HI, the support only: an event also needs a long enough run of frames), FineLAP's
# threshold set so that as many untagged gaps reach it. Untagged gaps hold some untagged sounds (mostly breaths),
# so breathing's numbers are low. Then what each detector heard at the gaps with one tag (the rule of verdict()).
# -> <out>/gaps.jsonl, summary.md
#
# tts: the same at the tags of synthesized eval items (omnivoice_eval.py runs: <run>/<system>/<id>.wav, items in
# <run>/items.jsonl), thresholds from real's gaps.jsonl: per system, what the scorer (nvv_tags.match) and FineLAP
# heard at each tag asked for, and where the two disagree. -> <out>/tts_tags.jsonl, tts_summary.md
#
#     cd <VLSP>; <para env python> D:/Code/Datascience/para_tts/eval.py compare real --out D:/Code/Datascience/para_tts/eval/detector_compare
#     ... eval.py compare tts --out ... --tts D:/Code/Datascience/para_tts/eval/test_a/omni_raw ...
# ====================================================================================================================

RESULTS = Path("vinv-tts-fixed/results.jsonl")
FINELAP = "D:/Code/Datascience/models/FineLAP"
COMPARE_TAGS = ["breathing", "laughter", "throatclearing", "sniff"]  # nvv_tags.TAG_PROMPT
HEARD = COMPARE_TAGS + ["nothing"]
COMPARE_PAD_S = 0.25  # nvv_tags.Analyzer.analyze: a tag's support is its gap's window +- this
CHUNK = 1024 * 160  # FineLAP reads at most 1024 10-ms mel frames (10.24 s) a call


class FineLAP:
    frame_s = 0.16  # 64 frames a 10.24 s call (16 mel frames a time patch)

    def __init__(self, device):
        # FineLAP's folder as a package of its own: transformers' trust_remote_code copy leaves out the files
        # its EAT encoder imports (eat_model.py, eat_model_core.py)
        package = types.ModuleType("finelap")
        package.__path__ = [FINELAP]
        sys.modules["finelap"] = package
        from finelap.modeling_finelap import FineLAPModel

        self.model = FineLAPModel.from_pretrained(FINELAP).to(device).eval()
        self.tmp = Path(tempfile.mkdtemp())

    def tracks(self, wav):
        """{class: score per frame} for 16 kHz `wav`, 10.24 s at a time through FineLAP's own audio loading."""
        parts = []
        for start in range(0, len(wav), CHUNK):
            piece = wav[start:start + CHUNK]
            # a short last piece padded to the 400 samples of one mel window (its frames past the end are dropped)
            sf.write(self.tmp / "chunk.wav", np.pad(piece, (0, max(0, 400 - len(piece)))), nt.SR)
            score = self.model.get_frame_level_score([str(self.tmp / "chunk.wav")], list(nt.TAG_PROMPT.values()))[0]
            parts.append(score[:, :int(np.ceil(len(piece) / nt.SR / self.frame_s))].float().cpu().numpy())
        probs = np.concatenate(parts, axis=1)
        return {tag: probs[i] for i, tag in enumerate(COMPARE_TAGS)}, self.frame_s


def window_max(track, fs, lo, hi):
    f0, f1 = int(max(0, lo - COMPARE_PAD_S) / fs), int(np.ceil((hi + COMPARE_PAD_S) / fs)) + 1
    return float(track[f0:f1].max(initial=0))


def auc(pos, neg):
    """P(a positive scores above a negative), ties half."""
    if not len(pos) or not len(neg):
        return float("nan")
    neg = np.sort(neg)
    below = np.searchsorted(neg, pos, side="left")
    ties = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * ties).sum() / (len(pos) * len(neg)))


def thresholds(gaps):
    """Per class: FlexSED's (nvv_tags.HI), the share of untagged gaps reaching it, and FineLAP's reached by
    the same share."""
    neg = [g for g in gaps if not g["tags"]]
    out = {"flexsed": dict(nt.HI), "finelap": {}, "false_alarm": {}}
    for tag in COMPARE_TAGS:
        fa = float(np.mean([g["flexsed"][tag] >= nt.HI[tag] for g in neg]))
        out["false_alarm"][tag] = fa
        out["finelap"][tag] = float(np.quantile([g["finelap"][tag] for g in neg], 1 - fa))
    return out


def compare_verdict(scores, tag, thr):
    """What a detector heard at a tag of class `tag`, from its window scores: that class when it reaches its
    threshold, else the class over its threshold by the largest ratio, else "nothing"."""
    if scores[tag] >= thr[tag]:
        return tag
    over = {c: scores[c] / thr[c] for c in COMPARE_TAGS if scores[c] >= thr[c]}
    return max(over, key=over.get) if over else "nothing"


def confusion(pairs):
    """Table of (asked, heard) counts: tag asked for (rows) x what was heard at it (columns)."""
    c = Counter(pairs)
    lines = ["| asked \\ heard | " + " | ".join(HEARD) + " | own class |", "|---|" + "---|" * (len(HEARD) + 1)]
    for tag in COMPARE_TAGS:
        n = sum(c[(tag, h)] for h in HEARD)
        if n:
            lines.append(f"| {tag} | " + " | ".join(str(c[(tag, h)]) for h in HEARD) + f" | {c[(tag, tag)] / n:.0%} |")
    return "\n".join(lines) + "\n"


def sample(n, rng):
    files = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng.shuffle(files)
    picked, seen = [], set()
    for tag in ("throatclearing", "sniff", "laughter", "breathing"):  # every rare one, up to n of the others
        having = [f for f in files if any(t["tag"] == tag for t in f["tags"]) and id(f) not in seen]
        for f in having[:n]:
            picked.append(f)
            seen.add(id(f))
    return picked


def report_real(gaps):
    thr = thresholds(gaps)
    lines = ["| class | tagged gaps | untagged gaps over threshold | AUC vs untagged FlexSED / FineLAP "
             "| AUC vs other-class FlexSED / FineLAP | recall FlexSED / FineLAP |", "|---|---|---|---|---|---|"]
    for tag in COMPARE_TAGS:
        pos_g = [g for g in gaps if tag in g["tags"]]
        neg_g = [g for g in gaps if not g["tags"]]
        other_g = [g for g in gaps if g["tags"] and tag not in g["tags"]]
        cells = {"auc": [], "other": [], "recall": []}
        for det in ("flexsed", "finelap"):
            pos = np.array([g[det][tag] for g in pos_g])
            cells["auc"].append(f"{auc(pos, np.array([g[det][tag] for g in neg_g])):.3f}")
            cells["other"].append(f"{auc(pos, np.array([g[det][tag] for g in other_g])):.3f}")
            cells["recall"].append(f"{(pos >= thr[det][tag]).mean():.0%}")
        lines.append(f"| {tag} | {len(pos_g)} | {thr['false_alarm'][tag]:.1%} | " + " | ".join(
            " / ".join(cells[k]) for k in ("auc", "other", "recall")) + " |")
    lines += ["", "Thresholds: " + ", ".join(f"{t} FlexSED {thr['flexsed'][t]:.2f} FineLAP {thr['finelap'][t]:.3f}"
                                              for t in COMPARE_TAGS)]
    single = [g for g in gaps if len(g["tags"]) == 1]
    for det, name in (("flexsed", "FlexSED"), ("finelap", "FineLAP")):
        lines += ["", f"{name}, gaps with one human tag:", "",
                  confusion((g["tags"][0], compare_verdict(g[det], g["tags"][0], thr[det])) for g in single)]
    return "\n".join(lines) + "\n"


def compare_real(args):
    files = sample(args.n, random.Random(args.seed))
    flexsed = nt.Analyzer()
    finelap = FineLAP("cuda" if torch.cuda.is_available() else "cpu")
    gaps = []
    for k, f in enumerate(files):
        x, sr = sf.read(nt.DATA / f["split"] / f["spk"] / f["audio"], dtype="float32", always_2d=True)
        wav = nt.resample(x.mean(axis=1), sr, nt.SR)
        tracks = {"flexsed": flexsed.tracks(wav), "finelap": finelap.tracks(wav)}
        at = {}
        for t in f["tags"]:
            at.setdefault(t["slot"], []).append(t["tag"])
        for slot, (lo, hi) in enumerate(f["bounds"]):
            gaps.append({"file": f"{f['split']}/{f['spk']}/{f['audio']}", "slot": slot, "tags": at.get(slot, []),
                         **{det: {tag: round(window_max(tr[tag], fs, lo, hi), 4) for tag in COMPARE_TAGS}
                            for det, (tr, fs) in tracks.items()}})
        print(f"{k + 1}/{len(files)} {gaps[-1]['file']}", flush=True)
    with (args.out / "gaps.jsonl").open("w", encoding="utf-8") as fh:
        for g in gaps:
            fh.write(json.dumps(g) + "\n")
    text = "# FlexSED against FineLAP on human-tagged recordings (vinv-tts)\n\n" + report_real(gaps)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def report_tts(rows):
    systems = list(dict.fromkeys(r["system"] for r in rows))
    lines = ["| system | tags | scorer: own / other / nothing | FineLAP: own / other / nothing | agree |",
             "|---|---|---|---|---|"]

    def split(rs, key):
        c = Counter("own" if r[key] == r["tag"] else "nothing" if r[key] == "nothing" else "other" for r in rs)
        return f"{c['own']} / {c['other']} / {c['nothing']}"

    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        lines.append(f"| {s} | {len(rs)} | {split(rs, 'scorer')} | {split(rs, 'finelap_heard')} "
                     f"| {np.mean([r['scorer'] == r['finelap_heard'] for r in rs]):.0%} |")
    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        lines += ["", f"## {s}", "", "Scorer (FlexSED events, nvv_tags.match):", "",
                  confusion((r["tag"], r["scorer"]) for r in rs), "FineLAP:", "",
                  confusion((r["tag"], r["finelap_heard"]) for r in rs)]
    lines += ["", "## Disagreements", "", "| system | item | asked | scorer heard | FineLAP heard | FineLAP scores |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        if r["scorer"] != r["finelap_heard"]:
            scores = ", ".join(f"{c} {v:.2f}" for c, v in r["finelap"].items())
            lines.append(f"| {r['system']} | [{r['id']}]({r['wav']}) | {r['tag']} | {r['scorer']} "
                         f"| {r['finelap_heard']} | {scores} |")
    return "\n".join(lines) + "\n"


def tts(args):
    gaps = [json.loads(line) for line in (args.out / "gaps.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    thr = thresholds(gaps)
    analyzer = nt.Analyzer()
    finelap = FineLAP("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for folder in args.tts:
        items = [json.loads(line) for line in (folder.parent / "items.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        for it in items:
            path = folder / f"{it['id']}.wav"
            x, sr = sf.read(path, dtype="float32", always_2d=True)
            wav = nt.resample(x.mean(axis=1), sr, nt.SR)
            tracks = {"flexsed": analyzer.tracks(wav), "finelap": finelap.tracks(wav)}
            res = analyzer.analyze(wav, it["text"], tracks["flexsed"])
            nt.match(res)
            for t in res["tags"]:
                lo, hi = res["bounds"][t["slot"]]
                win = {det: {c: round(window_max(tr[c], fs, lo, hi), 4) for c in COMPARE_TAGS}
                       for det, (tr, fs) in tracks.items()}
                rows.append({"system": folder.name, "id": it["id"], "wav": path.as_posix(), "tag": t["tag"],
                             "window": t["window"], "status": t["status"],
                             "scorer": {"ok": t["tag"], "misplaced": t["tag"], "unsupported": "nothing"}.get(
                                 t["status"], t.get("heard")),
                             **win, "finelap_heard": compare_verdict(win["finelap"], t["tag"], thr["finelap"])})
        print(f"{folder}: {len(items)} items", flush=True)
    with (args.out / "tts_tags.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    text = "# What FlexSED and FineLAP hear at the tags of synthesized items\n\n" + report_tts(rows)
    (args.out / "tts_summary.md").write_text(text, encoding="utf-8")
    print(text.split("\n## ")[0])


def compare_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["real", "tts"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150, help="real: files per class (all, if fewer), rarest classes first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tts", type=Path, nargs="+", default=[], help="tts: system folders of omnivoice_eval runs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"real": compare_real, "tts": tts}[args.step](args)


# ====================================================================================================================
# Result tables (eval/vc7_results.md): eval.py results   (para env)
#
# Results of train_eval_vc7.sh -> eval/vc7_results.md, and its resume check.
#
#     <para env python> eval.py results complete --out DIR --file scores.jsonl   # exit 0 when every system of
#                                                      # DIR/systems.json has a row for every item of DIR/items.jsonl
#     <para env python> eval.py results report                                   # -> eval/vc7_results.md
#
# Per test set: NVMR (share of tags `unsupported`) and NVPA (share `ok`) from scores.jsonl; WER (Zipformer), SIM-o
# (SS, ECAPA) and DNSMOS (pMOS) from track_a.md; per-class ok counts from scores.jsonl. RTF is the mean over items of
# (prompt encoding + generation) / output length: OmniVoice from eval.py omni-time's durations.jsonl (--extra 0, the
# system name with "_plus0s"), CosyVoice from eval.py synth-cosy's timing.jsonl (its inference_zero_shot call
# encodes the prompt and generates).
# ====================================================================================================================

EVAL = HERE / "eval"
CLASS_ORDER = ["breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
LABEL = {"throatclearing": "throat clearing"}
RESULTS_SYSTEMS = ["base", "omni_vc7_best", "omni_vc7_2000", "omni_vc7raw_best", "omni_vc7raw_2000",
           "cosy_base", "cosy_vc7", "cosy_vc7raw"]
SET_LABEL = {"vc7": "VC7", "vc7raw": "VC7-raw"}
RESULTS_NAMES = {"base": "OmniVoice, released", "cosy_base": "CosyVoice 2, released", "cosy_vc7": "CosyVoice 2 + VC7",
         "cosy_vc7raw": "CosyVoice 2 + VC7-raw"}


def best_step(s):
    """OmniVoice LoRA on set s: the step of the checkpoint in best_checkpoint.txt (None before training ends)."""
    path = HERE / "omnivoice" / "exp" / f"lora_{s}" / "best_checkpoint.txt"
    return int(path.read_text(encoding="utf-8").strip().rsplit("-", 1)[1]) if path.exists() else None


for _s in SET_LABEL:
    _b = best_step(_s)
    RESULTS_NAMES[f"omni_{_s}_best"] = f"OmniVoice + {SET_LABEL[_s]}, step {_b:,} (lowest dev loss)" if _b else         f"OmniVoice + {SET_LABEL[_s]}, lowest dev loss"
    RESULTS_NAMES[f"omni_{_s}_2000"] = f"OmniVoice + {SET_LABEL[_s]}, step 2,000" + (" (= lowest dev loss)" if _b == 2000 else "")
SETS = {
    "test_a": dict(title="public_test_A (4 classes, 210 items, 224 tags)", dir=EVAL / "test_a_vc7",
                   rtf=EVAL / "test_a_vc7_rtf",
                   gt=dict(nvmr=0.0975, nvpa=0.78, per={"breathing": 48, "laughter": 55, "throatclearing": 26, "sniff": 45}),
                   gt_note="GT: the scorer on 100 correct Para-raw rows per class, scored 4-class; per class scaled to 56 "
                           "(as in the thesis)."),
    "test_vn7": dict(title="test-VN-7 (7 classes, 392 items, 56 tags per class)", dir=EVAL / "test_vn7",
                     rtf=EVAL / "test_vn7_rtf",
                     gt=dict(nvmr=0.076, nvpa=0.723,
                             frac={"breathing": 0.77, "laughter": 0.94, "sigh": 0.80, "cough": 0.79,
                                   "throatclearing": 0.44, "sneeze": 0.66, "sniff": 0.66}),
                     gt_note="GT: the scorer on the 100 correct Seed-VC calibration rows per class, 7-class scoring "
                             "(eval/test_vn7/SCORING.md); per class NVPA x 56, rounded."),
}


def complete(args):
    path = args.out / args.file
    if not all(p.exists() for p in (path, args.out / "items.jsonl", args.out / "systems.json")):
        return 1
    items = {r["id"] for r in read_jsonl(args.out / "items.jsonl")}
    systems = json.loads((args.out / "systems.json").read_text(encoding="utf-8"))
    have = defaultdict(set)
    for r in read_jsonl(path):
        have[r["system"]].add(r["id"])
    missing = {s: len(items - have[s]) for s in systems if items - have[s]}
    if missing:
        print(f"{path}: rows missing {missing}")
    return 1 if missing else 0


def track_a(d):
    """track_a.md -> {system: {column: value}}"""
    lines = [l for l in (d / "track_a.md").read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return {cells[0]: dict(zip(head, cells)) for cells in
            ([c.strip() for c in l.strip("|").split("|")] for l in lines[2:])}


def rtf(conf, system):
    if system.startswith("cosy_"):
        path = conf["dir"] / "timing.jsonl"
        rows = {r["id"]: r for r in read_jsonl(path) if r["system"] == system} if path.exists() else {}
        vals = [r["gen_s"] / r["out_s"] for r in rows.values()]
    else:
        path = conf["rtf"] / "durations.jsonl"
        name = system
        if system.endswith("_2000") and best_step(system[len("omni_"):-len("_2000")]) == 2000:
            name = system[:-len("_2000")] + "_best"  # the same checkpoint: timed once
        rows = {r["id"]: r for r in read_jsonl(path) if r["system"] == f"{name}_plus0s"} if path.exists() else {}
        vals = [(r["gen_s"] + r["prompt_s"]) / r["out_s"] for r in rows.values()]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def set_tables(key, conf):
    d = conf["dir"]
    scores = [r for r in read_jsonl(d / "scores.jsonl") if r["system"] in RESULTS_SYSTEMS]
    ta = track_a(d)
    tags = defaultdict(list)
    for r in scores:
        tags[r["system"]] += r["tags"]
    classes = [c for c in CLASS_ORDER if any(t["tag"] == c for ts in tags.values() for t in ts)]
    n_items = len(read_jsonl(d / "items.jsonl"))
    L = [f"## {conf['title']}", "",
         f"Outputs: `{d.relative_to(HERE).as_posix()}` ({n_items} items per system). "
         "NVMR: share of tags with nothing at the tag (`unsupported`); NVPA: share of tags rendered at their position "
         "(`ok`); WER: Zipformer, %; SIM-o: ECAPA cosine to the voice prompt; DNSMOS: P.835 OVRL; RTF: (prompt "
         "encoding + generation) / output length, mean over items, after one untimed warm-up (RTX 5070 Ti).", "",
         "| system | NVMR | NVPA | WER % | SIM-o | DNSMOS | RTF |", "|---|---|---|---|---|---|---|",
         f"| GT (correct audio) | {conf['gt']['nvmr']:.4f} | {conf['gt']['nvpa']:.4f} | - | - | - | - |"]
    per_rows = []
    for s in RESULTS_SYSTEMS:
        ts = tags.get(s, [])
        if not ts:
            L.append(f"| {RESULTS_NAMES[s]} (`{s}`) | not scored | | | | | |")
            continue
        st = Counter(t["status"] for t in ts)
        row = ta.get(s, {})
        nvpa = st["ok"] / len(ts)
        nvpa_ta = row.get("NVPA")
        if nvpa_ta is not None and abs(float(nvpa_ta) - nvpa) > 0.0006:
            print(f"WARNING {key} {s}: NVPA {nvpa:.4f} vs track_a.md {nvpa_ta}", file=sys.stderr)
        wer = row.get("WER (Zipformer)")
        r, n = rtf(conf, s)
        rtf_s = "-" if r is None else (f"{r:.2f}" if n == n_items else f"{r:.2f} ({n} items)")
        L.append(f"| {RESULTS_NAMES[s]} (`{s}`) | {st['unsupported'] / len(ts):.4f} | {nvpa:.4f} "
                 f"| {float(wer) * 100:.1f} | {row.get('SS (ECAPA)', '-')} | {row.get('pMOS (DNSMOS)', '-')} | {rtf_s} |"
                 if wer else f"| {RESULTS_NAMES[s]} (`{s}`) | {st['unsupported'] / len(ts):.4f} | {nvpa:.4f} | - | - | - | {rtf_s} |")
        per = {c: (sum(t["status"] == "ok" for t in ts if t["tag"] == c), sum(t["tag"] == c for t in ts)) for c in classes}
        per_rows.append(f"| {RESULTS_NAMES[s]} | " + " | ".join(f"{ok}" if n == 56 else f"{ok}/{n}" for ok, n in per.values())
                        + f" | {st['ok']}/{len(ts)} |")
    gt = conf["gt"]
    gt_per = gt.get("per") or {c: round(f * 56) for c, f in gt["frac"].items()}
    L += ["", f"Tags rendered at their position (`ok`), per class, out of 56 each:", "",
          "| system | " + " | ".join(LABEL.get(c, c) for c in classes) + " | all |",
          "|---|" + "---|" * (len(classes) + 1),
          "| GT (correct audio) | " + " | ".join(str(gt_per[c]) for c in classes)
          + f" | {sum(gt_per[c] for c in classes)}/{56 * len(classes)} |"] + per_rows
    if "frac" in gt:
        L += ["", "GT NVPA per class: " + ", ".join(f"{LABEL.get(c, c)} {gt['frac'][c]:.2f}" for c in classes)
              + f"; mean {gt['nvpa']:.3f}."]
    # where the misses went
    L += ["", "Tag outcomes (all classes): ok / one word off (`misplaced`) / another class heard (`other_class`) / "
          "nothing (`unsupported`):", "", "| system | ok | one word off | other class | nothing | other class heard as |",
          "|---|---|---|---|---|---|"]
    for s in RESULTS_SYSTEMS:
        ts = tags.get(s, [])
        if not ts:
            continue
        st = Counter(t["status"] for t in ts)
        heard = Counter(t["heard"] for t in ts if t["status"] == "other_class" and t.get("heard"))
        L.append(f"| {s} | {st['ok']} | {st['misplaced']} | {st['other_class']} | {st['unsupported']} "
                 f"| {', '.join(f'{k} {v}' for k, v in heard.most_common())} |")
    L += ["", conf["gt_note"], ""]
    return L


def times():
    path = HERE / "train_eval_vc7.times"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, what, t = line.split()
            out.setdefault(name, {})[what] = int(t)
    return out


def hours(t, name):
    t = t.get(name, {})
    return f"{(t['end'] - t['start']) / 3600:.2f} h" if "start" in t and "end" in t and t["end"] >= t["start"] else "-"


def data_rows(s):
    out = {}
    for split in ("train", "dev"):
        lst = HERE / "omnivoice" / s / "tokens" / split / "data.lst"
        if lst.exists():
            n = sec = 0
            for line in lst.read_text(encoding="utf-8").splitlines():
                _, _, k, x = line.split()
                n, sec = n + int(k), sec + float(x)
            out[split] = (n, sec / 3600)
    return out


def omni_details(s, t):
    out = HERE / "omnivoice" / "exp" / f"lora_{s}"
    log = (out / "train.log").read_text(encoding="utf-8", errors="replace") if (out / "train.log").exists() else ""
    evals = [(int(a), float(b)) for a, b in re.findall(r"Running evaluation at step (\d+)\.\.\.\s.*?Eval Loss: ([\d.]+)",
                                                        log, flags=re.S)]
    smoothed = re.findall(r"Smoothed eval loss ([\d.]+) \(best ([\d.]+) around step (\d+)", log)
    conv = re.findall(r"Converged at step (\d+)", log)
    best = (out / "best_checkpoint.txt").read_text(encoding="utf-8").strip() if (out / "best_checkpoint.txt").exists() else "-"
    bstep = int(best.rsplit("-", 1)[1]) if best != "-" else None
    raw_at_best = dict(evals).get(bstep)
    stamps = re.findall(r"^(\d\d/\d\d/\d{4} \d\d:\d\d:\d\d) - ", log, flags=re.M)
    fmt = "%m/%d/%Y %H:%M:%S"
    wall = (f"{(datetime.datetime.strptime(stamps[-1], fmt) - datetime.datetime.strptime(stamps[0], fmt)).total_seconds() / 3600:.2f} h"
            if len(stamps) > 1 else hours(t, "omni_" + s))
    keep = HERE / "omnivoice" / "exp" / f"lora_{s}" / "checkpoint-2000"
    keep = "checkpoint-2000" if keep.exists() else f"`omnivoice/exp/lora_{s}_keep/checkpoint-2000` (pruned from the run)"
    rows = data_rows(s)
    return [f"- **OmniVoice + {s}** (`omnivoice/exp/lora_{s}`): "
            + (f"train {rows['train'][0]:,} rows ({rows['train'][1]:.1f} h), dev {rows['dev'][0]:,} rows; " if len(rows) == 2 else "")
            + (f"stopped at step {conv[-1]} (patience 6)" if conv else f"last eval at step {evals[-1][0]}" if evals else "no log")
            + f"; best checkpoint `{best}`"
            + (f", smoothed dev loss {smoothed[-1][1]}" if smoothed else "")
            + (f" (single eval at that step {raw_at_best:.4f})" if raw_at_best else "")
            + f"; also evaluated: {keep}; wall time {wall} (train.log, first to last line).",
            "  - dev loss per eval: " + ", ".join(f"{a}: {b:.3f}" for a, b in evals)]


def cosy_details(s, t):
    import yaml

    exp = HERE / "cosyvoice" / "exp" / f"llm_{s}"
    ck = []
    for y in sorted(exp.glob("epoch_*.yaml")):
        info = yaml.load(y.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        ck.append((y.stem, int(info["step"]), float(info["loss_dict"]["loss"]), info.get("save_time", "")))
    ck.sort(key=lambda c: c[1])
    best3 = sorted(ck, key=lambda c: c[2])[:3]
    n_train = sum(1 for _ in open(HERE / "cosyvoice" / "data" / s / "train" / "wav.scp", encoding="utf-8")) \
        if (HERE / "cosyvoice" / "data" / s / "train" / "wav.scp").exists() else None
    parquet = {}
    elog = HERE / "cosyvoice" / f"extract_{s}.log"
    if elog.exists():
        for m in re.finditer(r"(\d+) utterances -> \d+ shards in .*/(train|dev)/parquet", elog.read_text(encoding="utf-8", errors="replace")):
            parquet[m.group(2)] = int(m.group(1))
    return [f"- **CosyVoice 2 + {s}** (`cosyvoice/exp/llm_{s}` -> `cosyvoice/models/CosyVoice2-0.5B-{s}`): "
            + (f"train {n_train:,} rows" if n_train else "")
            + (f" ({parquet.get('train', '?'):,} with speech tokens), dev {parquet.get('dev', '?')}" if parquet else "")
            + (f"; {ck[-1][1]:,} steps over 3 epochs" if ck else "; no checkpoints")
            + (f"; averaged: " + ", ".join(f"{n} (cv loss {l:.4f})" for n, _, l, _ in best3) if best3 else "")
            + f"; training wall time {hours(t, 'cosy_' + s)} (features {hours(t, 'feats_' + s)}, CPU, alongside "
              "the OmniVoice trainings).",
            "  - cv loss per checkpoint: " + ", ".join(f"{n} (step {st}): {l:.4f}" for n, st, l, _ in ck)]


def results_report(args):
    L = ["# VC7 and VC7-raw: OmniVoice and CosyVoice 2 trained on each, public_test_A and test-VN-7", "",
         f"Written by `eval.py results report` ({datetime.datetime.now():%Y-%m-%d %H:%M}) from the outputs of "
         "`train_eval_vc7.sh`. Each metric is reported on its own (no combined score). Systems: the released models "
         "(OmniVoice `base`, CosyVoice 2 `cosy_base` = `cosyvoice/pretrained_models/CosyVoice2-0.5B`) and each model "
         "fine-tuned on VC7 (Seed-VC clips) and on VC7-raw (the same rows with the clip as recorded).", ""]
    for key, conf in SETS.items():
        if (conf["dir"] / "scores.jsonl").exists() and (conf["dir"] / "track_a.md").exists():
            L += set_tables(key, conf)
        else:
            L += [f"## {conf['title']}", "", "not scored yet", ""]
    t = times()
    L += ["## Training", "",
          "OmniVoice: LoRA (r 64, alpha 128) with `omnivoice/config/train_config_lora.json` (LR 1e-4 cosine, 3% warm-up, "
          "4096-token batches, accumulation 2), `omnivoice_finetune.sh` stage 2: MAX_VRAM_GB 10, gradient checkpointing, "
          "dev eval every 500 steps, early stop after 6 evals without improvement of the dev loss smoothed over the last "
          "evals; evaluated at `best_checkpoint.txt` - the Para-raw run's settings. CosyVoice 2: LLM supervised "
          "fine-tune with `cosyvoice/conf/cosyvoice2_para_3ep.yaml` (constant LR 2e-5 after 2,500 warm-up steps, 3 "
          "epochs, max_frames_in_batch 1000, accum_grad 4, cv every 2,000 steps), 1 loader worker, prefetch 10, average "
          "of the 3 checkpoints with the lowest cv loss - the CosyVoice2-0.5B-para-raw recipe.", ""]
    for s in ("vc7", "vc7raw"):
        L += omni_details(s, t)
    for s in ("vc7", "vc7raw"):
        L += cosy_details(s, t)
    L += ["", "For comparison, Para-raw: OmniVoice stopped at step 5,500, best checkpoint 2,000 (smoothed dev loss "
          "4.1695), 1.8 h; CosyVoice 2 8,298 steps, averaged epoch_1_whole (3.6826), epoch_2_step_8000 (3.7041), "
          "epoch_1_step_4000 (3.7179), 1.5 h.", ""]
    out = EVAL / "vc7_results.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


def results_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["complete", "report"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--file")
    args = ap.parse_args()
    return {"complete": complete, "report": results_report}[args.step](args) or 0


# ====================================================================================================================
# How the released models fail at a tag: eval.py stock-fail   (para env, run in VLSP with PYTHONPATH=VLSP (align); Python with faster-whisper (whisper); any (report))
#
# How do the released (stock) models fail at a tag? Two steps, two environments.
#
#   align   (para env, run in VLSP): the scorer's word alignment and verdict per tag, plus the length and loudness of
#           the bare word gap at the tag  -> <run>/stock_fail/align.jsonl
#   whisper (system python with faster-whisper): Whisper large-v3 on each tag's gap (+- 0.6 s) with English allowed,
#           and on the whole utterance (language detected)            -> <run>/stock_fail/whisper.jsonl
#   report  (either): one failure mode per tag                       -> <run>/stock_fail/report.md, cases.jsonl
#
# Failure modes, first that applies:
#   rendered    the scorer confirms the sound (ok or one word off)
#   read aloud  Whisper hears the tag's English name, or the bracketed tag, at the gap; or (OmniVoice only) the
#               Vietnamese ASR transcript has extra syllables at the tag, e.g. "se" for [sneeze], "sép" for [sniff]
#   skipped     no pause at the tag: the two words run together (gap under 0.15 s)
#   pause       a pause but no sound in it (loudest 50 ms frame 30 dB or more below speech)
#   wrong sound a sound in the pause that is not the tag's class (the scorer's other-class verdict, or nothing heard)
# ====================================================================================================================

FAIL_SYSTEMS = ["base", "cosy_base"]
FAIL_NAMES = {"base": "OmniVoice, released", "cosy_base": "CosyVoice 2, released"}
NO_GAP_S, SILENT_DB, FRAME_S, FAIL_PAD_S = 0.15, -30.0, 0.05, 0.6
SPOKEN = {"breathing": ["breath"], "laughter": ["laugh"], "throatclearing": ["throat", "clearing", "clear"],
          "sniff": ["sniff"], "sigh": ["sigh"], "cough": ["cough"], "sneeze": ["sneez"]}


def items(run):
    return [json.loads(l) for l in (run / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def align(run, out):
    import numpy as np
    import soundfile as sf
    import nvv_tags as nt
    if any(f"[{t}]" in it["text"] for it in items(run) for t in ("sigh", "cough", "sneeze")):
        nt.enable_extra_classes([it["text"] for it in items(run)])
    an = nt.Analyzer()
    with (out / "align.jsonl").open("w", encoding="utf-8") as fh:
        for system in FAIL_SYSTEMS:
            for it in items(run):
                path = run / system / f"{it['id']}.wav"
                x, sr = sf.read(path, dtype="float32", always_2d=True)
                wav = nt.resample(x.mean(axis=1), sr, nt.SR)
                res = an.analyze(wav, it["text"], an.tracks(wav))
                nt.match(res)
                hop = int(FRAME_S * nt.SR)
                lv = np.array([10 * np.log10(np.mean(wav[i:i + hop] ** 2) + 1e-10) for i in range(0, len(wav) - hop, hop)])
                speech = float(np.percentile(lv, 90))
                for t in res["tags"]:
                    lo, hi = res["bounds"][t["slot"]]
                    a, b = int(np.ceil(lo / FRAME_S)) + 1, min(len(lv), int(hi / FRAME_S) - 1)
                    fh.write(json.dumps({"system": system, "id": it["id"], "text": it["text"], "tag": t["tag"],
                                         "slot": t["slot"], "status": t["status"], "heard": t.get("heard"),
                                         "gap": [round(lo, 2), round(hi, 2)], "dur": round(len(wav) / nt.SR, 2),
                                         "peak_db": round(float(lv[a:b].max() - speech), 1) if b > a else None,
                                         "wav": path.as_posix()}, ensure_ascii=False) + "\n")
            print(system, flush=True)


def whisper(out):
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3", device="cuda", compute_type="float16")
    rows = [json.loads(l) for l in (out / "align.jsonl").read_text(encoding="utf-8").splitlines()]
    utt = {}
    with (out / "whisper.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            x, sr = sf.read(r["wav"], dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if sr != 16000:
                x = np.interp(np.arange(0, len(x), sr / 16000), np.arange(len(x)), x).astype("float32")
            if r["wav"] not in utt:
                segs, info = m.transcribe(x, beam_size=1)
                utt[r["wav"]] = (info.language, round(info.language_probability, 2), " ".join(s.text for s in segs).strip())
            lo, hi = r["gap"]
            seg = x[int(max(0, lo - FAIL_PAD_S) * 16000):int((hi + FAIL_PAD_S) * 16000)]
            segs, _ = m.transcribe(seg, language="en", beam_size=1, condition_on_previous_text=False,
                                   initial_prompt="[breathing] [laughter] [throatclearing] [sniff]")
            fh.write(json.dumps({"system": r["system"], "id": r["id"], "slot": r["slot"], "lang": utt[r["wav"]][0],
                                 "lang_p": utt[r["wav"]][1], "utt_text": utt[r["wav"]][2],
                                 "gap_text": " ".join(s.text for s in segs).strip()}, ensure_ascii=False) + "\n")


def extra_syllables(r, hyp):
    """Words of the Zipformer transcript inserted at the tag's slot (none for laughter, whose 'ha' is a laugh)."""
    import difflib
    ref = re.sub(r"[^\w\s]", " ", re.sub(r"\[\w+\]", " ", r["text"]).lower()).split()
    hyp = hyp.lower().split()
    ops = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_opcodes()
    return [w for op, i1, i2, j1, j2 in ops if op in ("insert", "replace") and abs(i1 - r["slot"]) <= 1
            for w in hyp[j1:j2]] if r["tag"] != "laughter" else []


def mode(r, w, hyp=None):
    if r["status"] in ("ok", "misplaced"):
        return "rendered"
    g = (w["gap_text"] if w else "").lower()
    if f"[{r['tag']}]" in g or any(k in g for k in SPOKEN[r["tag"]]):
        return "read aloud"
    if hyp is not None and extra_syllables(r, hyp):
        return "read aloud"
    if r["peak_db"] is None or r["gap"][1] - r["gap"][0] < NO_GAP_S:
        return "skipped"
    if r["peak_db"] < SILENT_DB:
        return "pause"
    return "wrong sound"


def fail_report(run, out):
    rows = [json.loads(l) for l in (out / "align.jsonl").read_text(encoding="utf-8").splitlines()]
    wp = out / "whisper.jsonl"
    ws = {(w["system"], w["id"], w["slot"]): w for w in map(json.loads, wp.read_text(encoding="utf-8").splitlines())} \
        if wp.exists() else {}
    order = ["rendered", "read aloud", "skipped", "pause", "wrong sound"]
    lines = [f"# How the released models fail at a tag ({run.name})", ""]
    cases = []
    # Zipformer transcripts: only for OmniVoice, the released CosyVoice 2 does not speak Vietnamese
    off = {(d["id"], d["system"]): d["zipformer"] for d in
           map(json.loads, (run / "official.jsonl").read_text(encoding="utf-8").splitlines())}
    for system in FAIL_SYSTEMS:
        rs = [r for r in rows if r["system"] == system]
        for r in rs:
            r["mode"] = mode(r, ws.get((system, r["id"], r["slot"])),
                             off.get((r["id"], system)) if system == "base" else None)
            w = ws.get((system, r["id"], r["slot"]), {})
            cases.append({**r, "gap_text": w.get("gap_text"), "lang": w.get("lang"), "utt_text": w.get("utt_text")})
        lines += [f"## {FAIL_NAMES[system]}", "", "| class | n | " + " | ".join(order) + " |",
                  "|---|---|" + "---|" * len(order)]
        for tag in list(dict.fromkeys(r["tag"] for r in rs)) + ["all"]:
            sub = [r for r in rs if tag in ("all", r["tag"])]
            c = Counter(r["mode"] for r in sub)
            lines.append(f"| {tag} | {len(sub)} | " + " | ".join(f"{c[m]/len(sub):.0%}" for m in order) + " |")
        if ws:
            langs = Counter(ws[(system, r["id"], r["slot"])]["lang"] for r in rs if (system, r["id"], r["slot"]) in ws)
            lines += ["", "Language Whisper detects in the whole output (per tag): "
                      + ", ".join(f"{k} {v}" for k, v in langs.most_common(5))]
        wrong = Counter(r["heard"] or "nothing" for r in rs if r["mode"] == "wrong sound")
        lines += ["", "wrong sound, what the scorer heard: " + ", ".join(f"{k} {v}" for k, v in wrong.most_common()), ""]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("\n".join(lines))


def fail_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["align", "whisper", "report"])
    ap.add_argument("--run", type=Path, required=True)
    a = ap.parse_args()
    o = a.run / "stock_fail"
    o.mkdir(exist_ok=True)
    {"align": lambda: align(a.run, o), "whisper": lambda: whisper(o), "report": lambda: fail_report(a.run, o)}[a.step]()



COMMANDS = {"make-test-vn7": testvn_main, "synth-cosy": cosy_main, "omni-time": time_main, "score": score_main,
            "calib": calib_main, "check": check_main, "compare": compare_main, "results": results_main,
            "stock-fail": fail_main}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        return 0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2
    command = sys.argv[1]
    sys.argv = [f"eval.py {command}"] + sys.argv[2:]  # each command parses its own arguments
    return COMMANDS[command]()


if __name__ == "__main__":
    sys.exit(main())
