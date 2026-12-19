"""Source-independent steps: cut a tagged event out of an utterance, check it, and record the result.

A source module (nvs38k, fsd50k) turns each of its items into events, each with a `region` where the
tagged sound was detected. cut_event() then
  - tightens the region's edges with frame energy inside region +/- REGION_MARGIN_S, pads by PAD_S
    and fades by FADE_S;
  - checks it: FlexSED scores the class over the sound, scores no original VocalSound class
    higher and finds none of the recording's other known sounds; a Qwen3-ASR transcript has no
    lexical words (speech overlap); the sound's length is in LENGTH_LIMITS_S; SNR against the
    utterance's noise floor; clipping.
run_items() writes the clips and one QC record per event, and resumes from the QC file.
"""
import json
from collections import Counter, defaultdict
from functools import cached_property
from itertools import islice

import soundfile as sf

from nvv import audio
from nvv.verify import SpeechDetector, TagConfirmer

SR = 16000
LENGTH_LIMITS_S = {  # duration of the detected sound, before padding
    "breathing": (0.2, 2.5),
    "burp": (0.15, 3.0),
    "crying": (0.5, 8.0),
    "gasp": (0.15, 1.5),
    "grunt": (0.15, 2.0),
    "moan": (0.3, 4.0),
    "pant": (0.3, 4.0),
    "screaming": (0.3, 4.0),
    "snoring": (0.4, 5.0),
    "yawn": (0.8, 4.0),
    "yell": (0.2, 4.0),
}
MIN_TAG_SCORE = 0.5
REGION_MARGIN_S = 0.2
PAD_S = 0.075
FADE_S = 0.01
MIN_SNR_DB = 6.0
MAX_CLIPPED = 0.001


class Models:
    def __init__(self, device, config):
        self.device = device
        self.names = config.models
        self.confirmer = TagConfirmer(config.paths.flexsed_dir, config.models.flexsed_ckpt, device)
        self.speech = SpeechDetector(device, config.models.asr)

    @cached_property
    def aligner(self):
        from nvv.align import ForcedAligner  # only sources with transcripts need it

        return ForcedAligner(self.device, self.names.aligner)


def r3(*values):
    return [round(float(v), 3) for v in values]


def cut_event(wav16, region, cls, lang, models, posteriors, reasons, margin=REGION_MARGIN_S, others=()):
    """Cut the `cls` event detected in `region` (start_s, end_s) of `wav16` and check it.
    `posteriors` are FlexSED's for the whole of wav16 (including the `others` prompts, sounds known
    to be in the recording that must be absent from the cut); `lang` is the ASR language name (e.g.
    "Chinese"; None = detect); `reasons` holds the source's own reject reasons and is extended; the sound may extend up
    to `margin` seconds past the region. Returns (QC fields, faded clip or None); the event is
    accepted when `reasons` ends up empty."""
    duration = len(wav16) / SR
    search = (max(0.0, region[0] - margin), min(duration, region[1] + margin))
    rec = {"region": r3(*region), "search": r3(*search)}

    db = audio.frame_db(wav16, SR)
    floor = audio.noise_floor_db(db)
    sound = audio.active_region(db, *search, prior=region, floor_db=floor)
    if sound is not None:
        # A run reaching an inner edge of the search window never went quiet there: it continues into
        # neighbouring sound, usually speech. Cut that side at the detected region's edge, unpadded.
        cut_start = search[0] > 0 and sound[0] - search[0] < audio.HOP_S
        cut_end = search[1] < duration and search[1] - sound[1] < audio.HOP_S
        sound = (max(sound[0], region[0]) if cut_start else sound[0], min(sound[1], region[1]) if cut_end else sound[1])
        rec["cut_at_region"] = [bool(cut_start), bool(cut_end)]
    if sound is None or sound[1] <= sound[0]:
        return rec | {"reasons": reasons + ["no_sound"]}, None
    start = sound[0] if cut_start else max(0.0, sound[0] - PAD_S)
    end = sound[1] if cut_end else min(duration, sound[1] + PAD_S)
    clip = wav16[int(start * SR):int(end * SR)]

    sound_dur = sound[1] - sound[0]
    lo, hi = LENGTH_LIMITS_S[cls]
    if sound_dur < lo:
        reasons.append("too_short")
    elif sound_dur > hi:
        reasons.append("too_long")
    sound_db = db[int(sound[0] / audio.HOP_S):int((sound[1] - audio.FRAME_S) / audio.HOP_S) + 1]
    snr = audio.power_mean_db(sound_db) - floor
    if snr < MIN_SNR_DB:
        reasons.append("low_snr")
    clipped = audio.clipped_fraction(clip)
    if clipped > MAX_CLIPPED:
        reasons.append("clipping")
    scores = models.confirmer.score(posteriors, sound, cls, others)
    if scores["tag_score"] < MIN_TAG_SCORE:
        reasons.append("low_tag_score")
    if scores["vocalsound_score"] >= max(MIN_TAG_SCORE, scores["tag_score"]):
        reasons.append("vocalsound_class")
    if scores["other_score"] >= MIN_TAG_SCORE:
        reasons.append("other_sound")
    asr_text, words = models.speech(clip, lang)
    if words:
        reasons.append("speech_overlap")

    overlap = max(0.0, min(sound[1], region[1]) - max(sound[0], region[0]))
    union = max(sound[1], region[1]) - min(sound[0], region[0])
    rec |= {
        "sound": r3(*sound), "clip": r3(start, end), "clip_dur": round(len(clip) / SR, 3),
        "sound_dur": round(sound_dur, 3), "region_iou": round(overlap / union, 3),
        # Sound runs into the utterance boundary, so the source's segmentation may have cut it off.
        "edge_cut": bool(sound[0] < audio.HOP_S or sound[1] > duration - audio.HOP_S), "snr_db": round(snr, 1),
        "clipped_frac": round(clipped, 5), **{k: v if k == "sed_scores" else round(v, 3) for k, v in scores.items()},
        "asr_text": asr_text, "asr_words": words, "reasons": reasons,
    }
    return rec, audio.fade(clip, SR, FADE_S)


def read_jsonl(path):
    """Rows of a JSONL file; a torn last line from an interrupted run is skipped (and redone)."""
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def run_items(items, process, qc_file, paths, keep_rejected, limit):
    """Process (item_id, item) pairs not yet in `qc_file`, at most `limit` of them.

    process(item) returns [(record, clip or None)], one per event; each record carries "spk_id",
    "class", "take" (unique per speaker and class) and "reasons". Accepted clips go to audio_dir,
    rejected ones to rejected_dir when keep_rejected."""
    qc_file.parent.mkdir(parents=True, exist_ok=True)
    done = {r["item_id"] for r in read_jsonl(qc_file)} if qc_file.exists() else set()
    todo = ((item_id, item) for item_id, item in items if item_id not in done)
    with qc_file.open("a", encoding="utf-8") as f:
        if f.tell() and qc_file.read_bytes()[-1:] != b"\n":
            f.write("\n")  # end a line torn by an interrupted run so the next record starts clean
        for item_id, item in islice(todo, limit):
            for rec, clip in process(item):
                rec = {"item_id": item_id} | rec
                rec["status"] = "rejected" if rec["reasons"] else "accepted"
                if clip is not None and (rec["status"] == "accepted" or keep_rejected):
                    out_dir = paths.audio_dir if rec["status"] == "accepted" else paths.rejected_dir
                    out_dir.mkdir(parents=True, exist_ok=True)
                    path = out_dir / f"{rec['spk_id']}_{rec['take']}_{rec['class']}.wav"
                    sf.write(path, clip, SR, subtype="PCM_16")
                    rec["audio"] = path.as_posix()
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{item_id} {rec['class']:9s} {rec['status']} {' '.join(rec['reasons'])}", flush=True)
            f.flush()


def write_vocalsound_jsonl(metadata_dir, source):
    """Rebuild <source>.jsonl from every qc/<source>/ file (so parallel or resumed runs all land in it)
    and print per-class counts."""
    rows = [r for qc in sorted((metadata_dir / "qc" / source).glob("*.jsonl")) for r in read_jsonl(qc)]
    out = metadata_dir / f"{source}.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            if r["status"] == "accepted":
                vs_row = {"audio": r["audio"], "spk_id": r["spk_id"], "answer": r["class"].capitalize(),
                          "age_group": None, "duration": r["clip_dur"]}
                f.write(json.dumps(vs_row, ensure_ascii=False) + "\n")
    tmp.replace(out)

    stats = defaultdict(Counter)
    for r in rows:
        stats[r["class"]].update([r["status"], *r["reasons"]])
    for cls, counts in sorted(stats.items()):
        total = counts["accepted"] + counts["rejected"]
        reasons = ", ".join(f"{k}={v}" for k, v in counts.most_common() if k not in ("accepted", "rejected"))
        print(f"{cls:9s} {counts['accepted']:4d}/{total:<4d} accepted  {reasons}")
    print(f"VocalSound manifest: {out}")
