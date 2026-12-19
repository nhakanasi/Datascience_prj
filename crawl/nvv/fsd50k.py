"""FSD50K: Freesound clips with clip-level labels only (no onsets), up to 30 s long.

The collection labels (metadata/collection/) name finer classes than the 200-class ground truth,
e.g. Yawn, Grunt and Wail_and_moan, which the ground truth files under Human_voice. A clip is a
candidate when exactly one of its collection labels is in LABEL_CLASS. Its other labels are sounds
known to be in the recording: each becomes a FlexSED prompt that must stay below the confirmation
threshold over a cut ("other_sound" otherwise), so events can be cut from mixtures too. Labels of
VocalSound classes are left to the VocalSound check, and IGNORED_LABELS are parent classes, not
separate sounds. Clips with two of our labels are skipped: their events could not be told apart.
Clips where annotators rated the label present but not predominant are kept (the localisation
below handles them) and flagged in QC.

FlexSED's posterior track for the class prompt locates the events: frames >= DETECT_THRESHOLD,
gaps up to MERGE_GAP_S bridged. Each event region is cut and checked like any other source's; every
accepted event of a clip is kept (they share its speaker id).

Speakers: the Freesound uploader, numbered SPK_BASE + its index among all uploaders, sorted.
"""
import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from huggingface_hub import hf_hub_download

from nvv import audio
from nvv.pipeline import MIN_TAG_SCORE, SR, cut_event, run_items
from nvv.verify import CLASS_PROMPTS, VOCALSOUND_PROMPTS

REPO = "Fhrozen/FSD50k"  # one wav per clip, unlike the official release's split zips
PARTS = ("dev", "eval")
METADATA = [
    *(f"labels/{part}.csv" for part in PARTS),
    *(f"metadata/collection/collection_{part}.csv" for part in PARTS),
    *(f"metadata/{part}_clips_info_FSD50K.json" for part in PARTS),
    "metadata/pp_pnp_ratings_FSD50K.json",
]
LABEL_CLASS = {
    "Breathing": "breathing", "Burping_and_eructation": "burp", "Crying_and_sobbing": "crying", "Gasp": "gasp",
    "Grunt": "grunt", "Wail_and_moan": "moan", "Pant": "pant", "Screaming": "screaming", "Snoring": "snoring",
    "Yawn": "yawn", "Yell": "yell",
}
IGNORED_LABELS = {"Human_voice", "Respiratory_sounds"}
DETECT_THRESHOLD = MIN_TAG_SCORE
MERGE_GAP_S = 0.3
# FlexSED's region often covers only the core of a long sound (a yawn's peak). These clips carry no
# speech beside the event, so its energy may be followed this far past the region.
REGION_MARGIN_S = 1.0
SPK_BASE = 200000


def select(root):
    """Candidate clips: [{"part", "fname", "path", "fsd_label", "other_labels", "class", "spk_id",
    "license", "predominant"}]."""
    info = {}
    for part in PARTS:
        info |= json.loads((root / "metadata" / f"{part}_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    ratings = json.loads((root / "metadata" / "pp_pnp_ratings_FSD50K.json").read_text(encoding="utf-8"))
    spk = {u: f"u{SPK_BASE + i}" for i, u in enumerate(sorted({ci["uploader"] for ci in info.values()}))}

    clips = []
    for part in PARTS:
        with (root / "metadata" / "collection" / f"collection_{part}.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                labels, mids = r["labels"].split(","), r["mids"].split(",")
                targets = [label for label in labels if label in LABEL_CLASS]
                if len(targets) != 1:
                    continue
                label = targets[0]
                ci = info[r["fname"]]
                votes = ratings.get(r["fname"], {}).get(mids[labels.index(label)], [])
                clips.append({
                    "part": part, "fname": r["fname"], "path": f"clips/{part}/{r['fname']}.wav",
                    "fsd_label": label, "other_labels": [o for o in labels if o != label and o not in IGNORED_LABELS],
                    "class": LABEL_CLASS[label], "spk_id": spk[ci["uploader"]],
                    "license": ci["license"], "predominant": bool(votes) and all(v == 1.0 for v in votes),
                })
    return clips


def download(root, workers=8):
    """Fetch the metadata, then every candidate clip not on disk yet."""
    for path in METADATA:
        hf_hub_download(REPO, path, repo_type="dataset", local_dir=root)
    todo = [c["path"] for c in select(root) if not (root / c["path"]).is_file()]
    print(f"downloading {len(todo)} clips")
    failed = []

    def fetch(path):
        try:
            hf_hub_download(REPO, path, repo_type="dataset", local_dir=root)
        except Exception as e:  # one missing clip shouldn't lose the rest
            failed.append(f"{path}: {e}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, todo))
    if failed:
        print(f"{len(failed)} downloads failed (re-run to retry), e.g. {failed[0]}")


def detect(track, frame_s):
    """(start_s, end_s) runs of frames >= DETECT_THRESHOLD, bridging gaps up to MERGE_GAP_S."""
    on = np.flatnonzero(track >= DETECT_THRESHOLD)
    if len(on) == 0:
        return []
    splits = np.flatnonzero(np.diff(on) > MERGE_GAP_S / frame_s + 1)
    return [(run[0] * frame_s, (run[-1] + 1) * frame_s) for run in np.split(on, splits + 1)]


def label_prompt(label):
    """FlexSED prompt in AudioSet wording: "Male_speech_and_man_speaking" -> "Male speech, man speaking"."""
    return label.replace("_and_", ", ").replace("_", " ")


def process(clip, root, models):
    wav, sr = audio.decode((root / clip["path"]).read_bytes())
    wav16 = audio.resample(wav, sr, SR)
    cls = clip["class"]
    base = {k: clip[k] for k in ("spk_id", "class", "fsd_label", "other_labels", "license", "predominant")}
    base["duration"] = round(len(wav16) / SR, 3)
    # A label sharing the class's own prompt (Shout on a Yell clip) is the event itself, not another sound.
    others = [p for p in map(label_prompt, clip["other_labels"]) if p not in VOCALSOUND_PROMPTS + [CLASS_PROMPTS[cls]]]

    posteriors = models.confirmer.posteriors(wav16, others)
    regions = detect(models.confirmer.track(posteriors, cls), posteriors.frame_s)
    if not regions:
        return [(base | {"reasons": ["no_event"]}, None)]
    results = []
    # Events are at least one frame plus a MERGE_GAP_S gap apart, so a 30 s clip has < 100 of them.
    for k, region in enumerate(regions):
        fields, cut = cut_event(wav16, region, cls, None, models, posteriors, [], REGION_MARGIN_S, others)
        results.append((base | {"take": int(clip["fname"]) * 100 + k} | fields, cut))
    return results


def run(paths, models, keep_rejected, limit):
    root = paths.fsd50k_dir
    clips = select(root)
    on_disk = [c for c in clips if (root / c["path"]).is_file()]
    if len(on_disk) < len(clips):
        print(f"{len(clips) - len(on_disk)} candidate clips not downloaded yet (python download.py)")
    items = ((f"{c['part']}/{c['fname']}", c) for c in on_disk)
    qc_file = paths.metadata_dir / "qc" / "fsd50k" / "fsd50k.jsonl"
    run_items(items, lambda c: process(c, root, models), qc_file, paths, keep_rejected, limit)
