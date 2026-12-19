"""NonVerbalSpeech-38K: tagged utterances with the dataset's own detected non_verbal_region.

Kept tags (-> class): breath -> breathing, crying, gasp, snore -> snoring, yawn. Excluded: laughing,
sigh, coughing, throatclearing, sniff (NVS-38K has no sneeze tag). Each caption carries one tag.

The caption words (tag removed) are force-aligned with Qwen3-ForcedAligner; the tag sits in the gap
between the word before it and the word after it. The aligner stretches those words over the
non-verbal sound (often to a zero-length gap), so the gap only confirms that the tag refers to the
detected non_verbal_region (within MAX_TAG_OFFSET_S of it); that region is what gets cut.

The data is read from a local copy (nvs38k_dir): the dataset repo's .parquet shards
(huggingface.co/datasets/nonverbalspeech/nonverbalspeech38k), or the .arrow files datasets writes
with save_to_disk or into its cache. Nothing is downloaded.

NVS-38K has no speaker labels, so every clip gets its own pseudo-speaker id.
"""
import re

import pyarrow as pa
import pyarrow.parquet as pq

from nvv import audio
from nvv.pipeline import SR, cut_event, run_items

TAG_CLASS = {"breath": "breathing", "crying": "crying", "gasp": "gasp", "snore": "snoring", "yawn": "yawn"}
LANGUAGES = {"ZH": "Chinese", "EN": "English"}  # NVS-38K language codes -> Qwen3 language names
MAX_TAG_OFFSET_S = 1.0
# Pseudo-speaker ids: SPK_BASE + shard * ROWS_PER_SHARD_MAX + row.
SPK_BASE = 100000
ROWS_PER_SHARD_MAX = 1000
COLUMNS = ["non_verbal_region", "source", "language", "label", "audio", "caption"]


def find_shards(root):
    """Shard files under `root`: .parquet ones, else .arrow ones, sorted."""
    return sorted(root.rglob("*.parquet")) or sorted(root.rglob("*.arrow"))


def _batches(path):
    if path.suffix == ".parquet":
        yield from pq.ParquetFile(path).iter_batches(columns=COLUMNS)
    else:
        with pa.memory_map(str(path)) as source:  # datasets writes Arrow IPC streams
            yield from pa.ipc.open_stream(source)


def iter_candidates(path, shard_idx):
    """(item id, row) for rows whose tag is kept."""
    offset = 0
    for batch in _batches(path):
        labels = batch.column("label").to_pylist()
        keep = [i for i, label in enumerate(labels) if label in TAG_CLASS]
        for i, row in zip(keep, batch.select(COLUMNS).take(keep).to_pylist()):
            idx = offset + i
            assert idx < ROWS_PER_SHARD_MAX, f"{path.name} row {idx} would collide with the next shard's speaker ids"
            yield f"{path.stem}/{idx}", row | {"spk_id": f"u{SPK_BASE + shard_idx * ROWS_PER_SHARD_MAX + idx}"}
        offset += len(labels)


def process(row, models):
    wav, sr = audio.decode(row["audio"]["bytes"])
    wav16 = audio.resample(wav, sr, SR)
    lang = LANGUAGES[row["language"]]
    region = tuple(row["non_verbal_region"])
    rec = {"spk_id": row["spk_id"], "class": TAG_CLASS[row["label"]], "take": 0,
           **{k: row[k] for k in ("label", "language", "source", "caption")}, "duration": round(len(wav16) / SR, 3)}

    gap = models.aligner.tag_gap(wav16, row["caption"], lang)
    if isinstance(gap, str):
        return [(rec | {"reasons": [gap]}, None)]
    gap_start, gap_end, tag = gap
    reasons = [] if tag == row["label"] else ["tag_label_mismatch"]
    if max(region[0] - gap_end, gap_start - region[1]) > MAX_TAG_OFFSET_S:
        reasons.append("tag_region_mismatch")
    rec["align_gap"] = [round(gap_start, 3), round(gap_end, 3)]

    fields, clip = cut_event(wav16, region, rec["class"], lang, models, models.confirmer.posteriors(wav16), reasons)
    return [(rec | fields, clip)]


def run(paths, models, shards, keep_rejected, limit):
    shards = shards or find_shards(paths.nvs38k_dir)
    if not shards:
        raise SystemExit(f"no .parquet or .arrow shards in {paths.nvs38k_dir}")
    for position, shard in enumerate(shards):
        # The shard index ("...-00012-of-00046") keeps speaker ids stable across partial runs.
        m = re.search(r"(\d+)-of-\d+", shard.name)
        shard_idx = int(m.group(1)) if m else position
        qc_file = paths.metadata_dir / "qc" / "nvs38k" / f"{shard.stem}.jsonl"
        run_items(iter_candidates(shard, shard_idx), lambda row: process(row, models), qc_file, paths,
                  keep_rejected, limit)
