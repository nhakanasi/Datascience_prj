#!/usr/bin/env python3
"""What `tempo_splice` actually did to a finished run: junction steps, and the gap budget.

Nothing here re-runs Seed-VC. A synthesized run's `metadata_synth.jsonl` records the source
recording, the converted event and the cut time, which is everything the splice needs — so
both passes are rebuilt from an existing run, by the same code the pipeline calls.

    python scripts/measure_splice.py --run data/output/default_run

**Pass 1, the junction-step A/B** that docs/PIPELINE.md reports as a 61x reduction: does
`tempo_splice` leave a smaller waveform discontinuity at the two cuts than the plain
`splice()` it replaced (mean max sample-to-sample step 0.04065 -> 0.00067 over 20 rows)? That
number predates slot-constrained placement, the gap budget and the per-class gap shaping.
Two numbers per arm, because they answer different questions: the step *across* the cut,
which is the click a fade exists to remove, and the largest step in a short window around it,
which also sees the fade and the event's attack. A row is scored on the worse of its two
junctions — one clean side does not excuse the other.

**Pass 2, the gap budget**: how much silence each side of the cut already had, how much
`tempo_splice` added on top, and where the event's level landed. This is the pass that says
whether `GAP_SHAPE` and `gap_scale` are doing anything at all — the budget only inserts a
shortfall, so a class prior with nothing to make up is inert no matter what it says.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from para_synth.audio_utils import (  # noqa: E402
    existing_silence_s, level_insert, load_mono, rms, speech_pause_s, splice, tempo_splice,
    trim_event,
)
from para_synth.config import load_config  # noqa: E402
from para_synth.vocalsound import gap_shape, level_offset_db  # noqa: E402


# The pipeline writes PCM_16, so a step smaller than one code is not in the file at all —
# the floor below which "smaller" stops meaning anything.
PCM16_QUANTUM = 1.0 / 32768


def crossing_step(out: np.ndarray, index: int) -> float:
    """The single sample-to-sample jump across `index` — the cut itself.

    This is the discontinuity a hard concatenation creates and a fade removes. Kept apart
    from `window_step` because only this one is about the join.
    """
    if index <= 0 or index >= len(out):
        return 0.0
    return float(abs(out[index] - out[index - 1]))


def window_step(out: np.ndarray, index: int, sr: int, win_ms: float) -> float:
    """Largest sample-to-sample step within `win_ms` either side of `index`.

    Not a discontinuity measure on its own: inside that window sit the fade and the first
    milliseconds of the event, so a loud event with a fast attack scores high here while
    being perfectly continuous. Reported anyway, because a fade too fast to be smooth shows
    up here and nowhere else.
    """
    win = max(int(win_ms / 1000 * sr), 2)
    lo, hi = max(0, index - win), min(len(out), index + win)
    seg = out[lo:hi]
    return float(np.max(np.abs(np.diff(seg)))) if len(seg) > 1 else 0.0


def junctions(out: np.ndarray, speech_len: int, cut: int) -> tuple[int, int]:
    """Sample indices of the entry and resume cuts.

    The resume junction is derived from the length the splice added rather than from either
    splice function's internals, so the same call works for whichever mode built `out`.
    """
    return cut, cut + (len(out) - speech_len)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default=None, help="run directory (default: config's output_dir)")
    ap.add_argument("--win-ms", type=float, default=5.0,
                    help="half-window around each junction for the windowed step")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(args.run) if args.run else cfg.paths.output_dir
    meta = run_dir / "metadata_synth.jsonl"
    if not meta.is_file():
        raise SystemExit(f"no metadata_synth.jsonl in {run_dir}")

    sr = cfg.sample_rate
    rows, naive_cuts, tempo_cuts, naive_wins, tempo_wins = [], [], [], [], []
    budget = []

    for line in meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source, converted = Path(row["source_audio"]), Path(row["converted_audio"])
        if not source.is_file() or not converted.is_file():
            # A run copied from another machine carries that machine's absolute paths, and
            # synth deletes the converted clip unless paths.keep_intermediates is true.
            print(f"   warn {row['id']}: source or converted audio missing - skipped "
                  f"(synth with paths.keep_intermediates: true to keep converted clips)")
            continue

        speech, _ = load_mono(source, sr)
        conv, _ = load_mono(converted, sr)
        conv = trim_event(conv, sr, pad_s=0.0)  # what synthesize_row splices
        at_s = row["splice_at_s"]
        cut = max(0, min(int(at_s * sr), len(speech)))

        naive, _ = splice(speech, conv, sr, cfg.splice.placement, cfg.splice.para_gain_db,
                          cfg.splice.pad_ms, cfg.splice.fade_ms, at_s=at_s)
        pre_scale, post_scale = gap_shape(row["vs_class"], cfg.splice.gap_shape)
        shaped, _ = tempo_splice(
            speech, conv, sr, cfg.splice.gain_db(), cfg.splice.fade_ms, at_s=at_s,
            gap_scale=cfg.splice.gap_scale, fade_k=cfg.splice.fade_k,
            pre_scale=pre_scale, post_scale=post_scale,
            level_ref=cfg.splice.level_ref, context_s=cfg.selection.context_s,
            level_offset_db=level_offset_db(row["vs_class"], cfg.splice.level_offsets_db),
            rng=cfg.rng(row["id"]),
        )

        js_naive = junctions(naive, len(speech), cut)
        js_tempo = junctions(shaped, len(speech), cut)
        n_cut = max(crossing_step(naive, j) for j in js_naive)
        t_cut = max(crossing_step(shaped, j) for j in js_tempo)
        n_win = max(window_step(naive, j, sr, args.win_ms) for j in js_naive)
        t_win = max(window_step(shaped, j, sr, args.win_ms) for j in js_tempo)
        rows.append((row["id"], row["vs_class"], n_cut, t_cut, n_win, t_win))
        naive_cuts.append(n_cut)
        tempo_cuts.append(t_cut)
        naive_wins.append(n_win)
        tempo_wins.append(t_win)

        # Pass 2 re-derives what tempo_splice decided, from the same inputs and the same
        # helpers, because the decision itself is not recorded anywhere in the run.
        pause = speech_pause_s(speech, sr)
        base = pause * cfg.splice.gap_scale
        have_pre, have_post = existing_silence_s(speech, sr, at_s)
        add_pre = max(0.0, base * pre_scale - have_pre)
        add_post = max(0.0, base * post_scale - have_post)
        ins = level_insert(conv, speech, sr, cfg.splice.gain_db(),
                           level_ref=cfg.splice.level_ref, at_s=at_s,
                           context_s=cfg.selection.context_s,
                           offset_db=level_offset_db(row["vs_class"],
                                                     cfg.splice.level_offsets_db))
        end = int(at_s * sr)
        ctx = rms(speech[max(0, end - int(cfg.selection.context_s * sr)):end])
        ev_db = 20 * float(np.log10((rms(ins) + 1e-12) / (ctx + 1e-12)))
        budget.append((row["id"], row["vs_class"], pause, have_pre, have_post,
                       add_pre, add_post, ev_db,
                       level_offset_db(row["vs_class"], cfg.splice.level_offsets_db)))

    if not rows:
        raise SystemExit("no rows with readable audio")

    win_hdr = f"+-{args.win_ms:g}ms splice()"
    print(f"\n-- junction step, worse of the two junctions ({len(rows)} rows) --")
    print(f"{'id':<24} {'class':<15} {'cut splice()':>13} {'cut tempo':>10} {'ratio':>7}"
          f" | {win_hdr:>16} {'tempo':>9}")
    for row_id, cls, n_cut, t_cut, n_win, t_win in rows:
        # On most rows the faded arm's step is smaller than one PCM_16 code, i.e. it does
        # not survive into the file the pipeline writes. Dividing by that is dividing by
        # nothing, and printing the 1e8 it produces invites reading it as a measurement.
        ratio = f"{n_cut / t_cut:>6.1f}x" if t_cut > PCM16_QUANTUM else "   inf "
        print(f"{row_id:<24} {cls:<15} {n_cut:>13.5f} {t_cut:>10.5f} "
              f"{ratio} | {n_win:>16.5f} {t_win:>9.5f}")

    n_mean, t_mean = float(np.mean(naive_cuts)), float(np.mean(tempo_cuts))
    nw_mean, tw_mean = float(np.mean(naive_wins)), float(np.mean(tempo_wins))
    improved = sum(1 for r in rows if r[3] < r[2])
    exact = sum(1 for r in rows if r[3] <= PCM16_QUANTUM)
    print(f"\n  mean cut step   splice() {n_mean:.5f} -> tempo {t_mean:.5f} "
          f"= {n_mean / max(t_mean, 1e-12):.1f}x reduction")
    print(f"  improved on {improved}/{len(rows)} rows; tempo cut is below one PCM_16 code "
          f"on {exact}")
    print(f"  mean +-{args.win_ms:g}ms   splice() {nw_mean:.5f} -> tempo {tw_mean:.5f}")
    print("\n  Read as: docs/PIPELINE.md reports 0.04065 -> 0.00067 (61x), measured on the\n"
          "  pre-slots pipeline where the cut landed mid-phonation on 20/20 rows.\n"
          "  Slot-constrained placement puts the cut in real silence, so the naive arm has\n"
          "  almost no discontinuity left to remove and the ratio collapses toward 1. What\n"
          "  matters now is the absolute cut step, not the ratio: both arms near zero.\n"
          "  The windowed column is not a discontinuity measure - it sees the fade and the\n"
          "  event's attack, so the tempo arm reads higher there because level_insert sets\n"
          "  the event to the context RMS rather than well under the speech peak splice()\n"
          "  aims at. A loud event is not a click.")

    print(f"\n-- gap budget and event level (gap_scale={cfg.splice.gap_scale:g}, "
          f"level_ref={cfg.splice.level_ref}, context_gain_db={cfg.splice.context_gain_db:g}) --")
    print(f"{'id':<24} {'class':<15} {'pause':>6} {'have_pre':>8} {'have_post':>9} "
          f"{'add_pre':>7} {'add_post':>8} {'tot_pre':>7} {'tot_post':>8} "
          f"{'ev/ctx dB':>9} {'aim':>5}")
    for row_id, cls, pause, hp, hq, ap_, aq, ev_db, aim in budget:
        print(f"{row_id:<24} {cls:<15} {pause:>6.3f} {hp:>8.3f} {hq:>9.3f} "
              f"{ap_:>7.3f} {aq:>8.3f} {hp + ap_:>7.3f} {hq + aq:>8.3f} "
              f"{ev_db:>9.1f} {aim:>5.1f}")

    bound_pre = sum(1 for b in budget if b[5] > 0)
    bound_post = sum(1 for b in budget if b[6] > 0)
    capped = sum(1 for b in budget if b[7] < b[8] - 0.25)
    print(f"\n  budget binds: pre on {bound_pre}/{len(budget)} rows, "
          f"post on {bound_post}/{len(budget)}")
    print(f"  event landed below its per-class aim on {capped}/{len(budget)} rows "
          f"(the peak cap in level_insert)")
    print("\n  Read as: add_* is the only silence GAP_SHAPE controls. Where it is 0 the class\n"
          "  prior changed nothing and the gap is whatever the recording already had, so\n"
          "  tuning pre_scale/post_scale there is tuning a number with no output. On the\n"
          "  slot-constrained path have_pre/have_post are ~pause/2 + vad.edge_margin_s by\n"
          "  construction, so raising gap_scale is what makes the shaping observable at all.\n"
          "  'aim' is the class's LEVEL_OFFSET_DB; ev/ctx dB below it means level_insert's\n"
          "  peak cap pulled the event down, not that the offset was ignored.")


if __name__ == "__main__":
    main()
