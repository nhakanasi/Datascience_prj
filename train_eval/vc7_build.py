"""Steps of vc7_build.sh (the VC7 and VC7-raw training sets); see that script's header for what each stage does.
Run with the Para conda env (it imports para_synth for row ids):

    python vc7_build.py prep              # stage 0: manifests, Para configs and stage dirs of the raw renderings
    python vc7_build.py verdicts          # stage 2: boundary verdicts; Seed-VC rows to tag-check
    python vc7_build.py parts SRC OUT N   # stage 3: SRC's boundary-passing rows in N parts, OUT/part<i>/para_out
    python vc7_build.py split             # stage 4: rows that pass every check in both versions; train/dev
    python vc7_build.py stats             # stage 6: omnivoice/vc7_stats.{md,json}
"""
import ast
import json
import random
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARA = Path("C:/Users/Admin/Documents/Code/Para")
VP = Path("D:/Code/Datascience/vivoice_para")
OMNI = HERE / "omnivoice"
IMP = OMNI / "vc7_import"
CLASSES = ["breathing", "laughter", "sigh", "cough", "throatclearing", "sneeze", "sniff"]
RARE, SCS = ["laughter", "throatclearing", "sniff"], ["sigh", "cough", "sneeze"]
DEV_ROWS, SEED = 400, 0
TAG_RE = re.compile(r"\[([a-z]+)\]")

# Seed-VC renderings (Para-VC-7) and the raw ones (no conversion) of the same rows.
VC_OUT = {"vs": VP / "output_vocalsound", "breath": VP / "output_breathing"}
RAW_OUT = {"rare": VP / "output_vocalsound_raw", "scs": VP / "output_vocalsound_scs_raw",
           "breath": VP / "output_breathing_raw"}
# Raw rows re-rendered with their Seed-VC twin's clip (selection.pin_clips): replace those of RAW_OUT.
REPIN_OUT = {"rare": VP / "output_vocalsound_raw_repin", "breath": VP / "output_breathing_raw_repin"}

# Tag position checks (para_import.py train.jsonl: every row that passed). Earlier runs are reused.
OLD_CHECKS = {"vc_rare": OMNI / "vc_checked_import" / "vs", "raw_rare": OMNI / "raw_vs_import",
              "raw_breath": OMNI / "raw_breath_import"}
NEW_CHECKS = {"vc_breath": IMP / "vc_breath", "vc_scs": IMP / "vc_scs",
              "raw_repin_rare": IMP / "raw_repin_rare", "raw_repin_breath": IMP / "raw_repin_breath"}
# Raw rows NOT tag-checked on their own audio (the user's call, to save time): a raw row of these classes passes iff
# its Seed-VC twin passed, and takes the twin's checked transcript (host sounds tagged by the check are in the source
# speech, which both versions share). Raw rows of the other four classes are checked on their own audio.
RAW_VERDICT_FROM_VC = SCS
# The superseded first renderings of the re-pinned rows, checked again for the statistics only.
SUPERSEDED = IMP / "raw_superseded"

# New Para configs: (template, manifest, stage dir, output dir, pin_clips, what the rows are, stage files from)
CONFIGS = {
    "vivoice_para_vs_scs_raw.yaml": (
        "vivoice_para_vs_raw.yaml", VP / "manifest_vocalsound_scs.jsonl", "data/work_raw/stages_vocalsound_scs",
        RAW_OUT["scs"], VC_OUT["vs"] / "metadata_synth.jsonl",
        "the manifest_vocalsound.jsonl rows that manifest_vocalsound_rare.jsonl leaves out (sighs, coughs, sneezes)",
        "data/work/stages_vocalsound"),
    "vivoice_para_vs_raw_repin.yaml": (
        "vivoice_para_vs_raw.yaml", VP / "manifest_vocalsound_rare_repin.jsonl", "data/work_raw/stages_vocalsound_repin",
        REPIN_OUT["rare"], VC_OUT["vs"] / "metadata_synth.jsonl",
        "the rows of output_vocalsound_raw whose clip is not their Seed-VC twin's, re-rendered with the twin's clip",
        "data/work/stages_vocalsound"),
    "vivoice_para_breath_raw_repin.yaml": (
        "vivoice_para_breath_raw.yaml", VP / "manifest_breathing_repin.jsonl", "data/work_raw/stages_breathing_repin",
        REPIN_OUT["breath"], VC_OUT["breath"] / "metadata_synth.jsonl",
        "the rows of output_breathing_raw whose clip is not their Seed-VC twin's, re-rendered with the twin's clip",
        "data/work/stages_breathing"),
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(path):
    return {r["id"]: r for r in read_jsonl(path)}


def write_new(path, text):
    """Write `text` to `path` unless it is there already; an existing file must hold exactly that text."""
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            sys.exit(f"{path} exists with other content: not overwritten")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- stage 0

def prep():
    sys.path.insert(0, str(PARA))
    from para_synth.dataset import manifest_row_id

    def manifest_lines(manifest):  # [(row id, line)]
        out = []
        for line in Path(manifest).read_text(encoding="utf-8").splitlines(keepends=True):
            if line.strip():
                a = Path(json.loads(line)["audio"])
                out.append((manifest_row_id(a if a.is_absolute() else Path(manifest).parent / a), line))
        return out

    rare_audio = {json.loads(l)["audio"] for _, l in manifest_lines(VP / "manifest_vocalsound_rare.jsonl")}
    scs = [l for _, l in manifest_lines(VP / "manifest_vocalsound.jsonl") if json.loads(l)["audio"] not in rare_audio]
    write_new(VP / "manifest_vocalsound_scs.jsonl", "".join(scs))
    print(f"manifest_vocalsound_scs.jsonl: {len(scs)} rows")

    # Raw rows whose clip is not their Seed-VC twin's: the clip pool (vocalsound_only.jsonl) changed while the
    # Seed-VC run was going, so a later re-draw of the same row can land on another clip of the class.
    for key, vc_dir, manifest in (("rare", VC_OUT["vs"], "manifest_vocalsound_rare.jsonl"),
                                  ("breath", VC_OUT["breath"], "manifest_breathing.jsonl")):
        vc = {r["id"]: r["vs_clip"] for r in read_jsonl(vc_dir / "metadata_synth.jsonl")}
        raw = {r["id"]: r["vs_clip"] for r in read_jsonl(RAW_OUT[key] / "metadata_synth.jsonl")}
        other = {i for i, c in raw.items() if vc.get(i) != c}
        lines = [l for i, l in manifest_lines(VP / manifest) if i in other]
        out = VP / manifest.replace(".jsonl", "_repin.jsonl")
        write_new(out, "".join(lines))
        print(f"{out.name}: {len(lines)} rows of {RAW_OUT[key].name} whose clip is not their Seed-VC twin's")

    for name, (template, manifest, stage_dir, out_dir, pin, what, stages_from) in CONFIGS.items():
        header = (f"# VC7-raw: {what}, spliced as recorded (no Seed-VC). Written by {HERE.as_posix()}/vc7_build.sh from\n"
                  f"# {template}, so the same rows, tags and splice points as the Seed-VC twins (alignments copied from\n"
                  f"# {stages_from} into stage_dir: no LLM call); selection.pin_clips gives each row its twin's clip.\n")
        lines, seen = [], set()
        for line in (PARA / "configs" / template).read_text(encoding="utf-8").splitlines(keepends=True):
            key = line.split(":")[0]
            if key == "  manifest":
                line = f"  manifest: {manifest.as_posix()}\n"
            elif key == "  stage_dir":
                line = f"  stage_dir: {stage_dir}\n"
            elif key == "  output_dir":
                line = f"  output_dir: {out_dir.as_posix()}\n"
            lines.append(line)
            if key == "  clip_index":
                lines.append(f"  pin_clips: {pin.as_posix()} # each row keeps its Seed-VC twin's clip\n")
            seen.add(key)
        assert {"  manifest", "  stage_dir", "  output_dir", "  clip_index"} <= seen, name
        write_new(PARA / "configs" / name, header + "".join(lines))
        align = PARA / stage_dir / "align.jsonl"
        if not align.exists():
            align.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PARA / stages_from / "align.jsonl", align)
        print(f"configs/{name} -> {out_dir}")


# ---------------------------------------------------------------- stage 2

def raw_rows():
    """{id: raw rendering's metadata row} over VC7-raw's classes, re-pinned renderings in place of the first ones."""
    rows = {}
    for key in ("rare", "scs", "breath"):
        rows |= by_id(RAW_OUT[key] / "metadata_synth.jsonl")
    for key in ("rare", "breath"):
        rows |= by_id(REPIN_OUT[key] / "metadata_synth.jsonl")
    return rows


def boundary_passed():
    """Ids whose raw rendering passed Para's filter (the splice boundary check), re-pinned renderings' verdicts
    in place of the first ones'. The check reads the source recording around the cut, so it holds for the
    Seed-VC twin too."""
    passed = set()
    for key in ("rare", "scs", "breath"):
        passed |= {r["id"] for r in read_jsonl(RAW_OUT[key] / "metadata_filtered.jsonl")}
    for key in ("rare", "breath"):
        redone = {r["id"] for r in read_jsonl(REPIN_OUT[key] / "metadata_synth.jsonl")}
        ok = {r["id"] for r in read_jsonl(REPIN_OUT[key] / "metadata_filtered.jsonl")}
        before = {i for i in redone if i in passed}
        if before != ok:
            print(f"warning: {key}: re-pinned rows' boundary verdicts differ from the first renderings' "
                  f"({len(before ^ ok)} rows)")
        passed = (passed - redone) | ok
    return passed


def verdicts():
    passed = boundary_passed()
    raw = raw_rows()
    vc = by_id(VC_OUT["vs"] / "metadata_synth.jsonl") | by_id(VC_OUT["breath"] / "metadata_synth.jsonl")
    no_twin = [i for i in vc if i not in raw]
    other_clip = [i for i in vc if i in raw and raw[i]["vs_clip"] != vc[i]["vs_clip"]]
    other_cut = [i for i in vc if i in raw and (raw[i]["splice_at_s"] != vc[i]["splice_at_s"]
                                                or raw[i]["transcript"] != vc[i]["transcript"])]
    print(f"{len(vc)} Seed-VC rows; {len(no_twin)} without a raw twin; {len(other_clip)} whose raw twin has another "
          f"clip; {len(other_cut)} whose raw twin has another splice point or tagged text")
    if other_cut:  # the twin's boundary verdict would not apply
        sys.exit(f"raw twins with another splice point or text: {other_cut[:5]}")
    for name, classes in (("src_vc_scs", SCS), ("src_vc_breath", ["breathing"])):
        rows = [r for r in vc.values() if r["vs_class"] in classes]
        ok = [r for r in rows if r["id"] in passed]
        d = IMP / name
        write_jsonl(d / "metadata_synth.jsonl", rows)
        write_jsonl(d / "metadata_filtered.jsonl", ok)
        print(f"{d}: {len(ok)} of {len(rows)} Seed-VC rows whose raw twin passed the boundary check")
    # The first renderings the re-pinned ones replace, checked again for the statistics only: the earlier runs'
    # logs give verdict totals, so these rows' verdicts are what has to come off them.
    first = []
    for key in REPIN_OUT:
        redone = set(by_id(REPIN_OUT[key] / "metadata_synth.jsonl"))
        ok = {r["id"] for r in read_jsonl(RAW_OUT[key] / "metadata_filtered.jsonl")}
        first += [(r, r["id"] in ok) for r in read_jsonl(RAW_OUT[key] / "metadata_synth.jsonl") if r["id"] in redone]
    d = IMP / "src_raw_superseded"
    write_jsonl(d / "metadata_synth.jsonl", [r for r, _ in first])
    write_jsonl(d / "metadata_filtered.jsonl", [r for r, ok in first if ok])
    print(f"{d}: {sum(ok for _, ok in first)} of {len(first)} superseded first renderings (statistics only)")


# ---------------------------------------------------------------- stage 3

def parts(src, out, n):
    """SRC's rows that passed the boundary check (metadata_filtered.jsonl), dealt into n parts as para_raw.sh's
    import_parts does (row k to part k mod n); each part's metadata_synth.jsonl holds only its own rows."""
    src, out, n = Path(src), Path(out), int(n)
    synth = by_id(src / "metadata_synth.jsonl")
    ok = [r["id"] for r in read_jsonl(src / "metadata_filtered.jsonl")]
    for i in range(n):
        d = out / f"part{i}" / "para_out"
        ids = ok[i::n]
        if (d / "metadata_filtered.jsonl").exists():
            assert [r["id"] for r in read_jsonl(d / "metadata_filtered.jsonl")] == ids, f"{d} holds other rows"
            continue
        write_jsonl(d / "metadata_synth.jsonl", [synth[k] for k in ids])
        write_jsonl(d / "metadata_filtered.jsonl", [synth[k] for k in ids])
    print(f"{out}: {len(ok)} rows in {n} parts")


def check_rows(d):
    """train.jsonl rows of a finished check (its parts, for a new run), by Para row id."""
    d = Path(d)
    logs = sorted(d.glob("part*/import.log"))
    if not logs or not all("kept up to" in p.read_text(encoding="utf-8", errors="replace") for p in logs):
        sys.exit(f"{d}: the tag position check has not finished")
    rows = [r for p in sorted(d.glob("part*/train.jsonl")) for r in read_jsonl(p)]
    return {r["id"][len("vivoice_"):]: r for r in rows}


# ---------------------------------------------------------------- stage 4

def final_rows():
    """(VC7 rows, VC7-raw rows, class of each id): the ids passing both checks in both versions."""
    vc = by_id(VC_OUT["vs"] / "metadata_synth.jsonl") | by_id(VC_OUT["breath"] / "metadata_synth.jsonl")
    raw = raw_rows()
    repinned = {i for key in REPIN_OUT for i in by_id(REPIN_OUT[key] / "metadata_synth.jsonl")}
    vc_ok = {}
    for name in ("vc_rare",):
        vc_ok |= check_rows(OLD_CHECKS[name])
    for name in ("vc_breath", "vc_scs"):
        vc_ok |= check_rows(NEW_CHECKS[name])
    raw_ok = {}
    for name in ("raw_rare", "raw_breath"):  # first renderings, less the re-pinned rows
        raw_ok |= {i: r for i, r in check_rows(OLD_CHECKS[name]).items() if i not in repinned}
    for name in ("raw_repin_rare", "raw_repin_breath"):
        raw_ok |= check_rows(NEW_CHECKS[name])
    for i, r in vc_ok.items():  # the classes whose raw rows take the Seed-VC twin's verdict and checked text
        if vc[i]["vs_class"] in RAW_VERDICT_FROM_VC:
            raw_ok[i] = {"id": r["id"], "audio_path": Path(raw[i]["para_audio"]).as_posix(), "text": r["text"],
                         "language_id": r["language_id"]}
    passed = boundary_passed()
    ids = sorted(i for i in vc_ok.keys() & raw_ok.keys() if i in passed)
    bad = [i for i in ids if vc[i]["vs_clip"] != raw[i]["vs_clip"] or vc[i]["splice_at_s"] != raw[i]["splice_at_s"]
           or vc[i]["transcript"] != raw[i]["transcript"]]
    if bad:
        sys.exit(f"{len(bad)} final rows whose two versions differ in clip, splice point or tagged text: {bad[:5]}")
    assert all(Path(vc_ok[i]["audio_path"]) == Path(vc[i]["para_audio"]) for i in ids)
    assert all(Path(raw_ok[i]["audio_path"]) == Path(raw[i]["para_audio"]) for i in ids)
    return ({i: vc_ok[i] for i in ids}, {i: raw_ok[i] for i in ids}, {i: vc[i]["vs_class"] for i in ids},
            vc_ok, raw_ok)


def stratified_dev(cls_of, n_dev, seed):
    """n_dev ids, each class's share as close to its share of the rows as whole rows allow (largest
    remainder), drawn at random within the class."""
    by_cls = defaultdict(list)
    for i in sorted(cls_of):
        by_cls[cls_of[i]].append(i)
    total = len(cls_of)
    exact = {c: n_dev * len(v) / total for c, v in by_cls.items()}
    quota = {c: int(x) for c, x in exact.items()}
    for c in sorted(exact, key=lambda c: (-(exact[c] - quota[c]), c))[:n_dev - sum(quota.values())]:
        quota[c] += 1
    dev = []
    for c in sorted(by_cls):
        ids = list(by_cls[c])
        random.Random(f"{seed}:{c}").shuffle(ids)
        dev += ids[:quota[c]]
    return set(dev)


def split():
    vc, raw, cls_of, _, _ = final_rows()
    dev = stratified_dev(cls_of, DEV_ROWS, SEED)
    order = sorted(cls_of)
    random.Random(SEED).shuffle(order)
    for name, rows in (("vc7", vc), ("vc7raw", raw)):
        for part in ("train", "dev"):
            write_jsonl(OMNI / name / f"{part}.jsonl",
                        [rows[i] for i in order if (i in dev) == (part == "dev")])
    count = Counter((cls_of[i], "dev" if i in dev else "train") for i in cls_of)
    for c in CLASSES:
        print(f"{c:15s} train {count[c, 'train']:6d}  dev {count[c, 'dev']:4d}")
    print(f"{'total':15s} train {len(cls_of) - len(dev):6d}  dev {len(dev):4d} -> {OMNI / 'vc7'}, {OMNI / 'vc7raw'}")


# ---------------------------------------------------------------- stage 6

def log_counts(d):
    """Summed verdict counts and the speech's own sounds tagged, from a check's part logs."""
    reasons, added = Counter(), Counter()
    for p in sorted(Path(d).glob("part*/import.log")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "tag position check: {" in line:
                reasons.update(ast.literal_eval(line.split("tag position check: ", 1)[1]))
            elif line.startswith("speech's own sounds tagged"):
                added.update(ast.literal_eval(line.split(": ", 1)[1]))
    return reasons, added


def row_verdicts(d):
    """{id: (class, verdict)} from a new check's verdicts.jsonl files."""
    return {v["id"]: (v["nv_tag"].strip("[]"), v["verdict"]) for p in sorted(Path(d).glob("part*/verdicts.jsonl"))
            for v in read_jsonl(p)}


VERDICTS = ["ok", "untagged breath in the speech", "word before runs into the sound",
            "word after starts inside the sound", "tag at an edge", "not one tag"]


def stats():
    import soundfile as sf

    out = {}
    vc_meta = by_id(VC_OUT["vs"] / "metadata_synth.jsonl") | by_id(VC_OUT["breath"] / "metadata_synth.jsonl")
    raw_meta = raw_rows()
    cls = {i: r["vs_class"] for i, r in vc_meta.items()}
    vc_fin, raw_fin, cls_fin, vc_ok, raw_ok = final_rows()
    dev = {r["id"][len("vivoice_"):] for r in read_jsonl(OMNI / "vc7" / "dev.jsonl")}
    assert dev == {r["id"][len("vivoice_"):] for r in read_jsonl(OMNI / "vc7raw" / "dev.jsonl")}

    def per_class(ids):
        c = Counter(cls[i] for i in ids)
        return {k: c[k] for k in CLASSES} | {"total": sum(c.values())}

    # 1. row counts at each stage
    n_rebuilt = sum(1 for _ in open(VP / "manifest.jsonl", encoding="utf-8"))
    retag = read_jsonl(VP / "retag_map.jsonl") + read_jsonl(VP / "retag_map_breathing.jsonl")
    retagged = {r["id"]: r for r in retag}
    assert all(cls[i] == r["to"] for i, r in retagged.items())
    passed = boundary_passed()
    stages = {
        "rebuilt viVoice rows (manifest.jsonl)": {"total": n_rebuilt},
        "assigned to the 7 classes": per_class(vc_meta),
        "  of which keep the LLM's tag": per_class([i for i in vc_meta if i not in retagged]),
        "  of which re-tagged (retag_map*.jsonl)": per_class(retagged),
        "synthesized, Seed-VC (Para-VC-7)": per_class(vc_meta),
        "synthesized, raw": per_class(raw_meta),
        "pass the boundary check (Para filter; VC twin = raw twin)": per_class(passed),
        "pass the tag check, VC": per_class(vc_ok),
        "pass the tag check, raw (sigh/cough/sneeze: the VC twin's verdict)": per_class(raw_ok),
        "pass both checks in both versions": per_class(cls_fin),
        "train": per_class([i for i in cls_fin if i not in dev]),
        "dev": per_class(dev),
    }
    out["stages"] = stages
    out["retag_from"] = {c: dict(Counter(r["from"] for r in retag if r["to"] == c).most_common()) for c in CLASSES}
    repinned = {key: sorted(by_id(REPIN_OUT[key] / "metadata_synth.jsonl")) for key in REPIN_OUT}
    out["raw_rerendered_with_twin_clip"] = {k: len(v) for k, v in repinned.items()}

    # 2. tag check verdicts
    checks = {}
    for name, d in [("vc_rare", OLD_CHECKS["vc_rare"]), ("raw_rare (first renderings)", OLD_CHECKS["raw_rare"]),
                    ("raw_breath (first renderings)", OLD_CHECKS["raw_breath"])]:
        reasons, added = log_counts(d)
        checks[name] = {"classes": "breathing" if "breath" in name else "laughter, throatclearing, sniff",
                        "per_class": None, "verdicts": dict(reasons), "host_tags_added": dict(added)}
    for name, d in NEW_CHECKS.items():
        v = row_verdicts(d)
        reasons, added = log_counts(d)
        pc = defaultdict(Counter)
        for c, why in v.values():
            pc[c][why] += 1
        checks[name] = {"classes": ", ".join(sorted(pc, key=CLASSES.index)), "per_class": {c: dict(pc[c]) for c in pc},
                        "verdicts": dict(reasons), "host_tags_added": dict(added)}
    out["tag_check"] = checks
    # Totals over the seven classes. Raw: the first runs less the superseded first renderings (checked again for
    # this), plus their re-pinned renderings.
    sup = row_verdicts(SUPERSEDED)
    sup_reasons, sup_added = log_counts(SUPERSEDED)
    first_pass = set(check_rows(OLD_CHECKS["raw_rare"])) | set(check_rows(OLD_CHECKS["raw_breath"]))
    out["superseded_recheck"] = {
        "rows": len(sup), "same_pass_or_fail_as_first_run": sum((v == "ok") == (i in first_pass) for i, (_, v) in sup.items()),
        "verdicts": dict(sup_reasons), "host_tags_added": dict(sup_added)}
    totals = {}
    own = "breathing, laughter, throatclearing, sniff"
    for name, plus, minus in (("VC, all seven classes", ["vc_rare", "vc_breath", "vc_scs"], []),
                              (f"VC, {own}", ["vc_rare", "vc_breath"], []),
                              (f"raw, {own} (checked on the raw audio)",
                               ["raw_rare (first renderings)", "raw_breath (first renderings)",
                                "raw_repin_rare", "raw_repin_breath"], [(sup_reasons, sup_added)])):
        v, a = Counter(), Counter()
        for k in plus:
            v.update(checks[k]["verdicts"]); a.update(checks[k]["host_tags_added"])
        for r, h in minus:
            v.subtract(r); a.subtract(h)
        totals[name] = {"verdicts": {k: x for k, x in v.items() if x}, "host_tags_added": {k: x for k, x in a.items() if x}}
    out["tag_check_totals"] = totals
    out["raw_verdict_source"] = {c: "the Seed-VC twin's verdict and checked text" if c in RAW_VERDICT_FROM_VC
                                 else "its own audio" for c in CLASSES}
    # How often the VC and raw verdicts agree where both were checked (rows that passed the boundary check).
    def agreement(checked, vc_pass, raw_pass):
        return {"rows": len(checked), "pass_both": len(checked & vc_pass & raw_pass),
                "fail_both": len(checked - vc_pass - raw_pass), "vc_only": len((checked & vc_pass) - raw_pass),
                "raw_only": len((checked & raw_pass) - vc_pass),
                "agree_pct": round(100 * (len(checked & vc_pass & raw_pass) + len(checked - vc_pass - raw_pass))
                                   / max(1, len(checked)), 1)}
    agree = {c: agreement({i for i in passed if cls[i] == c}, set(vc_ok), set(raw_ok))
             for c in CLASSES if c not in RAW_VERDICT_FROM_VC}
    four = {i for i in passed if cls[i] not in RAW_VERDICT_FROM_VC}
    agree["total (four classes)"] = agreement(four, set(vc_ok), set(raw_ok))
    first_rare = {r["id"] for r in read_jsonl(RAW_OUT["rare"] / "metadata_filtered.jsonl")}
    agree["laughter+throatclearing+sniff, first raw renderings (as first run)"] = agreement(
        first_rare, set(check_rows(OLD_CHECKS["vc_rare"])), set(check_rows(OLD_CHECKS["raw_rare"])))
    out["vc_raw_agreement"] = agree

    # 3. final sets
    vs_index = {Path(r["audio"]).name: r for f in ("vocalsound_only.jsonl", "breathing_only.jsonl")
                for r in read_jsonl(PARA / "data" / "vocalsound" / f)}
    finals = {}
    for name, rows, meta in (("VC7", vc_fin, vc_meta), ("VC7-raw", raw_fin, raw_meta)):
        dur, srs, tags, host = defaultdict(list), Counter(), Counter(), defaultdict(Counter)
        for i, r in rows.items():
            info = sf.info(r["audio_path"])
            dur[cls[i]].append(info.duration)
            srs[info.samplerate] += 1
            found = TAG_RE.findall(r["text"])
            inserted = meta[i]["nv_tag"].strip("[]")
            assert inserted in found, i
            found.remove(inserted)
            tags[cls[i]] += 1
            host[cls[i]].update(found)
        alld = [x for v in dur.values() for x in v]
        per = {}
        for c in CLASSES + ["total"]:
            d = alld if c == "total" else dur[c]
            ids = list(rows) if c == "total" else [i for i in rows if cls[i] == c]
            clips = {meta[i]["vs_clip"] for i in ids}
            h = sum(host.values(), Counter()) if c == "total" else host[c]
            per[c] = {
                "utterances": len(d), "train": sum(1 for i in ids if i not in dev), "dev": sum(1 for i in ids if i in dev),
                "hours": round(sum(d) / 3600, 3), "mean_s": round(statistics.mean(d), 3),
                "median_s": round(statistics.median(d), 3),
                "tags_inserted": len(ids), "host_tags_added": dict(h), "tags_total": len(ids) + sum(h.values()),
                "distinct_clips": len(clips),
                "clip_speakers": len({vs_index[k]["spk_id"] if k in vs_index else k.split("_")[0] for k in clips}),
                "clip_sources": dict(Counter(vs_index[meta[i]["vs_clip"]]["source"] if meta[i]["vs_clip"] in vs_index
                                             else "unknown" for i in ids)),
                "keep_llm_tag": sum(1 for i in ids if i not in retagged),
                "retagged": sum(1 for i in ids if i in retagged),
            }
        finals[name] = {"sample_rates": dict(srs), "per_class": per}
    same_text = sum(vc_fin[i]["text"] == raw_fin[i]["text"] for i in vc_fin)
    out["final"] = finals
    out["final_text_identical_in_both_versions"] = same_text
    out["paths"] = {
        "vc7": {p: (OMNI / "vc7" / f"{p}.jsonl").as_posix() for p in ("train", "dev")},
        "vc7raw": {p: (OMNI / "vc7raw" / f"{p}.jsonl").as_posix() for p in ("train", "dev")},
    }
    (OMNI / "vc7_stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (OMNI / "vc7_stats.md").write_text(stats_md(out), encoding="utf-8")
    print(f"-> {OMNI / 'vc7_stats.md'}, {OMNI / 'vc7_stats.json'}")


def stats_md(s):
    cols = CLASSES + ["total"]
    L = ["# VC7 and VC7-raw: dataset statistics", "",
         "Written by `vc7_build.sh` stage 6 (`vc7_build.py stats`). VC7: the inserted clip converted to the host voice "
         "with Seed-VC (Para-VC-7). VC7-raw: the same rows, clips, tags and splice points with the clip spliced in as "
         "recorded. Both sets hold the same row ids and the same train/dev split.", "",
         "## Rows at each stage", "",
         "| stage | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, c in s["stages"].items():
        L.append(f"| {name} | " + " | ".join(f"{c[k]:,}" if k in c else "" for k in cols) + " |")
    rr = s["raw_rerendered_with_twin_clip"]
    L += ["",
          f"Raw rows re-rendered with their Seed-VC twin's clip (the clip pool changed during the Seed-VC run, so a "
          f"re-draw landed on another clip of the class): {rr['rare']:,} laughter/throat-clearing/sniff rows and "
          f"{rr['breath']:,} breathing rows; their re-renderings replace the first ones (boundary and tag checks re-run "
          f"on them). The sigh/cough/sneeze raw rows were rendered with the twin's clip from the start; their tag check "
          f"verdict is the Seed-VC twin's (see below).", "",
          "LLM tags that were re-tagged into each class (retag_map*.jsonl):", ""]
    for c in CLASSES:
        L.append(f"- {c}: " + ", ".join(f"{k} {v:,}" for k, v in s["retag_from"][c].items()))
    src = s["raw_verdict_source"]
    own = [c for c in CLASSES if src[c] == "its own audio"]
    reuse = [c for c in CLASSES if c not in own]
    L += ["", "## Which audio the tag position check heard", "",
          f"- **VC7 (Seed-VC):** every class is checked on the converted audio.",
          f"- **VC7-raw, {', '.join(own)}:** checked on the raw (as-recorded) audio itself; a row is kept only when "
          f"it passes in both versions, and each version keeps the transcript its own check wrote.",
          f"- **VC7-raw, {', '.join(reuse)}:** NOT checked on the raw audio (the user's decision, to save time): a raw "
          f"row passes iff its Seed-VC twin passed, and takes the twin's checked transcript (the host sounds the check "
          f"tags are in the source speech, which both versions share). For these classes the final set is the VC "
          f"pass set.", "",
          "Where both versions were checked, the verdicts agree on most rows (rows that passed the boundary check):", "",
          "| classes | rows | pass both | fail both | VC only | raw only | agree |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, a in s["vc_raw_agreement"].items():
        L.append(f"| {k} | {a['rows']:,} | {a['pass_both']:,} | {a['fail_both']:,} | {a['vc_only']:,} | "
                 f"{a['raw_only']:,} | {a['agree_pct']}% |")
    L += ["", "## Tag position check verdicts", "",
          "VLSP `para_import.py --per_tag 100000 --strict_breath 0.5` on the rows that passed the boundary check. "
          "Earlier runs are reused (their logs give totals, not per-class verdicts). No check ran on raw "
          f"{'/'.join(reuse)} audio.", "",
          "| check | classes | rows | kept | untagged breath in the speech | word before runs into the sound | "
          "word after starts inside the sound | other | host sounds tagged (passing rows) |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|"]

    def row(name, classes, v, added):
        n = sum(v.values())
        other = n - sum(v.get(k, 0) for k in VERDICTS[:4])
        L.append(f"| {name} | {classes} | {n:,} | {v.get('ok', 0):,} | {v.get(VERDICTS[1], 0):,} | "
                 f"{v.get(VERDICTS[2], 0):,} | {v.get(VERDICTS[3], 0):,} | {other:,} | "
                 + ", ".join(f"{k} {x}" for k, x in added.items()) + " |")

    for name, c in s["tag_check_totals"].items():
        row(f"**{name.split(', ', 1)[0]}**", name.split(", ", 1)[1], c["verdicts"], c["host_tags_added"])
    for name, c in s["tag_check"].items():
        row(name, c["classes"], c["verdicts"], c["host_tags_added"])
        if c["per_class"] and len(c["per_class"]) > 1:
            for k, v in c["per_class"].items():
                row(f"  {name}: {k}", k, v, {})
    sr = s["superseded_recheck"]
    L += ["", f"Raw totals: the first runs less the {sr['rows']:,} superseded first renderings that passed the boundary "
              f"check (checked again for this: {sr['same_pass_or_fail_as_first_run']:,} of {sr['rows']:,} got the same "
              f"pass/fail as in the first run), plus their re-renderings with the twin's clip. Host sounds are tagged on "
              f"passing rows only. 'other' = tag at an edge of the transcript, or not exactly one tag."]
    for name, f in s["final"].items():
        L += ["", f"## {name}: final set", "",
              f"Sample rate: {', '.join(f'{k} Hz ({v:,} files)' for k, v in f['sample_rates'].items())}.", "",
              "| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        p = f["per_class"]
        for key, label, fmt in (("utterances", "utterances", "{:,}"), ("train", "train", "{:,}"), ("dev", "dev", "{:,}"),
                                ("hours", "hours", "{:.2f}"), ("mean_s", "mean duration (s)", "{:.2f}"),
                                ("median_s", "median duration (s)", "{:.2f}"),
                                ("tags_inserted", "tags: inserted", "{:,}"), ("tags_total", "tags: total", "{:,}"),
                                ("keep_llm_tag", "rows keeping the LLM's tag", "{:,}"),
                                ("retagged", "rows re-tagged", "{:,}"),
                                ("distinct_clips", "distinct clips", "{:,}"),
                                ("clip_speakers", "clip speakers", "{:,}")):
            L.append(f"| {label} | " + " | ".join(fmt.format(p[c][key]) for c in cols) + " |")
        L.append("| host sounds tagged | " + " | ".join(
            "<br>".join(f"{k} {v:,}" for k, v in p[c]["host_tags_added"].items()) for c in cols) + " |")
        L.append("| clip sources (rows) | " + " | ".join(
            "<br>".join(f"{k} {v:,}" for k, v in p[c]["clip_sources"].items()) for c in cols) + " |")
    L += ["", f"Rows whose text (inserted tag + host sounds tagged by the check) is identical in both versions: "
              f"{s['final_text_identical_in_both_versions']:,} of {s['stages']['pass both checks in both versions']['total']:,} "
              "(for the four classes checked on both audios each version keeps the text its own check wrote; raw "
              "sigh/cough/sneeze rows take the Seed-VC twin's).", "",
          "Clip sources: VocalSound clips come from the local clip index `Para/data/vocalsound/vocalsound_only.jsonl`, "
          "which lists the whole Zenodo mirror (20,985 clips, every split), not only VocalSound's test and validation "
          "splits (5,446 clips) that the server build restricts the pool to; the split of each clip is not recorded "
          "locally. Breathing clips: FSD50K (`fsd50k`) and NonVerbalSpeech-38K (`nvs38k`) from "
          "`breathing_only.jsonl`.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"prep": prep, "verdicts": verdicts, "parts": parts, "split": split, "stats": stats}[cmd](*args)
