#!/bin/bash
# VC7 and VC7-raw: two training sets over the seven NVV classes (breathing, laughter, sigh, cough, throatclearing,
# sneeze, sniff) made of the same row ids, differing only in voice conversion. VC7 (the final set) holds Para-VC-7's
# rows (output_vocalsound, output_breathing: the inserted clip converted to the host voice with Seed-VC); VC7-raw the
# same rows, clips, tags and splice points with the clip spliced in as recorded. A row is kept when it passes the
# boundary check (Para's filter) and the tag position check (VLSP para_import.py) in BOTH versions (a raw
# sigh/cough/sneeze row takes its Seed-VC twin's tag verdict: see stage 3); both sets then get the same train/dev
# split. Builds data only: no training.
# Run from Git Bash:   bash vc7_build.sh > vc7_build.log 2>&1      (resume: stage=N bash vc7_build.sh; stop_stage=M)
#
#   stage 0: raw renderings VC7-raw still lacks (Para synth, configs written by vc7_build.py prep from
#            vivoice_para_{vs,breath}_raw.yaml: the Seed-VC run's alignments copied into stage_dir, so no LLM call,
#            and selection.pin_clips = the Seed-VC metadata, so every row keeps its twin's clip):
#            - sighs/coughs/sneezes: manifest_vocalsound_scs.jsonl (manifest_vocalsound.jsonl rows not in
#              manifest_vocalsound_rare.jsonl), configs/vivoice_para_vs_scs_raw.yaml -> output_vocalsound_scs_raw
#            - the rows of output_vocalsound_raw / output_breathing_raw whose clip is not their twin's (the clip pool
#              changed during the Seed-VC run, so the raw run's re-draw landed elsewhere for ~3%), re-rendered with the
#              twin's clip: configs/vivoice_para_{vs,breath}_raw_repin.yaml -> output_{vocalsound,breathing}_raw_repin
#   stage 1: Para filter (splice boundary check) on those -> metadata_filtered.jsonl
#   stage 2: boundary verdicts: a raw row's is Para's filter's (a re-rendered row's replaces its first rendering's);
#            a Seed-VC row's is its raw twin's, as vc_checked.sh stage 0 (the check reads the source recording around
#            the cut, which conversion does not change) -> omnivoice/vc7_import/src_vc_{scs,breath}
#   stage 3: tag position check (para_import.py --per_tag 100000 --strict_breath 0.5, as para_raw.sh) on what no
#            earlier run checked: Seed-VC breathing, Seed-VC sigh/cough/sneeze, re-rendered raw rows (and, for the
#            statistics only, the first renderings those replace: raw_superseded). Raw sigh/cough/sneeze rows are NOT
#            checked on their own audio (the user's decision, to save time): stage 4 gives each its Seed-VC twin's
#            verdict and checked transcript (vc7_build.py RAW_VERDICT_FROM_VC); raw rows of the other four classes are
#            checked on the raw audio and must pass there too
#            -> omnivoice/vc7_import/<check>/part*/{train,verdicts}.jsonl. Reused: raw_vs_import, raw_breath_import,
#            vc_checked_import/vs. Each check runs in parts, at most IMPORT_JOBS at once and only while MIN_FREE_GB of RAM
#            is free, from a frozen copy of para_import.py + nvv_tags.py (omnivoice/vc7_import/code)
#   stage 4: ids passing both checks in both versions (raw sigh/cough/sneeze: the twin's tag verdict); 400 dev rows
#            stratified by class, the same ids in both
#            -> omnivoice/{vc7,vc7raw}/{train,dev}.jsonl, cosyvoice/data/{vc7,vc7raw}/{train,dev} (prepare.py --omnivoice),
#            omnivoice/config/data_config_{vc7,vc7raw}.json
#   stage 5: OmniVoice tokens (omnivoice_finetune.sh stage 1) -> omnivoice/{vc7,vc7raw}/tokens
#   stage 6: statistics -> omnivoice/vc7_stats.{md,json}
# Everything runs at below-normal priority (set on this shell; its children inherit it).

set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)

stage=${stage:-0}
stop_stage=${stop_stage:-6}

PARA=/c/Users/Admin/Documents/Code/Para
VLSP=/c/Users/Admin/Documents/Code/VLSP
PARA_PY=/c/Users/Admin/miniconda3-para/envs/para/python.exe
VP=D:/Code/Datascience/vivoice_para
IMP=$HERE/omnivoice/vc7_import
WORKERS=${WORKERS:-4}
IMPORT_JOBS=${IMPORT_JOBS:-2}
MIN_FREE_GB=${MIN_FREE_GB:-6}  # a para_import process takes ~2-3 GB resident (~5 GB committed)
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

powershell.exe -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'"
mkdir -p "$IMP/logs"

RAW_CONFIGS="vivoice_para_vs_scs_raw vivoice_para_vs_raw_repin vivoice_para_breath_raw_repin"

if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
    echo "Stage 0: raw renderings ($(date '+%F %T'))"
    "$PARA_PY" vc7_build.py prep
    for cfg in $RAW_CONFIGS; do
        n=$(wc -l < "$(sed -n 's|^  manifest: \([^ ]*\).*|\1|p' "$PARA/configs/$cfg.yaml")")
        w=$(( n < 200 ? 1 : WORKERS ))
        echo "Para synth, $cfg.yaml: $n rows, $w worker(s) -> $IMP/logs/synth_$cfg.log"
        (cd "$PARA" && "$PARA_PY" -m para_synth.cli --config configs/$cfg.yaml synth $([ $w -gt 1 ] && echo --workers $w)) \
            > "$IMP/logs/synth_$cfg.log" 2>&1
        grep -E "rows synthesized|already synthesized|merged|rows total|no alignment" "$IMP/logs/synth_$cfg.log" | tail -n 4
    done
fi

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
    for cfg in $RAW_CONFIGS; do
        echo "Stage 1: Para filter, $cfg.yaml ($(date '+%F %T')) -> $IMP/logs/filter_$cfg.log"
        (cd "$PARA" && "$PARA_PY" -m para_synth.cli --config configs/$cfg.yaml filter) > "$IMP/logs/filter_$cfg.log" 2>&1
        grep "quality filter:" "$IMP/logs/filter_$cfg.log"
    done
fi

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
    echo "Stage 2: boundary verdicts ($(date '+%F %T'))"
    "$PARA_PY" vc7_build.py verdicts
fi

free_gb() { "$PARA_PY" -c "import psutil; print(int(psutil.virtual_memory().available / 2**30))"; }

if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
    echo "Stage 3: tag position check ($(date '+%F %T'))"
    CODE=$IMP/code
    if [ ! -f "$CODE/SHA256SUMS" ]; then  # frozen: later edits to VLSP's copies do not reach a resumed run
        mkdir -p "$CODE"
        cp "$VLSP/para_import.py" "$VLSP/nvv_tags.py" "$CODE/"
        mkdir -p "$CODE/ckpt" && cp -r "$VLSP/ckpt/wav2vec2-base-vietnamese-250h" "$CODE/ckpt/"  # nvv_tags' CTC_CKPT
        (cd "$CODE" && sha256sum para_import.py nvv_tags.py > SHA256SUMS)
    fi
    (cd "$CODE" && sha256sum -c SHA256SUMS)
    JOBS=()
    add_parts() {  # <para_out-like dir> <check name> <parts> <tags...>
        local src=$1 name=$2 n=$3; shift 3
        "$PARA_PY" vc7_build.py parts "$src" "$IMP/$name" "$n"
        for i in $(seq 0 $((n - 1))); do JOBS+=("$IMP/$name/part$i|$*"); done
    }
    add_parts "$VP/output_vocalsound_raw_repin" raw_repin_rare 1 laughter throatclearing sniff
    add_parts "$VP/output_breathing_raw_repin" raw_repin_breath 1 breathing
    add_parts "$IMP/src_vc_breath" vc_breath 3 breathing
    add_parts "$IMP/src_vc_scs" vc_scs 8 sigh cough sneeze
    # statistics only: the first renderings the re-pinned rows replace (the earlier runs' logs give totals only)
    add_parts "$IMP/src_raw_superseded" raw_superseded 1 laughter throatclearing sniff breathing
    for job in "${JOBS[@]}"; do
        p=${job%%|*}; tags=${job#*|}
        if grep -qs "kept up to" "$p/import.log"; then echo "$p: done"; continue; fi
        waited=0
        while [ "$(jobs -rp | wc -l)" -ge "$IMPORT_JOBS" ] || [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
            [ $((waited % 600)) -eq 0 ] && [ "$(jobs -rp | wc -l)" -lt "$IMPORT_JOBS" ] && \
                echo "$(date '+%F %T') waiting for $MIN_FREE_GB GB free RAM ($(free_gb) GB)"
            sleep 20; waited=$((waited + 20))
        done
        echo "$(date '+%F %T') start $p ($(wc -l < "$p/para_out/metadata_filtered.jsonl") rows, $(free_gb) GB free)"
        (cd "$CODE" && "$PARA_PY" para_import.py --para_out "$p/para_out" --out "$p" \
            --tags $tags --per_tag 100000 --strict_breath 0.5 > "$p/import.log" 2>&1 \
            || echo "$(date '+%F %T') FAILED $p (see $p/import.log)") &
        sleep 90  # let it load its models before free RAM is judged again
    done
    wait
    for name in raw_repin_rare raw_repin_breath vc_breath vc_scs raw_superseded; do
        for p in "$IMP/$name"/part*; do
            grep -qs "kept up to" "$p/import.log" || { echo "$p did not finish: rerun stage=3"; exit 1; }
            tail -n 3 "$p/import.log"
        done
        cat "$IMP/$name"/part*/train.jsonl > "$IMP/$name/train.jsonl"
        echo "$(wc -l < "$IMP/$name/train.jsonl") rows -> $IMP/$name/train.jsonl"
    done
fi

if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then
    echo "Stage 4: rows passing every check in both versions, train/dev ($(date '+%F %T'))"
    "$PARA_PY" vc7_build.py split
    for s in vc7 vc7raw; do
        "$PARA_PY" prepare.py --set $s --omnivoice omnivoice/$s  # CosyVoice dirs of the same split
        cat > omnivoice/config/data_config_$s.json <<JSON
{
    "train": [{"language_id": "vi", "manifest_path": ["D:/Code/Datascience/para_tts/omnivoice/$s/tokens/train/data.lst"], "repeat": 1}],
    "dev": [{"language_id": "vi", "manifest_path": ["D:/Code/Datascience/para_tts/omnivoice/$s/tokens/dev/data.lst"], "repeat": 1}]
}
JSON
    done
fi

if [ $stage -le 5 ] && [ $stop_stage -ge 5 ]; then
    for s in vc7 vc7raw; do
        if [ -s omnivoice/$s/tokens/train/data.lst ] && [ -s omnivoice/$s/tokens/dev/data.lst ] && [ "${FORCE_TOKENS:-0}" = 0 ]; then
            echo "Stage 5: omnivoice/$s/tokens exists: skipped (FORCE_TOKENS=1 redoes it)"; continue
        fi
        echo "Stage 5: tokenize omnivoice/$s ($(date '+%F %T'))"
        SET=$s stage=1 stop_stage=1 bash omnivoice_finetune.sh
    done
fi

if [ $stage -le 6 ] && [ $stop_stage -ge 6 ]; then
    echo "Stage 6: statistics ($(date '+%F %T'))"
    "$PARA_PY" vc7_build.py stats
fi
echo "done ($(date '+%F %T'))"
