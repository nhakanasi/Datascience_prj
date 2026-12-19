#!/bin/bash
# VC7 and VC7-raw (vc7_build.sh): train both models on each set with the Para-raw recipes, then evaluate them and the
# released models on public_test_A and test-VN-7. One GPU job at a time, everything at below-normal priority.
# Run from Git Bash:   bash train_eval_vc7.sh >> train_eval_vc7.log 2>&1
# Resume: run it again; every stage skips the work it finds done (stage=N / stop_stage=M run a part). A training or
# feature job an earlier run of this script left running is waited for, not started again.
# CHECK_ONLY=1 bash train_eval_vc7.sh: exit 0 when the data is ready (stage 0's preconditions), 1 if not.
#
#   stage 0: preconditions: omnivoice/{vc7,vc7raw}/tokens/{train,dev}/data.lst, omnivoice/vc7_stats.md,
#            cosyvoice/data/{vc7,vc7raw}/{train,dev}, and no data process (vc7_build.sh, para_import.py, para_synth,
#            extract_audio_tokens) running. The CosyVoice features of both sets (cosyvoice_finetune.sh stages 1-3:
#            onnxruntime on the CPU) then start in the background at idle priority, alongside the OmniVoice trainings
#   stage 1: OmniVoice LoRA on vc7    -> omnivoice/exp/lora_vc7      (omnivoice_finetune.sh stage 2 with the Para-raw
#   stage 2: OmniVoice LoRA on vc7raw -> omnivoice/exp/lora_vc7raw    run's settings: train_config_lora.json,
#            MAX_VRAM_GB 10, patience 6). Two systems each: the checkpoint in best_checkpoint.txt (omni_<set>_best)
#            and checkpoint-2000 (omni_<set>_2000, the step the earlier OmniVoice systems were evaluated at); once
#            checkpoint-2500 exists, checkpoint-2000 is hard-linked to omnivoice/exp/lora_<set>_keep, out of reach of
#            the trainer's pruning (it keeps the last 10)
#   stage 3: CosyVoice 2 LLM on vc7    -> cosyvoice/exp/llm_vc7, cosyvoice/models/CosyVoice2-0.5B-vc7
#   stage 4: CosyVoice 2 LLM on vc7raw -> cosyvoice/exp/llm_vc7raw, cosyvoice/models/CosyVoice2-0.5B-vc7raw
#            (cosyvoice_finetune.sh stages 4-5 as for CosyVoice2-0.5B-para-raw: cosyvoice2_para_3ep.yaml, i.e.
#            constant LR 2e-5 after 2,500 warm-up steps, 3 epochs, accum_grad 4; 1 loader worker, prefetch 10;
#            average of the 3 checkpoints with the lowest cv loss)
#   stage 5: synthesis, public_test_A -> eval/test_a_vc7 (items of eval/test_a; base and cosy_base copied from
#            eval/test_a: same items and seed)
#   stage 6: synthesis, test-VN-7 -> eval/test_vn7 (eval/test_vn7/SCORING.md)
#   stage 7: RTF as before: OmniVoice with eval.py omni-time (prompt encoding + generate, GPU-synchronized, after
#            one untimed warm-up, the duration OmniVoice estimates: --extra 0) -> eval/test_vn7_rtf, eval/test_a_vc7_rtf;
#            CosyVoice from eval.py synth-cosy's timing.jsonl (stages 5-6)
#   stage 8: scoring, both sets: eval.py score (tags + wav2vec2 WER), track_a.py extra / official / report
#   stage 9: eval/vc7_results.md (eval.py results report)
#
# Systems: base (OmniVoice released), omni_vc7_best, omni_vc7_2000, omni_vc7raw_best, omni_vc7raw_2000 (LoRAs),
# cosy_base, cosy_vc7, cosy_vc7raw (CosyVoice 2). When the best checkpoint is checkpoint-2000, _2000 is a copy of
# _best's outputs (same model, same seed).

set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)
HW=$(cygpath -m "$HERE")
E=$HW/eval

stage=${stage:-0}
stop_stage=${stop_stage:-9}
CHECK_ONLY=${CHECK_ONLY:-0}
# the sub-scripts read these from the environment: only what this script passes may reach them
unset SET SYNTH DEV_ROWS TRAIN_CONFIG DATA_CONFIG OUTPUT_DIR INIT_ADAPTER MAX_VRAM_GB PATIENCE GRAD_CKPT \
      TRAIN_SETS EXP MODEL_DIR CONFIG INIT_CHECKPOINT NUM_THREAD NUM_WORKERS PREFETCH

VLSP=/c/Users/Admin/Documents/Code/VLSP
OMNI_PY=$VLSP/.venv-omnivoice/Scripts/python.exe
COSY_PY=$HERE/cosyvoice/.venv/Scripts/python.exe
PARA_PY=/c/Users/Admin/miniconda3-para/envs/para/python.exe
SETS="vc7 vc7raw"
SYS_LIST="base omni_vc7_best omni_vc7_2000 omni_vc7raw_best omni_vc7raw_2000 cosy_base cosy_vc7 cosy_vc7raw"
SYSTEMS='["base", "omni_vc7_best", "omni_vc7_2000", "omni_vc7raw_best", "omni_vc7raw_2000", "cosy_base", "cosy_vc7", "cosy_vc7raw"]'
TIMES=$HERE/train_eval_vc7.times  # "<name> start|end <unix time>": wall times for eval.py results
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

log() { echo "$(date '+%F %T') $*"; }
mark() { echo "$2 $1 $(date +%s)" >> "$TIMES"; }  # mark start|end NAME

# Number of processes matching a PowerShell condition on $_ (Name, CommandLine). Bracketed letters in the patterns
# keep them from matching this query's own command line.
count_procs() {
    local n
    n=$(powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { $1 }).Count" | tr -d '\r')
    echo "${n:-0}"
}

data_ready() {
    local s sp missing=0
    for s in $SETS; do
        for sp in train dev; do
            [ -s omnivoice/$s/tokens/$sp/data.lst ] || { echo "missing omnivoice/$s/tokens/$sp/data.lst"; missing=1; }
            [ -s cosyvoice/data/$s/$sp/wav.scp ] || { echo "missing cosyvoice/data/$s/$sp/wav.scp"; missing=1; }
        done
        [ -s omnivoice/config/data_config_$s.json ] || { echo "missing omnivoice/config/data_config_$s.json"; missing=1; }
    done
    [ -s omnivoice/vc7_stats.md ] || { echo "missing omnivoice/vc7_stats.md"; missing=1; }
    local busy
    busy=$(powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object {
        (\$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'para_impor[t]|para_synt[h]|extract_audio_token[s]') -or
        (\$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'vc7_buil[d]\.sh\"?\s*$') } |
        ForEach-Object { \"\$(\$_.ProcessId) \$(\$_.Name)\" }" | tr -d '\r')
    [ -z "$busy" ] || { echo "data processes running: $(echo $busy)"; missing=1; }
    return $missing
}

if [ "$CHECK_ONLY" = 1 ]; then data_ready; exit $?; fi

powershell.exe -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'"
log "train_eval_vc7.sh stage $stage..$stop_stage"

if [ $stage -le 0 ]; then
    data_ready || { log "data not ready: stop"; exit 1; }
    log "data ready"
fi

# ---------------------------------------------------------------- CosyVoice features (CPU, background) ----------
feats_done() { [ -f cosyvoice/data/$1/feats.done ] && [ -s cosyvoice/data/$1/train/parquet/data.list ] \
               && [ -s cosyvoice/data/$1/dev/parquet/data.list ]; }
feats_running() {  # a feature job (this run's or one an earlier run left running)
    [ "$(count_procs "(\$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'extract_embeddin[g]|extract_speech_toke[n]|make_parque[t]') -or (\$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'cosyvoice_finetun[e]\.sh\"?\s*$')")" -gt 0 ]
}
FEATS_PID=
if [ $stage -le 4 ] && [ $stop_stage -ge 3 ] && ! { feats_done vc7 && feats_done vc7raw; }; then
    if feats_running; then
        log "CosyVoice features: an earlier run's job is still running; the CosyVoice trainings wait for it"
    else
        (
            # idle priority: the GPU job's data loading comes first; children inherit it. (read, not $(cat ...):
            # in a command substitution $BASHPID is the substitution's own, short-lived process)
            read -r wp < /proc/$BASHPID/winpid
            powershell.exe -NoProfile -Command "(Get-Process -Id $wp).PriorityClass = 'Idle'" \
                || log "features: could not set idle priority (stays below normal)"
            for s in $SETS; do
                if feats_done $s; then echo "features $s: done before"; continue; fi
                mark start feats_$s
                log "features $s -> cosyvoice/extract_$s.log"
                SET=$s stage=1 stop_stage=3 bash cosyvoice_finetune.sh > cosyvoice/extract_$s.log 2>&1
                touch cosyvoice/data/$s/feats.done
                mark end feats_$s
                log "features $s: done ($(grep -h "utterances ->" cosyvoice/extract_$s.log | tr '\n' ' '))"
            done
        ) &
        FEATS_PID=$!
        log "CosyVoice features started in the background (pid $FEATS_PID)"
    fi
fi

# ---------------------------------------------------------------- OmniVoice LoRA -----------------------------------
omni_running() {  # <set>: a training into omnivoice/exp/lora_<set> is running (this run's or an earlier run's)
    [ "$(count_procs "\$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'omnivoice_trai[n]\.py' -and \$_.CommandLine -match 'exp/lora_$1(\s|\"|$)'")" -gt 0 ]
}

keep2000() {  # <set>: once checkpoint-2500 is written, hard-link checkpoint-2000 where pruning cannot reach it
    local out=omnivoice/exp/lora_$1 keep=omnivoice/exp/lora_$1_keep
    if [ -d $out/checkpoint-2500 ] && [ -d $out/checkpoint-2000 ] && [ ! -d $keep/checkpoint-2000 ]; then
        mkdir -p $keep && cp -rl $out/checkpoint-2000 $keep/ && log "OmniVoice $1: checkpoint-2000 hard-linked to $keep"
    fi
}

ckpt2000() {  # <set> -> checkpoint-2000's path (the run's own, else the kept link), empty if there is none
    if [ -d "$HERE/omnivoice/exp/lora_$1/checkpoint-2000" ]; then echo "$HW/omnivoice/exp/lora_$1/checkpoint-2000"
    elif [ -d "$HERE/omnivoice/exp/lora_$1_keep/checkpoint-2000" ]; then echo "$HW/omnivoice/exp/lora_$1_keep/checkpoint-2000"
    fi
}

omni_train() {  # <set>
    local s=$1 out=omnivoice/exp/lora_$1
    if omni_running $s; then
        log "OmniVoice $s: an earlier run's training into $out is running; waiting for it"
        while omni_running $s; do keep2000 $s; sleep 60; done
    fi
    if [ -s $out/best_checkpoint.txt ] && [ -d "$(tr -d '\r\n' < $out/best_checkpoint.txt)" ]; then
        keep2000 $s
        log "OmniVoice $s: trained ($(cat $out/best_checkpoint.txt); $(grep -a "Converged at step" $out/train.log | tail -n 1 | sed 's/.* - //' || true))"
        return
    fi
    if [ -e $out ]; then  # an interrupted run: slim checkpoints cannot be resumed; keep it aside, start again
        log "OmniVoice $s: $out without best_checkpoint.txt, moved to $out.interrupted_$(date +%Y%m%d_%H%M%S)"
        mv $out $out.interrupted_$(date +%Y%m%d_%H%M%S)
    fi
    log "OmniVoice $s: training -> $out (log omnivoice/train_$s.log)"
    mark start omni_$s
    stage=2 stop_stage=2 TRAIN_CONFIG=omnivoice/config/train_config_lora.json \
        DATA_CONFIG=omnivoice/config/data_config_$s.json OUTPUT_DIR=$out \
        bash omnivoice_finetune.sh > omnivoice/train_$s.log 2>&1 &
    local pid=$!
    while kill -0 $pid 2> /dev/null; do keep2000 $s; sleep 60; done
    wait $pid
    keep2000 $s
    mark end omni_$s
    log "OmniVoice $s: best $(cat $out/best_checkpoint.txt); $(grep -a "Converged at step" $out/train.log | tail -n 1 | sed 's/.* - //' || true)"
}

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then omni_train vc7; fi
if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then omni_train vc7raw; fi

# ---------------------------------------------------------------- CosyVoice 2 LLM ----------------------------------
wait_feats() {  # <set>
    if [ -n "$FEATS_PID" ]; then
        log "waiting for the CosyVoice features"
        wait $FEATS_PID || { log "CosyVoice features failed: see cosyvoice/extract_*.log"; exit 1; }
        FEATS_PID=
    fi
    local idle=0
    until feats_done $1; do  # an earlier run's feature job; 3 idle checks in a row: it is gone without the set
        if feats_running; then idle=0; else idle=$((idle + 1)); fi
        [ $idle -ge 3 ] && { log "no CosyVoice features for $1 (see cosyvoice/extract_$1.log)"; exit 1; }
        [ $idle -eq 0 ] && [ $((SECONDS % 1800)) -lt 60 ] && log "waiting for the CosyVoice features of $1"
        sleep 60
    done
}

cosy_train() {  # <set>
    local s=$1 exp=cosyvoice/exp/llm_$1 model=cosyvoice/models/CosyVoice2-0.5B-$1 st=4 init=
    if [ -s $model/llm.pt ]; then log "CosyVoice $s: done before ($model)"; return; fi
    wait_feats $s
    if [ -f $exp/epoch_2_whole.pt ]; then
        st=5  # trained, not yet averaged
    elif ls $exp/epoch_*_whole.pt > /dev/null 2>&1; then
        init=$(ls $exp/epoch_*_whole.pt | sort -V | tail -n 1)  # train.py goes on after the epoch it records
        log "CosyVoice $s: resuming after $init"
    elif [ -e $exp ]; then
        log "CosyVoice $s: $exp without a finished epoch, moved to $exp.interrupted_$(date +%Y%m%d_%H%M%S)"
        mv $exp $exp.interrupted_$(date +%Y%m%d_%H%M%S)
    fi
    log "CosyVoice $s: stages $st-5 -> $exp, $model (log cosyvoice/train_$s.log)"
    mark start cosy_$s
    env ${init:+INIT_CHECKPOINT=$init} stage=$st stop_stage=5 TRAIN_SETS=$s EXP=$exp MODEL_DIR=$model \
        CONFIG=cosyvoice/conf/cosyvoice2_para_3ep.yaml NUM_WORKERS=1 PREFETCH=10 \
        bash cosyvoice_finetune.sh >> cosyvoice/train_$s.log 2>&1
    mark end cosy_$s
    log "CosyVoice $s: $(grep -a -A3 "^Stage 5" cosyvoice/train_$s.log | tail -n 4 | tr '\n' ' ')"
}

if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then cosy_train vc7; fi
if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then cosy_train vc7raw; fi
if [ -n "$FEATS_PID" ]; then wait $FEATS_PID || true; fi

# ---------------------------------------------------------------- synthesis ----------------------------------------
best() { tr -d '\r\n' < "$HERE/omnivoice/exp/lora_$1/best_checkpoint.txt"; }
n_wavs() { ls "$1"/*.wav 2>/dev/null | wc -l; }

# OMNI_ARGS: --lora NAME=CHECKPOINT for every distinct OmniVoice LoRA system; OMNI_DUP: "src:dst" pairs whose
# checkpoint is the same (dst gets a copy of src's outputs)
OMNI_ARGS=()
OMNI_DUP=()
omni_systems() {
    OMNI_ARGS=(); OMNI_DUP=()
    local s b k
    for s in $SETS; do
        b=$(best $s); k=$(ckpt2000 $s)
        [ -n "$k" ] || { log "no checkpoint-2000 for $s"; exit 1; }
        OMNI_ARGS+=(--lora "omni_${s}_best=$b")
        if [ "$k" = "$b" ]; then OMNI_DUP+=("omni_${s}_best:omni_${s}_2000"); else OMNI_ARGS+=(--lora "omni_${s}_2000=$k"); fi
    done
    log "OmniVoice systems: ${OMNI_ARGS[*]}${OMNI_DUP[*]:+; copies: ${OMNI_DUP[*]}}"
}

copy_dups() {  # <set dir>
    local p
    for p in ${OMNI_DUP[@]+"${OMNI_DUP[@]}"}; do
        if [ "$(n_wavs "$1/${p#*:}")" -lt "$(n_wavs "$1/${p%%:*}")" ]; then
            mkdir -p "$1/${p#*:}" && cp "$1/${p%%:*}"/*.wav "$1/${p#*:}/"
        fi
    done
}

synth_omni() {  # <set dir>: base + the LoRAs (omnivoice_eval.py synth skips wavs already written)
    (cd "$VLSP" && PYTHONPATH=OmniVoice "$OMNI_PY" omnivoice_eval.py synth --items "$1/items.jsonl" --out "$1" \
        "${OMNI_ARGS[@]}")
    copy_dups "$1"
}

synth_cosy() {  # <set dir> <name=model dir>... (eval.py synth-cosy skips wavs already written)
    local out=$1; shift
    local args=()
    for m in "$@"; do args+=(--model "$m"); done
    "$COSY_PY" eval.py synth-cosy --out "$out" "${args[@]}"
}

if [ $stop_stage -ge 5 ]; then omni_systems; fi

TA=$E/test_a_vc7
VN=$E/test_vn7
if [ $stage -le 5 ] && [ $stop_stage -ge 5 ]; then
    log "synthesis, public_test_A -> $TA (log eval/vc7_synth_test_a.log)"
    mkdir -p "$TA/base" "$TA/cosy_base"
    [ -s "$TA/items.jsonl" ] || cp eval/test_a/items.jsonl "$TA/items.jsonl"
    n=$(grep -c . "$TA/items.jsonl")
    for sys in base cosy_base; do  # the released models: copied, never re-synthesized
        if [ "$(n_wavs "$TA/$sys")" -lt "$n" ]; then
            for f in eval/test_a/$sys/*.wav; do [ -e "$TA/$sys/$(basename "$f")" ] || cp "$f" "$TA/$sys/"; done
        fi
        [ "$(n_wavs "$TA/$sys")" -eq "$n" ] || { log "$TA/$sys: $(n_wavs "$TA/$sys") of $n wavs"; exit 1; }
    done
    {
        synth_omni "$TA"
        synth_cosy "$TA" cosy_vc7=cosyvoice/models/CosyVoice2-0.5B-vc7 cosy_vc7raw=cosyvoice/models/CosyVoice2-0.5B-vc7raw
    } >> eval/vc7_synth_test_a.log 2>&1
    echo "$SYSTEMS" > "$TA/systems.json"
    for sys in $SYS_LIST; do echo "  $sys: $(n_wavs "$TA/$sys")/$n"; done
fi

if [ $stage -le 6 ] && [ $stop_stage -ge 6 ]; then
    log "synthesis, test-VN-7 -> $VN (log eval/vc7_synth_test_vn7.log)"
    [ -s "$VN/items.orig.jsonl" ] || cp "$VN/items.jsonl" "$VN/items.orig.jsonl"  # omnivoice_eval.py rewrites items.jsonl
    n=$(grep -c . "$VN/items.jsonl")
    {
        synth_omni "$VN"
        synth_cosy "$VN" cosy_base=cosyvoice/pretrained_models/CosyVoice2-0.5B \
            cosy_vc7=cosyvoice/models/CosyVoice2-0.5B-vc7 cosy_vc7raw=cosyvoice/models/CosyVoice2-0.5B-vc7raw
    } >> eval/vc7_synth_test_vn7.log 2>&1
    cmp -s "$VN/items.jsonl" "$VN/items.orig.jsonl" || log "WARNING: $VN/items.jsonl differs from items.orig.jsonl"
    echo "$SYSTEMS" > "$VN/systems.json"
    for sys in $SYS_LIST; do echo "  $sys: $(n_wavs "$VN/$sys")/$n"; done
fi

# ---------------------------------------------------------------- RTF (OmniVoice) ---------------------------------
rtf_omni() {  # <items.jsonl> <out dir>
    if [ -s "$2/durations.jsonl" ]; then log "RTF $2: done before"; return; fi
    log "RTF (OmniVoice) -> $2 (log eval/vc7_rtf.log)"
    (cd "$VLSP" && PYTHONPATH=OmniVoice "$OMNI_PY" "$HW/eval.py" omni-time synth --items "$1" --out "$2" \
        --tag all --extra 0 --lora base= "${OMNI_ARGS[@]}") >> eval/vc7_rtf.log 2>&1
}

if [ $stage -le 7 ] && [ $stop_stage -ge 7 ]; then
    rtf_omni "$VN/items.jsonl" "$E/test_vn7_rtf"
    rtf_omni "$TA/items.jsonl" "$E/test_a_vc7_rtf"
fi

# ---------------------------------------------------------------- scoring -----------------------------------------
score_set() {  # <set dir> <log>
    local d=$1 lg=$2
    if "$PARA_PY" eval.py results complete --out "$d" --file scores.jsonl; then
        log "score $d: scores.jsonl complete"
    else
        log "score $d: eval.py score (log $lg)"
        (cd "$VLSP" && "$PARA_PY" "$HW/eval.py" score --out "$d") >> "$lg" 2>&1
    fi
    for step in extra official; do
        if "$PARA_PY" eval.py results complete --out "$d" --file $step.jsonl; then log "score $d: $step.jsonl complete"; continue; fi
        log "score $d: track_a.py $step"
        (cd "$VLSP" && PYTHONPATH=OmniVoice "$OMNI_PY" track_a.py $step --out "$d") >> "$lg" 2>&1
    done
    (cd "$VLSP" && PYTHONPATH=OmniVoice "$OMNI_PY" track_a.py report --out "$d") >> "$lg" 2>&1
    log "score $d: done"
    cat "$d/track_a.md"
}

if [ $stage -le 8 ] && [ $stop_stage -ge 8 ]; then
    score_set "$TA" eval/vc7_score_test_a.log
    score_set "$VN" eval/vc7_score_test_vn7.log
    grep -a "event classes" eval/vc7_score_test_a.log eval/vc7_score_test_vn7.log | tail -n 2
fi

if [ $stage -le 9 ] && [ $stop_stage -ge 9 ]; then
    log "results -> eval/vc7_results.md"
    "$PARA_PY" eval.py results report
fi
log "done"
