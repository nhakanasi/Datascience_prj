#!/bin/bash
# Fine-tune CosyVoice 2 (FunAudioLLM/CosyVoice2-0.5B) on Para's synthetic rows: the recipe of
# cosyvoice/CosyVoice/examples/libritts/cosyvoice2/run.sh (stages 1-6), LLM only, on one GPU under Windows.
# Run from Git Bash:   bash cosyvoice_finetune.sh
# Resume from a stage: stage=3 bash cosyvoice_finetune.sh
#
#   stage 0: Kaldi-style data dirs -> cosyvoice/data[/$SET]/{train,dev} (prepare.py, shared with OmniVoice)
#   stage 1: CAM++ speaker embeddings (utt2embedding.pt, spk2embedding.pt), onnxruntime on CPU
#   stage 2: speech tokens with speech_tokenizer_v2.onnx (25 Hz, what CosyVoice 2's LLM predicts), CPU
#   stage 3: parquet shards + data.list
#   stage 4: LLM fine-tune (the text -> speech token model, where Vietnamese and the tags live; the flow
#            decoder and HiFT vocoder stay as released) on every set in TRAIN_SETS, cv loss every save_per_step
#   stage 5: average the 3 checkpoints with the lowest cv loss -> $EXP/llm.pt, and a model dir (released
#            CosyVoice2-0.5B with that llm.pt) for inference
#
# Runs (VC7 and VC7-raw, as train_eval_vc7.sh calls it; data dirs from prepare.py):
#     SET=vc7 stage=1 stop_stage=3 bash cosyvoice_finetune.sh
#     TRAIN_SETS=vc7 EXP=cosyvoice/exp/llm_vc7 MODEL_DIR=cosyvoice/models/CosyVoice2-0.5B-vc7 \
#         CONFIG=cosyvoice/conf/cosyvoice2_para_3ep.yaml stage=4 bash cosyvoice_finetune.sh
#
# Environment: cosyvoice/.venv (--system-site-packages on the system Python: torch 2.8 cu128 for the RTX 50xx;
# transformers 4.51.3, HyperPyYAML, conformer, diffusers, openai-whisper, wetext, x-transformers, pyworld
# installed in the venv; a stub `deepspeed` package in its site-packages, since CosyVoice imports deepspeed
# at module level and it has no Windows build). One process without torch.distributed (train_single.py).

set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)

stage=${stage:-0}
stop_stage=${stop_stage:-5}

PY=$HERE/cosyvoice/.venv/Scripts/python.exe
REPO=$HERE/cosyvoice/CosyVoice
PRETRAINED=$HERE/cosyvoice/pretrained_models/CosyVoice2-0.5B
SET=${SET:-}
SYNTH=${SYNTH:-D:/Code/Datascience/vivoice_para/output_vocalsound/metadata_synth.jsonl}
DEV_ROWS=${DEV_ROWS:-400}
DATA=$HERE/cosyvoice/data${SET:+/$SET}
TRAIN_SETS=${TRAIN_SETS:-.}
EXP=$(realpath -m "${EXP:-cosyvoice/exp/llm}")
MODEL_DIR=$(realpath -m "${MODEL_DIR:-cosyvoice/models/CosyVoice2-0.5B-para}")
CONFIG=$(realpath "${CONFIG:-cosyvoice/conf/cosyvoice2_para.yaml}")
# Start (or resume) from this llm checkpoint; train.py continues after the epoch it records, so a mid-epoch
# checkpoint skips the rest of its epoch.
INIT_CHECKPOINT=$(realpath "${INIT_CHECKPOINT:-$PRETRAINED/llm.pt}")
NUM_THREAD=${NUM_THREAD:-8}
# Training data loader processes (each a ~1.5 GB spawn of torch) and the batches each keeps ready.
NUM_WORKERS=${NUM_WORKERS:-4}
PREFETCH=${PREFETCH:-50}

REPO_WIN=$(cygpath -m "$REPO")  # Windows Python cannot read MSYS /d/... paths in PYTHONPATH
export PYTHONPATH="$REPO_WIN;$REPO_WIN/third_party/Matcha-TTS"
export PYTHONUTF8=1  # the recipe tools open Vietnamese text files with the locale encoding
export PYTHONIOENCODING=utf-8

if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
    echo "Stage 0: data dirs -> $DATA"
    "$PY" prepare.py --synth "$SYNTH" --set "$SET" --dev "$DEV_ROWS"
fi

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
    for x in train dev; do
        echo "Stage 1: speaker embeddings $DATA/$x"
        "$PY" "$REPO/tools/extract_embedding.py" --dir "$DATA/$x" --onnx_path "$PRETRAINED/campplus.onnx" \
            --num_thread $NUM_THREAD
    done
fi

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
    for x in train dev; do
        echo "Stage 2: speech tokens $DATA/$x"
        "$PY" "$REPO/tools/extract_speech_token.py" --dir "$DATA/$x" --onnx_path "$PRETRAINED/speech_tokenizer_v2.onnx" \
            --num_thread $NUM_THREAD
    done
fi

if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
    for x in train dev; do
        echo "Stage 3: parquet $DATA/$x"
        rm -rf "$DATA/$x/parquet" && mkdir -p "$DATA/$x/parquet"
        # The recipe's make_parquet_list.py writes nothing under Windows' spawn (see make_parquet.py).
        "$PY" cosyvoice/make_parquet.py --src_dir "$DATA/$x" --des_dir "$DATA/$x/parquet"
    done
fi

if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then
    echo "Stage 4: LLM fine-tune on sets [$TRAIN_SETS] -> $EXP (tensorboard --logdir $HERE/cosyvoice/tensorboard)"
    mkdir -p "$EXP"
    : > "$EXP/train.data.list"; : > "$EXP/cv.data.list"
    for s in $TRAIN_SETS; do
        cat "$HERE/cosyvoice/data/$s/train/parquet/data.list" >> "$EXP/train.data.list"
        cat "$HERE/cosyvoice/data/$s/dev/parquet/data.list" >> "$EXP/cv.data.list"
    done
    # One process, no torchrun and no process group: this Windows torch has no gloo transport, so
    # train_single.py runs train.py with torch.distributed stubbed out (see there).
    export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1
    # No --onnx_path: embeddings and speech tokens come from the parquet (offline), so training does not run
    # the tokenizer on onnxruntime CPU. train.py sets os.environ['onnx_path'] unconditionally, which fails on
    # None; guard it (idempotent).
    "$PY" - "$REPO/cosyvoice/bin/train.py" <<'EOF'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
old = "    os.environ['onnx_path'] = args.onnx_path\n"
if "if args.onnx_path is not None:" not in s:
    p.write_text(s.replace(old, "    if args.onnx_path is not None:\n    " + old), encoding="utf-8")
EOF
    "$PY" cosyvoice/train_single.py \
        --train_engine torch_ddp \
        --config "$CONFIG" \
        --train_data "$EXP/train.data.list" \
        --cv_data "$EXP/cv.data.list" \
        --qwen_pretrain_path "$PRETRAINED/CosyVoice-BlankEN" \
        --model llm \
        --checkpoint "$INIT_CHECKPOINT" \
        --model_dir "$EXP" \
        --tensorboard_dir "$HERE/cosyvoice/tensorboard/$(basename "$EXP")" \
        --num_workers $NUM_WORKERS --prefetch $PREFETCH --pin_memory --use_amp
fi

if [ $stage -le 5 ] && [ $stop_stage -ge 5 ]; then
    echo "Stage 5: average the best 3 checkpoints by cv loss -> $EXP/llm.pt, model dir $MODEL_DIR"
    # The recipe's average_model.py --val_best loads the wrong files for mid-epoch checkpoints (see there).
    "$PY" cosyvoice/average_best.py --dst_model "$EXP/llm.pt" --src_path "$EXP" --num 3
    # Hard links (same drive), not copies: the released files and llm.pt are ~5 GB a model.
    mkdir -p "$MODEL_DIR"
    for f in "$PRETRAINED"/*; do
        [ "$(basename "$f")" = llm.pt ] || cp -rul "$f" "$MODEL_DIR/"
    done
    ln -f "$EXP/llm.pt" "$MODEL_DIR/llm.pt"
fi
