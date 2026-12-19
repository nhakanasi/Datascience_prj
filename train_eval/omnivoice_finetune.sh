#!/bin/bash
# LoRA fine-tune OmniVoice on Para's synthetic rows, with VLSP's tools and settings
# (../../../Users/Admin/Documents/Code/VLSP/omnivoice_finetune.sh, stages 4-5).
# Run from Git Bash:   bash omnivoice_finetune.sh
# Resume from a stage: stage=1 bash omnivoice_finetune.sh
#
#   stage 0: manifests -> omnivoice[/$SET]/{train,dev}.jsonl (prepare.py)
#   stage 1: tokenize them into WebDataset shards (Higgs audio tokenizer) -> omnivoice[/$SET]/tokens
#   stage 2: LoRA training, VRAM-capped, until the dev loss stops improving (VLSP's omnivoice_train.py), on
#            every set DATA_CONFIG lists; from INIT_ADAPTER's LoRA if set (a second fine-tune)
#
# Runs (VC7 and VC7-raw, as train_eval_vc7.sh calls it):
#     stage=2 stop_stage=2 TRAIN_CONFIG=omnivoice/config/train_config_lora.json \
#         DATA_CONFIG=omnivoice/config/data_config_vc7.json OUTPUT_DIR=omnivoice/exp/lora_vc7 bash omnivoice_finetune.sh

set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)

stage=${stage:-0}
stop_stage=${stop_stage:-2}

VLSP=/c/Users/Admin/Documents/Code/VLSP
PY=$VLSP/.venv-omnivoice/Scripts/python.exe
CKPT=$VLSP/ckpt/OmniVoice
SET=${SET:-}
SYNTH=${SYNTH:-D:/Code/Datascience/vivoice_para/output_vocalsound/metadata_synth.jsonl}
DEV_ROWS=${DEV_ROWS:-400}
SET_DIR=omnivoice${SET:+/$SET}
TRAIN_CONFIG=$(cd "$HERE" && realpath "${TRAIN_CONFIG:-omnivoice/config/train_config_lora.json}")
DATA_CONFIG=$(cd "$HERE" && realpath "${DATA_CONFIG:-omnivoice/config/data_config.json}")
OUTPUT_DIR=$(cd "$HERE" && realpath -m "${OUTPUT_DIR:-omnivoice/exp/lora_para_vs}")
INIT_ADAPTER=${INIT_ADAPTER:+$(cd "$HERE" && realpath "$INIT_ADAPTER")}
MAX_VRAM_GB=${MAX_VRAM_GB:-10}  # 12 GB plus the desktop's ~2 GB ran the 16 GB card out of memory at step 3340
PATIENCE=${PATIENCE:-6}  # dev evals without improvement before stopping; 0 runs the config's steps
# Gradient checkpointing: less activation memory, ~30% slower; 0 (same results) needs ~13 GB.
GRAD_CKPT=${GRAD_CKPT:-1}

export PYTHONPATH="$VLSP/OmniVoice:${PYTHONPATH:-}"
export PYTHONIOENCODING=utf-8

# webdataset reads a Windows path "C:\..." as a URL with scheme "c"; give data.lst file: URLs.
fix_lst() {
    "$PY" - "$1" <<'EOF'
import sys
from pathlib import Path
lst = Path(sys.argv[1])
rows = []
for line in lst.read_text(encoding="utf-8").splitlines():
    tar, jsonl, n, sec = line.split()
    if not tar.startswith("file:"):
        tar = "file:" + Path(tar).as_posix()
    rows.append(f"{tar} {Path(jsonl).as_posix()} {n} {sec}")
lst.write_text("\n".join(rows) + "\n", encoding="utf-8")
EOF
}

if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
    echo "Stage 0: manifests -> $SET_DIR"
    "$PY" prepare.py --synth "$SYNTH" --set "$SET" --dev "$DEV_ROWS"
fi

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
    for split in train dev; do
        echo "Stage 1: tokenize $SET_DIR/$split"
        rm -rf $SET_DIR/tokens/$split  # a re-run must not leave shards of an earlier, larger set behind
        "$PY" -m omnivoice.scripts.extract_audio_tokens \
            --input_jsonl $SET_DIR/$split.jsonl \
            --tar_output_pattern $SET_DIR/tokens/$split/audios/shard-%06d.tar \
            --jsonl_output_pattern $SET_DIR/tokens/$split/txts/shard-%06d.jsonl \
            --tokenizer_path "$CKPT/audio_tokenizer" \
            --nj_per_gpu 2 --loader_workers 4 --min_num_shards 8 --shuffle True --skip_errors
        fix_lst $SET_DIR/tokens/$split/data.lst
    done
fi

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
    echo "Stage 2: LoRA training -> $OUTPUT_DIR (tensorboard --logdir $OUTPUT_DIR/tensorboard)"
    cd "$VLSP"  # omnivoice_train.py and the Qwen3 tokenizer lookup run from VLSP
    "$PY" omnivoice_train.py --train_config "$TRAIN_CONFIG" --data_config "$DATA_CONFIG" \
        --output_dir "$OUTPUT_DIR" --max_vram_gb "$MAX_VRAM_GB" $([ "$GRAD_CKPT" = 0 ] || echo --grad_ckpt) --patience "$PATIENCE" --slim_checkpoints \
        ${INIT_ADAPTER:+--init_adapter "$INIT_ADAPTER"}
fi
