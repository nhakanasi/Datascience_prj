#!/usr/bin/env bash
# Pre-fetch the model weights into the global Hugging Face cache (HF_HOME / HF_HUB_CACHE),
# so the pipeline also runs offline (HF_HUB_OFFLINE=1). Without this, from_pretrained()
# downloads each model on first use. Already-cached files are skipped, and interrupted
# downloads are resumed rather than mistaken for complete ones.
#
# Ids and revision must match the `models` section of configs/default.yaml.
#
# Usage: scripts/download_models.sh
set -euo pipefail

hf download Qwen/Qwen3-ASR-0.6B                # ~1.9GB, para_synth/asr.py
hf download Qwen/Qwen3-ForcedAligner-0.6B      # ~1.8GB, para_synth/align/qwen3.py

# ~390MB, speaker-similarity QC (para_synth/quality.py). Pinned to SFconvertbot's
# safetensors conversion (refs/pr/8) and fetched without pytorch_model.bin: transformers
# >= 4.56 refuses to torch.load the .bin under the torch 2.4 that Seed-VC pins.
hf download microsoft/wavlm-base-plus-sv config.json preprocessor_config.json model.safetensors \
  --revision 1bfd64eca136543feb28c5ffaf05381c6af33121

echo "done"
