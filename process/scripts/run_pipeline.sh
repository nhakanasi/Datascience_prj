#!/usr/bin/env bash
# Example end-to-end run. See README.md for what each stage needs and when to skip it.
set -euo pipefail
cd "$(dirname "$0")/.."

para-synth doctor

# One-time setup (skip any already done):
# ./scripts/download_vocalsound.sh
# ./scripts/download_models.sh
# para-synth setup-seedvc

# Only needed if data/raw/audio/ has clips with no data/raw/transcripts/{id}.txt yet:
# para-synth transcribe

# Insert a paralinguistic [tag] into each transcript. Needs the Qwen3-Omni vLLM server from
# configs/default.yaml: tagging.server_url to be up, with --allowed-local-media-path
# covering the audio. No API key. Check the wiring first with:
#   para-synth tag-transcripts --limit 2 --dry-run
para-synth tag-transcripts

# Sanity-check the pairing before committing to a full run:
para-synth build-manifest --tagged

# Full synthesis. Drop --limit once a small batch looks right.
para-synth run --limit 5

para-synth inspect

# `run` chains three stages that can also be run one at a time. Each skips rows it has
# already done, so re-tuning a splice or a quality threshold doesn't re-pay for the stage
# before it (add --force to redo, --limit N to cap; see "Staged execution" in
# docs/PIPELINE.md):
#
#   para-synth align     # 1. where each [tag] belongs in time -> data/work/stages/align.jsonl
#   para-synth synth     # 2. convert + splice            -> para_*.wav + metadata_synth.jsonl
#   para-synth filter    # 3. NISQA quality gate          -> metadata_filtered.jsonl
