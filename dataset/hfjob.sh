#!/bin/bash
# Build the August part of the training games (train-00011 onwards) on Hugging Face Jobs, and publish it as a pull
# request on the dataset dlouapre/smolchess, to merge on the Hub after a check. It runs on 32 CPUs with 256 GB of
# memory (cpu-performance, $1.90 per hour, billed by the minute), in about 2 hours 15 minutes: 100 seconds for each of
# the 66 files of August (measured on 2 files), then the shuffle and the upload.
#
# Usage, from the root of the repo (HF_TOKEN must hold a token that can write to the dataset):
#   dataset/hfjob.sh
#   hf jobs logs -f <job id>    # follow the job
#
# - The code of this folder, as it is now, committed or not, is copied to the bucket of the runs, like
#   scripts/hfjobs.sh does.
# - The new files are also copied to the bucket (folder dataset/), so that they are kept if the upload fails.
set -euo pipefail
BUCKET=${SMOLCHESS_BUCKET:-dlouapre/smolchess-runs}
: "${HF_TOKEN:?set HF_TOKEN to a token that can write to the dataset}"

hf buckets create "$BUCKET" --private --exist-ok
hf sync . "hf://buckets/$BUCKET/code" --delete \
    --exclude ".git/*" --exclude ".venv/*" --exclude "data/*" --exclude "tmp/*" --exclude "*__pycache__*" \
    --exclude ".ruff_cache/*" --exclude "experiments/*/results/*" --exclude "experiments/*/checkpoints/*"

hf jobs run --flavor cpu-performance --timeout 4h --detach --name smolchess-dataset \
    --secrets HF_TOKEN \
    -v "hf://buckets/$BUCKET:/bucket" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c "
        set -e
        cp -r /bucket/code /work && cd /work
        UV_LINK_MODE=copy uv sync --frozen --no-dev --quiet
        PYTHONUNBUFFERED=1 .venv/bin/python dataset/build_dataset.py august
        .venv/bin/hf sync data/dataset/train hf://buckets/$BUCKET/dataset/train
        .venv/bin/hf upload dlouapre/smolchess data/dataset/train train --repo-type dataset --create-pr \
            --commit-message 'Add the games of August 2025: train-00011 onwards'
    "
