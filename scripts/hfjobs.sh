#!/bin/bash
# Run one experiment on Hugging Face Jobs, on one L4 GPU by default ($0.80 per hour, billed by the minute).
#
# Usage, from the root of the repo (needs `hf auth login`, and credits on the account):
#   scripts/hfjobs.sh experiments/00-test/run.py [flavor] [timeout]    # by default l4x1 and 1h, for example a10g-small 3h
#   hf jobs logs -f <job id>                                           # follow the job
#   scripts/sync.sh pull experiments/00-test                           # bring its results here once it is done
#
# - The code of this folder, as it is now, committed or not, is copied to the bucket (folder code/).
# - The results of the experiment already on this machine are pushed to the bucket first, so that the job skips the
#   runs done here.
# - In the job, the results/ and checkpoints/ folders of every experiment are links to the bucket: each run is saved
#   there as soon as it ends, a job that stops keeps its finished runs, and a run can read the checkpoints of another
#   experiment.
# SMOLCHESS_BUCKET sets another bucket than dlouapre/smolchess-runs.
set -euo pipefail
RUN=$1
FLAVOR=${2:-l4x1}
TIMEOUT=${3:-1h}
EXPERIMENT=$(dirname "$RUN")
BUCKET=${SMOLCHESS_BUCKET:-dlouapre/smolchess-runs}

hf buckets create "$BUCKET" --private --exist-ok
hf sync . "hf://buckets/$BUCKET/code" --delete \
    --exclude ".git/*" --exclude ".venv/*" --exclude "data/*" --exclude "tmp/*" --exclude "*__pycache__*" \
    --exclude ".ruff_cache/*" --exclude "experiments/*/results/*" --exclude "experiments/*/checkpoints/*"
scripts/sync.sh push "$EXPERIMENT"

hf jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --detach --name "smolchess-$(basename "$EXPERIMENT")" \
    -v "hf://buckets/$BUCKET:/bucket" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c "
        set -e
        cp -r /bucket/code /work && cd /work
        for experiment in experiments/*; do
            for folder in \$experiment/results \$experiment/checkpoints; do
                mkdir -p /bucket/\$folder && rm -rf \$folder && ln -s /bucket/\$folder \$folder
            done
        done
        UV_LINK_MODE=copy uv sync --frozen --no-dev --quiet
        PYTHONUNBUFFERED=1 .venv/bin/python $RUN
    "
