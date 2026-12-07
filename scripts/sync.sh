#!/bin/bash
# Copy the results and checkpoints of one experiment between this machine and the bucket of the runs, where all the
# machines meet: the jobs on Hugging Face write into it directly, the cluster and the Mac push to it.
# Only new or changed files are copied, and nothing is ever deleted, on either side.
#
# Usage, from the root of the repo (needs `hf auth login`):
#   scripts/sync.sh push experiments/00-test                # results/ and checkpoints/ -> the bucket
#   scripts/sync.sh pull experiments/00-test                # results/ of the bucket -> here
#   scripts/sync.sh pull experiments/00-test checkpoints    # the checkpoints too
# SMOLCHESS_BUCKET sets another bucket than dlouapre/smolchess-runs.
set -euo pipefail
ACTION=$1
EXPERIMENT=${2%/}
BUCKET=hf://buckets/${SMOLCHESS_BUCKET:-dlouapre/smolchess-runs}

if [ "$ACTION" = push ]; then
    for folder in results checkpoints; do
        if [ -d "$EXPERIMENT/$folder" ]; then
            hf sync "$EXPERIMENT/$folder" "$BUCKET/$EXPERIMENT/$folder"
        fi
    done
elif [ "$ACTION" = pull ]; then
    hf sync "$BUCKET/$EXPERIMENT/results" "$EXPERIMENT/results"
    if [ "${3:-}" = checkpoints ]; then
        hf sync "$BUCKET/$EXPERIMENT/checkpoints" "$EXPERIMENT/checkpoints"
    fi
else
    echo "usage: scripts/sync.sh push|pull experiments/<name> [checkpoints]"
    exit 1
fi
