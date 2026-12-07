#!/bin/bash
# Run one experiment on one H100 of the cluster.
#
# Usage, from the root of the repo on the cluster, after `git pull`:
#   sbatch scripts/slurm.sbatch experiments/00-test/run.py
#   sbatch --time=12:00:00 scripts/slurm.sbatch experiments/13-grid/run.py    # a longer limit than the default 2 hours
# The results and checkpoints are written in this clone, and pushed to the bucket at the end of the job, from where
# `scripts/sync.sh pull` brings them to the Mac. If the job stops early, push its finished runs with
# `scripts/sync.sh push experiments/<name>`. Pushing needs `hf auth login`, once, on the cluster.
#
# - hopper-dev: the partition with free GPUs and no queue (one node of 8 H100, at most 2 jobs per user).
# - One GPU, 8 CPUs, and 96 GB of memory, enough to tokenize the 10.2M training games (a few GB).
# - The log goes to smolchess-<job id>.log, in the root of the repo, on /fsx, which the login node sees.

#SBATCH --job-name=smolchess
#SBATCH --partition=hopper-dev
#SBATCH --qos=normal
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
export PYTHONUNBUFFERED=1  # print the progress as it comes, not when the job ends
RUN=$1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv sync --frozen --quiet  # .python-version picks Python 3.13: uv would pick 3.15, for which torch 2.14.1 has no wheel
export PATH="$PWD/.venv/bin:$PATH"  # the python and the hf of the environment
python "$RUN"
scripts/sync.sh push "$(dirname "$RUN")"
