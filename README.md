# smolchess

Tiny language models trained on chess games, to run at small scale the experiments of a series of nine blog posts on pretraining. A game is a sequence of moves, each move two tokens (its origin and destination squares), and the models learn to predict the next move. The dataset is [`dlouapre/smolchess`](https://huggingface.co/datasets/dlouapre/smolchess) on the Hugging Face Hub.

## Layout

```
smolchess/            the core, a Python package
    data.py           the tokenizer, and the loading of the games from the Hub
    model.py          the transformer
    train.py          the schedule, the training loop (with the optimizer), the validation loss
    evaluate.py       legal-move rate, move agreement, end of game, duels against Stockfish and a random mover
    results.py        saving the results of runs, and helpers shared by the experiments
experiments/          one folder per experiment, named after the number of its post (02-learning-rate is in post 2)
    00-test/          a test of the setup, run on each new machine
    01-benchmark/     the speed and memory of a training step on the machine where it runs (posts 1 and 4)
    01-first-model/   the first model of post 1. It runs on a Mac only: its duels need Stockfish (brew install stockfish)
scripts/              the launchers: Hugging Face Jobs, the Slurm cluster, and the bucket of the runs
dataset/              the script that builds the dataset from the Lichess dumps, its card, and the launcher of the
                      job that built the games of August 2025 on Hugging Face Jobs
```

## An experiment

Every experiment is a folder of `experiments/` with the same content:

- `run.py` trains and evaluates the runs of the experiment. It takes no arguments.
- `results/` holds one JSON file per run, with its final loss, its values at every step (rounded to 4 significant digits), and the name of the device it ran on. A run whose file exists is skipped, so an experiment can be stopped and started again, on the same machine or another one. The results are committed to git.
- `checkpoints/` holds the final weights of each run (`<run name>.pt`), and the full checkpoints (weights, optimizer and step) of the runs that another run resumes from. It is not committed: the checkpoints are kept in the bucket of the runs.
- `analysis.py` reads `results/` and writes `figures/`. It never trains or evaluates a model, so it runs anywhere in seconds. It prints the numbers that the post quotes, and writes them to a text file in `figures/`.
- `figures/` holds the figures, committed to git.
- `post_data.py`, in an experiment whose post has interactive figures, writes the data of these figures to `figures/` as JSON files, which the post copies. Like `analysis.py`, it reads `results/` and trains nothing; it may load the final weights from `checkpoints/`.

The results of a run do not depend on the machine, up to the rounding of the hardware, except for the test of the setup (`00-test`) and the benchmark (`01-benchmark`), which save one file per device.

A value decided by an earlier experiment (a learning rate, a batch size) is written as a constant in the `run.py` that uses it, with a comment naming the experiment it comes from. No `run.py` reads the results of another experiment. An experiment can read the checkpoints of another one, from `experiments/<other>/checkpoints/`.

## Running an experiment

Every command runs from the root of the repo. Install [uv](https://docs.astral.sh/uv/) and the `hf` command line of `huggingface_hub`, and log in to the Hub with `hf auth login`.

The repo holds the results of our runs, and an experiment skips every run whose result exists. To run an experiment yourself, delete its results first, for example `rm -r experiments/00-test/results`. `git checkout experiments/00-test/results` brings ours back.

**On your machine** (a Mac uses its GPU through MPS; without a GPU, the experiments run on the CPU, slowly):

```bash
uv run experiments/00-test/run.py
uv run experiments/00-test/analysis.py
scripts/sync.sh push experiments/00-test     # optional: copy the results and checkpoints to the bucket
```

**On Hugging Face Jobs**, on one L4 GPU by default ($0.80 per hour, billed by the minute while the job starts and runs; it needs credits on the account):

```bash
scripts/hfjobs.sh experiments/00-test/run.py [flavor] [timeout]   # by default l4x1 and 1h
hf jobs logs -f <job id>                                          # follow the job
scripts/sync.sh pull experiments/00-test                          # once it is done, bring its results here
uv run experiments/00-test/analysis.py
```

The script copies the code of the folder, as it is now, to the bucket, and runs `run.py` in a container. The `results/` and `checkpoints/` folders of the job are links to the bucket, so each run is saved there as soon as it ends, and a job that stops keeps its finished runs. The results already on your machine are pushed to the bucket first, so the job skips the runs you already did.

**On a Slurm cluster** with H100 GPUs (the script is set for ours: partition, resources), after `git pull`:

```bash
sbatch scripts/slurm.sbatch experiments/00-test/run.py
sbatch --time=12:00:00 scripts/slurm.sbatch experiments/<name>/run.py    # a longer limit than the default 2 hours
```

The job writes its results in the clone of the cluster and pushes them to the bucket when it ends. On the Mac, `scripts/sync.sh pull experiments/<name>` brings them back. Pushing from the cluster needs `hf auth login`, once, there.

## The bucket of the runs

The bucket `dlouapre/smolchess-runs` (private for now) is where the machines meet. It mirrors the repo: `experiments/<name>/results/` and `experiments/<name>/checkpoints/`, plus `code/`, the copy of the code that the jobs run. `scripts/sync.sh` copies an experiment's folders between a machine and the bucket. It only copies new or changed files, and never deletes any. To use a bucket of your own, set `SMOLCHESS_BUCKET`, for example `export SMOLCHESS_BUCKET=<your user name>/smolchess-runs`.

## License

MIT, see `LICENSE`.
