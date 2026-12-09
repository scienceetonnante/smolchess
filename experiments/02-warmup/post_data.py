"""
The data of the interactive figure of the warmup (post 2), written to figures/warmup.json, which the post copies: for
each warmup (25, 100 and 400 steps), the final loss of the seeds 0, 1 and 2 at each learning rate, and their mean. The
runs with 100 steps are those of the learning rate sweep, in experiments/02-learning-rate/results; it has no run of
seeds 1 and 2 at 0.0362 and 0.0512 (null in the file), since all its runs stall from 0.0181. The figure draws every run
at its own loss, the stalled ones too.

Run with `uv run experiments/02-warmup/post_data.py`, after run.py.
"""

import json
from pathlib import Path

from smolchess.results import load_results

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
SWEEP = Path(__file__).parent.parent / "02-learning-rate" / "results"
BASE_LEARNING_RATE = 0.0064
SEEDS = [0, 1, 2]

results = load_results(Path(__file__).parent / "results")
results += [{**r, "warmup": 100} for r in load_results(SWEEP) if r["clipping"] and r["seed"] in SEEDS]
loss_of = {(r["warmup"], r["seed"], r["learning_rate"]): r["validation_loss"] for r in results}
warmups = sorted({warmup for warmup, _, _ in loss_of})
rates = sorted({learning_rate for warmup, _, learning_rate in loss_of if warmup != 100})

curves = []
for warmup in warmups:
    losses = [[loss_of.get((warmup, seed, learning_rate)) for learning_rate in rates] for seed in SEEDS]
    losses = [[None if loss is None else round(loss, 4) for loss in row] for row in losses]
    means = [None if None in column else round(sum(column) / len(column), 4) for column in zip(*losses)]
    curves.append({"warmup": warmup, "losses": losses, "means": means})
    print(f"Warmup of {warmup} steps, mean of the 3 seeds: " + ", ".join(
        f"{learning_rate:.4g}: {'-' if mean is None else f'{mean:.3f}'}" for learning_rate, mean in zip(rates, means)))

(FIGURES / "warmup.json").write_text(json.dumps({
    "base_learning_rate": BASE_LEARNING_RATE, "seeds": SEEDS, "learning_rates": rates, "curves": curves,
}))
print(f"Written: {FIGURES / 'warmup.json'}")
