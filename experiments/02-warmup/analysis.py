"""
The figures and numbers of the warmup, from the results of run.py, and of experiments/02-learning-rate for the warmup of
100 steps (seeds 0 to 2):
- figures/warmup.png: the final loss on the validation games against the learning rate, for each warmup: the mean of
  the 3 seeds, and each seed. The runs far above the floor are drawn at the top edge;
- the numbers below, printed and written to figures/numbers.txt: for each warmup and learning rate, the loss of each
  seed and their mean, and the number of runs that stall; the cliff of each warmup; and whether the seed effect found
  in the learning rate sweep holds across the warmups.

Run with `uv run experiments/02-warmup/analysis.py`, after run.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from smolchess.results import load_results

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
SWEEP = Path(__file__).parent.parent / "02-learning-rate" / "results"
BASE_LEARNING_RATE = 0.0064
# A run has stalled when it ends more than 0.1 above the lowest mean of its warmup, at a learning rate above that of
# the lowest mean (as in experiments/02-learning-rate/analysis.py)
STALL = 0.1
TOP = 0.3     # the top edge of the figure, above the lowest mean
NOISE = 0.0165  # the standard deviation of the final loss of one run, from experiments/02-learning-rate
SEEDS = [0, 1, 2]

results = load_results(Path(__file__).parent / "results")
results += [{**r, "warmup": 100} for r in load_results(SWEEP) if r["clipping"] and r["seed"] in SEEDS]
loss_of = {(r["warmup"], r["seed"], r["learning_rate"]): r["validation_loss"] for r in results}
warmups = sorted({warmup for warmup, _, _ in loss_of})
rates = np.array(sorted({learning_rate for warmup, _, learning_rate in loss_of if warmup != 100}))
# The final losses: one table per warmup, one row per seed and one column per learning rate (NaN where no run exists)
tables = {warmup: np.array([[loss_of.get((warmup, seed, learning_rate), np.nan) for learning_rate in rates]
                            for seed in SEEDS]) for warmup in warmups}

lines = []
stalled = {}  # for each warmup, the runs that stall
top = min(np.nanmin(table.mean(axis=0)) for table in tables.values()) + TOP
figure, ax = plt.subplots(figsize=(6, 4))
for color, warmup in zip(["C1", "C0", "C2"], warmups):
    table = tables[warmup]
    means = table.mean(axis=0)
    stalls = (table > np.nanmin(means) + STALL) & (rates > rates[np.nanargmin(means)])
    stalled[warmup] = stalls
    lines.append(f"\nWarmup of {warmup} steps")
    lines.append("learning rate | " + " | ".join(f"seed {seed}" for seed in SEEDS) + " | mean   | stalled")
    for learning_rate, column, count in zip(rates, table.T, stalls.sum(axis=0)):
        lines.append(f"{learning_rate:13.5f} | " + " | ".join(f"{loss:.4f}" for loss in column) +
                     f" | {column.mean():.4f} | {count} of {len(SEEDS)}")
    cliff = rates[stalls.any(axis=0)]
    lines.append(f"Lowest mean: {np.nanmin(means):.4f} at {rates[np.nanargmin(means)]:.5f}; cliff (the lowest learning "
                 f"rate where a run stalls): {f'{cliff.min():.4g}' if len(cliff) else 'none'}")

    fine = ~stalls.any(axis=0) & ~np.isnan(means)
    ax.plot(rates[fine], means[fine], "o-", color=color, label=f"warmup of {warmup} steps")
    edge = top - 0.015 * warmups.index(warmup)  # the stalled runs of each warmup, at the top edge, one row per warmup
    for row, stall in zip(table, stalls):
        ax.plot(rates[~stall], row[~stall], ".", color=color, alpha=0.4)
        ax.plot(rates[stall], np.minimum(row[stall], edge), "^", color=color, alpha=0.6)

ax.axvline(BASE_LEARNING_RATE, color="gray", linestyle=":")
ax.set_xscale("log")
ax.set_xticks(rates[::2], [f"{learning_rate:.2g}" for learning_rate in rates[::2]])
ax.minorticks_off()
ax.set(xlabel="learning rate", ylabel="final loss (validation)", ylim=(top - TOP - 0.06, top + 0.02))
ax.legend(title="mean of 3 seeds (triangles: stalled runs)")
figure.tight_layout()
figure.savefig(FIGURES / "warmup.png", dpi=150)

# Does the seed effect of the learning rate sweep hold across the warmups? On the learning rates where every warmup
# has its 3 runs and none of them stalls: the mean of each seed for each warmup, and an analysis of variance with two
# factors, the seed and the setting (a warmup and a learning rate)
kept = np.all([~np.isnan(tables[warmup]).any(axis=0) & ~stalled[warmup].any(axis=0) for warmup in warmups], axis=0)
lines.append(f"\nMean of each seed on the learning rates {', '.join(f'{r:.4g}' for r in rates[kept])}")
for warmup in warmups:
    lines.append(f"  warmup of {warmup:3} steps: " + ", ".join(f"seed {seed} {tables[warmup][i, kept].mean():.4f}"
                                                          for i, seed in enumerate(SEEDS)))
levels = {warmup: tables[warmup][:, kept].mean() for warmup in warmups}
noise = NOISE * np.sqrt(2 / (len(SEEDS) * kept.sum()))  # of the difference of two such means of independent runs
for warmup in warmups:
    lines.append(f"  warmup of {warmup:3} steps: mean of the {len(SEEDS) * kept.sum()} runs {levels[warmup]:.4f}, "
                 f"{levels[warmup] - levels[100]:+.4f} against 100 steps (standard deviation of the difference {noise:.4f})")
x = np.concatenate([tables[warmup][:, kept] for warmup in warmups], axis=1)
residuals = x - x.mean(axis=1, keepdims=True) - x.mean(axis=0) + x.mean()
seed_degrees, residual_degrees = len(SEEDS) - 1, (len(SEEDS) - 1) * (x.shape[1] - 1)
f_ratio = x.shape[1] * x.mean(axis=1).var(ddof=1) / ((residuals ** 2).sum() / residual_degrees)
lines.append(f"Seed effect across the {x.shape[1]} settings: F = {f_ratio:.2f}, "
             f"p = {stats.f.sf(f_ratio, seed_degrees, residual_degrees):.4f}")

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")
