"""
The figures and numbers of the schedule, from the results of run.py, and of experiments/02-learning-rate for the cosine
at 262,144 games (seed 0):
- figures/sweep-262k.png (part 1): the final loss on the validation games against the peak learning rate, for the
  cosine and WSD, with the level of each schedule over its 5 learning rates. The runs that stall are drawn at the top
  edge;
- the numbers below, printed and written to figures/numbers.txt: for each schedule, the loss at each learning rate and
  whether the run stalls, its cliff, its lowest run, and its level (the mean of the 5 consecutive learning rates without
  a stall whose mean is lowest, as decided in post 2); the difference of the two levels; and the average learning rate
  of each schedule at the middle of its floor.

Run with `uv run experiments/03-schedule/analysis.py`, after run.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from smolchess.results import load_results
from smolchess.train import schedule_factor

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
SWEEP = Path(__file__).parent.parent / "02-learning-rate" / "results"
BASE_GAMES = 262_144
BASE_LEARNING_RATE = 0.0064
# A run has stalled when it ends more than 0.1 above the lowest loss of its sweep, at a learning rate above that of the
# lowest loss (as in experiments/02-learning-rate/analysis.py)
STALL = 0.1
TOP = 0.3  # the top edge of the figure, above the lowest loss
# The standard deviation of the difference of two levels (means of 5 runs) on the same seed: the part of the noise of
# one run that is not shared by the runs of a seed, 0.014, times √(2/5) (experiments/02-learning-rate)
NOISE = 0.009

results = load_results(Path(__file__).parent / "results")
sweeps = {
    "cosine": {r["learning_rate"]: r["validation_loss"] for r in load_results(SWEEP) if r["seed"] == 0 and r["clipping"]},
    "wsd": {r["learning_rate"]: r["validation_loss"] for r in results
            if r["schedule"] == "wsd" and r["num_games"] == BASE_GAMES and r["seed"] == 0},
}

lines = []
levels, middles = {}, {}
top = min(min(sweep.values()) for sweep in sweeps.values()) + TOP
figure, ax = plt.subplots(figsize=(6, 4))
for color, (schedule, sweep) in zip(["C0", "C1"], sweeps.items()):
    rates = np.array(sorted(sweep))
    losses = np.array([sweep[learning_rate] for learning_rate in rates])
    stalls = (losses > losses.min() + STALL) & (rates > rates[np.argmin(losses)])

    # The level: the 5 consecutive learning rates without a stall whose mean is lowest
    windows = [i for i in range(len(rates) - 4) if not stalls[i:i + 5].any()]
    start = min(windows, key=lambda i: losses[i:i + 5].mean())
    levels[schedule] = losses[start:start + 5].mean()
    middles[schedule] = rates[start + 2]

    lines.append(f"\n{schedule} at {BASE_GAMES:,} games, seed 0")
    for learning_rate, loss, stall in zip(rates, losses, stalls):
        lines.append(f"  {learning_rate:.5f} | {loss:.4f}" + (" | stalls" if stall else ""))
    cliff = rates[stalls]
    lines.append(f"Lowest run: {losses.min():.4f} at {rates[np.argmin(losses)]:.5f}; cliff (the lowest learning rate "
                 f"where the run stalls): {f'{cliff.min():.4g}' if len(cliff) else 'none'}")
    lines.append(f"Level: {levels[schedule]:.4f}, the mean of the 5 learning rates from {rates[start]:.5f} to "
                 f"{rates[start + 4]:.5f}, whose middle is {middles[schedule]:.5f}" +
                 (" (at an edge of the sweep: the floor may extend beyond it)"
                  if start == 0 or start + 5 == len(rates) else ""))

    ax.plot(rates[~stalls], losses[~stalls], "o-", color=color, label=schedule)
    ax.plot(rates[stalls], np.minimum(losses[stalls], top), "^", color=color, alpha=0.6)
    ax.hlines(levels[schedule], rates[start], rates[start + 4], color=color, linestyle="--")

lines.append(f"\nWSD against the cosine: {levels['wsd'] - levels['cosine']:+.4f} "
             f"(standard deviation of the difference, on the same seed: {NOISE})")
num_steps = BASE_GAMES // 64
for schedule, middle in middles.items():
    average = np.mean([schedule_factor(step, num_steps, schedule) for step in range(num_steps)])
    lines.append(f"Average learning rate of {schedule} at the middle of its floor: {middle:.5f} × {average:.3f} = "
                 f"{middle * average:.5f}")

ax.axvline(BASE_LEARNING_RATE, color="gray", linestyle=":")
ax.set_xscale("log")
ticks = sorted(sweeps["cosine"])[::2]
ax.set_xticks(ticks, [f"{learning_rate:.2g}" for learning_rate in ticks])
ax.minorticks_off()
ax.set(xlabel="peak learning rate", ylabel="final loss (validation)", ylim=(top - TOP - 0.03, top + 0.02))
ax.legend(title="seed 0 (dashed: level over 5 learning rates)")
figure.tight_layout()
figure.savefig(FIGURES / "sweep-262k.png", dpi=150)

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")
