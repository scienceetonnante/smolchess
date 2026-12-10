"""
The figures and numbers of the schedule, from the results of run.py, and of experiments/02-learning-rate for the cosine
at 262,144 games (seed 0):
- figures/sweep-262k.png (part 1): the final loss on the validation games against the peak learning rate, for the
  cosine and WSD, with the level of each schedule over its 5 learning rates. The runs that stall are drawn at the top
  edge;
- figures/lengths.png (part 2): the final loss against the length, at 0.0064, for WSD, the cosine, and the cosine of
  2,097,152 games stopped early;
- figures/branches.png (part 2): the training loss along the WSD run of 2,097,152 games and its decays, and along the
  cosine of 2,097,152 games;
- the numbers below, printed and written to figures/numbers.txt:
  - part 1: for each schedule, the loss at each learning rate and whether the run stalls, its cliff, its lowest run,
    and its level (the mean of the 5 consecutive learning rates without a stall whose mean is lowest, as decided in
    post 2); the difference of the two levels; and the average learning rate of each schedule at the middle of its
    floor;
  - part 2: the final loss of each schedule at each length, and of the cosine stopped early;
  - part 3: WSD against the cosine on 8 seeds at 262,144 games and 0.0064 (the cosine runs are those of the learning
    rate sweep): the mean difference, the standard deviation of one run of each schedule, and their correlation.

Run with `uv run experiments/03-schedule/analysis.py`, after run.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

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


# Part 2: the final loss against the length, at 0.0064 for both schedules, and the cosine of 2,097,152 games stopped
# early. The cosine of 262,144 games is the run of post 2.
LENGTHS = [131_072, 262_144, 524_288, 1_048_576, 2_097_152]
at_base = [r for r in results if r["seed"] == 0 and abs(r["learning_rate"] - BASE_LEARNING_RATE) < 1e-9]
loss_of = {(r["schedule"], r["num_games"]): r["validation_loss"] for r in at_base}
loss_of["cosine", BASE_GAMES] = sweeps["cosine"][min(sweeps["cosine"], key=lambda x: abs(x - BASE_LEARNING_RATE))]
curves = {"wsd": "WSD, the shorter runs branched off the longest", "cosine": "cosine, one run per length",
          "cosine stopped early": "the cosine of 2,097,152 games, stopped early"}
lines.append(f"\nPart 2, final loss against the length, at {BASE_LEARNING_RATE} for both schedules, seed 0")
lines.append("games     | WSD    | cosine | cosine stopped early | WSD - cosine | stopped - cosine")
for length in LENGTHS:
    wsd, cosine = loss_of.get(("wsd", length), np.nan), loss_of.get(("cosine", length), np.nan)
    stopped = loss_of.get(("cosine stopped early", length), np.nan)
    lines.append(f"{length:9,} | {wsd:.4f} | {cosine:.4f} | {stopped:20.4f} | {wsd - cosine:+12.4f} | "
                 f"{stopped - cosine:+.4f}")
differences = [loss_of["wsd", n] - loss_of["cosine", n] for n in LENGTHS if ("wsd", n) in loss_of and ("cosine", n) in loss_of]
lines.append(f"WSD - cosine, mean over the {len(differences)} lengths: {np.mean(differences):+.4f}")
lines.append(f"Games trained: WSD {LENGTHS[-1] + sum(n // 5 for n in LENGTHS[:-1]):,} (one run and its decays), "
             f"cosine {sum(LENGTHS):,} (one run per length)")

figure, ax = plt.subplots(figsize=(6, 4))
for color, (schedule, label) in zip(["C1", "C0", "C7"], curves.items()):
    lengths = [n for n in LENGTHS if (schedule, n) in loss_of]
    ax.plot(lengths, [loss_of[schedule, n] for n in lengths], "o-" if schedule != "cosine stopped early" else "s--",
            color=color, label=label)
ax.set_xscale("log", base=2)
ax.set_xticks(LENGTHS, ["131k", "262k", "524k", "1M", "2M"])
ax.minorticks_off()
ax.set(xlabel="games", ylabel="final loss (validation)")
ax.legend(title=f"peak learning rate {BASE_LEARNING_RATE}, seed 0")
figure.tight_layout()
figure.savefig(FIGURES / "lengths.png", dpi=150)

# The training loss along the runs of part 2 (its mean over 64 steps): the WSD run of 2,097,152 games and its branches,
# the decay of the run of 262,144 games of part 1 (a branch would be the same run), and the cosine of 2,097,152 games
figure, ax = plt.subplots(figsize=(7, 4))
for r in at_base:
    if r["schedule"] not in ["wsd", "cosine"] or (r["schedule"] == "cosine" and r["num_games"] != LENGTHS[-1]):
        continue
    steps, losses = np.array(r["steps"]["step"]), np.array(r["steps"]["train_loss"])
    if r["schedule"] == "wsd" and r["num_games"] == BASE_GAMES:
        keep = steps >= 0.8 * BASE_GAMES // 64
        steps, losses = steps[keep], losses[keep]
    smooth = np.convolve(losses, np.ones(64) / 64, mode="valid")
    ax.plot((steps[63:] + 1) * 64, smooth, color="C1" if r["schedule"] == "wsd" else "C0", lw=1,
            label={"wsd": "WSD and its decays", "cosine": "cosine of 2M games"}[r["schedule"]]
            if r["num_games"] == LENGTHS[-1] else None)
ax.set_xscale("log", base=2)
ax.set_xticks(LENGTHS, ["131k", "262k", "524k", "1M", "2M"])
ax.minorticks_off()
ax.set(xlabel="games", ylabel="training loss (mean over 64 steps)", xlim=(2 ** 15, 2.2e6), ylim=(1.2, 1.9))
ax.legend()
figure.tight_layout()
figure.savefig(FIGURES / "branches.png", dpi=150)


# Part 3: WSD against the cosine at 262,144 games and 0.0064, on the 8 seeds of the learning rate sweep
wsd = {r["seed"]: r["validation_loss"] for r in results
       if r["schedule"] == "wsd" and r["num_games"] == BASE_GAMES and abs(r["learning_rate"] - BASE_LEARNING_RATE) < 1e-9}
cosine = {r["seed"]: r["validation_loss"] for r in load_results(SWEEP)
          if r["clipping"] and abs(r["learning_rate"] - BASE_LEARNING_RATE) < 1e-9}
seeds = sorted(set(wsd) & set(cosine))
lines.append(f"\nPart 3, {BASE_GAMES:,} games at {BASE_LEARNING_RATE}, {len(seeds)} seeds")
lines.append("seed | WSD    | cosine | WSD - cosine")
for seed in seeds:
    lines.append(f"{seed:4} | {wsd[seed]:.4f} | {cosine[seed]:.4f} | {wsd[seed] - cosine[seed]:+.4f}")
x, y = np.array([wsd[s] for s in seeds]), np.array([cosine[s] for s in seeds])
d = x - y
lines.append(f"Means: WSD {x.mean():.4f}, cosine {y.mean():.4f}; WSD - cosine {d.mean():+.4f}, standard error "
             f"{d.std(ddof=1) / np.sqrt(len(d)):.4f} (paired t-test p = {stats.ttest_rel(x, y).pvalue:.4f})")
ratio = x.var(ddof=1) / y.var(ddof=1)
p_ratio = 2 * min(stats.f.sf(ratio, len(x) - 1, len(y) - 1), stats.f.cdf(ratio, len(x) - 1, len(y) - 1))
lines.append(f"Standard deviation of one run: WSD {x.std(ddof=1):.4f} (90% interval "
             f"{x.std(ddof=1) * np.sqrt((len(x) - 1) / stats.chi2.ppf(0.95, len(x) - 1)):.4f} to "
             f"{x.std(ddof=1) * np.sqrt((len(x) - 1) / stats.chi2.ppf(0.05, len(x) - 1)):.4f}), cosine {y.std(ddof=1):.4f}; "
             f"ratio of the variances {ratio:.2f}, p = {p_ratio:.3f}")
lines.append(f"Correlation of the two schedules across seeds (the part of the noise that the seed carries): "
             f"{np.corrcoef(x, y)[0, 1]:+.2f}")

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")
