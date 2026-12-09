"""
The figures and numbers of the learning rate sweep, from the results of run.py:
- figures/sweep.png (1a): the final loss on the validation games against the learning rate, with seed 0. The runs
  that stalled are drawn at the top edge, with their loss;
- figures/runs.png (1a): the training loss along the run (its mean over 64 steps), at the base learning rate and at
  the learning rates around the cliff;
- figures/clipping.png (1b): the training loss with and without clipping, at the learning rates of 1b;
- figures/seeds.png (1c): the final loss of the 8 seeds against the learning rate, and their mean;
- the numbers below, printed and written to figures/numbers.txt:
  - 1a: for each run, its final loss, whether it stalled, how often clipping acted and the duration of its training;
    the lowest loss and the cliff;
  - 1b: the final loss with and without clipping;
  - 1c: at each learning rate, the number of runs that stalled, and the mean and the standard deviation of the others;
    the standard deviation of one run on the floor, with its 90% interval; the floor; and for each seed, the best
    learning rate and the level of the floor read in three ways (the best run, the parabola through the best run and
    its two neighbors, the mean of the floor), against the mean of the 8 seeds;
  - for the section on Adam, how far a weight moves at a step, in units of the learning rate.

Run with `uv run experiments/02-learning-rate/analysis.py`, after run.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from smolchess.model import Model
from smolchess.results import best_learning_rate, load_results

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
BASE_LEARNING_RATE = 0.0064
# A run has stalled when it ends more than 0.1 above the lowest loss (in 1c, the lowest mean), at a learning rate above
# that of the lowest loss. A stalled run may recover in part before the end: at 0.0181, the runs end from 1.58 to 2.06,
# while the runs of the floor stay within 0.05 of its lowest mean. Below the floor, the runs learn slowly; they do not stall.
STALL = 0.1
TOP = 0.3    # the top edge of the figures, above the lowest loss
WINDOW = 64  # the training loss is shown as its mean over 64 steps

results = load_results(Path(__file__).parent / "results")
sweep = sorted([r for r in results if r["seed"] == 0 and r["clipping"]], key=lambda r: r["learning_rate"])
learning_rates = np.array([r["learning_rate"] for r in sweep])
losses = np.array([r["validation_loss"] for r in sweep])
lowest = losses.min()
stalled = (losses > lowest + STALL) & (learning_rates > learning_rates[np.argmin(losses)])
lines = []

# The sweep with seed 0
lines.append("1a, the sweep with seed 0: final loss on the 50,000 validation games")
lines.append("learning rate | loss   | stalled | steps clipped | largest gradient norm | minutes | device")
for r, loss, stall in zip(sweep, losses, stalled):
    grad_norms = np.array(r["steps"]["grad_norm"])
    lines.append(f"{r['learning_rate']:13.5f} | {loss:.4f} | {'yes' if stall else '':7} | {np.mean(grad_norms > 1):12.1%} "
                 f"| {grad_norms.max():21.2f} | {r['seconds'] / 60:7.2f} | {r['device']}")
best = np.argmin(losses)
lines.append(f"Lowest loss: {lowest:.4f} at {learning_rates[best]:.5f}")
cliff = np.argmax(stalled) if stalled.any() else None
if cliff is not None:
    lines.append(f"Cliff (the lowest learning rate whose run stalls): {learning_rates[cliff]:.5f}, "
                 f"{learning_rates[cliff] / BASE_LEARNING_RATE:.1f} times the base learning rate")
else:
    lines.append("No run stalls")

top = lowest + TOP
figure, ax = plt.subplots(figsize=(6, 4))
ax.plot(learning_rates[~stalled], losses[~stalled], "o-", color="C0")
ax.plot(learning_rates[stalled], np.full(stalled.sum(), top), "^", color="C3", label="stalled (loss written above)")
for learning_rate, loss in zip(learning_rates[stalled], losses[stalled]):
    ax.annotate(f"{loss:.2f}", (learning_rate, top), textcoords="offset points", xytext=(0, 6), ha="center",
                color="C3", fontsize=8)
ax.axvline(BASE_LEARNING_RATE, color="gray", linestyle=":", label="base learning rate")
ax.set_xscale("log")
ax.set_xticks(learning_rates[::2], [f"{learning_rate:.2g}" for learning_rate in learning_rates[::2]])
ax.minorticks_off()
ax.set(xlabel="learning rate", ylabel="final loss (validation)", ylim=(lowest - 0.02, top + 0.05))
ax.legend()
figure.tight_layout()
figure.savefig(FIGURES / "sweep.png", dpi=150)

# The training loss along the run, at the base learning rate and around the cliff
around = range(len(sweep) - 4, len(sweep)) if cliff is None else range(max(cliff - 2, 0), min(cliff + 2, len(sweep)))
shown = sorted({int(np.argmin(abs(learning_rates - BASE_LEARNING_RATE)))} | set(around))
figure, ax = plt.subplots(figsize=(6, 4))
for i in shown:
    train_loss = np.array(sweep[i]["steps"]["train_loss"])
    smoothed = np.convolve(train_loss, np.ones(WINDOW) / WINDOW, mode="valid")
    ax.plot(np.arange(WINDOW - 1, len(train_loss)), smoothed, label=f"{learning_rates[i]:.4f}",
            linestyle="--" if stalled[i] else "-")
ax.set(xlabel="step", ylabel=f"training loss (mean over {WINDOW} steps)", ylim=(1, 4))
ax.legend(title="learning rate (dashed: stalled)")
figure.tight_layout()
figure.savefig(FIGURES / "runs.png", dpi=150)

# 1b, clipping: seed 0 with and without clipping
no_clipping = sorted([r for r in results if not r["clipping"]], key=lambda r: r["learning_rate"])
with_clipping = {r["learning_rate"]: r for r in sweep}
lines.append("\n1b, seed 0 with and without clipping: final loss")
figure, ax = plt.subplots(figsize=(6, 4))
for color, r in zip(["C0", "C3"], no_clipping):
    c = with_clipping[r["learning_rate"]]
    lines.append(f"{r['learning_rate']:.4f}: {c['validation_loss']:.4f} with clipping, {r['validation_loss']:.4f} "
                 f"without (largest gradient norm {max(c['steps']['grad_norm']):.1f} with, "
                 f"{max(r['steps']['grad_norm']):.1f} without)")
    for run, linestyle, label in [(c, "-", "with clipping"), (r, "--", "without")]:
        train_loss = np.array(run["steps"]["train_loss"])
        smoothed = np.convolve(train_loss, np.ones(WINDOW) / WINDOW, mode="valid")
        ax.plot(np.arange(WINDOW - 1, len(train_loss)), smoothed, color=color, linestyle=linestyle,
                label=f"{r['learning_rate']:.4f}, {label}")
ax.set(xlabel="step", ylabel=f"training loss (mean over {WINDOW} steps)", ylim=(1, 4))
ax.legend()
figure.tight_layout()
figure.savefig(FIGURES / "clipping.png", dpi=150)

# 1c, seven more seeds: the table of the final losses, one row per seed and one column per learning rate
loss_of = {(r["seed"], r["learning_rate"]): r["validation_loss"] for r in results if r["clipping"]}
seeds = sorted({seed for seed, _ in loss_of})
rates = np.array(sorted({learning_rate for seed, learning_rate in loss_of if seed == 1}))
table = np.array([[loss_of[(seed, learning_rate)] for learning_rate in rates] for seed in seeds])
means = table.mean(axis=0)
stalls = (table > means.min() + STALL) & (rates > rates[np.argmin(means)])
fine = ~stalls.any(axis=0)  # the learning rates where no run stalls

lines.append(f"\n1c, {len(seeds)} seeds: final loss")
lines.append("learning rate | stalled | mean   | standard deviation | lowest | highest")
for learning_rate, column, count in zip(rates, table.T, stalls.sum(axis=0)):
    lines.append(f"{learning_rate:13.5f} | {count} of {len(seeds)}  | {column.mean():.4f} | {column.std(ddof=1):18.4f} | "
                 f"{column.min():.4f} | {column.max():.4f}")

# The noise of one run: the standard deviation between seeds, pooled over the learning rates where no run stalls
deviations = table[:, fine] - means[fine]
degrees = deviations.size - fine.sum()
sigma = np.sqrt((deviations ** 2).sum() / degrees)
low, high = sigma * np.sqrt(degrees / stats.chi2.ppf([0.95, 0.05], degrees))
lines.append(f"Standard deviation of one run, pooled over the {fine.sum()} learning rates where no run stalls: "
             f"{sigma:.4f} (90% interval {low:.4f} to {high:.4f})")

# Is there a seed effect, seeds whose runs are better or worse at every learning rate? An analysis of variance with
# two factors, the seed and the learning rate, on the learning rates where no run stalls
x = table[:, fine]
residuals = x - x.mean(axis=1, keepdims=True) - x.mean(axis=0) + x.mean()
seed_degrees, residual_degrees = len(seeds) - 1, (len(seeds) - 1) * (fine.sum() - 1)
f_ratio = fine.sum() * x.mean(axis=1).var(ddof=1) / ((residuals ** 2).sum() / residual_degrees)
lines.append(f"Seed effect: F = {f_ratio:.2f}, p = {stats.f.sf(f_ratio, seed_degrees, residual_degrees):.4f} "
             f"(F is about 1 when every run is an independent draw)")
# The noise of one run splits into a part shared by every run of a seed, and a part of its own
run_sigma = np.sqrt((residuals ** 2).sum() / residual_degrees)
seed_sigma = np.sqrt(x.mean(axis=1).var(ddof=1) - run_sigma ** 2 / fine.sum())
lines.append(f"  part shared by the runs of a seed: {seed_sigma:.4f}; part of each run: {run_sigma:.4f}")
lines.append(f"  the difference of two means of 5 runs, on the same seed: {np.sqrt(2 / 5) * run_sigma:.4f}; "
             f"on two seeds: {np.sqrt(2 * (seed_sigma ** 2 + run_sigma ** 2 / 5)):.4f}")

# The floor, read strictly: the learning rates whose mean is within one standard deviation of a run of the lowest mean.
# The difference of two means of 8 runs has a standard deviation of sigma / 2, so this is within 2 of its standard
# deviations.
level = means[fine].min()
floor = fine & (means < level + sigma)
lines.append(f"Floor, read strictly: {', '.join(f'{x:.4g}' for x in rates[floor])}; lowest mean {level:.4f}")

# How to read a sweep with one seed: the best run, the parabola through the best run and its two neighbors (both on the
# learning rates where no run stalls), and the mean of the 5 learning rates from 0.0032 to 0.0128, how the later posts
# measure an option (decided on 2026-12-09)
method = (rates > 0.003) & (rates < 0.013)
method_level = table[:, method].mean()
lines.append(f"\nseed | best run          | parabola           | mean of the {method.sum()} learning rates from "
             f"{rates[method][0]:.4f} to {rates[method][-1]:.4f}")
readings = []
for seed, row in zip(seeds, table):
    x, y = rates[fine], row[fine]
    best = np.argmin(y)
    if 0 < best < len(y) - 1:
        parabola_rate, parabola_loss = best_learning_rate(x, y)
    else:
        parabola_rate, parabola_loss = np.nan, np.nan  # the best run is at an edge, next to the cliff
    readings.append([y[best], parabola_loss, row[method].mean(), x[best], parabola_rate, y[best] - means[fine][best]])
    lines.append(f"{seed:4} | {y[best]:.4f} at {x[best]:.5f} | {parabola_loss:.4f} at {parabola_rate:.5f} | "
                 f"{row[method].mean():.4f}")
readings = np.array(readings)
for name, column, target, target_name in [("best run", 0, level, "the lowest mean of the 8 seeds"),
                                          ("parabola", 1, level, "the lowest mean of the 8 seeds"),
                                          ("mean of the 5", 2, method_level, "the mean of the 8 seeds on the same 5")]:
    errors = readings[:, column] - target
    lines.append(f"{name:13}: {np.nanmean(errors):+.4f} on average against {target_name}, "
                 f"standard deviation {np.nanstd(errors, ddof=1):.4f} between seeds")
lines.append(f"The best run of a seed against the mean of the 8 seeds at the same learning rate: "
             f"{readings[:, 5].mean():+.4f} on average")
lines.append(f"Expected for the mean of {method.sum()} runs of one seed: {sigma / np.sqrt(method.sum()):.4f} if every run "
             f"were an independent draw, {np.sqrt(seed_sigma ** 2 + run_sigma ** 2 / method.sum()):.4f} with the seed effect")
lines.append(f"Parabola undefined (best run next to the cliff) for {np.isnan(readings[:, 4]).sum()} seeds of {len(seeds)}")
for name, column in [("best run", 3), ("parabola", 4)]:
    found = readings[:, column][~np.isnan(readings[:, column])]
    lines.append(f"Best learning rate by the {name}: from {found.min():.5f} to {found.max():.5f} between seeds, "
                 f"a factor {found.max() / found.min():.2f}")

top = level + TOP
figure, ax = plt.subplots(figsize=(6, 4))
for row in table:
    ax.plot(rates[fine], row[fine], "o-", color="lightgray", markersize=3, linewidth=0.8)
ax.plot(rates[fine], means[fine], "o-", color="C0", label=f"mean of the {len(seeds)} seeds")
ax.plot(np.repeat(rates[~fine], len(seeds)), np.minimum(table[:, ~fine].T.flatten(), top), "^", color="C3",
        markersize=4, label="far above the floor (range written above)")
for learning_rate, column in zip(rates[~fine], table[:, ~fine].T):
    ax.annotate(f"{column.min():.2f}\nto {column.max():.2f}", (learning_rate, top), textcoords="offset points",
                xytext=(0, 6), ha="center", color="C3", fontsize=8)
ax.axvline(BASE_LEARNING_RATE, color="gray", linestyle=":", label="base learning rate")
ax.set_xscale("log")
ax.set_xticks(rates[::2], [f"{learning_rate:.2g}" for learning_rate in rates[::2]])
ax.minorticks_off()
ax.set(xlabel="learning rate", ylabel="final loss (validation)", ylim=(level - 0.06, top + 0.1))
ax.legend(loc="upper left")
figure.tight_layout()
figure.savefig(FIGURES / "seeds.png", dpi=150)

# For the section on Adam: the root mean square of the update of a weight, divided by the learning rate of the step.
# train() logs the update ratio |ΔW| / |W| over all the matrices, and the root mean square of the weights of the input
# embedding, of the hidden matrices and of the output layer, from which the root mean square of all the matrices.
model = Model()
counts = np.array([model.embedding.weight.numel(),
                   sum(p.numel() for p in model.layers.parameters() if p.dim() == 2),
                   model.unembedding.weight.numel()])
base = sweep[int(np.argmin(abs(learning_rates - BASE_LEARNING_RATE)))]
steps = base["steps"]
rms = np.array([steps["embedding_rms"], steps["hidden_rms"], steps["output_rms"]])
weights_rms = np.sqrt((counts[:, None] * rms ** 2).sum(axis=0) / counts.sum())
lines.append(f"\nAdam's step, at the learning rate {base['learning_rate']:.4f} with seed 0: the root mean square of the "
             f"update of a weight, in units of the learning rate of the step")
for step in [0, 1, 10, 99, 500, 1000, 2000, 3000, 4000]:
    step_size = steps["update_ratio"][step] * weights_rms[step] / steps["learning_rate"][step]
    lines.append(f"  step {step:4}: {step_size:.3f}   (root mean square of the weights {weights_rms[step]:.4f}, relative "
                 f"change of the matrices {steps['update_ratio'][step]:.2%})")

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")
