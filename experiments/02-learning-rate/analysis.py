"""
The figures and numbers of the learning rate sweep, from the results of run.py. For now, part 1a, the sweep with
seed 0:
- figures/sweep.png: the final loss on the validation games against the learning rate. The runs that stalled are
  drawn at the top edge, with their loss;
- figures/runs.png: the training loss along the run (its mean over 64 steps), at the base learning rate and at the
  learning rates around the cliff;
- the numbers below, printed and written to figures/numbers.txt: for each run, its final loss, whether it stalled, how
  often clipping acted and the duration of its training; the lowest loss and the cliff; and for the section on Adam,
  how far a weight moves at a step, in units of the learning rate.

Run with `uv run experiments/02-learning-rate/analysis.py`, after run.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from smolchess.model import Model
from smolchess.results import load_results

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
BASE_LEARNING_RATE = 0.0064
STALL = 0.3  # a run has stalled when it ends more than 0.3 above the lowest loss (stalled runs end near 2 or above)
WINDOW = 64  # the training loss is shown as its mean over 64 steps

results = load_results(Path(__file__).parent / "results")
sweep = sorted([r for r in results if r["seed"] == 0 and r["clipping"]], key=lambda r: r["learning_rate"])
learning_rates = np.array([r["learning_rate"] for r in sweep])
losses = np.array([r["validation_loss"] for r in sweep])
lowest = losses.min()
stalled = losses > lowest + STALL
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

top = lowest + STALL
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
    lines.append(f"  step {step:4}: {step_size:.3f}   (root mean square of the weights {weights_rms[step]:.4f})")

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")
