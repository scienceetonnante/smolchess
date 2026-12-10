"""
The data of the interactive figures of the learning rate sweep (post 2), written to figures/learning-rate.json, which the
post copies:
- "step_size", for the figure "How far a weight moves" (section 1): along the run of post 1's first model
  (../01-first-model, the base configuration, seed 0), the learning rate, the root mean square of the change of the
  weights of the matrices at one step, and the root mean square of these weights, every 8 steps;
- "sweep", for the figure "A sweep with one seed" (1a): the final loss of the 13 runs of seed 0;
- "runs", for the figure "Above the cliff" (1a and 1b): the training loss along the run of seed 0 at 0.0064 and 0.0128
  (on the floor) and at 0.0181 and 0.0256 (above it), with clipping, and at 0.0128 and 0.0181 without clipping. The
  training loss is its mean over the 65 steps centered on each step (fewer at the start, where the window stays
  centered), every 8 steps;
- "seeds", for the figure "Eight seeds" (1c): the final loss of the 8 seeds at the 8 learning rates of 1c, and their mean.
The figures draw every run at its own loss, the stalled ones too. It also prints the numbers of the text that come from
these figures; analysis.py prints the others.

Run with `uv run experiments/02-learning-rate/post_data.py`, after run.py.
"""

import json
import math
from pathlib import Path

import numpy as np

from smolchess.model import Model
from smolchess.results import load_results

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
BASE_LEARNING_RATE = 0.0064
HALF_WINDOW = 32  # the mean of the training loss is over the 32 steps before and the 32 steps after
EVERY = 8         # the training loss is written every 8 steps
CURVES = [0.0064, 0.0128, 0.0181, 0.0256]  # the learning rates of the figure "Above the cliff", as named in the results
NO_CLIPPING = [0.0128, 0.0181]

results = {r["name"]: r for r in load_results(Path(__file__).parent / "results")}


def smoothed(losses):
    """The mean of the losses over the steps from i - h to i + h, with h = 32, or less at the start (the window stays
    centered) and at the end (the window is cut), every 8 steps and at the last step."""
    steps = list(range(0, len(losses), EVERY)) + [len(losses) - 1]
    means = []
    for i in steps:
        h = min(HALF_WINDOW, i)
        window = losses[i - h:min(len(losses), i + h + 1)]
        means.append(round(sum(window) / len(window), 4))
    return steps, means


# How far a weight moves, in post 1's first model. train() logs at every step the relative change of the matrices,
# |after - before| / |after|, and the root mean square of the weights of the embedding, of the hidden matrices and of
# the output layer. The root mean square of all the matrices weighs each group by its number of weights.
first_model = json.loads((Path(__file__).parent.parent / "01-first-model" / "results" / "training.json").read_text())
logged = first_model["steps"]
model = Model()
counts = [model.embedding.weight.numel(),
          sum(p.numel() for p in model.layers.parameters() if p.dim() == 2),
          model.unembedding.weight.numel()]
size = [math.sqrt((counts[0] * e ** 2 + counts[1] * h ** 2 + counts[2] * o ** 2) / sum(counts))
        for e, h, o in zip(logged["embedding_rms"], logged["hidden_rms"], logged["output_rms"])]
move = [ratio * s for ratio, s in zip(logged["update_ratio"], size)]  # the root mean square of the change at one step
every_8 = range(0, len(size), EVERY)

# A sweep with one seed
sweep = sorted([r for r in results.values() if r["seed"] == 0 and r["clipping"]], key=lambda r: r["learning_rate"])

# Above the cliff
curves = []
for learning_rate in CURVES:
    for clipping in [True, False]:
        if not clipping and learning_rate not in NO_CLIPPING:
            continue
        r = results[f"seed-0-lr-{learning_rate}" + ("" if clipping else "-no-clipping")]
        steps, means = smoothed(r["steps"]["train_loss"])
        curves.append({"learning_rate": r["learning_rate"], "clipping": clipping, "validation_loss": r["validation_loss"],
                       "loss": means})

# Eight seeds
seeds = sorted({r["seed"] for r in results.values()})
rates = sorted({r["learning_rate"] for r in results.values() if r["seed"] == 1})
table = [[round(results[f"seed-{seed}-lr-{learning_rate:.3g}"]["validation_loss"], 4) for learning_rate in rates]
         for seed in seeds]

(FIGURES / "learning-rate.json").write_text(json.dumps({
    "base_learning_rate": BASE_LEARNING_RATE,
    "step_size": {"steps": list(every_8), "warmup_steps": 100,
                  "learning_rate": [logged["learning_rate"][i] for i in every_8],
                  "move": [float(f"{move[i]:.4g}") for i in every_8],
                  "size": [float(f"{size[i]:.4g}") for i in every_8]},
    "sweep": {"learning_rates": [r["learning_rate"] for r in sweep],
              "losses": [round(r["validation_loss"], 4) for r in sweep]},
    "runs": {"steps": steps, "half_window": HALF_WINDOW, "warmup_steps": 100, "curves": curves},
    "seeds": {"seeds": seeds, "learning_rates": rates, "losses": table,
              "means": [round(float(m), 4) for m in np.mean(table, axis=0)]},
}))

print("How far a weight moves, in post 1's first model (root mean square over the matrices)")
for i in [0, 1, 10, 99, 500, 1000, 2000, 3000, 4000, len(size) - 1]:
    lr = logged["learning_rate"][i]
    print(f"  step {i:4}: learning rate {lr:.2e}, move {move[i]:.2e} ({move[i] / lr if lr else 0:.2f} of the learning "
          f"rate), weights {size[i]:.3f}, relative change {logged['update_ratio'][i]:.2%}")
after_warmup = [move[i] / logged["learning_rate"][i] for i in range(100, 4000)]
print(f"  after the warmup, a weight moves by {min(after_warmup):.2f} to {max(after_warmup):.2f} of the learning rate; "
      f"the weights are largest at step {size.index(max(size))} ({max(size):.3f})")
print("Above the cliff: the training loss (mean over 65 steps) at a few steps, seed 0")
for curve in curves:
    values = ", ".join(f"step {step}: {curve['loss'][steps.index(step)]:.2f}" for step in [104, 296, 496, 1000, 1504, 2000])
    print(f"  {curve['learning_rate']:.4f} {'with' if curve['clipping'] else 'without'} clipping: {values}, "
          f"validation {curve['validation_loss']:.3f}")
print(f"Written: {FIGURES / 'learning-rate.json'}")
