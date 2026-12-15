"""
The data of the figures of the schedule (post 3), written to figures/schedule.json, which the post copies:
- sweep: the final loss against the peak learning rate at 262,144 games, seed 0, for the cosine (the learning rate
  sweep, in experiments/02-learning-rate/results) and for WSD (part 1). null where a schedule has no run;
- lengths: the final loss at the five lengths, at 0.0064, for WSD, the cosine, and the cosine of 2,097,152 games
  stopped early (part 2);
- runs: the learning rate and the training loss along the cosine and the WSD run of 2,097,152 games, and along the
  decays of WSD at the shorter lengths (part 2; for 262,144 games, the decay of the run of part 1, which is the same run
  as a branch), and along the cosines planned for the shorter lengths (for 262,144 games, the run of the learning rate
  sweep). The training loss is its mean over the last 64 steps, every 32 steps. For a decay, the mean includes the steps
  of the longest run before the decay starts, which are the same steps;
- seeds: the final loss of the cosine and WSD at 262,144 games and 0.0064, for seeds 0 to 7 (part 3; the cosine runs
  are those of the learning rate sweep).

Run with `uv run experiments/03-schedule/post_data.py`, after run.py.
"""

import json
from pathlib import Path

import numpy as np

from smolchess.results import load_results

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
SWEEP = Path(__file__).parent.parent / "02-learning-rate" / "results"
BASE_GAMES = 262_144
BASE_LEARNING_RATE = 0.0064
LENGTHS = [131_072, 262_144, 524_288, 1_048_576, 2_097_152]
BATCH_SIZE = 64
WINDOW = 64  # the training loss is shown as its mean over the last 64 steps...
EVERY = 32   # ...every 32 steps

results = load_results(Path(__file__).parent / "results")
at_base = lambda r: abs(r["learning_rate"] - BASE_LEARNING_RATE) < 1e-9
sweep_runs = [r for r in load_results(SWEEP) if r["clipping"]]
cosine_sweep = [r for r in sweep_runs if r["seed"] == 0]

# The sweep at 262,144 games
cosine = {r["learning_rate"]: r["validation_loss"] for r in cosine_sweep}
wsd = {r["learning_rate"]: r["validation_loss"] for r in results
       if r["schedule"] == "wsd" and r["num_games"] == BASE_GAMES and r["seed"] == 0}
rates = sorted(cosine | wsd)
sweep = {"learning_rates": rates,
         "cosine": [round(cosine[lr], 4) if lr in cosine else None for lr in rates],
         "wsd": [round(wsd[lr], 4) if lr in wsd else None for lr in rates]}

# The final loss against the length, at 0.0064
loss_of = {(r["schedule"], r["num_games"]): r["validation_loss"] for r in results if r["seed"] == 0 and at_base(r)}
loss_of["cosine", BASE_GAMES] = next(r["validation_loss"] for r in cosine_sweep if at_base(r))
lengths = {"games": LENGTHS}
for schedule, key in [("wsd", "wsd"), ("cosine", "cosine"), ("cosine stopped early", "stopped")]:
    lengths[key] = [round(loss_of[schedule, n], 4) if (schedule, n) in loss_of else None for n in LENGTHS]


# The runs along the way
def curve(steps, train_losses, learning_rates, start):
    """The learning rate and the mean training loss over the last WINDOW steps, at `start`, then every EVERY steps."""
    steps, train_losses = np.array(steps), np.array(train_losses)
    means = np.convolve(train_losses, np.ones(WINDOW) / WINDOW, mode="valid")  # means[i] ends at step i + WINDOW - 1
    kept = [i for i in range(WINDOW - 1, len(steps)) if steps[i] == start or (steps[i] > start and (steps[i] + 1) % EVERY == 0)]
    kept += [len(steps) - 1] if kept[-1] != len(steps) - 1 else []  # always the last step
    return {"games": [int(steps[i] + 1) * BATCH_SIZE for i in kept],
            "train_loss": [round(float(means[i - WINDOW + 1]), 4) for i in kept],
            "learning_rate": [float(f"{learning_rates[i]:.4g}") for i in kept]}


run_of = {(r["schedule"], r["num_games"]): r for r in results if r["seed"] == 0 and at_base(r) and "steps" in r}
longest = {schedule: run_of[schedule, LENGTHS[-1]] for schedule in ["cosine", "wsd"]}
runs = {schedule: curve(r["steps"]["step"], r["steps"]["train_loss"], r["steps"]["learning_rate"], 0)
        for schedule, r in longest.items()}
runs["decays"] = []
for length in LENGTHS[:-1]:
    branch = run_of["wsd", length]
    start = branch["steps"]["step"][0]  # where the decay starts; 0 for the run of part 1, which is not a branch
    if start == 0:
        start = int(0.8 * length) // BATCH_SIZE
        steps, train_losses, learning_rates = (branch["steps"][k] for k in ["step", "train_loss", "learning_rate"])
    else:  # the steps before the decay are those of the longest run
        parent = longest["wsd"]["steps"]
        steps = parent["step"][:start] + branch["steps"]["step"]
        train_losses = parent["train_loss"][:start] + branch["steps"]["train_loss"]
        learning_rates = parent["learning_rate"][:start] + branch["steps"]["learning_rate"]
    runs["decays"].append({"length": length, **curve(steps, train_losses, learning_rates, start - 1)})
runs["cosines"] = []
for length in LENGTHS[:-1]:
    planned = run_of.get(("cosine", length)) or next(r for r in cosine_sweep if at_base(r))  # 262,144: post 2
    runs["cosines"].append({"length": length, **curve(planned["steps"]["step"], planned["steps"]["train_loss"],
                                                      planned["steps"]["learning_rate"], 0)})

# The eight seeds at 262,144 games and 0.0064
cosine_of = {r["seed"]: r["validation_loss"] for r in sweep_runs if at_base(r)}
wsd_of = {r["seed"]: r["validation_loss"] for r in results
          if r["schedule"] == "wsd" and r["num_games"] == BASE_GAMES and at_base(r)}
seeds = sorted(wsd_of)
seeds = {"seeds": seeds, "cosine": [round(cosine_of[s], 4) for s in seeds], "wsd": [round(wsd_of[s], 4) for s in seeds]}

data = {"base_learning_rate": BASE_LEARNING_RATE, "sweep": sweep, "lengths": lengths, "runs": runs, "seeds": seeds}
(FIGURES / "schedule.json").write_text(json.dumps(data))
print("Sweep at 262,144 games:", ", ".join(f"{lr:.4g}: {c} / {w}" for lr, c, w in zip(rates, sweep["cosine"], sweep["wsd"])))
print("Lengths:", json.dumps(lengths))
print("Points along the runs:", {k: len(v["games"]) for k, v in runs.items() if k in ["cosine", "wsd"]},
      [len(d["games"]) for d in runs["decays"]], [len(c["games"]) for c in runs["cosines"]])
print("Seeds:", json.dumps(seeds))
print(f"Written: {FIGURES / 'schedule.json'} ({(FIGURES / 'schedule.json').stat().st_size / 1000:.0f} kB)")
