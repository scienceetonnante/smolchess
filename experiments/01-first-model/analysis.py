"""
The figures and numbers of the first model, from the results of run.py:
- figures/training-loss.png: the training loss at every step, and its mean over 64 steps;
- figures/move-accuracy.png: the legal-move rate and the move agreement on 5,000 validation games, against the step
  (the untrained model, at step 0, is in the numbers only, since the axis of steps is logarithmic);
- the numbers below, printed and written to figures/numbers.txt: the final loss, the duration of the run, the two rates
  at each saved step, and for each duel the score, how the games ended, the score with each color, the length of the
  games, how often the most likely move of the model was legal, and how many games were different.

Run with `uv run experiments/01-first-model/analysis.py`, after run.py.
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).parent / "results"
FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
lines = []

# The run
training = json.loads((RESULTS / "training.json").read_text())
losses = np.array(training["steps"]["train_loss"])
lines.append(f"Training: {training['num_games']:,} games, {len(losses):,} steps, {training['seconds'] / 60:.1f} minutes "
             f"on {training['device']}. Loss on the 50,000 validation games: {training['validation_loss']:.4f}")

window = 64
smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
figure, ax = plt.subplots(figsize=(6, 4))
ax.plot(losses, color="lightgray", linewidth=0.5, label="every step")
ax.plot(np.arange(window - 1, len(losses)), smoothed, color="C0", label=f"mean over {window} steps")
ax.set(xlabel="step", ylabel="training loss", ylim=(1, 4.5))
ax.legend()
figure.tight_layout()
figure.savefig(FIGURES / "training-loss.png", dpi=150)

# What the model learns first
accuracy = json.loads((RESULTS / "move-accuracy.json").read_text())
lines.append(f"\nOn the first {accuracy['num_games']:,} validation games:")
lines.append(" step | legal moves | agreement")
for row in accuracy["accuracy"]:
    lines.append(f"{row['step']:5} | {100 * row['legal']:10.1f}% | {100 * row['agreement']:8.1f}%")

rows = [row for row in accuracy["accuracy"] if row["step"] > 0]
steps = [row["step"] for row in rows]
figure, ax = plt.subplots(figsize=(6, 4))
ax.plot(steps, [100 * row["legal"] for row in rows], "o-", label="legal move")
ax.plot(steps, [100 * row["agreement"] for row in rows], "o-", label="move played")
ax.set_xscale("log", base=2)
ax.set(xlabel="step", ylabel="% of the moves of the games", ylim=(0, 100))
ax.legend()
figure.tight_layout()
figure.savefig(FIGURES / "move-accuracy.png", dpi=150)

# How well it plays
for opponent in ["stockfish", "random"]:
    duel = json.loads((RESULTS / f"duel-{opponent}.json").read_text())
    games = duel["games"]
    lines.append(f"\nAgainst {opponent}: {duel['score']} out of {len(games)} ({duel['wins']} wins, {duel['draws']} "
                 f"draws, {duel['losses']} losses), {duel['seconds'] / 60:.1f} minutes")
    for color in ["white", "black"]:
        scores = [g["score"] for g in games if g["model_color"] == color]
        lines.append(f"  with {color}: {sum(scores)} out of {len(scores)}")
    endings = Counter((g["ending"], g["score"]) for g in games)
    lines.append("  endings (model's score): " + ", ".join(f"{ending} ({score}): {count}"
                                                          for (ending, score), count in sorted(endings.items())))
    lines.append(f"  plies per game: {np.mean([g['plies'] for g in games]):.0f} on average")
    lines.append(f"  most likely move legal: {100 * duel['raw_legal']:.1f}% of the model's moves")
    lines.append(f"  different games: {duel['distinct_games']}")

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")
