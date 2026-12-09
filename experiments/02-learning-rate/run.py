"""
The learning rate sweep (post 2). The base configuration, which is the default of train.py, at several learning rates.
Three parts, run one after the other, since the learning rates of the second and the third are chosen from the result
of the first:

- 1a, the sweep with seed 0: 13 learning rates spaced by a factor √2, from 0.0008 to 0.0512.
- 1b, clipping: seed 0 again without gradient clipping, at learning rates near and beyond the cliff of 1a. Does the
  loss get worse without clipping?
- 1c, seven more seeds: seeds 1 to 7 on 8 learning rates around the floor and the cliff of 1a. They give the standard
  deviation of the final loss of one run, the error bar of the later posts.

The seed changes only the random draw of the initialization: every run sees the first 262,144 training games, in the
same order.

Run with `uv run experiments/02-learning-rate/run.py`: about 3 minutes per run on a Mac (M4 Pro). On Hugging Face Jobs,
`scripts/hfjobs.sh experiments/02-learning-rate/run.py l4x1 2h`: about a minute per run on an L4.

Each run saves results/<name>.json, where the name is seed-<seed>-lr-<learning rate>, followed by -no-clipping in 1b:
its final loss on the 50,000 validation games, the duration of its training (the compilation of the model included),
the device, and the values of every step. Its final weights are in checkpoints/<name>.pt. analysis.py makes the
figures.
"""

import math
import time
from pathlib import Path

import torch

from smolchess.data import load_games
from smolchess.model import Model
from smolchess.results import done, save_result
from smolchess.train import DEVICE, train, validation_loss

RESULTS = Path(__file__).parent / "results"
CHECKPOINTS = Path(__file__).parent / "checkpoints"
NUM_GAMES = 262_144  # the base length: 2^18 games, so 4,096 steps of 64 games

# The grid of learning rates of the series, 1e-4 × 2^(k/2): 0.0008, 0.00113, 0.0016, ..., 0.0362, 0.0512
GRID = [1e-4 * 2 ** (k / 2) for k in range(6, 19)]

# Chosen from the result of 1a, where the lowest loss is at 0.00905 and the runs stall from 0.0181 up
NO_CLIPPING = GRID[8:10]   # 1b: 0.0128, the last run that does not stall, and 0.0181, the cliff
SEED_SWEEP = GRID[3:11]    # 1c: 0.00226 to 0.0256, the floor, the cliff, and one learning rate above it
OTHER_SEEDS = range(1, 8)

games = load_games("train", num_games=NUM_GAMES)
validation = load_games("validation")


def run(seed, learning_rate, clipping=True):
    """Train the base model at a learning rate, from the initialization drawn by a seed, and save its loss and weights."""
    name = f"seed-{seed}-lr-{learning_rate:.3g}" + ("" if clipping else "-no-clipping")
    path = RESULTS / f"{name}.json"
    if done(path):
        return
    print(name)
    torch.manual_seed(seed)
    model = Model().to(DEVICE)
    start = time.time()
    # Without clipping, the gradient is never scaled down, but its norm is still logged
    steps = train(model, games, learning_rate=learning_rate, max_grad_norm=1.0 if clipping else math.inf)
    seconds = time.time() - start
    loss = validation_loss(model, validation)
    print(f"Loss on the 50,000 validation games: {loss:.4f}\n")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")  # before the result, which marks the run as done
    save_result(path, {"name": name, "seed": seed, "learning_rate": learning_rate, "clipping": clipping,
                       "num_games": NUM_GAMES, "validation_loss": loss, "seconds": seconds, "steps": steps})


if __name__ == "__main__":
    for learning_rate in GRID:          # 1a
        run(0, learning_rate)
    for learning_rate in NO_CLIPPING:   # 1b
        run(0, learning_rate, clipping=False)
    for seed in OTHER_SEEDS:            # 1c
        for learning_rate in SEED_SWEEP:
            run(seed, learning_rate)
