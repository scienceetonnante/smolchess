"""
The warmup (post 2). Does the length of the warmup move the cliff of the learning rate, the floor, or both?

The base configuration, which is the default of train.py, with a warmup of 25 or 400 steps instead of 100 (0.6% and
9.8% of the 4,096 steps of a run), each on 9 learning rates spaced by a factor √2, from 0.0032 to 0.0512, with 3 seeds
(0, 1 and 2), since whether a run near the cliff stalls changes from seed to seed. The runs with the warmup of 100 steps
are those of the learning rate sweep, seeds 0 to 2, in experiments/02-learning-rate/results.

The seed changes only the random draw of the initialization: every run sees the first 262,144 training games, in the
same order.

Run with `uv run experiments/02-warmup/run.py`: about 3 minutes per run on a Mac (M4 Pro). On Hugging Face Jobs,
`scripts/hfjobs.sh experiments/02-warmup/run.py l4x1 2h`: about a minute per run on an L4.

Each run saves results/warmup-<steps>-seed-<seed>-lr-<learning rate>.json: its final loss on the 50,000 validation
games, the duration of its training (the compilation of the model included), the device, and the values of every step.
Its final weights are in checkpoints/ with the same name. analysis.py makes the figures.
"""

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

WARMUPS = [25, 400]                                   # in steps; the base configuration has 100
LEARNING_RATES = [1e-4 * 2 ** (k / 2) for k in range(10, 19)]  # 0.0032, 0.00453, ..., 0.0362, 0.0512
SEEDS = [0, 1, 2]

games = load_games("train", num_games=NUM_GAMES)
validation = load_games("validation")


def run(warmup, seed, learning_rate):
    """Train the base model with a warmup and a learning rate, from the initialization drawn by a seed."""
    name = f"warmup-{warmup}-seed-{seed}-lr-{learning_rate:.3g}"
    path = RESULTS / f"{name}.json"
    if done(path):
        return
    print(name)
    torch.manual_seed(seed)
    model = Model().to(DEVICE)
    start = time.time()
    steps = train(model, games, learning_rate=learning_rate, warmup_steps=warmup)
    seconds = time.time() - start
    loss = validation_loss(model, validation)
    print(f"Loss on the 50,000 validation games: {loss:.4f}\n")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")  # before the result, which marks the run as done
    save_result(path, {"name": name, "warmup": warmup, "seed": seed, "learning_rate": learning_rate,
                       "num_games": NUM_GAMES, "validation_loss": loss, "seconds": seconds, "steps": steps})


if __name__ == "__main__":
    for warmup in WARMUPS:
        for seed in SEEDS:
            for learning_rate in LEARNING_RATES:
                run(warmup, seed, learning_rate)
