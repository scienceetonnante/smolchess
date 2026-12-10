"""
The schedule (post 3). A cosine and WSD, both decaying to zero: does the schedule move the best learning rate, and does
WSD end at the same loss as the cosine once each has its own learning rate?

- Part 1, at the base length (262,144 games): WSD with seed 0 on 8 learning rates spaced by a factor √2, from 0.0016 to
  0.0181. The cosine runs are those of the learning rate sweep with seed 0 (the base configuration, whose schedule is
  the cosine), in experiments/02-learning-rate/results. Every option is measured on seed 0 (post 2): two options on the
  same seed differ with a noise of about 0.009.

WSD: the warmup, then the peak learning rate, then a linear decay to zero over the last 20% of the run (train.py). The
rest is the base configuration, the default of train.py: batches of 64 games, a warmup of 100 steps. Every run sees the
first training games, in the same order.

Run with `uv run experiments/03-schedule/run.py`: about 3 minutes per run of 262,144 games on a Mac (M4 Pro). On Hugging
Face Jobs, `scripts/hfjobs.sh experiments/03-schedule/run.py l4x1 1h`: about a minute per run on an L4.

Each run saves results/<schedule>-<games>-lr-<learning rate>.json: its final loss on the 50,000 validation games, the
duration of its training (the compilation of the model included), the device, and the values of every step. Its final
weights are in checkpoints/ with the same name. analysis.py makes the figures.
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
SEED = 0              # every option on the same seed (post 2)
BASE_GAMES = 262_144  # the base length: 2^18 games, so 4,096 steps of 64 games

# The grid of learning rates of the series, 1e-4 × 2^(k/2): 0.0016, 0.00226, 0.0032, ..., 0.0128, 0.0181
WSD_SWEEP = [1e-4 * 2 ** (k / 2) for k in range(8, 16)]

games = load_games("train", num_games=BASE_GAMES)
validation = load_games("validation")


def run(schedule, num_games, learning_rate):
    """Train the base model on the first num_games training games, with a schedule and a peak learning rate."""
    name = f"{schedule}-{num_games}-lr-{learning_rate:.3g}"
    path = RESULTS / f"{name}.json"
    if done(path):
        return
    print(name)
    torch.manual_seed(SEED)
    model = Model().to(DEVICE)
    start = time.time()
    steps = train(model, games[:num_games], learning_rate=learning_rate, schedule_shape=schedule)
    seconds = time.time() - start
    loss = validation_loss(model, validation)
    print(f"Loss on the 50,000 validation games: {loss:.4f}\n")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")  # before the result, which marks the run as done
    save_result(path, {"name": name, "schedule": schedule, "seed": SEED, "learning_rate": learning_rate,
                       "num_games": num_games, "validation_loss": loss, "seconds": seconds, "steps": steps})


if __name__ == "__main__":
    for learning_rate in WSD_SWEEP:  # part 1
        run("wsd", BASE_GAMES, learning_rate)
