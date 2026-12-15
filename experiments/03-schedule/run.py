"""
The schedule (post 3). A cosine and WSD, both decaying to zero: does the schedule move the best learning rate, and does
WSD end at the same loss as the cosine once each has its own learning rate?

- Part 1, at the base length (262,144 games): WSD with seed 0 on 13 learning rates spaced by a factor √2, from 0.0008 to
  0.0512, those of the cosine. The cosine runs are those of the learning rate sweep with seed 0 (the base configuration,
  whose schedule is the cosine), in experiments/02-learning-rate/results. Every option is measured on seed 0 (post 2): two options on the
  same seed differ with a noise of about 0.009.
- Part 2, five lengths (131,072 to 2,097,152 games, 2^17 to 2^21), one peak learning rate per schedule, the same at
  every length: the middle of its floor in part 1. WSD: one run of 2,097,152 games, saved where the decay of each
  shorter length starts (at 80% of its length); each shorter run continues from there with its own decay, so it costs
  only the games of its decay. Until its decay starts, it is the same run as the longest one. The run of 262,144 games
  is that of part 1. Cosine: one run per length (262,144 games: the run of post 2). The run of 2,097,152 games also
  saves its weights at each shorter length, whose loss is that of a cosine stopped early.
- Part 3, seeds 1 to 7 of WSD at 262,144 games and 0.0064. The learning rate sweep has the cosine at 0.0064 with the same
  8 seeds: WSD against the cosine on 8 pairs of runs, and the noise of one run of WSD, to compare with the cosine's.

WSD: the warmup, then the peak learning rate, then a linear decay to zero over the last 20% of the run (train.py). The
rest is the base configuration, the default of train.py: batches of 64 games, a warmup of 100 steps. Every run sees the
first training games, in the same order.

Run with `uv run experiments/03-schedule/run.py`: about 3 minutes per run of 262,144 games on a Mac (M4 Pro). On Hugging
Face Jobs, `scripts/hfjobs.sh experiments/03-schedule/run.py l4x1 2h`: about a minute per run of 262,144 games on an
L4, and about 50 minutes for the whole experiment.

Each run saves results/<schedule>-<games>-lr-<learning rate>.json (followed by -seed-<seed> in part 3): its final loss on the 50,000 validation games, the
duration of its training (the compilation of the model included), the device, and the values of every step. Its final
weights are in checkpoints/ with the same name, and the checkpoints of the longest runs in
checkpoints/<name>-at-<games>.pt. The cosine stopped early saves results/<name>-stopped-at-<games>.json, with its loss
on the validation games. analysis.py makes the figures.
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
LENGTHS = [131_072, 262_144, 524_288, 1_048_576, 2_097_152]  # part 2: 2^17 to 2^21 games
LONGEST = LENGTHS[-1]

# The grid of learning rates of the series, 1e-4 × 2^(k/2): 0.0008, 0.00113, 0.0016, ..., 0.0362, 0.0512, as the cosine's
WSD_SWEEP = [1e-4 * 2 ** (k / 2) for k in range(6, 19)]

# Part 2: the peak learning rate of each schedule, the middle of its floor at 262,144 games
COSINE_LEARNING_RATE = 0.0064  # the base learning rate, the middle of the floor of seed 0 (02-learning-rate)
WSD_LEARNING_RATE = 0.0064     # the middle of the floor of WSD in part 1, the same as the cosine's
OTHER_SEEDS = range(1, 8)      # part 3

games = load_games("train", num_games=LONGEST)  # the first 2,097,152 training games, the same for every run
validation = load_games("validation")


def run(schedule, num_games, learning_rate, checkpoints={}, resume_from=None, seed=SEED):
    """
    Train the base model on the first num_games training games, with a schedule and a peak learning rate, from the
    initialization drawn by a seed. The run is saved at the numbers of games of checkpoints, or continues from
    resume_from.
    """
    name = f"{schedule}-{num_games}-lr-{learning_rate:.3g}" + (f"-seed-{seed}" if seed != SEED else "")
    path = RESULTS / f"{name}.json"
    if done(path):
        return
    print(name)
    torch.manual_seed(seed)  # the random draw of the initialization (replaced by the checkpoint when resuming)
    model = Model().to(DEVICE)
    start = time.time()
    steps = train(model, games[:num_games], learning_rate=learning_rate, schedule_shape=schedule,
                  checkpoints=checkpoints, resume_from=resume_from)
    seconds = time.time() - start
    loss = validation_loss(model, validation)
    print(f"Loss on the 50,000 validation games: {loss:.4f}\n")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")  # before the result, which marks the run as done
    save_result(path, {"name": name, "schedule": schedule, "seed": seed, "learning_rate": learning_rate,
                       "num_games": num_games, "validation_loss": loss, "seconds": seconds, "steps": steps})


def stopped(length):
    """The cosine of 2,097,152 games stopped after a shorter length: the loss of the weights it saved there."""
    name = f"cosine-{LONGEST}-lr-{COSINE_LEARNING_RATE:.3g}"
    path = RESULTS / f"{name}-stopped-at-{length}.json"
    if done(path):
        return
    model = Model().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINTS / f"{name}-at-{length}.pt", map_location=DEVICE)["model"])
    loss = validation_loss(model, validation)
    print(f"{name} stopped at {length:,} games: loss on the 50,000 validation games {loss:.4f}")
    save_result(path, {"name": f"{name}-stopped-at-{length}", "schedule": "cosine stopped early", "seed": SEED,
                       "learning_rate": COSINE_LEARNING_RATE, "num_games": length, "validation_loss": loss})


if __name__ == "__main__":
    for learning_rate in WSD_SWEEP:  # part 1
        run("wsd", BASE_GAMES, learning_rate)

    # Part 2, WSD: the longest run, saved where the decay of each shorter length starts, then the shorter runs, each
    # continuing from there with its own decay (262,144 games: the run of part 1)
    name = f"wsd-{LONGEST}-lr-{WSD_LEARNING_RATE:.3g}"
    decay_starts = {length: length * 4 // 5 for length in LENGTHS if length not in [BASE_GAMES, LONGEST]}
    run("wsd", LONGEST, WSD_LEARNING_RATE,
        checkpoints={start: CHECKPOINTS / f"{name}-at-{start}.pt" for start in decay_starts.values()})
    for length, start in decay_starts.items():
        run("wsd", length, WSD_LEARNING_RATE, resume_from=CHECKPOINTS / f"{name}-at-{start}.pt")

    # Part 2, cosine: one run per length (262,144 games: the run of post 2). The longest run is saved at each shorter
    # length, to give a cosine stopped early.
    for length in LENGTHS:
        if length not in [BASE_GAMES, LONGEST]:
            run("cosine", length, COSINE_LEARNING_RATE)
    name = f"cosine-{LONGEST}-lr-{COSINE_LEARNING_RATE:.3g}"
    run("cosine", LONGEST, COSINE_LEARNING_RATE,
        checkpoints={length: CHECKPOINTS / f"{name}-at-{length}.pt" for length in LENGTHS[:-1]})
    for length in LENGTHS[:-1]:
        stopped(length)

    for seed in OTHER_SEEDS:  # part 3
        run("wsd", BASE_GAMES, WSD_LEARNING_RATE, seed=seed)
