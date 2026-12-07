"""
A test of the setup, not an experiment of the post. In a few minutes, it checks that a machine can run the
experiments: the environment, the download of the games, the compilation of the model, a run resumed from a
checkpoint, and the saving of the results and weights where the launchers expect them.

Two runs of the base model on the first 25,600 training games (400 steps of 64 games), with a WSD schedule:
- full: from start to end, with a checkpoint at 20,480 games, where its decay starts;
- resumed: the same run, continued from that checkpoint. It must end at the same loss as full, up to the rounding of
  the GPU. This is what the branched decays of WSD rely on.

Run with `uv run experiments/00-test/run.py`: about a minute on a Mac. The runs are named after the device, so that
each machine runs its own: results/<device>-full.json and results/<device>-resumed.json, with their final weights in
checkpoints/. Delete the results of a device to test it again. analysis.py compares the two runs of each device.
"""

from pathlib import Path

import torch

from smolchess.data import load_games
from smolchess.model import Model
from smolchess.results import done, save_result
from smolchess.train import DEVICE, DEVICE_NAME, train, validation_loss

RESULTS = Path(__file__).parent / "results"
CHECKPOINTS = Path(__file__).parent / "checkpoints"
DEVICE_SLUG = DEVICE_NAME.lower().replace(" ", "-")  # "NVIDIA L4" -> "nvidia-l4"

games = load_games("train")[:25_600]   # 400 steps of 64 games
validation = load_games("validation")  # the 50,000 validation games


def run(name, checkpoints={}, resume_from=None):
    """Train the base model on the games, with the default learning rate and batch, and save its loss and weights."""
    path = RESULTS / f"{name}.json"
    if done(path):
        return
    print(name)
    torch.manual_seed(0)
    model = Model().to(DEVICE)
    steps = train(model, games, schedule_shape="wsd", checkpoints=checkpoints, resume_from=resume_from)
    loss = validation_loss(model, validation)
    print(f"Loss on the 50,000 validation games: {loss:.4f}\n")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")  # before the result, which marks the run as done
    save_result(path, {"name": name, "num_games": len(games), "validation_loss": loss, "steps": steps})


if __name__ == "__main__":
    run(f"{DEVICE_SLUG}-full", checkpoints={20_480: CHECKPOINTS / f"{DEVICE_SLUG}-full-at-20k.pt"})
    run(f"{DEVICE_SLUG}-resumed", resume_from=CHECKPOINTS / f"{DEVICE_SLUG}-full-at-20k.pt")
