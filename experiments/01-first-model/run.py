"""
A first model (post 1). The base configuration, trained once, then evaluated beyond the loss: what does the model
learn first, and how well does it play?

- The run: the base configuration, which is the default of train.py (decided on 2026-12-07). The base model (width
  128, depth 4) is trained on the first 262,144 training games (2^18), in 4,096 steps of 64 games, at the learning rate
  0.0064, with a warmup of 100 steps then a cosine to zero. Seed 0. Its weights are saved before training and at every
  step that is a power of 2, from 16 to 4,096.
- What it learns first: at each of these steps, the legal-move rate and the move agreement on the first 5,000
  validation games (evaluate.move_accuracy).
- How well it plays: the final model plays 100 games against Stockfish at its lowest level and 100 against a random
  mover, alternating colors (evaluate.duel).

Run on a Mac with `uv run experiments/01-first-model/run.py`, after installing Stockfish (`brew install stockfish`):
about 12 minutes. Not on Hugging Face Jobs, whose container has no Stockfish.

The results, each skipped when its file exists:
- results/training.json: the final loss on the 50,000 validation games, the duration of the training (the loading of
  the games and the compilation of the model included), the device, and the values of every step;
- results/move-accuracy.json: the legal-move rate and the move agreement at each saved step;
- results/duel-stockfish.json and results/duel-random.json: the score, and every game.
The weights are in checkpoints/step-<step>.pt, with the state of the optimizer except at step 0. analysis.py makes
the figures.
"""

import time
from pathlib import Path

import torch

from smolchess.data import load_games
from smolchess.evaluate import duel, move_accuracy
from smolchess.model import Model
from smolchess.results import done, save_result
from smolchess.train import BATCH_SIZE, DEVICE, train, validation_loss

RESULTS = Path(__file__).parent / "results"
CHECKPOINTS = Path(__file__).parent / "checkpoints"
NUM_GAMES = 262_144                           # 2^18 games, so 4,096 steps of 64 games
STEPS = [0] + [2 ** k for k in range(4, 13)]  # the saved steps: 0, 16, 32, ..., 4,096
EVALUATION_GAMES = 5_000                      # the first 5,000 validation games


def load_model(step):
    """
    The base model with the weights saved at a step. A new model rather than the one train() returns, which is
    compiled, and would be compiled again for every new length of its input.
    """
    model = Model().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINTS / f"step-{step}.pt", map_location=DEVICE)["model"])
    return model


if __name__ == "__main__":

    # The run
    path = RESULTS / "training.json"
    if not done(path):
        torch.manual_seed(0)  # the random draw of the initialization
        model = Model().to(DEVICE)
        CHECKPOINTS.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "step": 0}, CHECKPOINTS / "step-0.pt")
        start = time.time()
        steps = train(model, load_games("train", num_games=NUM_GAMES),
                      checkpoints={step * BATCH_SIZE: CHECKPOINTS / f"step-{step}.pt" for step in STEPS[1:]})
        seconds = time.time() - start
        loss = validation_loss(model, load_games("validation"))
        print(f"Loss on the 50,000 validation games: {loss:.4f}\n")
        save_result(path, {"num_games": NUM_GAMES, "seed": 0, "validation_loss": loss, "seconds": seconds,
                           "steps": steps})

    # What the model learns first
    path = RESULTS / "move-accuracy.json"
    if not done(path):
        games = load_games("validation")[:EVALUATION_GAMES]
        accuracy = []
        for step in STEPS:
            result = move_accuracy(load_model(step), games)
            print(f"step {step:5} | legal moves {result['legal']:.3f} | agreement {result['agreement']:.3f}")
            accuracy.append({"step": step, **result})
        save_result(path, {"num_games": EVALUATION_GAMES, "accuracy": accuracy})

    # How well it plays
    for opponent in ["stockfish", "random"]:
        path = RESULTS / f"duel-{opponent}.json"
        if not done(path):
            start = time.time()
            result = duel(load_model(STEPS[-1]), opponent)
            result["seconds"] = time.time() - start
            print(f"Against {opponent}: {result['score']} out of 100 ({result['wins']} wins, {result['draws']} draws, "
                  f"{result['losses']} losses)")
            save_result(path, result)
