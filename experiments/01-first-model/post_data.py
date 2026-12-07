"""
The data of the interactive figures of post 1, written to figures/ as JSON files, which the post copies:
- game-figure.json, for the figure "One game, three ways": the first 16 plies of the validation game JfA9Beqj, in
  standard algebraic notation (as in a PGN file), in UCI notation and as tokens, with the position after each ply;
- banner.json, for the banner under the title: the first 7 plies of that game (1. e4 c5 2. Nf3 d6 3. c3 Nf6 4. e5),
  and the probabilities that the final model gives to the next token, the origin square of Black's 4th move (in the
  game, dxe5: the token d6);
- first-model-loss.json, for the figure "The training loss": the training loss at every step, its mean over 65 steps
  centered on each step, and the learning rate, with the validation loss at the end;
- first-model.json, for the figure "What the model learns first": the legal-move rate and the move agreement on the
  first 5,000 validation games at each saved step, with the training loss at that step (the same centered mean).
It also prints the numbers of the text that come from these figures. analysis.py prints the others.

The mean of the training loss is centered, not over the steps that end at a step: early in the run the loss falls
fast, and a mean over the 64 previous steps lags behind it (3.57 at step 64, where the loss is 3.06).

Run with `uv run experiments/01-first-model/post_data.py`, after run.py. It needs the final weights,
checkpoints/step-4096.pt: run.py writes them, and `scripts/sync.sh pull experiments/01-first-model` gets them from
the bucket.
"""

import json
import math
from pathlib import Path

import chess
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from smolchess.data import SQUARES, START
from smolchess.model import Model

RESULTS = Path(__file__).parent / "results"
FIGURES = Path(__file__).parent / "figures"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "step-4096.pt"
GAME_ID = "JfA9Beqj"  # a blitz game whose first moves have a capture, a check, a disambiguation and a castling
NUM_PLIES = 16  # the plies of the figure "One game, three ways"
BANNER_PLIES = 7  # the plies of the banner, before the token to predict
HALF_WINDOW = 32  # the mean of the training loss is over the 32 steps before and the 32 steps after
WARMUP_STEPS = 100  # the warmup of the base configuration
GAMES_PER_STEP = 64
FIGURES.mkdir(exist_ok=True)

# One game, three ways
path = hf_hub_download("dlouapre/smolchess", "validation.parquet", repo_type="dataset")
games = pd.read_parquet(path)
game = games[games.id == GAME_ID].iloc[0]

board = chess.Board()
positions = [board.board_fen()]  # the position before the first move, then after each move
plies = []
for uci in game.moves.split()[:NUM_PLIES]:
    move = chess.Move.from_uci(uci)
    plies.append({
        "san": board.san(move),
        "uci": uci,
        "tokens": [SQUARES.index(uci[0:2]), SQUARES.index(uci[2:4])],
    })
    board.push(move)
    positions.append(board.board_fen())

(FIGURES / "game-figure.json").write_text(json.dumps({
    "white_elo": int(game.white_elo),
    "black_elo": int(game.black_elo),
    "speed": game.speed,
    "time_control": game.time_control,
    "num_plies": int(game.num_plies),
    "start_token": START,
    "plies": plies,
    "positions": positions,
}, indent=1))
print(" ".join(p["san"] for p in plies))
print(" ".join(p["uci"] for p in plies))

# The banner: what the final model predicts after the first 7 plies
tokens = [START] + [t for p in plies[:BANNER_PLIES] for t in p["tokens"]]
model = Model()
model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu")["model"])
model.eval()
with torch.no_grad():
    probabilities = torch.softmax(model(torch.tensor([tokens]))[0, -1], dim=-1)

# The probability of each square, the 64 tokens a move can start with (the 3 other tokens get less than 0.1%)
squares = {SQUARES[t]: round(probabilities[t].item(), 4) for t in range(64)}
(FIGURES / "banner.json").write_text(json.dumps({
    "plies": plies[:BANNER_PLIES],
    "position": positions[BANNER_PLIES],
    "next_token": plies[BANNER_PLIES]["uci"][:2],
    "probabilities": squares,
}, indent=1))
print(f"\nBanner, the next token after {BANNER_PLIES} plies. Other tokens: {1 - sum(squares.values()):.4f}")
for square, p in sorted(squares.items(), key=lambda item: -item[1])[:6]:
    print(f"{square}: {p:.3f}")

# The training loss, and what the model learns first
training = json.loads((RESULTS / "training.json").read_text())
accuracy = json.loads((RESULTS / "move-accuracy.json").read_text())
losses = training["steps"]["train_loss"]  # losses[i]: the loss of the batch seen after i updates


def smoothed(i):
    """The mean of the training loss over the steps from i - h to i + h, with h = 32, or less at the start, where the
    loss falls fast (the window stays centered), and cut at the end, where it is flat."""
    h = min(HALF_WINDOW, i)
    window = losses[i - h:min(len(losses), i + h + 1)]
    return sum(window) / len(window)


(FIGURES / "first-model-loss.json").write_text(json.dumps({
    "warmup_steps": WARMUP_STEPS,
    "games_per_step": GAMES_PER_STEP,
    "half_window": HALF_WINDOW,
    "uniform_loss": math.log(67),
    "validation_loss": training["validation_loss"],
    "loss": [round(v, 4) for v in losses],
    "smoothed": [round(smoothed(i), 4) for i in range(len(losses))],
    "learning_rate": [float(f"{v:.4g}") for v in training["steps"]["learning_rate"]],
}, separators=(",", ":")))

points = []
for row in accuracy["accuracy"]:
    step = row["step"]
    points.append({"step": step, "legal": row["legal"], "agreement": row["agreement"],
                   "train_loss": smoothed(min(step, len(losses) - 1))})
(FIGURES / "first-model.json").write_text(json.dumps({
    "num_games": accuracy["num_games"],
    "warmup_steps": WARMUP_STEPS,
    "points": points,
}, indent=1))

print(f"\nTraining loss, mean over {2 * HALF_WINDOW + 1} steps centered on each step (first step {losses[0]:.3f}):")
for step in [0, 50, 100, 200, 500, 1000, 2000, 3000, 4095]:
    print(f"  step {step:5}: {smoothed(step):.3f}, learning rate {training['steps']['learning_rate'][step]:.5f}")
for p in points:
    print(f"  step {p['step']:5}: legal {100 * p['legal']:4.1f}%, agreement {100 * p['agreement']:4.1f}%, "
          f"training loss {p['train_loss']:.2f}")
print(f"\nWrote game-figure.json, banner.json, first-model-loss.json and first-model.json in {FIGURES}.")
