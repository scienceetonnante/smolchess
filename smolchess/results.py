"""
Helpers shared by the experiments: saving and loading the results of runs, the best learning rate of a sweep, and
the number of games that spends a compute budget.

The result of a run is a JSON file in the folder results/ of its experiment. An experiment skips the runs whose file
exists, so that it can be stopped and started again, on the same machine or on another one.
"""

import functools
import json
from pathlib import Path

import numpy as np

from smolchess.data import PAD, load_games
from smolchess.model import Model
from smolchess.train import DEVICE_NAME


def done(path):
    """Whether the result of a run is already saved."""
    if Path(path).exists():
        print(f"{Path(path).name}: already done")
        return True
    return False


def save_result(path, result):
    """Save the result of a run, a dictionary, as JSON, with the name of the device it ran on."""
    result["device"] = DEVICE_NAME
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result))


def load_results(folder):
    """The results of all the runs saved in a folder, sorted by file name."""
    return [json.loads(path.read_text()) for path in sorted(Path(folder).glob("*.json"))]


def best_learning_rate(learning_rates, losses):
    """
    The best learning rate of a sweep, found between the points of the grid: the minimum of the parabola in
    log(learning rate) through the best run and its two neighbors.
    Returns the learning rate and the loss at the minimum.
    """
    order = np.argsort(learning_rates)
    x = np.log(np.array(learning_rates)[order])
    y = np.array(losses)[order]
    best = np.argmin(y)
    assert 0 < best < len(y) - 1, "the best learning rate is at an edge of the sweep"
    a, b, c = np.polyfit(x[best - 1:best + 2], y[best - 1:best + 2], 2)
    x_min = -b / (2 * a)
    return float(np.exp(x_min)), float(a * x_min ** 2 + b * x_min + c)


@functools.cache
def real_tokens_per_game():
    """The mean number of real tokens per game (the moves and the end token, not the padding), on 1M training games."""
    games = load_games("train")
    return (games[:, 1:] != PAD).sum().item() / len(games)


def games_for_budget(flops, width, layers):
    """
    The number of games that spends a compute budget, counted as C = 6 N D, with a model of a given width and depth.
    N is the number of parameters without the input embedding, and D the number of real tokens.
    """
    parameters = Model(width, layers).num_parameters()
    return round(flops / (6 * parameters * real_tokens_per_game()))
