"""
Build the smolchess dataset from the games played on Lichess in August and September 2025.

The games come from the dataset Lichess/standard-chess-games on the Hugging Face Hub, which holds all the rated games
played on lichess.org (CC0 license). One month is 62 to 72 Parquet files of about 1.4M games each, in time order.
For each game, it gives the PGN headers (ratings, speed, titles...) and the moves, in a column `movetext` like:
1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 ...

The steps, the cheap ones first:
1. Read the headers of each game. The player names are not read.
2. Keep the blitz, rapid and classical games, and remove the games played by bots.
3. Read the moves of the games kept, and convert them to UCI notation with python-chess: "e2e4 e7e5 g1f3 ...".
   This replays every game, so it is slow.
4. Keep the games with at least 10 plies and without underpromotion (a pawn promoted to a knight, bishop or rook).
5. Shuffle, split, and write Parquet files.

Splits:
- train, first the games of files 0 to 11 of September (10.2M games), shuffled, in files train-00000 to train-00010,
  then all the games of August (66 files, about 56M games), shuffled, in files train-00011 onwards. Each file has
  1M games, except train-00010 and the last one.
- validation: 50,000 games of file 12 of September,
- strong: the games of files 13 to 24 of September where both players are rated 2200 or more (about 300k games).
All the training games were played before the games of validation and strong.

The dataset was built in two parts: September on 2026-10-26, and August on 2026-11-10, appended so that the first 11
files of train stay the same. Each month is shuffled on its own, so a run that reads the files in order sees the
games of early September first, then those of August.

Run with `uv run dataset/build_dataset.py`, from the root of the repository, or `uv run dataset/build_dataset.py
september` (25 GB to download) or `... august` (67 GB to download, about 10 hours on one core of a Mac, and 80 GB of
memory) for one part only. The files are downloaded into the Hugging Face cache, and the dataset is written in data/dataset.
Then publish it with `hf upload dlouapre/smolchess data/dataset --repo-type dataset`.
The August part was built on Hugging Face Jobs with dataset/hfjob.sh, which also publishes it.
"""

import io
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import chess.pgn
import pandas as pd
from huggingface_hub import hf_hub_download

FILES_PER_MONTH = {8: 66, 9: 62}  # the number of Parquet files of each month of 2025, part of the file names

VALIDATION_FILE = 12          # of September
STRONG_FILES = range(13, 25)  # of September

VALIDATION_SIZE = 50_000
STRONG_ELO = 2200
MIN_PLIES = 10
TRAIN_FILE_SIZE = 1_000_000

OUTPUT = Path("data/dataset")


def download(month, index):
    """Download one Parquet file of a month of 2025 (once, it is then cached) and return its local path."""
    filename = f"data/year=2025/month={month:02d}/train-{index:05d}-of-{FILES_PER_MONTH[month]:05d}.parquet"
    return hf_hub_download("Lichess/standard-chess-games", filename, repo_type="dataset")


def to_uci(movetext):
    """'1. e4 { [%clk 0:03:00] } 1... e5 ...' -> 'e2e4 e7e5 ...'"""
    game = chess.pgn.read_game(io.StringIO(movetext))
    return " ".join(move.uci() for move in game.mainline_moves())


def has_underpromotion(moves):
    """In UCI, a promotion has a fifth letter for the new piece: e7e8q for a queen, e7e8n for a knight..."""
    return any(len(move) == 5 and move[4] != "q" for move in moves.split())


def read_games(month, index, min_elo=0):
    """Read one file of Lichess games, and return the games that pass our filters, with our columns."""
    path = download(month, index)

    # Cheap filters, on the headers. The speed is a word of the event: "Rated Blitz game", "Blitz swiss https://..."
    headers = ["Site", "Event", "WhiteTitle", "BlackTitle", "WhiteElo", "BlackElo",
               "Result", "Termination", "TimeControl", "ECO", "Opening"]
    games = pd.read_parquet(path, columns=headers)
    games["speed"] = games.Event.str.removeprefix("Rated ").str.split().str[0].str.lower()
    keep = games.speed.isin(["blitz", "rapid", "classical"])
    keep &= (games.WhiteTitle != "BOT") & (games.BlackTitle != "BOT")
    keep &= (games.WhiteElo >= min_elo) & (games.BlackElo >= min_elo)
    games = games[keep]

    # Expensive step: read the moves of the games kept, and replay them with python-chess on all the cores
    movetext = pd.read_parquet(path, columns=["movetext"]).movetext[keep]
    with Pool() as pool:
        games["moves"] = pool.map(to_uci, movetext, chunksize=1000)

    # Filters on the moves
    games["num_plies"] = games.moves.str.split().str.len()
    keep = (games.num_plies >= MIN_PLIES) & ~games.moves.map(has_underpromotion)
    games = games[keep]

    print(f"File {index} of month {month}: kept {len(games):,} games")
    return pd.DataFrame({
        "id": games.Site.str.removeprefix("https://lichess.org/"),  # the game is at https://lichess.org/<id>
        "moves": games.moves,
        "white_elo": games.WhiteElo,
        "black_elo": games.BlackElo,
        "speed": games.speed,
        "time_control": games.TimeControl,
        "termination": games.Termination,
        "result": games.Result,
        "eco": games.ECO,
        "opening": games.Opening,
        "num_plies": games.num_plies,
    })


def build_train(month, indices, first_number):
    """
    Shuffle the games of these files of a month, so that each output file of 1M games is a random sample of all of
    them, and write the output files from train-<first_number>.parquet onwards.
    """
    train = pd.concat([read_games(month, index) for index in indices])
    train = train.sample(frac=1, random_state=0)
    (OUTPUT / "train").mkdir(parents=True, exist_ok=True)
    for number, start in enumerate(range(0, len(train), TRAIN_FILE_SIZE), start=first_number):
        train.iloc[start:start + TRAIN_FILE_SIZE].to_parquet(OUTPUT / f"train/train-{number:05d}.parquet", index=False)
    print(f"train, month {month}: {len(train):,} games")


def build_validation():
    validation = read_games(9, VALIDATION_FILE).sample(VALIDATION_SIZE, random_state=0)
    validation.to_parquet(OUTPUT / "validation.parquet", index=False)
    print(f"validation: {len(validation):,} games")


def build_strong():
    strong = pd.concat([read_games(9, index, min_elo=STRONG_ELO) for index in STRONG_FILES])
    strong = strong.sample(frac=1, random_state=0)
    strong.to_parquet(OUTPUT / "strong.parquet", index=False)
    print(f"strong: {len(strong):,} games")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["september", "august"]
    # One function per split, so that the memory used by a split is freed before the next one
    if "september" in parts:
        build_train(9, range(0, 12), first_number=0)   # train-00000 to train-00010
        build_validation()
        build_strong()
    if "august" in parts:
        build_train(8, range(0, 66), first_number=11)  # train-00011 onwards, after the 11 files of September
    shutil.copy(Path(__file__).parent / "dataset_card.md", OUTPUT / "README.md")
