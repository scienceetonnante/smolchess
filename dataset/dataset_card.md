---
license: cc0-1.0
pretty_name: smolchess
tags:
- chess
size_categories:
- 10M<n<100M
configs:
- config_name: default
  data_files:
  - split: train
    path: train/*.parquet
  - split: validation
    path: validation.parquet
  - split: strong
    path: strong.parquet
- config_name: 1M
  data_files:
  - split: train
    path: train/train-00000.parquet
  - split: validation
    path: validation.parquet
  - split: strong
    path: strong.parquet
---

# smolchess

Chess games played on [Lichess](https://lichess.org), prepared to train tiny language models that predict the next move. The dataset serves the experiments and exercises of the blog series *Learning to pretrain with chess (when you're GPU poor)*. It was built by the script `build_dataset.py` of the smolchess repository.

```python
from datasets import load_dataset

games = load_dataset("dlouapre/smolchess", "1M")  # 1M training games
games = load_dataset("dlouapre/smolchess")        # all the training games, 66.4M (14 GB)

# The first 5 files of train only (5M games)
files = [f"train/train-{number:05d}.parquet" for number in range(5)]
games = load_dataset("dlouapre/smolchess", data_files={"train": files}, split="train")
```

## Splits

| Split | Games | Content |
|---|---|---|
| train | 66,358,071 | games of all ratings, played in September 2025 (files `train-00000` to `train-00010`), then in August 2025 (files `train-00011` to `train-00067`) |
| validation | 50,000 | games of all ratings, played after the training games |
| strong | 298,826 | games where both players are rated 2200 or more, played after the validation games |

The training games of each month are shuffled, so that each file is a random sample of the games of its month. Each file has 1M games, except `train-00010` (239,287) and `train-00067` (118,784). The games of August were added on 2026-11-10, after those of September, so that the first 11 files did not change. A model that reads the files in order sees the games of September first, then those of August.

The config `1M` holds the first file of train, and the same validation and strong splits.

In train and validation, 2.9% of the games have both players rated 2200 or more, and 0.6% have both players rated 2400 or more (1,406 and 267 games of validation). In strong, 59,397 games (20%) have both players rated 2400 or more.

## Source and filters

The games come from [`Lichess/standard-chess-games`](https://huggingface.co/datasets/Lichess/standard-chess-games), the rated games played on Lichess in August and September 2025. The files of each month are in time order. Of September's 62 files, we used the first 25, which cover about the first twelve days of the month: files 0 to 11 for train, file 12 for validation, files 13 to 24 for strong. Of August, we used all 66 files, for train.

We kept the games that pass these filters:

- blitz, rapid and classical games only (bullet, ultrabullet and correspondence games are removed);
- no player is a bot;
- at least 10 plies (half-moves);
- no underpromotion: every promotion is to a queen.

The player names are removed.

## Columns

| Column | Example | Description |
|---|---|---|
| `id` | `N7XFOnPO` | Lichess id: the game is at `https://lichess.org/<id>` |
| `moves` | `e2e4 e7e5 g1f3 b8c6 f1b5` | the moves in UCI notation, separated by spaces |
| `white_elo`, `black_elo` | `2002` | the players' Lichess ratings, for the speed of the game |
| `speed` | `blitz` | `blitz`, `rapid` or `classical` |
| `time_control` | `180+2` | initial time and increment per move, in seconds |
| `termination` | `Normal` | `Normal` (79% of the games), `Time forfeit` (21%), and rarely `Insufficient material`, `Rules infraction` or `Abandoned` |
| `result` | `1-0` | `1-0`, `0-1`, `1/2-1/2`, or `*` for the few abandoned games (85 per million in train: 2 per million in September, 100 in August) |
| `eco`, `opening` | `C60`, `Ruy Lopez` | opening code and name, as given by Lichess |
| `num_plies` | `73` | number of moves played by both players |

In UCI notation, a move is its origin square followed by its destination square. Castling is written as the king's move (`e1g1`). A promotion has a fifth letter for the new piece, which is always `q` here (`e7e8q`).

## License

CC0, like the Lichess database.
