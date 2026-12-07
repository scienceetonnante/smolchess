"""
Evaluation of a model on held-out games, beyond the loss.

- Legal-move rate and move agreement. Before every move of a game, the model predicts the next move greedily: the
  most likely origin square, then the most likely destination given that origin. The move agrees if it is the move
  that was played, and it is legal if python-chess accepts it in the position. Predicting the end token while the game
  goes on counts as an illegal move.
- End of game. The probability that the model gives to the end token after the last move of a game, by way of ending
  (checkmate, resignation, loss on time...), and after the other moves of the same games.
- Duels. The model plays games against Stockfish at its lowest level, or against a random mover. Needs Stockfish
  (`brew install stockfish` on a Mac).

In a row of tokens, position 0 holds the start token, and move k (k = 0, 1, ...) is at positions 2k + 1 (its origin)
and 2k + 2 (its destination). So the origin of move k is predicted at position 2k, and its destination at 2k + 1.
"""

import random

import chess
import chess.engine
import torch

from smolchess.data import END, MAX_PLIES, START, load_games, load_split
from smolchess.train import DEVICE

STOCKFISH = "stockfish"  # the command that starts Stockfish (version 18 for the posts)
MOVE_TIME = 0.05         # seconds of search per move of Stockfish at its lowest level. At that level it picks its move
                         # after a search of depth 1, so a longer search barely changes its strength.
JUDGE_TIME = 1.0         # seconds of search of Stockfish at full strength, to judge a game stopped at MAX_PLIES
JUDGE_MARGIN = 300       # in hundredths of a pawn: a side ahead by 3 pawns or more wins a game stopped at MAX_PLIES


def compute_logits(model, inputs):
    """The logits of the next token at every position, in fp32, with the matrix multiplications in bf16 on the GPU."""
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
        logits = model(inputs)
    return logits.float()


def to_move(board, origin, destination):
    """The move from origin to destination, for python-chess. A pawn that reaches the last rank becomes a queen."""
    promotion = None
    if board.piece_type_at(origin) == chess.PAWN and chess.square_rank(destination) in (0, 7):
        promotion = chess.QUEEN
    return chess.Move(origin, destination, promotion)


@torch.no_grad()
def predict_moves(model, games, batch_size=500):
    """
    The move that the model predicts greedily before each move of the games: the origin and the destination, two
    tensors of shape (games, MAX_PLIES). Values above 63 are tokens that are not squares (the end token...).
    """
    origins, destinations = [], []
    for start in range(0, len(games), batch_size):
        inputs = games[start:start + batch_size, :-1].to(DEVICE).long()
        played_origin = inputs[:, 1::2]  # the origin of move k is at position 2k + 1

        # One pass with the moves played gives the predicted origins, and the destinations given the played origins
        predicted = compute_logits(model, inputs).argmax(dim=-1)
        origin = predicted[:, 0::2]       # the origin of move k is predicted at position 2k
        destination = predicted[:, 1::2]  # its destination at position 2k + 1

        # Where the predicted origin is not the played one, the destination is predicted again, with the predicted
        # origin in place of the played one. This needs one pass per move, since a changed origin would also change
        # what the model sees before all the later moves. The pass stops at the position read.
        for k in range(MAX_PLIES):
            rows = (origin[:, k] != played_origin[:, k]) & (origin[:, k] < 64) & (played_origin[:, k] < 64)
            if rows.any():
                changed = inputs[rows, :2 * k + 2].clone()
                changed[:, 2 * k + 1] = origin[rows, k]
                destination[rows, k] = compute_logits(model, changed)[:, 2 * k + 1].argmax(dim=-1)

        origins.append(origin[:, :MAX_PLIES].cpu())
        destinations.append(destination[:, :MAX_PLIES].cpu())
    return torch.cat(origins), torch.cat(destinations)


def move_accuracy(model, games):
    """
    The legal-move rate and the move agreement, over all the moves of the games (a tensor of tokens, as returned by
    load_games). Returns {"legal": ..., "agreement": ...}.
    """
    origins, destinations = predict_moves(model, games)
    legal = agreement = total = 0
    for game, origin, destination in zip(games.tolist(), origins.tolist(), destinations.tolist()):
        board = chess.Board()
        for k in range(MAX_PLIES):
            played_origin, played_destination = game[2 * k + 1], game[2 * k + 2]
            if played_origin > 63:  # the end of the game, or the end of the row for a game that was cut
                break
            total += 1
            agreement += (origin[k], destination[k]) == (played_origin, played_destination)
            if origin[k] < 64 and destination[k] < 64:
                legal += board.is_legal(to_move(board, origin[k], destination[k]))
            board.push(to_move(board, played_origin, played_destination))
    return {"legal": legal / total, "agreement": agreement / total}


def ending(moves, termination, result):
    """How a game ended: "checkmate", "stalemate", "resignation", "draw", "time" or "other"."""
    if termination == "Time forfeit":
        return "time"
    if termination != "Normal":
        return "other"  # abandoned games, rules infractions
    board = chess.Board()
    for move in moves.split():
        board.push_uci(move)
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if result == "1/2-1/2":
        return "draw"  # by agreement, repetition, insufficient material...
    return "resignation"  # a winner without a checkmate


@torch.no_grad()
def end_of_game(model, split="validation", min_elo=0, batch_size=500):
    """
    The probability that the model gives to the end token after the last move of the games of a split, by way of
    ending, and after the other moves of the same games. Games cut at MAX_PLIES moves are left out, since they have no
    end token. Returns {ending: {"games": ..., "after_last_move": ..., "after_other_moves": ...}}, with mean
    probabilities.
    """
    dataset = load_split(split, min_elo=min_elo)
    games = load_games(split, min_elo=min_elo)

    # The probability of the end token after each move: after k moves, the input is at position 2k
    probabilities = []
    for start in range(0, len(games), batch_size):
        inputs = games[start:start + batch_size, :-1].to(DEVICE).long()
        probabilities.append(compute_logits(model, inputs).softmax(dim=-1)[:, 0::2, END].cpu())
    probabilities = torch.cat(probabilities)

    # The games of each ending, as (row, number of moves)
    endings = {}
    columns = zip(dataset["moves"], dataset["termination"], dataset["result"], dataset["num_plies"])
    for row, (moves, termination, result, num_plies) in enumerate(columns):
        if num_plies <= MAX_PLIES:
            endings.setdefault(ending(moves, termination, result), []).append((row, num_plies))

    summary = {}
    for name, rows in endings.items():
        summary[name] = {
            "games": len(rows),
            "after_last_move": torch.stack([probabilities[row, n] for row, n in rows]).mean().item(),
            "after_other_moves": torch.cat([probabilities[row, 1:n] for row, n in rows]).mean().item(),
        }
    return summary


@torch.no_grad()
def model_move(model, board):
    """
    The move of the model in a position: its most likely legal move. The origin is the most likely square among those
    that have a legal move, then the destination is the most likely square among the legal destinations of that origin.
    Also returns whether the move the model would play without this restriction is legal: whether its most likely
    token was already that origin, and then that destination.
    """
    tokens = [START] + [square for move in board.move_stack for square in (move.from_square, move.to_square)]
    legal_moves = list(board.legal_moves)

    logits = compute_logits(model, torch.tensor([tokens], device=DEVICE))[0, -1].tolist()
    origin = max({move.from_square for move in legal_moves}, key=lambda square: logits[square])
    raw_legal = logits.index(max(logits)) == origin

    logits = compute_logits(model, torch.tensor([tokens + [origin]], device=DEVICE))[0, -1].tolist()
    destinations = {move.to_square for move in legal_moves if move.from_square == origin}
    destination = max(destinations, key=lambda square: logits[square])
    raw_legal = raw_legal and logits.index(max(logits)) == destination

    return to_move(board, origin, destination), raw_legal


def duel(model, opponent, num_games=100, seed=0):
    """
    Games between the model and an opponent: "stockfish", at its lowest level (Skill Level 0), or "random", which plays
    a random legal move. The model plays white in the even games and black in the odd ones, with model_move.

    A game ends by the rules of chess: checkmate, stalemate, insufficient material, or a draw as soon as a position
    occurs for the third time or 50 moves pass without a capture or a pawn move, as on Lichess. (python-chess's
    claim_draw=True would end the game earlier, as soon as one legal move could reach such a draw.) Otherwise it ends
    after MAX_PLIES moves, the longest game the model was trained on. There, Stockfish at full strength judges the
    position: a side ahead by JUDGE_MARGIN or more wins, otherwise the game is a draw. The model scores 1 for a win and
    1/2 for a draw.

    - The random mover promotes its pawns to queens only, since the tokens do not record the piece of a promotion: the
      model takes every promotion for a queen, as do Stockfish's rare other promotions.
    - Stockfish draws the randomness of its low levels from the clock, so the games against it cannot be replayed
      exactly. The games against the random mover can, with the same seed.

    Returns {"score", "wins", "draws", "losses", "raw_legal": the fraction of the model's moves that would have been
    legal without the restriction to legal moves, "distinct_games": the number of different games, "games": one
    dictionary per game}.
    """
    rng = random.Random(seed)
    judge = chess.engine.SimpleEngine.popen_uci(STOCKFISH)  # at full strength
    if opponent == "stockfish":
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
        engine.configure({"Skill Level": 0})

    games = []
    for game in range(num_games):
        model_color = chess.WHITE if game % 2 == 0 else chess.BLACK
        board = chess.Board()
        raw_legal = []
        while not (board.is_game_over() or board.is_repetition(3) or board.is_fifty_moves() or board.ply() == MAX_PLIES):
            if board.turn == model_color:
                move, legal = model_move(model, board)
                raw_legal.append(legal)
            elif opponent == "stockfish":
                # game=game tells Stockfish when a new game starts, so that it forgets the positions of the last one
                move = engine.play(board, chess.engine.Limit(time=MOVE_TIME), game=game).move
            else:
                move = rng.choice([move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)])
            board.push(move)

        outcome = board.outcome()
        evaluation = None
        if outcome:
            ending = outcome.termination.name.lower()  # "checkmate", "stalemate" or "insufficient_material"
            winner = outcome.winner                    # None for a draw
        elif board.is_repetition(3):
            ending, winner = "repetition", None
        elif board.is_fifty_moves():
            ending, winner = "fifty_moves", None
        else:
            ending = "judged"
            info = judge.analyse(board, chess.engine.Limit(time=JUDGE_TIME), game=game)
            evaluation = info["score"].white().score(mate_score=100_000)  # in hundredths of a pawn, for white
            winner = chess.WHITE if evaluation >= JUDGE_MARGIN else chess.BLACK if evaluation <= -JUDGE_MARGIN else None
        games.append({
            "model_color": "white" if model_color == chess.WHITE else "black",
            "score": 0.5 if winner is None else float(winner == model_color),
            "ending": ending,
            "evaluation": evaluation,
            "plies": board.ply(),
            "model_moves": len(raw_legal),
            "raw_legal_moves": sum(raw_legal),
            "moves": " ".join(move.uci() for move in board.move_stack),
        })

    judge.quit()
    if opponent == "stockfish":
        engine.quit()
    scores = [g["score"] for g in games]
    return {
        "score": sum(scores),
        "wins": scores.count(1.0),
        "draws": scores.count(0.5),
        "losses": scores.count(0.0),
        "raw_legal": sum(g["raw_legal_moves"] for g in games) / sum(g["model_moves"] for g in games),
        "distinct_games": len({g["moves"] for g in games}),
        "games": games,
    }
