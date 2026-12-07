"""
smolchess: tiny language models trained on chess games, for the series of blog posts "Learning to pretrain with chess
(when you're GPU poor)".

- data.py: the tokenizer, and the loading of the games from the Hugging Face Hub
- model.py: the transformer
- train.py: the schedule, the training loop (with the optimizer), the validation loss
- evaluate.py: legal-move rate, move agreement, end of game, duels against Stockfish and a random mover
- results.py: saving the results of runs, and helpers shared by the experiments
"""
