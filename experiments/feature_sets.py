"""Does logistic regression do better with few features or many?

Trains one model per feature set and prints its win rate on unseen validation
words and on words it practised on. The gap between them shows memorising.

Run it:  OPENBLAS_NUM_THREADS=1 python3 -m experiments.feature_sets
"""

import random

from arena import evaluate, load_words, split_validation
from players import logistic

GAMES_PER_WORD = 8
all_clues = logistic.clues


def no_letters(state):
    """Length, blanks, positions and wrong letters: nothing about the letters showing."""
    logistic.MAX_CHUNK = 0
    return all_clues(state)


def letter_at_each_position(state):
    return no_letters(state) + [f"letter_at:{i}={c}" for i, c in enumerate(state[0])]


# name, clue function, longest chunk, minimum times a clue must be seen
FEATURE_SETS = [
    ("No letters at all", no_letters, 0, 3),
    ("Letter at each position", letter_at_each_position, 0, 3),
    ("Chunks up to 2", all_clues, 2, 3),
    ("Chunks up to 3", all_clues, 3, 3),
    ("Chunks up to 4", all_clues, 4, 3),
    ("Chunks up to 6", all_clues, 6, 3),
    ("Chunks up to 6, rare removed", all_clues, 6, 50),
]


def compare(fit, validation, games_per_word=GAMES_PER_WORD):
    practised = random.Random(1).sample(fit, len(validation))
    print(f"{'Feature set':<30}{'Slots':>8}{'Unseen':>9}{'Practised':>11}{'Gap':>7}")
    for name, clue_fn, max_chunk, min_count in FEATURE_SETS:
        logistic.clues, logistic.MAX_CHUNK, logistic.MIN_CLUE_COUNT = clue_fn, max_chunk, min_count
        player = logistic.LogisticPlayer(fit, games_per_word)
        unseen = evaluate(player, validation)["win_rate"]
        seen = evaluate(player, practised)["win_rate"]
        slots = len(player.vectorizer.vocabulary_)
        print(f"{name:<30}{slots:>8}{unseen:>9.1%}{seen:>11.1%}{(seen - unseen) * 100:>7.1f}", flush=True)


if __name__ == "__main__":
    train, _ = load_words()
    fit, validation = split_validation(train)
    compare(fit, validation)
