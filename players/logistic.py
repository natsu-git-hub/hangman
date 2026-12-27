"""Approach 3: logistic regression. Describe the board as a list of clues, and
let the model learn how much each clue should count towards each letter.

Run it:  python3 -m players.logistic
"""

import os
import random
import string

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import SGDClassifier

from arena import LIVES, compete, evaluate, leaderboard, load_words, play, split_validation

LETTERS = string.ascii_lowercase
VOWELS = set("aeiouy")
MAX_CHUNK = 6
MIN_CLUE_COUNT = 3  # ignore clues seen fewer times than this in practice
PRACTICE_OPTIONS = (3, 8, 20)  # practice games per word
# Letters fitted at the same time. Each one copies the data, so more jobs need more
# memory. It doesn't change the scores
JOBS = int(os.environ.get("HANGMAN_JOBS", 2))


def clues(state):
    """Turn a board into a list of named clues. This is where our knowledge goes."""
    pattern, guessed = state
    found = [f"length:{len(pattern)}", f"blanks:{pattern.count('_')}"]
    if not VOWELS & set(pattern):
        found.append("no_vowel_showing")

    # Letters further away: unlike the n-gram player, a chunk may hold many blanks
    padded = f"^{pattern}$"
    for n in range(1, MAX_CHUNK + 1):
        for start in range(len(padded) - n + 1):
            chunk = padded[start : start + n]
            if "_" in chunk:
                found.append("chunk:" + chunk)

    # Position: which slots are still hidden
    found += [f"blank_at:{i}" for i, c in enumerate(pattern) if c == "_"]
    # Letters tried and known to be wrong
    found += [f"wrong:{c}" for c in guessed if c not in pattern]
    return found


def practice_games(words, games_per_word):
    """Collect boards from made-up games, guessing common letters more often.

    Returns (states, answers): each answer is the letters still hidden on that
    board, which is what the model must learn to predict.
    """
    rng = random.Random(0)
    common = {c: sum(c in w for w in words) for c in LETTERS}
    states, answers = [], []
    for word in words:
        for _ in range(games_per_word):
            guessed, wrong = set(), 0
            while True:
                pattern = "".join(c if c in guessed else "_" for c in word)
                if "_" not in pattern or wrong == LIVES:
                    break
                states.append((pattern, tuple(sorted(guessed))))
                answers.append(set(word) - guessed)
                options = [c for c in LETTERS if c not in guessed]
                letter = rng.choices(options, [common[c] for c in options])[0]
                guessed.add(letter)
                wrong += letter not in word
    return states, answers


def fit_letter(X, y, rows, seed):
    """Fit one letter's scorecard. Slicing here keeps only a few copies in memory."""
    X, y = X[rows], y[rows]
    model = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=5, tol=None, average=True, random_state=seed)
    model.fit(X, y)
    return model.coef_[0], model.intercept_[0]


class LogisticPlayer:
    """One small model per letter, each answering "is my letter still hidden?"."""

    def __init__(self, words, games_per_word):
        states, answers = practice_games(words, games_per_word)
        self.vectorizer = CountVectorizer(analyzer=clues, binary=True, min_df=MIN_CLUE_COUNT, dtype=np.float32)
        X = self.vectorizer.fit_transform(states).tocsr()

        jobs = []
        for i, letter in enumerate(LETTERS):
            # Learn only from boards where this letter is still untried
            rows = np.array([letter not in s[1] for s in states])
            y = np.array([letter in a for a in answers])
            jobs.append(delayed(fit_letter)(X, y, rows, i))
        fitted = Parallel(n_jobs=JOBS, prefer="threads")(jobs)
        self.weights = np.array([coef for coef, _ in fitted])  # letters x clues
        self.starting_score = np.array([bias for _, bias in fitted])

    def scores(self, pattern, guessed):
        """For each letter: its starting score plus the weights of the clues present."""
        x = self.vectorizer.transform([(pattern, tuple(sorted(guessed)))])
        return self.starting_score + (x @ self.weights.T).ravel()

    def guess(self, pattern, guessed):
        scores = self.scores(pattern, guessed)
        return max((c for c in LETTERS if c not in guessed), key=lambda c: scores[LETTERS.index(c)])

    def explain(self, pattern, guessed, letter, top=5):
        """The clues that pushed hardest for and against one letter."""
        row = self.weights[LETTERS.index(letter)]
        vocab = self.vectorizer.vocabulary_
        found = {c: row[vocab[c]] for c in clues((pattern, tuple(sorted(guessed)))) if c in vocab}
        ranked = sorted(found.items(), key=lambda kv: -kv[1])
        chance = 1 / (1 + np.exp(-self.scores(pattern, guessed)[LETTERS.index(letter)]))
        print(f"\n  Letter {letter} at {pattern}: {chance:.0%} chance it's hidden here")
        print("    for:     " + ", ".join(f"{c} {w:+.2f}" for c, w in ranked[:top]))
        print("    against: " + ", ".join(f"{c} {w:+.2f}" for c, w in ranked[-top:]))


def choose_practice(train):
    """Compare amounts of practice on validation words, never the test set."""
    fit, validation = split_validation(train)
    print(f"Choosing practice amount: learn from {len(fit)} words, try on {len(validation)}", flush=True)
    scores = {}
    for games in PRACTICE_OPTIONS:
        result = evaluate(LogisticPlayer(fit, games), validation)
        scores[games] = result["win_rate"]
        print(f"  {games} games per word: {result['win_rate']:.1%} ±{result['margin']:.1%}", flush=True)
    return max(scores, key=scores.get)


if __name__ == "__main__":
    train, test = load_words()
    best = choose_practice(train)
    print(f"Best: {best} games per word\n", flush=True)

    compete("Logistic regression", lambda words: LogisticPlayer(words, best))
    leaderboard()

    player = LogisticPlayer(train, best)
    won, wrong, history = play("sniper", player)
    print("\nSecret word: sniper")
    for pattern, letter in history:
        print(f"  {pattern:<14}guess {letter}   {'yes' if letter in 'sniper' else 'NO'}")
    print(f"  {'WON' if won else 'LOST'} with {wrong} wrong guesses")

    board = "s___er"
    tried = frozenset("ser")
    ranked = sorted((c for c in LETTERS if c not in tried), key=lambda c: -player.scores(board, tried)[LETTERS.index(c)])
    print(f"\nAt {board}, top letters: {', '.join(ranked[:6])}")
    for letter in ranked[:2]:
        player.explain(board, tried, letter)
