"""The shared arena: game rules, train/test split, and scoring.

Every approach we build plugs into this file, so they all play the same game
on the same words. A player is any object with this method:

    guess(pattern, guessed) -> letter
        pattern: what's visible, e.g. "_a__a_"
        guessed: set of letters tried so far (right and wrong)

Players only ever get those two things, so they can't peek at the answer.
"""

import json
import math
import multiprocessing
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
WORDS_FILE = HERE / "data" / "words.txt"
RESULTS_FILE = HERE / "results" / "results.json"
GAMES_DIR = HERE / "results" / "games"
LIVES = 6  # wrong guesses allowed; the 6th wrong guess loses the game
TEST_FRACTION = 0.2
SPLIT_SEED = 42


def load_words():
    """Return (train, test). Same split every run; the two never overlap."""
    words = WORDS_FILE.read_text().split()
    random.Random(SPLIT_SEED).shuffle(words)
    n_test = int(len(words) * TEST_FRACTION)
    return sorted(words[n_test:]), sorted(words[:n_test])


def split_validation(train, fraction=0.1):
    """Carve practice-exam words out of train, for choosing a player's settings.

    Returns (fit, validation). The test set stays untouched for the final score.
    """
    words = list(train)
    random.Random(SPLIT_SEED).shuffle(words)
    n_val = int(len(words) * fraction)
    return sorted(words[n_val:]), sorted(words[:n_val])


def without_relatives(words, known_words):
    """Keep only words with no close relative in known_words.

    Rough rule: two words are relatives if they share a start of 4+ letters and
    each has at most 3 letters after it (snipe, sniper, sniping). It misses
    things like happy/unhappy, and it wrongly links a few like plant/plane.
    """
    shortest = {}  # word start -> length of the shortest known word with it
    for known in known_words:
        for n in range(4, len(known) + 1):
            start = known[:n]
            shortest[start] = min(shortest.get(start, 99), len(known))

    def has_relative(word):
        return any(
            len(word) - n <= 3 and shortest.get(word[:n], 99) - n <= 3
            for n in range(4, len(word) + 1)
        )

    return [word for word in words if not has_relative(word)]


def play(word, player, lives=LIVES):
    """Play one game. Returns (won, wrong_guesses, history)."""
    guessed = set()
    wrong = 0
    history = []  # one (pattern before the guess, letter) per turn
    while True:
        pattern = "".join(c if c in guessed else "_" for c in word)
        if "_" not in pattern:
            return True, wrong, history
        if wrong == lives:
            return False, wrong, history

        letter = player.guess(pattern, frozenset(guessed))
        if len(letter) != 1 or not "a" <= letter <= "z" or letter in guessed:
            raise ValueError(f"illegal guess {letter!r} at {pattern}")
        history.append((pattern, letter))
        guessed.add(letter)
        if letter not in word:
            wrong += 1


_player = None  # handed to worker processes when they fork


def _play_one(word):
    random.seed(word)  # makes any randomness in a player repeatable
    won, wrong, _ = play(word, _player)
    return len(word), won, wrong


def play_every_word(player, words, parallel=True):
    """Play every word once. Returns one (word length, won, wrong guesses) per word.

    Neural players bring their own play_all(), which plays thousands of games side
    by side on the GPU. Everyone else goes one game at a time, on all CPU cores.
    """
    if hasattr(player, "play_all"):
        won, wrong = player.play_all(words)
        return [(len(word), w, k) for word, w, k in zip(words, won, wrong)]
    global _player
    _player = player
    if parallel:
        with multiprocessing.get_context("fork").Pool() as pool:
            return pool.map(_play_one, words, chunksize=50)
    return [_play_one(word) for word in words]


def summarise(games):
    """Turn a list of (length, won, wrong) into the scores we report."""
    by_length = defaultdict(list)
    for length, won, _ in games:
        by_length[length].append(won)
    win_rate = sum(won for _, won, _ in games) / len(games)
    return {
        "win_rate": win_rate,
        # 95% margin of error: how much of the score could just be luck of the words
        "margin": 1.96 * math.sqrt(win_rate * (1 - win_rate) / len(games)),
        "avg_wrong": sum(wrong for _, _, wrong in games) / len(games),
        "games": len(games),
        "win_rate_by_length": {n: sum(v) / len(v) for n, v in sorted(by_length.items())},
    }


def evaluate(player, words, parallel=True):
    """Play every word once and return the scores."""
    return summarise(play_every_word(player, words, parallel))


def games_file(name):
    return GAMES_DIR / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".csv")


def save_games(name, words, unseen, knows_all):
    """Keep every test game, so players can be compared word by word later."""
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["word,unseen_won,unseen_wrong,knows_all_won,knows_all_wrong"]
    for word, (_, won, wrong), (_, won2, wrong2) in zip(words, unseen, knows_all):
        lines.append(f"{word},{int(won)},{wrong},{int(won2)},{wrong2}")
    games_file(name).write_text("\n".join(lines) + "\n")


def compete(name, make_player, parallel=True):
    """Score an approach three ways, and return the player trained on unseen-words rules.

    make_player(words) builds a player from a word list.
    """
    train, test = load_words()
    unseen_player = make_player(train)
    unseen = play_every_word(unseen_player, test, parallel)
    no_relatives = play_every_word(unseen_player, without_relatives(test, train), parallel)
    # Rebuilt with the test words included, so they're all memorisable
    knows_all = play_every_word(make_player(train + test), test, parallel)

    save_games(name, test, unseen, knows_all)
    result = {"unseen": summarise(unseen), "no_relatives": summarise(no_relatives), "knows_all": summarise(knows_all)}
    scores = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
    scores[name] = result
    RESULTS_FILE.write_text(json.dumps(scores, indent=2))
    print(f"{name}: " + ", ".join(f"{k} {r['win_rate']:.1%}" for k, r in result.items()), flush=True)
    return unseen_player


def leaderboard():
    """Sorted by the unseen-words score, which decides the winner."""
    scores = json.loads(RESULTS_FILE.read_text())
    print(f"{'Player':<28}{'Unseen':>15}{'Avg wrong':>11}{'No relatives':>15}{'Knows all':>15}{'Gap':>7}")
    for name, r in sorted(scores.items(), key=lambda kv: -kv[1]["unseen"]["win_rate"]):
        cells = [f"{r[k]['win_rate']:.1%} ±{r[k]['margin']:.1%}" for k in ("unseen", "no_relatives", "knows_all")]
        gap = (r["knows_all"]["win_rate"] - r["unseen"]["win_rate"]) * 100
        print(f"{name:<28}{cells[0]:>15}{r['unseen']['avg_wrong']:>11.2f}{cells[1]:>15}{cells[2]:>15}{gap:>7.1f}")
