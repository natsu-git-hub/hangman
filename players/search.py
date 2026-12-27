"""Approach 1: search. Keep the dictionary words that still fit, then ask
which letter appears in the most of them.

Run it:  python3 -m players.search
"""

import random
import re
import string
from collections import Counter, defaultdict

from arena import compete, leaderboard, load_words, play


class RandomPlayer:
    """Baseline: any untried letter. Anything smart must beat this."""

    def guess(self, pattern, guessed):
        return random.choice([c for c in string.ascii_lowercase if c not in guessed])


def letter_counts(words):
    """For each letter, how many words contain it (a word counts once)."""
    return Counter(letter for word in words for letter in set(word))


class FrequencyPlayer:
    """Baseline: always the same order, e, s, i, a, ... Ignores the board."""

    def __init__(self, words):
        counts = letter_counts(words)
        self.order = sorted(string.ascii_lowercase, key=lambda c: -counts[c])

    def guess(self, pattern, guessed):
        return next(c for c in self.order if c not in guessed)


class SearchPlayer:
    def __init__(self, words):
        self.by_length = defaultdict(list)
        for word in words:
            self.by_length[len(word)].append(word)
        self.fallback = FrequencyPlayer(words)

    def candidates(self, pattern, guessed):
        """Words that could still be the answer.

        A blank can't be any letter we've tried: a wrong letter isn't in the
        word, and a right letter would already be showing. So after guessing
        a and e, "_a__" becomes the regex [^ae]a[^ae][^ae].
        """
        blank = f"[^{''.join(guessed)}]" if guessed else "."
        regex = re.compile(pattern.replace("_", blank))
        return [w for w in self.by_length[len(pattern)] if regex.fullmatch(w)]

    def guess(self, pattern, guessed):
        counts = letter_counts(self.candidates(pattern, guessed))
        for letter in guessed:
            del counts[letter]
        if not counts:  # no dictionary word fits, so we have nothing to go on
            return self.fallback.guess(pattern, guessed)
        return max(sorted(counts), key=counts.get)  # ties: earliest in the alphabet


def show_game(word, player):
    """Replay one game, showing how the search narrows down."""
    won, wrong, history = play(word, player)
    print(f"\nSecret word: {word}")
    guessed = set()
    for pattern, letter in history:
        left = len(player.candidates(pattern, guessed))
        hit = "yes" if letter in word else "NO"
        print(f"  {pattern:<14}{left:>6} words fit   guess {letter}   {hit}")
        guessed.add(letter)
    print(f"  {'WON' if won else 'LOST'} with {wrong} wrong guesses")


if __name__ == "__main__":
    compete("Random letters", lambda words: RandomPlayer())
    compete("Fixed letter order", FrequencyPlayer)
    compete("Search", SearchPlayer)
    leaderboard()

    train, test = load_words()
    for word in test[3000], test[6000]:
        show_game(word, SearchPlayer(train))
