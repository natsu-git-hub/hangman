"""Approach 1b: search that thinks ahead.

Plain search takes the letter most likely to be in the word. That's greedy: it
wants to be right now. But the goal is to win, and sometimes a riskier letter
is better, because the answer (even a "no") splits the remaining words better.

This player asks of each promising letter "if I guess this, and then play on, how
many of the words that still fit would I end up winning?" and takes the best.
It needs no learning, because with a full word list we can count the wins exactly.

Run it:  python3 -m players.lookahead
"""

import string
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena import LIVES, compete, leaderboard
from players.search import SearchPlayer

LETTERS = string.ascii_lowercase
TOP_LETTERS = 6  # how many letters to consider on each board
THINK_HARD_BELOW = 60  # with this many words or fewer left, look all the way to the end


class Planner:
    """Works out what to guess on every reachable board, for words of one length."""

    def __init__(self, words):
        self.words = words
        # where[w, c]: which positions hold letter c, packed into one number (0 = none)
        self.where = np.zeros((len(words), 26), dtype=np.int32)
        for w, word in enumerate(words):
            for i, c in enumerate(word):
                self.where[w, LETTERS.index(c)] |= 1 << i
        self.has = self.where > 0
        self.greedy_wins, self.best_wins, self.choice = {}, {}, {}

    def promising(self, left, tried):
        """Untried letters, starting with the one in the most remaining words."""
        counts = self.has[left].sum(0)
        order = np.argsort(-counts, kind="stable")
        return [c for c in order if counts[c] and not tried >> c & 1]

    def outcomes(self, left, letter):
        """Group the words by what the board would show after this guess."""
        shown = self.where[left, letter]
        for value in np.unique(shown):
            yield value == 0, left[shown == value]

    def follow(self, how, left, tried, wrong, letter):
        """Guess this letter, carry on with method `how`, and count the words won."""
        total = 0
        for missed, group in self.outcomes(left, letter):
            if wrong + missed < LIVES:
                total += how(group, tried | 1 << int(letter), wrong + int(missed))
        return total

    def greedy(self, left, tried, wrong):
        """How many of these words does plain search win from here?"""
        if len(left) == 1:
            return 1  # only one word fits, so just spell it out
        key = (int(left[0]), tried)  # these two pin down the board exactly
        if key not in self.greedy_wins:
            options = self.promising(left, tried)
            # No options means every letter is showing: already won
            self.greedy_wins[key] = (
                self.follow(self.greedy, left, tried, wrong, options[0]) if options else len(left)
            )
        return self.greedy_wins[key]

    def best(self, left, tried, wrong):
        """How many can we win by thinking ahead? Also records the letter to guess."""
        key = (int(left[0]), tried)
        if key in self.best_wins:
            return self.best_wins[key]
        options = self.promising(left, tried)
        if not options:
            return len(left)
        letter, wins = options[0], self.greedy(left, tried, wrong)
        if wins < len(left):  # plain search already wins them all? Then don't bother
            how = self.best if len(left) <= THINK_HARD_BELOW else self.greedy
            for option in options[:TOP_LETTERS]:
                count = self.follow(how, left, tried, wrong, option)
                if count > wins:
                    letter, wins = option, count
        # Play that letter and plan the boards it leads to
        wins = self.follow(self.best, left, tried, wrong, letter)
        self.best_wins[key] = wins
        self.choice[key] = LETTERS[letter]
        return wins

    def plan(self):
        """Return {(board, letters tried): letter to guess} for every board we could meet."""
        everything = np.arange(len(self.words))
        self.best(everything, 0, 0)
        policy = {}
        for (w, tried), letter in self.choice.items():
            guessed = frozenset(c for i, c in enumerate(LETTERS) if tried >> i & 1)
            pattern = "".join(c if c in guessed else "_" for c in self.words[w])
            policy[pattern, guessed] = letter
        return policy


def plan_for(words):
    sys.setrecursionlimit(10_000)
    return Planner(words).plan()


class LookaheadPlayer:
    def __init__(self, words):
        self.search = SearchPlayer(words)  # takes over if the word isn't in our list
        by_length = defaultdict(list)
        for word in sorted(words):
            by_length[len(word)].append(word)
        self.policy = {}
        with ProcessPoolExecutor() as pool:
            for policy in pool.map(plan_for, by_length.values()):
                self.policy.update(policy)

    def guess(self, pattern, guessed):
        letter = self.policy.get((pattern, frozenset(guessed)))
        return letter or self.search.guess(pattern, guessed)


if __name__ == "__main__":
    compete("Look-ahead search", LookaheadPlayer)
    leaderboard()
