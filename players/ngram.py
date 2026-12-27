"""Approach 2: n-grams. Learn which letters fill a gap, given the letters
around it, by counting short chunks of the training words.

Run it:  python3 -m players.ngram
"""

from collections import Counter, defaultdict

from arena import compete, evaluate, leaderboard, load_words, play, split_validation
from experiments import log

MAX_N_OPTIONS = range(1, 9)
GROWTH = 2  # each extra letter of chunk length doubles a chunk's voting power


class NgramPlayer:
    def __init__(self, words, max_n):
        self.max_n = max_n
        # self.gaps["ni_e"] = Counter({"p": 12, "n": 5, ...}) says how often
        # each letter filled that gap in training
        self.gaps = defaultdict(Counter)
        for word in words:
            padded = f"^{word}$"  # ^ and $ mark the word's start and end
            for n in range(1, max_n + 1):
                for start in range(len(padded) - n + 1):
                    chunk = padded[start : start + n]
                    for i, letter in enumerate(chunk):
                        if letter not in "^$":
                            self.gaps[chunk[:i] + "_" + chunk[i + 1 :]][letter] += 1

    def chunks_around(self, padded, blank):
        """Every chunk containing this blank, and no other blank."""
        for n in range(1, self.max_n + 1):
            for start in range(max(0, blank - n + 1), min(blank, len(padded) - n) + 1):
                chunk = padded[start : start + n]
                if chunk.count("_") == 1:
                    yield n, chunk

    def blank_scores(self, padded, blank, guessed):
        """Score letters for one blank: a weighted vote among its chunks."""
        votes = Counter()
        total_weight = 0
        for n, chunk in self.chunks_around(padded, blank):
            options = {c: k for c, k in self.gaps.get(chunk, {}).items() if c not in guessed}
            if options:
                weight = GROWTH**n  # longer chunks are more specific, so they count more
                total_weight += weight
                seen = sum(options.values())
                for letter, count in options.items():
                    votes[letter] += weight * count / seen
        return {letter: vote / total_weight for letter, vote in votes.items()}

    def letter_scores(self, pattern, guessed):
        """Add up the scores across all blanks; each blank gets an equal say."""
        padded = f"^{pattern}$"
        totals = Counter()
        for blank, c in enumerate(padded):
            if c == "_":
                totals.update(self.blank_scores(padded, blank, guessed))
        return totals

    def guess(self, pattern, guessed):
        scores = self.letter_scores(pattern, guessed)
        return max(sorted(scores), key=scores.get)


def choose_max_n(train):
    """Pick the longest chunk size using validation words, never the test set."""
    fit, validation = split_validation(train)
    print(f"Choosing chunk size: learn from {len(fit)} words, try on {len(validation)}")
    scores = {}
    for max_n in MAX_N_OPTIONS:
        result = evaluate(NgramPlayer(fit, max_n), validation)
        scores[max_n] = result["win_rate"]
        log.save("ngram_length", str(max_n), result)
        print(f"  up to {max_n}-letter chunks: {result['win_rate']:.1%} ±{result['margin']:.1%}")
    return max(scores, key=scores.get)


def show_game(word, player):
    won, wrong, history = play(word, player)
    print(f"\nSecret word: {word}")
    for pattern, letter in history:
        print(f"  {pattern:<14}guess {letter}   {'yes' if letter in word else 'NO'}")
    print(f"  {'WON' if won else 'LOST'} with {wrong} wrong guesses")


def explain_blank(pattern, guessed, player):
    """Show the chunks around the first blank and what each one votes for."""
    padded = f"^{pattern}$"
    print(f"\nInside the player's head at {pattern} (tried: {''.join(sorted(guessed))})")
    for n, chunk in player.chunks_around(padded, padded.index("_")):
        options = Counter({c: k for c, k in player.gaps.get(chunk, {}).items() if c not in guessed})
        top = ", ".join(f"{c} {k}" for c, k in options.most_common(4))
        print(f"  {chunk:<10}{top}")
    top = player.letter_scores(pattern, guessed).most_common(4)
    print("  Final: " + ", ".join(f"{c} {score:.2f}" for c, score in top))


if __name__ == "__main__":
    train, test = load_words()
    best = choose_max_n(train)
    print(f"Best: up to {best}-letter chunks\n")

    compete("N-gram", lambda words: NgramPlayer(words, best))
    leaderboard()

    player = NgramPlayer(train, best)
    show_game("sniper", player)
    explain_blank("sni_er", frozenset("sedrtin"), player)
