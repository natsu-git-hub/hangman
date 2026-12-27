"""Hangman on the GPU: play thousands of games side by side as tensors.

arena.play() handles one game at a time, using strings. That's easy to read but slow,
and most of a neural player's training time went on it. Here every game is a row
in a table, so one operation moves every game forward together.

The rules are the same as in arena.py. Run this file to check that:

    python3 -m players.games
"""

import os
import string

import torch

from arena import LIVES

LETTERS = string.ascii_lowercase
BOARD_SIZE = 12  # the longest word in our list
# Each board position becomes one token: 0 = padding, 1 = blank, 2-27 = a to z
PADDING, BLANK = 0, 1


def pick_device():
    if os.environ.get("HANGMAN_DEVICE"):
        return torch.device(os.environ["HANGMAN_DEVICE"])
    if torch.backends.mps.is_available():
        return torch.device("mps")  # the GPU in Apple chips
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = pick_device()


def free_memory():
    """Hand unused GPU memory back to the Mac.

    PyTorch keeps old blocks in case it needs one that size again. Our batches keep
    changing size as games finish, so the pile grew to 8 GB while only 0.05 GB was in
    use, and the whole computer slowed down.
    """
    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def words_to_tensor(words):
    """One row per word, one column per position: 0-25 for a letter, -1 past the end."""
    rows = [[LETTERS.index(c) for c in w] + [-1] * (BOARD_SIZE - len(w)) for w in words]
    return torch.tensor(rows, device=DEVICE)


class Table:
    """A table of games in progress, one row per word."""

    def __init__(self, letters):
        self.letters = letters  # the secret words, as numbers
        rows = len(letters)
        # contains[g, c]: is letter c in game g's word? (column 26 catches the padding)
        contains = torch.zeros(rows, 27, dtype=torch.bool, device=letters.device)
        contains.scatter_(1, torch.where(letters < 0, 26, letters), True)
        self.contains = contains[:, :26]
        self.tried = torch.zeros(rows, 26, dtype=torch.bool, device=letters.device)
        self.wrong = torch.zeros(rows, dtype=torch.long, device=letters.device)

    def boards(self):
        """What a player may see: the board tokens and the letters tried."""
        real = self.letters >= 0
        showing = self.tried.gather(1, self.letters.clamp(min=0)) & real
        tokens = torch.where(showing, self.letters + 2, torch.where(real, BLANK, PADDING))
        return tokens, self.tried

    def hidden(self):
        """The answer key: letters in the word that aren't showing yet."""
        return self.contains & ~self.tried

    def guess(self, picks):
        """Every game makes its guess. Returns True where the guess was right."""
        column = picks.unsqueeze(1)
        right = self.contains.gather(1, column).squeeze(1)
        self.tried = self.tried.scatter(1, column, True)
        self.wrong = self.wrong + (~right).long()
        return right

    def won(self):
        return ~self.hidden().any(dim=1)

    def over(self):
        return self.won() | (self.wrong >= LIVES)

    def keep(self, rows):
        """Drop finished games, so we don't waste work on them."""
        self.letters, self.contains = self.letters[rows], self.contains[rows]
        self.tried, self.wrong = self.tried[rows], self.wrong[rows]


@torch.no_grad()
def play_all(score_letters, words, batch=8192):
    """Play each word once, always taking the top-scoring letter.

    score_letters(tokens, tried) returns one row of 26 scores per board.
    Returns two lists: won, and number of wrong guesses.
    """
    won, wrong = [], []
    for start in range(0, len(words), batch):
        table = Table(words_to_tensor(words[start : start + batch]))
        final_won = torch.zeros(len(table.letters), dtype=torch.bool, device=DEVICE)
        final_wrong = torch.zeros(len(table.letters), dtype=torch.long, device=DEVICE)
        row = torch.arange(len(table.letters), device=DEVICE)  # where each live game reports back
        while len(row):
            tokens, tried = table.boards()
            scores = score_letters(tokens, tried).masked_fill(tried, float("-inf"))
            table.guess(scores.argmax(dim=1))
            over = table.over()
            final_won[row[over]] = table.won()[over]
            final_wrong[row[over]] = table.wrong[over]
            table.keep(~over)
            row = row[~over]
        won += final_won.tolist()
        wrong += final_wrong.tolist()
    return won, wrong


def encode(boards):
    """Turn (pattern, guessed) pairs, as used by arena.play, into tensors."""
    tokens = [
        [BLANK if c == "_" else LETTERS.index(c) + 2 for c in pattern] + [PADDING] * (BOARD_SIZE - len(pattern))
        for pattern, _ in boards
    ]
    tried = [[c in guessed for c in LETTERS] for _, guessed in boards]
    return torch.tensor(tokens, device=DEVICE), torch.tensor(tried, device=DEVICE)


if __name__ == "__main__":
    from arena import load_words, play

    # A made-up player whose choice depends on every part of the board. If the two
    # engines ever showed it different boards, its games would come out differently.
    torch.manual_seed(0)
    by_token = torch.randn(BOARD_SIZE * 28, 26, device=DEVICE)
    by_tried = torch.randn(26, 26, device=DEVICE)

    def scores(tokens, tried):
        one_hot = torch.nn.functional.one_hot(tokens, 28).float().flatten(1)
        return one_hot @ by_token + tried.float() @ by_tried

    class Checker:
        def guess(self, pattern, guessed):
            tokens, tried = encode([(pattern, guessed)])
            return LETTERS[scores(tokens, tried).masked_fill(tried, float("-inf")).argmax().item()]

    words = load_words()[1][::5]
    slow = [play(word, Checker())[:2] for word in words]
    fast = list(zip(*play_all(scores, words)))
    assert slow == fast, "the two engines disagree"
    print(f"Both engines agree on all {len(words)} games ({sum(w for w, _ in fast)} wins), on {DEVICE}")
