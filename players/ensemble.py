"""Approach 6: ask everyone. Average the opinions of several players.

Different players make different mistakes. Where one is wrong, the others often
aren't, so the average can beat every member.

Run it:  python3 -m players.ensemble
"""

import torch

from arena import compete, evaluate, leaderboard, load_words, split_validation
from experiments import log
from players.games import BLANK, DEVICE, LETTERS, PADDING, encode, play_all
from players.neural import chosen_networks, trained
from players.ngram import NgramPlayer

MEMBERS = ("CNN", "GRU", "Transformer")
NGRAM_SHARES = (0.0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0)  # how much of the vote the n-gram gets


def to_strings(tokens, tried):
    """Tensors back to the (pattern, guessed) pairs the n-gram player reads."""
    for row, letters in zip(tokens.tolist(), tried.tolist()):
        pattern = "".join("_" if t == BLANK else LETTERS[t - 2] for t in row if t != PADDING)
        yield pattern, {c for c, used in zip(LETTERS, letters) if used}


class EnsemblePlayer:
    def __init__(self, words, ngram_share):
        self.ngram_share = ngram_share
        choices = chosen_networks()
        self.networks = [trained(words, k, choices[k]["settings"], choices[k]["epochs"]) for k in MEMBERS]
        self.ngram = NgramPlayer(words, 6)

    def score_letters(self, tokens, tried):
        """Average chance that each letter is hidden, over all the members."""
        votes = torch.stack([p.score_letters(tokens, tried).sigmoid() for p in self.networks]).mean(0)
        if self.ngram_share == 0:
            return votes
        rows = []
        for pattern, guessed in to_strings(tokens, tried):
            scores = self.ngram.letter_scores(pattern, guessed)
            rows.append([min(1.0, scores[c]) for c in LETTERS])
        return (1 - self.ngram_share) * votes + self.ngram_share * torch.tensor(rows, device=DEVICE)

    def play_all(self, words):
        return play_all(self.score_letters, words)

    @torch.no_grad()
    def guess(self, pattern, guessed):
        tokens, tried = encode([(pattern, guessed)])
        return LETTERS[self.score_letters(tokens, tried).masked_fill(tried, -1).argmax().item()]


def choose_ngram_share(train):
    """Pick the n-gram's share of the vote on validation words, never the test set."""
    fit, validation = split_validation(train)
    for share in NGRAM_SHARES:
        result = evaluate(EnsemblePlayer(fit, share), validation)
        log.save("ensemble", str(share), result)
        print(f"  n-gram gets {share:.0%} of the vote: {result['win_rate']:.1%} ±{result['margin']:.1%}", flush=True)
    return max(NGRAM_SHARES, key=lambda s: log.load("ensemble")[str(s)]["win_rate"])


if __name__ == "__main__":
    train, _ = load_words()
    share = choose_ngram_share(train)
    print(f"Best: {share:.0%}\n", flush=True)
    compete("Ensemble", lambda words: EnsemblePlayer(words, share))
    leaderboard()
