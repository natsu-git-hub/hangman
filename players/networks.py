"""The networks: four ways to read a hangman board.

Every network has the same three parts:

    look up     each position's token, its place in the word, and the letters tried
    read        this is where the four differ (see each class)
    decide      turn what was read into one score per letter

There are two ways to decide, called the "question":

    "letters"   Look at the whole board and answer 26 yes/no questions:
                "is an a still hidden? is a b still hidden? ..."
    "blanks"    Go to each blank and ask "which letter is here?", then combine
                the blanks. It's the same puzzle as a fill-in-the-gap exercise, and
                it's how language models like BERT are trained.
"""

import torch
from torch import nn

from players.games import BLANK, BOARD_SIZE

NO = -1e4  # a score so low that the letter is never chosen


class HangmanNet(nn.Module):
    def __init__(self, size, dropout, question):
        super().__init__()
        self.size, self.question = size, question
        self.token = nn.Embedding(28, size, padding_idx=0)
        self.place = nn.Embedding(BOARD_SIZE, size)
        self.tried = nn.Linear(26, size)
        self.dropout = nn.Dropout(dropout)
        if question == "letters":
            self.decide = nn.Sequential(
                nn.Linear(2 * size + 26, size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(size, 26)
            )
        else:
            self.decide = nn.Linear(size, 26)

    def look_up(self, tokens, tried):
        places = torch.arange(BOARD_SIZE, device=tokens.device)
        x = self.token(tokens) + self.place(places) + self.tried(tried.float()).unsqueeze(1)
        return self.dropout(x * (tokens > 0).unsqueeze(2))

    def read(self, x, real):
        """Return one vector per position. real marks positions inside the word."""
        raise NotImplementedError

    def summary(self, tokens, tried):
        """Squash the whole board into one vector: the average and the strongest signals."""
        real = (tokens > 0).unsqueeze(2)
        x = self.dropout(self.read(self.look_up(tokens, tried), real))
        average = (x * real).sum(1) / real.sum(1)
        strongest = x.masked_fill(~real, NO).max(1).values
        return torch.cat([average, strongest, tried.float()], dim=1)

    def blank_scores(self, tokens, tried):
        """For each position, a log-probability for every letter it could be."""
        real = (tokens > 0).unsqueeze(2)
        x = self.dropout(self.read(self.look_up(tokens, tried), real))
        # A blank can't be a letter we've tried, so rule those out
        return self.decide(x).masked_fill(tried.unsqueeze(1), NO).log_softmax(2)

    def forward(self, tokens, tried):
        """One score per letter: the log-odds that it's still hidden somewhere."""
        if self.question == "letters":
            return self.decide(self.summary(tokens, tried))
        # P(letter is hidden) = 1 - P(it's in none of the blanks)
        chance = self.blank_scores(tokens, tried).exp().clamp(max=1 - 1e-6)
        log_absent = (torch.log1p(-chance) * (tokens == BLANK).unsqueeze(2)).sum(1).clamp(max=-1e-6)
        return torch.log(-torch.expm1(log_absent)) - log_absent


class MLP(HangmanNet):
    """A plain network. All 12 positions are laid end to end and wired to everything.

    It has no idea that positions 3 and 4 are neighbours, or that "ing" means the
    same thing at position 3 as at position 6. It must learn each case separately.
    """

    def __init__(self, size=256, dropout=0.0, question="letters", layers=3):
        super().__init__(size, dropout, question)
        wide = 4 * size
        parts = [nn.Linear(BOARD_SIZE * size, wide), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(layers - 1):
            parts += [nn.Linear(wide, wide), nn.ReLU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*parts, nn.Linear(wide, BOARD_SIZE * size))

    def read(self, x, real):
        return self.body(x.flatten(1)).view(-1, BOARD_SIZE, self.size)


class CNNBlock(nn.Module):
    """One sliding window, 3 letters wide.

    This is what nn.Conv1d(size, size, kernel_size=3) computes. Writing it as "glue
    each position to its two neighbours, then one linear layer" gives the same sums
    and ran 1.7 times as fast on a Mac GPU.
    """

    def __init__(self, size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.window = nn.Linear(3 * size, size)
        self.mix = nn.Linear(size, size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, real):
        y = nn.functional.pad(self.norm(x), (0, 0, 1, 1))  # an empty slot at each end
        y = torch.cat([y[:, :-2], y[:, 1:-1], y[:, 2:]], dim=2)  # left, self, right
        y = self.mix(nn.functional.gelu(self.window(y)))
        return (x + self.dropout(y)) * real  # keep the old signal and add to it


class CNN(HangmanNet):
    """Slides a 3-letter window along the word, using the same weights everywhere.

    Think of it as an n-gram that learns which chunks matter. Each layer sees one
    letter further on both sides, so 5 layers cover 11 letters around a blank.
    """

    def __init__(self, size=256, dropout=0.0, question="letters", layers=5):
        super().__init__(size, dropout, question)
        self.blocks = nn.ModuleList(CNNBlock(size, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(size)

    def read(self, x, real):
        for block in self.blocks:
            x = block(x, real)
        return self.norm(x)


class GRU(HangmanNet):
    """Reads one position at a time, in both directions, keeping a running memory.

    We don't use PyTorch's pack_padded_sequence to skip the padding: on a Mac GPU it
    made training 1.2 to 4 times slower in our tests. Blanked-out padding does the job.
    """

    def __init__(self, size=256, dropout=0.0, question="letters", layers=2):
        super().__init__(size, dropout, question)
        self.reader = nn.GRU(
            size, size // 2, num_layers=layers, bidirectional=True, batch_first=True, dropout=dropout
        )

    def read(self, x, real):
        return self.reader(x)[0]


class Transformer(HangmanNet):
    """Every position looks directly at every other one and decides which to listen to.

    Distance doesn't matter to it, so it has to learn from the place embeddings
    that neighbours are usually the most useful.
    """

    def __init__(self, size=256, dropout=0.0, question="letters", layers=4, heads=8):
        super().__init__(size, dropout, question)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                size, heads, 2 * size, dropout, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(size)

    def read(self, x, real):
        padding = ~real.squeeze(2)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=padding)
        return self.norm(x)


NETWORKS = {"MLP": MLP, "CNN": CNN, "GRU": GRU, "Transformer": Transformer}


def build(kind, **settings):
    return NETWORKS[kind](**settings)


def count_weights(net):
    return sum(p.numel() for p in net.parameters())
