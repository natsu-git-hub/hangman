"""Approach 4: deep learning. A neural network reads the raw board and learns its
own clues. No chunks, no hand-made features: just the letters on the board and
the letters tried.

The networks themselves (MLP, CNN, GRU, transformer) are in networks.py. This file
trains them. Choosing their settings happens in experiments/architectures.py.

Run it:  python3 -m players.neural
"""

import json
import time

import torch
from torch import nn

from arena import HERE, compete, evaluate, leaderboard, load_words, play
from players.games import BLANK, DEVICE, LETTERS, Table, encode, free_memory, play_all, words_to_tensor
from players.networks import build

EPOCHS = 30
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
CHECK_EVERY = 5  # epochs between progress checks
MODELS_DIR = HERE / "results" / "models"
CHOSEN_FILE = HERE / "results" / "chosen_networks.json"  # written by experiments.architectures


@torch.no_grad()
def practice_games(net, letters, noise, common):
    """Play a game per word, returning (tokens, tried, answers, words) for every board met.

    Each guess is random (common letters more often) with probability noise, and
    otherwise the network's own pick, so it practises on boards it will really meet.
    """
    net.eval()
    table = Table(letters)
    seen = []
    while len(table.letters):
        tokens, tried = table.boards()
        seen.append((tokens.to(torch.int8), tried, table.hidden(), table.letters.to(torch.int8)))
        own = net(tokens, tried).masked_fill(tried, float("-inf")).argmax(1)
        chances = common.expand(len(tokens), 26).masked_fill(tried, 0)
        explore = torch.multinomial(chances, 1).squeeze(1)
        table.guess(torch.where(torch.rand(len(tokens), device=tokens.device) < noise, explore, own))
        table.keep(~table.over())
    return [torch.cat(column) for column in zip(*seen)]


def loss_on(net, tokens, tried, answers, words):
    if net.question == "letters":
        # 26 yes/no questions. Only untried letters count.
        scores = net(tokens, tried)
        losses = nn.functional.binary_cross_entropy_with_logits(scores, answers.float(), reduction="none")
        return (losses * ~tried).sum() / (~tried).sum()
    # One multiple-choice question per blank: which letter is here?
    is_blank = tokens == BLANK
    log_chance = net.blank_scores(tokens, tried)
    right_letter = log_chance.gather(2, words.clamp(min=0).unsqueeze(2)).squeeze(2)
    return -(right_letter * is_blank).sum() / is_blank.sum()


class NeuralPlayer:
    def __init__(self, words, kind, settings, epochs=EPOCHS, validation=None, seed=0):
        torch.manual_seed(seed)
        self.kind, self.settings = kind, settings
        self.net = build(kind, **settings).to(DEVICE)
        self.history = []
        letters = words_to_tensor(words)
        common = Table(letters).contains.float().sum(0)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(epochs, 1))
        started = time.time()

        for epoch in range(1, epochs + 1):
            noise = max(0.2, 1 - epoch / (epochs / 2))  # guess randomly less often over time
            boards = practice_games(self.net, letters, noise, common)
            free_memory()

            self.net.train()
            total = torch.zeros((), device=DEVICE)
            for batch in torch.randperm(len(boards[0]), device=DEVICE).split(BATCH_SIZE):
                tokens, tried, answers, secret = (column[batch] for column in boards)
                loss = loss_on(self.net, tokens.long(), tried, answers, secret.long())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                total += loss.detach() * len(batch)
            schedule.step()

            if validation and (epoch % CHECK_EVERY == 0 or epoch == epochs):
                self.history.append({
                    "epoch": epoch,
                    "seconds": time.time() - started,
                    "loss": total.item() / len(boards[0]),
                    "unseen": evaluate(self, validation)["win_rate"],
                    "practised": evaluate(self, words[:: max(1, len(words) // len(validation))])["win_rate"],
                })
                h = self.history[-1]
                print(f"    epoch {epoch:>3} ({h['seconds']:.0f}s): loss {h['loss']:.3f}, "
                      f"unseen {h['unseen']:.1%}, practised {h['practised']:.1%}", flush=True)
        self.net.eval()

    def score_letters(self, tokens, tried):
        return self.net(tokens, tried)

    def play_all(self, words):
        self.net.eval()
        return play_all(self.score_letters, words)

    @torch.no_grad()
    def guess(self, pattern, guessed):
        self.net.eval()
        tokens, tried = encode([(pattern, guessed)])
        return LETTERS[self.score_letters(tokens, tried).masked_fill(tried, float("-inf")).argmax().item()]


def model_file(words, kind, settings, epochs, seed=0):
    label = "_".join(f"{k}{v}" for k, v in sorted(settings.items()))
    return MODELS_DIR / f"{kind}_{label}_{epochs}epochs_{len(words)}words_seed{seed}.pt"


def save_network(player, path):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(player.net.state_dict(), path)


def trained(words, kind, settings, epochs=EPOCHS, seed=0):
    """Train a player on these words, or reload it if it's already been saved."""
    path = model_file(words, kind, settings, epochs, seed)
    if path.exists():
        player = NeuralPlayer(words, kind, settings, epochs=0)
        player.net.load_state_dict(torch.load(path, map_location=DEVICE))
        return player
    player = NeuralPlayer(words, kind, settings, epochs, seed=seed)
    save_network(player, path)
    return player


def chosen_networks():
    """The settings that did best on validation words, for each kind of network."""
    return json.loads(CHOSEN_FILE.read_text())


if __name__ == "__main__":
    train, test = load_words()
    for kind, choice in chosen_networks().items():
        print(f"{kind}: {choice}", flush=True)
        player = compete(
            f"Neural network ({kind})",
            lambda words: trained(words, kind, choice["settings"], choice["epochs"]),
        )
        won, wrong, history = play("sniper", player)
        print("  sniper: " + " ".join(f"{p}:{c}" for p, c in history), "WON" if won else "LOST", flush=True)
    leaderboard()
