"""Fill visuals/reading_the_board.html with real numbers from the trained networks.

Run it after experiments.architectures:  python3 -m experiments.explainer_data
"""

import json
import re

import torch

from arena import HERE, load_words, play, split_validation
from players.games import BLANK, LETTERS, encode
from players.neural import chosen_networks, trained

PAGE = HERE / "visuals" / "reading_the_board.html"
GAMES = ("sniper", "blushing", "lifeboat", "monkey", "embassy")  # words to play, all unseen
BOARDS = (("s___er", "ser"), ("_r_tt__g", "rtge"), ("_un__in_", "uine"), ("__o_e", "oeat"))


@torch.no_grad()
def turns(player, word):
    _, _, history = play(word, player)
    out, guessed = [], set()
    for pattern, letter in history:
        tokens, tried = encode([(pattern, guessed)])
        grid = player.net.blank_scores(tokens, tried).exp()[0]
        blanks = [i for i, c in enumerate(pattern) if c == "_"]
        out.append({
            "board": pattern, "guess": letter, "wrong": sorted(guessed - set(word)),
            "blanks": {i: [round(x, 3) for x in grid[i].tolist()] for i in blanks},
            "hidden": [round(x, 3) for x in player.score_letters(tokens, tried).sigmoid()[0].tolist()],
        })
        guessed.add(letter)
    return out


@torch.no_grad()
def listening(net, pattern, guessed):
    """For each blank: how much does its answer change if we cover up another letter?

    0 = not at all, 1 = a completely different answer.
    """
    tokens, tried = encode([(pattern, set(guessed))])
    normal = net.blank_scores(tokens, tried).exp()[0]
    table = {}
    for i, c in enumerate(pattern):
        if c == "_":
            table[i] = []
            for j, other in enumerate(pattern):
                covered = tokens.clone()
                covered[0, j] = BLANK
                changed = net.blank_scores(covered, tried).exp()[0]
                shift = 0 if other == "_" else 0.5 * (changed[i] - normal[i]).abs().sum().item()
                table[i].append(round(shift, 3))
    return table


if __name__ == "__main__":
    train, _ = load_words()
    fit, _ = split_validation(train)
    choices = chosen_networks()
    players = {k: trained(fit, k, c["settings"], c["epochs"]) for k, c in choices.items()}
    data = {
        "letters": LETTERS,
        "games": {w: {"practised": w in fit, "turns": turns(players["CNN"], w)} for w in GAMES},
        "listening": {p: {k: listening(players[k].net, p, g) for k in ("MLP", "CNN", "GRU", "Transformer")} for p, g in BOARDS},
    }
    for w, g in data["games"].items():
        print(w, "practised" if g["practised"] else "unseen", " ".join(t["board"] + ":" + t["guess"] for t in g["turns"]))
    for p, nets in data["listening"].items():
        print(p, nets)
    if PAGE.exists():
        line = "const DATA=" + json.dumps(data, separators=(",", ":")) + ";"
        PAGE.write_text(re.sub(r"const DATA=.*;", lambda _: line, PAGE.read_text(), count=1))
