"""Which network reads a board best, and with which settings?

Trains on the fit words and scores on validation words, never the test set. Four rounds:
    1. every network, with both ways of asking the question
    2. how much dropout (randomly hiding signals, to discourage memorising)
    3. twice as much training
    4. the best network again with other random seeds, to see how much is luck
Then it writes the best settings for each network to results/chosen_networks.json.

Run it:  python3 -m experiments.architectures
"""

import json
import time

from arena import evaluate, load_words, split_validation
from experiments import log
from players.networks import NETWORKS, count_weights
from players.neural import CHOSEN_FILE, NeuralPlayer, model_file, save_network

NAME = "architectures"
# The transformer is the slowest to train, so it gets a narrower network
SIZES = {"MLP": 256, "CNN": 256, "GRU": 256, "Transformer": 128}


def run(fit, validation, kind, question, dropout=0.1, epochs=30, seed=0):
    size = SIZES[kind]
    key = f"{kind} {question} size{size} dropout{dropout} epochs{epochs} seed{seed}"
    done = log.load(NAME)
    if key not in done:
        print(key, flush=True)
        started = time.time()
        settings = {"size": size, "dropout": dropout, "question": question}
        player = NeuralPlayer(fit, kind, settings, epochs, validation, seed)
        save_network(player, model_file(fit, kind, settings, epochs, seed))
        log.save(NAME, key, {
            "kind": kind, "settings": settings, "epochs": epochs, "seed": seed,
            "weights": count_weights(player.net),
            "minutes": (time.time() - started) / 60,
            "validation": evaluate(player, validation),
            "history": player.history,
        })
    return log.load(NAME)[key]


def choose():
    """For each network, the run with the best validation score (first seed only)."""
    best = {}
    for r in log.load(NAME).values():
        if r["seed"] == 0:
            score = r["validation"]["win_rate"]
            if r["kind"] not in best or score > best[r["kind"]]["validation"]:
                best[r["kind"]] = {"settings": r["settings"], "epochs": r["epochs"], "validation": score}
    CHOSEN_FILE.write_text(json.dumps(best, indent=1))
    return best


if __name__ == "__main__":
    train, _ = load_words()
    fit, validation = split_validation(train)

    # Round 1: network x question
    for question in ("letters", "blanks"):
        for kind in NETWORKS:
            run(fit, validation, kind, question)

    # Round 2: dropout.
    for dropout in (0.0, 0.3):
        for kind in NETWORKS:
            run(fit, validation, kind, "blanks", dropout=dropout)

    # Round 3: more training, at each network's best question and dropout so far
    for kind, choice in choose().items():
        settings = choice["settings"]
        run(fit, validation, kind, settings["question"], settings["dropout"], epochs=60)

    # Round 4: same settings, different luck. These runs never decide the winner
    best = choose()
    kind = max(best, key=lambda k: best[k]["validation"])
    settings = best[kind]["settings"]
    for seed in (1, 2):
        run(fit, validation, kind, settings["question"], settings["dropout"], best[kind]["epochs"], seed)

    for kind, choice in choose().items():
        print(kind, choice)
