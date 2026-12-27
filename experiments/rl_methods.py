"""How do the RL methods compare, and does RL help a network that's already trained?

Learns from the fit words and scores on validation words, never the test set.

    1. five methods from scratch, with the same network and the same number of games
    2. fine-tuning the best network from approach 4 on the words it was trained on
    3. fine-tuning on words it has never seen. In (2) the network already wins most
       of its practice games, so there are few mistakes to learn from. Here we train
       it on 80% of the words and let RL practise on the other 20%

Run it:  python3 -m experiments.rl_methods
"""

from arena import evaluate, load_words, split_validation
from experiments import log
from players.neural import chosen_networks, trained
from players.rl import FINE_TUNE, FROM_SCRATCH, RLPlayer, answer_key_network, best_kind, fine_tuned

NAME = "rl_methods"


def record(key, player, validation, **extra):
    log.save(NAME, key, {"validation": evaluate(player, validation), "history": player.history, **extra})


if __name__ == "__main__":
    train, _ = load_words()
    fit, validation = split_validation(train)

    # Part 2 first: it's quick, and players.rl needs the sharpness it chooses
    for sharpness in (1.0, 2.0, 4.0):
        key = f"fine-tuned, sharpness {sharpness}"
        if key not in log.load(NAME):
            print(key, flush=True)
            before = evaluate(answer_key_network(fit), validation)
            record(key, fine_tuned(fit, validation, sharpness=sharpness), validation, before=before, sharpness=sharpness)
    tuned = [r for r in log.load(NAME).values() if "sharpness" in r and "held_back" not in r]
    best = max(tuned, key=lambda r: r["validation"]["win_rate"])["sharpness"]
    log.save("rl_choice", "sharpness", best)

    # Part 3
    key = "fine-tuned on held-back words"
    if key not in log.load(NAME):
        print(key, flush=True)
        known, held_back = split_validation(fit, fraction=0.2)
        choice = chosen_networks()[best_kind()]
        start = trained(known, best_kind(), choice["settings"], choice["epochs"])
        before = evaluate(start, validation)
        settings = {**FINE_TUNE, "sharpness": best}
        for label, words in [("same words", known), ("held-back words", held_back)]:
            player = RLPlayer(words, start_from=start.net, validation=validation, **settings)
            record(f"fine-tuned on {label}", player, validation, before=before, sharpness=best, held_back=True)

    # Part 1
    for name, settings in FROM_SCRATCH.items():
        if name not in log.load(NAME):
            print(name, flush=True)
            record(name, RLPlayer(fit, validation=validation, **settings), validation)

    for key, r in log.load(NAME).items():
        before = f" (was {r['before']['win_rate']:.1%})" if "before" in r else ""
        print(f"{key:<40}{r['validation']['win_rate']:.1%}{before}")
