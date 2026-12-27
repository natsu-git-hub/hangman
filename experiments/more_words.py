"""Would a longer word list help? Train on part of the list and watch the score climb.

If the curve is still rising at 100%, more words would probably help further.

Run it:  python3 -m experiments.more_words
"""

import random

from arena import evaluate, load_words, split_validation
from experiments import log
from players.neural import NeuralPlayer, chosen_networks
from players.ngram import NgramPlayer
from players.rl import best_kind

NAME = "more_words"
SHARES = (0.05, 0.1, 0.25, 0.5, 1.0)

if __name__ == "__main__":
    train, _ = load_words()
    fit, validation = split_validation(train)
    shuffled = random.Random(0).sample(fit, len(fit))
    kind = best_kind()
    settings = chosen_networks()[kind]["settings"]
    for share in SHARES:
        words = sorted(shuffled[: int(share * len(shuffled))])
        # Fewer words means fewer practice games per epoch, so add epochs to make up for
        # it (up to a point: past 4x, a small list is only memorised harder)
        epochs = int(30 * min(4, 1 / share))
        builders = {"N-gram": lambda: NgramPlayer(words, 6), kind: lambda: NeuralPlayer(words, kind, settings, epochs)}
        for name, make in builders.items():
            key = f"{name} {share}"
            if key not in log.load(NAME):
                result = evaluate(make(), validation)
                log.save(NAME, key, {"player": name, "words": len(words), "validation": result})
            print(f"{key:<20}{log.load(NAME)[key]['validation']['win_rate']:.1%}", flush=True)
