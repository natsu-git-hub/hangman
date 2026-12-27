"""Draw every figure in the README from the saved results. Trains nothing.

Figures whose data doesn't exist yet are skipped.

Run it:  python3 -m experiments.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from arena import HERE, RESULTS_FILE, load_words, split_validation
from experiments import log

OUT = HERE / "visuals" / "figures"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
# One colour per network, the same in every figure
COLOURS = {"CNN": BLUE, "GRU": ORANGE, "Transformer": AQUA, "MLP": YELLOW, "N-gram": INK2}
NETWORK_ORDER = ["CNN", "Transformer", "GRU", "MLP"]
BLUES = LinearSegmentedColormap.from_list("blues", [SURFACE, "#cce3fd", "#84b9f3", "#2a78d6", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def percent(axis):
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def finish(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def runs(**wanted):
    """Architecture runs matching these settings, first seed unless asked otherwise."""
    wanted = {"seed": 0, **wanted}
    flat = [{**r, **r["settings"]} for r in log.load("architectures").values()]
    return [r for r in flat if all(r[k] == v for k, v in wanted.items())]


def dumbbells(ax, rows, left_label, right_label, left_colour=MUTED, right_colour=BLUE):
    """Two dots per row joined by a line. rows: (name, left, right), top to bottom."""
    for y, (_, a, b) in enumerate(reversed(rows)):
        ax.plot([a, b], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter(a, y, s=75, color=left_colour, edgecolor=SURFACE, lw=2, zorder=3, label=left_label if y == 0 else None)
        ax.scatter(b, y, s=75, color=right_colour, edgecolor=SURFACE, lw=2, zorder=3, label=right_label if y == 0 else None)
        for value, other in ((a, b), (b, a)):
            side = -1 if value < other or (value == other and value is a) else 1
            ax.annotate(f"{value:.1%}", (value, y), (side * 9, 0), textcoords="offset points", va="center",
                        ha="right" if side < 0 else "left", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    percent(ax.xaxis)


def leaderboard():
    scores = json.loads(RESULTS_FILE.read_text())
    ranked = sorted(scores, key=lambda n: -scores[n]["unseen"]["win_rate"])
    rows = [(n, scores[n]["unseen"]["win_rate"], scores[n]["knows_all"]["win_rate"]) for n in ranked]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.2))
    dumbbells(ax, rows, "Unseen words (decides the ranking)", "Knows all the words", BLUE, ORANGE)
    ax.set_xlim(-0.1, 1.06)
    ax.set_title("Test win rate for every player", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, fontsize=10, handletextpad=0.2)
    finish(fig, "leaderboard")


def by_length():
    scores = json.loads(RESULTS_FILE.read_text())
    lines = {"Ensemble": AQUA, "Neural network (CNN)": BLUE, "N-gram": ORANGE, "Fixed letter order": MUTED}
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, colour in lines.items():
        data = scores[name]["unseen"]["win_rate_by_length"]
        xs = [int(k) for k in data]
        ax.plot(xs, list(data.values()), color=colour, marker="o", ms=6, mec=SURFACE, mew=1.5, label=name)
    percent(ax.yaxis)
    ax.set(ylim=(0, 1), xlabel="Word length", title="Short words are the hard ones (unseen words)")
    ax.set_xticks(range(3, 13))
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 0.95), fontsize=10)
    finish(fig, "by_length")


def ngram_length():
    data = log.load("ngram_length")
    xs, ys = [int(k) for k in data], [r["win_rate"] for r in data.values()]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(xs, ys, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0%}", (x, y), (0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=INK2)
    percent(ax.yaxis)
    ax.set(ylim=(0, 0.8), xlabel="Longest chunk counted (letters)", title="N-gram: longer chunks help, then level off")
    finish(fig, "ngram_length")


def lookahead():
    scores = json.loads(RESULTS_FILE.read_text())
    fig, ax = plt.subplots(figsize=(8, 3.8))
    rows = []
    for n in scores["Search"]["knows_all"]["win_rate_by_length"]:
        rows.append((f"{n} letters", *(scores[p]["knows_all"]["win_rate_by_length"][n] for p in ("Search", "Look-ahead search"))))
    dumbbells(ax, rows[:6], "Search", "Look-ahead search", MUTED, BLUE)
    ax.set_xlim(0.3, 1.06)
    ax.set_title("Thinking ahead helps on short words (knows all the words)", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, fontsize=10, handletextpad=0.2)
    finish(fig, "lookahead")


def ensemble():
    data = log.load("ensemble")
    xs = sorted(float(k) for k in data)
    ys = [data[str(x)]["win_rate"] for x in xs]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(xs, ys, color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1%}", (x, y), (0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=INK2)
    percent(ax.xaxis), percent(ax.yaxis)
    ax.set(ylim=(0.6, 0.77), xlabel="The n-gram's share of the vote (three networks split the rest)",
           title="Mixing two kinds of player (validation words)")
    finish(fig, "ensemble")


def question():
    found = {(r["kind"], r["question"]): r["validation"]["win_rate"] for r in runs(dropout=0.1, epochs=30)}
    rows = [(k, found[k, "letters"], found[k, "blanks"]) for k in NETWORK_ORDER]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    dumbbells(ax, rows, "“Which letters are hidden?”", "“Which letter is in this blank?”")
    ax.set_title("Same networks, better question (validation words)", pad=30)
    ax.margins(x=0.15)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, fontsize=10, handletextpad=0.2)
    finish(fig, "question")


def learning_curves():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for ax, kind in zip(axes, NETWORK_ORDER):
        history = runs(kind=kind, question="blanks", dropout=0.1, epochs=30)[0]["history"]
        xs = [h["epoch"] for h in history]
        for key, colour, label in (("practised", ORANGE, "Practised words"), ("unseen", BLUE, "Unseen words")):
            ys = [h[key] for h in history]
            ax.plot(xs, ys, color=colour, label=label)
            ax.annotate(f"{ys[-1]:.0%}", (xs[-1], ys[-1]), (4, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set(title=kind, xlabel="Epochs", ylim=(0.2, 1), xlim=(3, 34))
        percent(ax.yaxis)
    axes[0].legend(loc="lower right", fontsize=9.5)
    finish(fig, "learning_curves")


def dropout():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, kind in zip(axes, NETWORK_ORDER):
        found = sorted(runs(kind=kind, question="blanks", epochs=30), key=lambda r: r["dropout"])
        xs = [r["dropout"] for r in found]
        for key, colour, label, above in (("practised", ORANGE, "Practised words", 8), ("unseen", BLUE, "Unseen words", -16)):
            ys = [r["history"][-1][key] for r in found]
            ax.plot(xs, ys, color=colour, marker="o", ms=7, mec=SURFACE, mew=1.5, label=label)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.0%}", (x, y), (0, above), textcoords="offset points", ha="center", fontsize=9, color=INK2)
        ax.set(title=kind, xlabel="Dropout", ylim=(0.3, 1.05), xlim=(-0.05, 0.35), xticks=xs)
        percent(ax.yaxis)
    axes[0].legend(loc="lower left", fontsize=9.5)
    finish(fig, "dropout")


def rl_curves():
    data = log.load("rl_methods")
    colours = {"RL: PPO with hints": AQUA, "RL: PPO": BLUE, "RL: actor-critic": ORANGE, "RL: REINFORCE": YELLOW, "RL: DQN": PINK}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, colour in sorted(colours.items(), key=lambda c: -data[c[0]]["validation"]["win_rate"]):
        history = data[name]["history"]
        ax.plot([h["games"] / 1e6 for h in history], [h["unseen"] for h in history], color=colour,
                label=f"{name[4:]}  ({data[name]['validation']['win_rate']:.0%})")
    network = max(r["validation"]["win_rate"] for r in runs(kind="GRU", question="letters"))
    ax.axhline(network, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.text(0.01, network + 0.012, f"The same kind of GRU, taught with the answer key: {network:.0%}", fontsize=10, color=INK2)
    percent(ax.yaxis)
    ax.set(ylim=(0, 0.75), xlabel="Practice games (millions)", title="Learning only from wins and losses (validation words)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 0.85), fontsize=10)
    finish(fig, "rl_curves")


def fine_tuning():
    data = log.load("rl_methods")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    rows = []
    for key, label in [(f"fine-tuned, sharpness {log.load('rl_choice')['sharpness']}", "All words, RL on the same words"),
                       ("fine-tuned on same words", "80% of words, RL on the same words"),
                       ("fine-tuned on held-back words", "80% of words, RL on the other 20%")]:
        rows.append((label, data[key]["before"]["win_rate"], data[key]["validation"]["win_rate"]))
    dumbbells(ax, rows, "Before RL", "After RL")
    ax.set_xticks([0.55, 0.6, 0.65, 0.7, 0.75])
    ax.set_xlim(0.55, 0.75)  # wide enough that a gain smaller than the noise looks small
    ax.set_title("What RL adds to a trained network (validation words)", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, fontsize=10, handletextpad=0.2)
    finish(fig, "fine_tuning")


def more_words():
    data = log.load("more_words").values()
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in dict.fromkeys(r["player"] for r in data):
        points = [(r["words"], r["validation"]["win_rate"]) for r in data if r["player"] == name]
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=ORANGE if name == "N-gram" else BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5,
                label=name)
        for x, y in zip(xs, ys):
            above = (name == "N-gram") == (x < 20_000)  # the lines cross before the last point
            ax.annotate(f"{y:.0%}", (x, y), (0, 9 if above else -17), textcoords="offset points", ha="center", fontsize=9.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1300, 2600, 6600, 13000, 26000], ["1.3K", "2.6K", "6.6K", "13K", "26.5K"])
    ax.minorticks_off()
    percent(ax.yaxis)
    ax.set(ylim=(0, 0.8), xlabel="Words to learn from (each step is about double)", title="More words keep helping (validation words)")
    ax.legend(loc="lower right")
    finish(fig, "more_words")


def device_speed():
    data = log.load("device_speed")
    names = ["MLP", "GRU", "GRU, packed", "CNN", "CNN, Conv1d", "Transformer"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for y, name in enumerate(reversed(names)):
        for device, colour, shift in (("mps", BLUE, 0.17), ("cpu", MUTED, -0.17)):
            v = data[name][device] / 1000
            ax.barh(y + shift, v, height=0.3, color=colour, label={"mps": "GPU (MPS)", "cpu": "CPU"}[device] if y == 0 else None)
            ax.annotate(f"{v:.0f}K", (v, y + shift), (4, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(names)), list(reversed(names)))
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Boards trained per second (thousands)", title="Training speed on an M4 Pro")
    ax.legend(loc="lower right")
    finish(fig, "device_speed")


def network_eyes():
    """What the best network thinks is in each blank of s___er, and how honest its odds are."""
    from players.games import DEVICE, LETTERS, Table, encode, words_to_tensor
    from players.rl import answer_key_network, best_kind

    train, _ = load_words()
    fit, validation = split_validation(train)
    player = answer_key_network(fit)
    if player.net.question == "blanks":
        board = "s___er"
        tokens, tried = encode([(board, set("ser"))])
        with torch.no_grad():
            grid = player.net.blank_scores(tokens, tried).exp()[0, 1:4].cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 2.3))
        ax.imshow(grid, cmap=BLUES, vmin=0, vmax=max(0.4, grid.max()), aspect="auto")
        for i, j in np.argwhere(grid >= 0.05):
            ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", fontsize=8.5, color="white" if grid[i, j] > 0.25 else INK)
        ax.set_xticks(range(26), LETTERS)
        ax.set_yticks(range(3), ["1st blank", "2nd blank", "3rd blank"])
        ax.grid(False)
        ax.set_title(f"What the {best_kind()} expects in each blank of  s _ _ _ e r")
        finish(fig, "network_eyes")

    # Calibration: when it says 70%, is it right 70% of the time?
    table = Table(words_to_tensor(validation))
    said, right = [], []
    with torch.no_grad():
        while len(table.letters):
            tokens, tried = table.boards()
            chance = player.score_letters(tokens, tried).sigmoid().masked_fill(tried, -1)
            top, pick = chance.max(1)
            said += top.tolist()
            right += table.guess(pick).tolist()
            table.keep(~table.over())
    said, right = np.array(said), np.array(right)
    bins = np.clip((said * 10).astype(int), 0, 9)
    points = [(said[bins == b].mean(), right[bins == b].mean(), (bins == b).sum()) for b in range(10) if (bins == b).sum() >= 30]
    log.save("calibration", "best_network", [[float(a), float(b), int(c)] for a, b, c in points])
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.text(0.36, 0.43, "perfectly honest", rotation=45, color=INK2, fontsize=9.5, rotation_mode="anchor")
    xs, ys, _ = zip(*points)
    ax.plot(xs, ys, color=BLUE, marker="o", ms=8, mec=SURFACE, mew=1.5)
    percent(ax.xaxis), percent(ax.yaxis)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="How sure it said it was", ylabel="How often it was right",
           title=f"Is the {best_kind()} honest?")
    finish(fig, "calibration")


if __name__ == "__main__":
    for draw in (leaderboard, by_length, ngram_length, lookahead, ensemble, question, learning_curves, dropout,
                 rl_curves, fine_tuning, more_words, device_speed, network_eyes):
        try:
            draw()
            print("drew", draw.__name__)
        except (KeyError, IndexError, FileNotFoundError, ValueError) as missing:
            print("skipped", draw.__name__, "-", type(missing).__name__, missing)
