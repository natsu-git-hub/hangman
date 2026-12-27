"""Is one player really better than another, or was it lucky with the words?

The ± on the leaderboard treats each player as if it had its own random words. But
everyone plays the same words, so we can compare them word by word, which is a much
sharper test. Words that both win or both lose tell us nothing about who's better,
so only the words where they disagree count.

Run it:  python3 -m experiments.paired
"""

import csv
import math

from arena import games_file


def results(name, column):
    with open(games_file(name)) as f:
        return [int(row[column]) for row in csv.DictReader(f)]


def compare(a, b, column="unseen_won"):
    """How far ahead of b is a? Returns (lead, margin, only a won, only b won)."""
    pairs = list(zip(results(a, column), results(b, column)))
    only_a = sum(x > y for x, y in pairs)
    only_b = sum(x < y for x, y in pairs)
    n = len(pairs)
    lead = (only_a - only_b) / n
    margin = 1.96 * math.sqrt((only_a + only_b) / n - lead**2) / math.sqrt(n)
    return lead, margin, only_a, only_b


def verdict(lead, margin):
    return "too close to call" if abs(lead) <= margin else ("ahead" if lead > 0 else "behind")


if __name__ == "__main__":
    import json

    from arena import RESULTS_FILE

    scores = json.loads(RESULTS_FILE.read_text())
    ranked = [n for n in sorted(scores, key=lambda n: -scores[n]["unseen"]["win_rate"]) if games_file(n).exists()]
    print("Unseen words: each player against the next one down")
    for a, b in zip(ranked, ranked[1:]):
        lead, margin, only_a, only_b = compare(a, b)
        print(f"  {a:<28} vs {b:<28} {lead:+.1%} ±{margin:.1%}  ({only_a} v {only_b})  {verdict(lead, margin)}")
    print("\nKnows all the words: everyone against Search")
    for a in sorted(ranked, key=lambda n: -scores[n]["knows_all"]["win_rate"]):
        if a != "Search":
            lead, margin, only_a, only_b = compare(a, "Search", "knows_all_won")
            print(f"  {a:<28} {lead:+.1%} ±{margin:.1%}  ({only_a} v {only_b})  {verdict(lead, margin)}")
