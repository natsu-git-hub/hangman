"""Approach 5: reinforcement learning. No answer key: the player only finds out
whether it won or lost, and must work out for itself which guesses helped.

Five ways to learn from that, from simplest to most involved:

    reinforce     Won more than usual? Make every guess in that game more likely.
    actor-critic  A critic forecasts the chance of winning from each board, and each
                  guess is judged by whether things went better than forecast.
    ppo           Actor-critic that learns several times from each batch of games,
                  with a limit on how far one batch can change the player.
    ppo-hints     PPO, but half the reward comes from letters found along the way.
    dqn           No actor. Learn "chance of winning if I guess this letter" for
                  all 26 letters, then take the best one.

All five can start from nothing. PPO can also start from a network that was
trained with the answer key (approach 4), which is called fine-tuning.

Run it:  python3 -m players.rl
"""

import copy
import time

import torch
from torch import nn

from arena import LIVES, compete, evaluate, leaderboard
from experiments import log
from players.games import DEVICE, LETTERS, Table, encode, free_memory, play_all, words_to_tensor
from players.networks import NO, build
from players.neural import chosen_networks, trained

GAMES_PER_UPDATE = 512
UPDATES = 2000  # so every from-scratch method gets the same 1 million games
MIX = 0.9  # how much a guess is judged on later results rather than just the next board
CHECK_EVERY = 100  # updates between progress checks
SCRATCH_NETWORK = ("GRU", {"size": 256, "dropout": 0.0, "question": "letters"})


class ActorCriticNet(nn.Module):
    """The actor is a network from approach 4. The critic is a small extra head."""

    def __init__(self, actor, critic_shares_reader, sharpness=1.0):
        super().__init__()
        self.actor = actor
        self.critic_shares_reader = critic_shares_reader
        self.sharpness = sharpness  # higher = samples its favourite letters more often
        size = actor.size
        self.critic = nn.Sequential(nn.Linear(2 * size + 26, size), nn.ReLU(), nn.Linear(size, 1))

    def letter_scores(self, tokens, tried):
        return (self.sharpness * self.actor(tokens, tried)).masked_fill(tried, NO)

    def both(self, tokens, tried):
        """Actor's scores and critic's forecast, reading the board only once if possible."""
        if self.critic_shares_reader and self.actor.question == "letters":
            summary = self.actor.summary(tokens, tried)
            scores = (self.sharpness * self.actor.decide(summary)).masked_fill(tried, NO)
            return scores, self.critic(summary).squeeze(1)
        return self.letter_scores(tokens, tried), self.value(tokens, tried)

    def value(self, tokens, tried):
        """The critic's forecast, as log-odds of winning."""
        if self.critic_shares_reader:
            return self.critic(self.actor.summary(tokens, tried)).squeeze(1)
        with torch.no_grad():  # the critic may look at the reader but not change it
            summary = self.actor.summary(tokens, tried)
        return self.critic(summary).squeeze(1)


@torch.no_grad()
def play_games(choose, letters, hints=False):
    """Play one game per row. Returns one entry per turn, stacked as turns x games.

    live marks real turns: games end at different times, so later rows have gaps.
    """
    table = Table(letters)
    distinct = table.contains.sum(1).float()
    won = torch.zeros(len(letters), dtype=torch.bool, device=letters.device)
    turns = []
    while True:
        live = ~won & (table.wrong < LIVES)
        if not live.any():
            break
        tokens, tried = table.boards()
        picks = choose(tokens, tried)
        before = table.wrong
        right = table.guess(picks)
        # Games that are over keep guessing, but nothing they do counts. Without the
        # "live &", a player who lost and then finished the word would be called a winner
        table.wrong = torch.where(live, table.wrong, before)
        won_now = live & table.won()
        won |= won_now
        reward = won_now.float()
        if hints:  # half for winning, half shared between the letters of the word
            reward = 0.5 * reward + 0.5 * (right & live).float() / distinct
        turns.append((tokens, tried, picks, reward, live))
    names = ("tokens", "tried", "picks", "reward", "live")
    games = {name: torch.stack(column) for name, column in zip(names, zip(*turns))}
    games["won"] = won
    return games


def sample(scores):
    """Pick letters at random, following the actor's probabilities."""
    noise = -torch.log(-torch.log(torch.rand_like(scores).clamp(1e-9, 1 - 1e-7)))
    return (scores + noise).argmax(1)


def judge(reward, live, forecast):
    """Work backwards from the end of each game to get a target for every guess."""
    targets = torch.zeros_like(reward)
    later = torch.zeros_like(reward[0])
    for turn in range(len(reward) - 1, -1, -1):
        last = turn == len(reward) - 1
        next_live = torch.zeros_like(live[0]) if last else live[turn + 1]
        next_forecast = later if last else forecast[turn + 1]
        future = (1 - MIX) * next_forecast + MIX * later
        targets[turn] = reward[turn] + torch.where(next_live, future, torch.zeros_like(future))
        later = targets[turn]
    return targets


class RLPlayer:
    def __init__(self, words, method, updates=UPDATES, learning_rate=1e-3, curiosity=0.01, start_from=None,
                 sharpness=1.0, critic_warmup=0, validation=None, seed=0):
        torch.manual_seed(seed)
        self.method = method
        self.letters = words_to_tensor(words)
        self.curiosity = curiosity
        if start_from is None:
            kind, settings = SCRATCH_NETWORK
            actor = build(kind, **settings)
        else:
            actor = copy.deepcopy(start_from)
        self.net = ActorCriticNet(actor, critic_shares_reader=start_from is None, sharpness=sharpness).to(DEVICE)
        self.net.eval()  # no dropout: the player that learns is the player that plays
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate, eps=1e-5)
        self.usual = torch.tensor(0.0, device=DEVICE)  # REINFORCE's idea of a normal result
        self.history = []
        if method == "dqn":
            self.memory = Memory()
            self.slow_net = copy.deepcopy(self.net)
        started = time.time()
        recent = []

        for self.update in range(1, updates + 1):
            self.progress = self.update / updates
            if self.update % 20 == 0:
                free_memory()
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate * (1 - 0.9 * self.progress)
            batch = self.letters[torch.randint(len(self.letters), (GAMES_PER_UPDATE,), device=DEVICE)]
            games = play_games(self.explore, batch, hints=method == "ppo-hints")
            recent.append(games["won"].float().mean())
            if method == "reinforce":
                self.learn_reinforce(games)
            elif method == "dqn":
                self.learn_dqn(games)
            else:
                # During warm-up only the critic learns, so it isn't guessing when the actor starts
                self.learn_actor_critic(games, train_actor=self.update > critic_warmup)

            if validation and (self.update % CHECK_EVERY == 0 or self.update == 1):
                self.history.append({
                    "games": self.update * GAMES_PER_UPDATE,
                    "seconds": time.time() - started,
                    "exploring": torch.stack(recent).mean().item(),
                    "unseen": evaluate(self, validation)["win_rate"],
                })
                recent = []
                h = self.history[-1]
                print(f"    update {self.update:>5} ({h['seconds']:.0f}s): exploring {h['exploring']:.1%}, "
                      f"best guesses on unseen {h['unseen']:.1%}", flush=True)
        if method == "dqn":
            del self.memory, self.slow_net

    def explore(self, tokens, tried):
        """How it guesses while learning: with some randomness, to find things out."""
        scores = self.net.letter_scores(tokens, tried)
        if self.method != "dqn":
            return sample(scores)
        # DQN: usually the best letter, sometimes any letter at all
        chance = max(0.05, 1 - 3 * self.progress)
        anything = sample(torch.zeros_like(scores).masked_fill(tried, NO))
        return torch.where(torch.rand(len(scores), device=DEVICE) < chance, anything, scores.argmax(1))

    def step(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimizer.step()

    def learn_reinforce(self, games):
        live = games["live"]
        tokens, tried, picks = (games[k][live] for k in ("tokens", "tried", "picks"))
        result = games["won"].float().expand(live.shape)[live]  # every guess gets the game's result
        self.usual = 0.95 * self.usual + 0.05 * games["won"].float().mean()
        log_chance = self.net.letter_scores(tokens, tried).log_softmax(1)
        chosen = log_chance.gather(1, picks.unsqueeze(1)).squeeze(1)
        spread = -(log_chance.exp() * log_chance).sum(1).mean()
        self.step(-(chosen * (result - self.usual)).mean() - self.curiosity * spread)

    def learn_actor_critic(self, games, train_actor):
        live = games["live"]
        tokens, tried, picks = (games[k][live] for k in ("tokens", "tried", "picks"))
        with torch.no_grad():
            forecast = torch.zeros_like(games["reward"])
            scores, value = self.net.both(tokens, tried)
            forecast[live] = value.sigmoid()
            targets = judge(games["reward"], live, forecast)[live]
            advantage = targets - forecast[live]  # better or worse than expected?
            old = scores.log_softmax(1).gather(1, picks.unsqueeze(1)).squeeze(1)

        ppo = self.method != "actor-critic"
        if ppo:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        for _ in range(4 if ppo else 1):
            pieces = torch.randperm(len(picks), device=DEVICE).split(2048) if ppo else [slice(None)]
            for piece in pieces:
                if not train_actor:
                    value = self.net.value(tokens[piece], tried[piece])
                    self.step(nn.functional.binary_cross_entropy_with_logits(value, targets[piece]))
                    continue
                scores, value = self.net.both(tokens[piece], tried[piece])
                critic_loss = nn.functional.binary_cross_entropy_with_logits(value, targets[piece])
                log_chance = scores.log_softmax(1)
                chosen = log_chance.gather(1, picks[piece].unsqueeze(1)).squeeze(1)
                spread = -(log_chance.exp() * log_chance).sum(1).mean()
                if ppo:
                    # How much more likely is this guess now than when it was made? Past 20%
                    # either way there's no further reward for changing it
                    ratio = (chosen - old[piece]).exp()
                    gain = torch.minimum(ratio * advantage[piece], ratio.clamp(0.8, 1.2) * advantage[piece])
                else:
                    gain = chosen * advantage[piece]
                self.step(critic_loss - gain.mean() - self.curiosity * spread)

    def learn_dqn(self, games):
        self.memory.add(games)
        for _ in range(8):
            tokens, tried, picks, reward, more, next_tokens, next_tried = self.memory.sample(1024)
            with torch.no_grad():
                # The live network picks the next letter and a slow-moving copy rates it.
                # Using one network for both makes it believe its own lucky overestimates
                best = self.net.letter_scores(next_tokens, next_tried).argmax(1, keepdim=True)
                future = self.slow_net.letter_scores(next_tokens, next_tried).gather(1, best).squeeze(1).sigmoid()
                target = reward + more * future
            guess = self.net.letter_scores(tokens, tried).gather(1, picks.unsqueeze(1)).squeeze(1)
            self.step(nn.functional.binary_cross_entropy_with_logits(guess, target))
        with torch.no_grad():
            for slow, live in zip(self.slow_net.parameters(), self.net.parameters()):
                slow.lerp_(live, 0.02)

    def score_letters(self, tokens, tried):
        return self.net.letter_scores(tokens, tried)

    def play_all(self, words):
        return play_all(self.score_letters, words)

    @torch.no_grad()
    def guess(self, pattern, guessed):
        return LETTERS[self.score_letters(*encode([(pattern, guessed)])).argmax().item()]


class Memory:
    """DQN's scrapbook of past turns. It learns from random pages, not just the latest."""

    SIZE = 400_000

    def __init__(self):
        self.columns, self.next, self.count = None, 0, 0

    def add(self, games):
        live = games["live"]
        after = torch.cat([live[1:], torch.zeros_like(live[:1])])  # is there another turn?
        following = [torch.cat([games[k][1:], games[k][-1:]])[live] for k in ("tokens", "tried")]
        new = [games["tokens"][live], games["tried"][live], games["picks"][live], games["reward"][live],
               after[live].float(), *following]
        if self.columns is None:
            self.columns = [torch.zeros(self.SIZE, *c.shape[1:], dtype=c.dtype, device=DEVICE) for c in new]
        slots = (self.next + torch.arange(len(new[0]), device=DEVICE)) % self.SIZE
        for column, values in zip(self.columns, new):
            column[slots] = values
        self.next = (self.next + len(slots)) % self.SIZE
        self.count = min(self.SIZE, self.count + len(slots))

    def sample(self, n):
        rows = torch.randint(self.count, (n,), device=DEVICE)
        return [column[rows] for column in self.columns]


# name on the leaderboard -> settings. Tried out in experiments/rl_methods.py
FROM_SCRATCH = {
    "RL: REINFORCE": {"method": "reinforce", "learning_rate": 1e-3, "curiosity": 0.01},
    "RL: actor-critic": {"method": "actor-critic", "learning_rate": 1e-3, "curiosity": 0.01},
    "RL: PPO": {"method": "ppo", "learning_rate": 5e-4, "curiosity": 0.01},
    "RL: PPO with hints": {"method": "ppo-hints", "learning_rate": 5e-4, "curiosity": 0.01},
    "RL: DQN": {"method": "dqn", "learning_rate": 5e-4},
}

# Starting from a trained network: small steps, and it samples its favourites more often
FINE_TUNE = {"method": "ppo", "updates": 400, "learning_rate": 5e-5, "curiosity": 0.0, "critic_warmup": 50}


def best_kind():
    choices = chosen_networks()
    return max(choices, key=lambda kind: choices[kind]["validation"])


def answer_key_network(words):
    """The best network from approach 4, trained on these words with the answer key."""
    kind = best_kind()
    choice = chosen_networks()[kind]
    return trained(words, kind, choice["settings"], choice["epochs"])


def fine_tuned(words, validation=None, **changes):
    return RLPlayer(words, start_from=answer_key_network(words).net, validation=validation, **{**FINE_TUNE, **changes})


if __name__ == "__main__":
    sharpness = log.load("rl_choice")["sharpness"]  # chosen in experiments/rl_methods.py
    compete(f"RL: fine-tuned {best_kind()}", lambda words: fine_tuned(words, sharpness=sharpness))
    for name, settings in FROM_SCRATCH.items():
        compete(name, lambda words: RLPlayer(words, **settings))
    leaderboard()
