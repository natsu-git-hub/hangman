# Hangman: comparing different approaches

Can a program get good at hangman, and which way of building it works best?

This project builds several players, from simple search to deep learning and
reinforcement learning, and has them all play the same game on the same words. It's
also a learning project, so this file explains the ideas as well as the results.

**The short answer:** the best player is a team. Three neural networks and a simple
chunk counter vote on every guess, and together they win 75.0% of games on words they've
never seen. The best single player is a CNN, at about 70% (the plain one and a version
fine-tuned with reinforcement learning tie). Counting chunks gets 66.3% with no training
at all. Reinforcement learning, which learns only from wins and losses, reaches 49.4%
from nothing, and adds nothing we can measure to a network that's already trained.

![Test win rate for every player](visuals/figures/leaderboard.png)


## The results

Each player tries to guess 7,367 test words, losing on its 6th wrong guess.

| Player | Unseen words | Avg wrong guesses | Unseen, no relatives | Knows all the words | Gap (points) |
|---|---|---|---|---|---|
| Ensemble | **75.0%** ±1.0 | 3.31 | 48.3% ±3.2 | 86.6% ±0.8 | 11.7 |
| RL: fine-tuned CNN | 70.5% ±1.0 | 3.60 | 42.9% ±3.2 | 86.2% ±0.8 | 15.7 |
| Neural network (CNN) | 70.1% ±1.0 | 3.57 | 44.0% ±3.2 | 88.2% ±0.7 | 18.1 |
| Neural network (GRU) | 68.2% ±1.1 | 3.65 | 42.6% ±3.2 | 85.2% ±0.8 | 17.0 |
| Neural network (Transformer) | 67.5% ±1.1 | 3.70 | 44.5% ±3.2 | 80.4% ±0.9 | 12.9 |
| N-gram | 66.3% ±1.1 | 3.86 | 42.1% ±3.2 | 75.8% ±1.0 | 9.5 |
| GRU, first version (CPU) | 64.5% ±1.1 | 3.82 | 36.2% ±3.1 | 84.6% ±0.8 | 20.1 |
| Logistic regression | 64.3% ±1.1 | 3.82 | 41.3% ±3.2 | 72.6% ±1.0 | 8.3 |
| Neural network (MLP) | 63.9% ±1.1 | 3.86 | 29.0% ±2.9 | 89.4% ±0.7 | 25.5 |
| RL: DQN | 49.4% ±1.1 | 4.61 | 34.2% ±3.0 | 56.1% ±1.1 | 6.7 |
| RL: PPO with hints | 46.5% ±1.1 | 4.77 | 32.3% ±3.0 | 52.5% ±1.1 | 6.0 |
| RL: PPO | 41.7% ±1.1 | 4.92 | 26.4% ±2.8 | 43.7% ±1.1 | 1.9 |
| RL: actor-critic | 38.3% ±1.1 | 5.01 | 29.5% ±2.9 | 40.9% ±1.1 | 2.6 |
| RL: REINFORCE | 34.5% ±1.1 | 5.11 | 25.5% ±2.8 | 37.6% ±1.1 | 3.1 |
| Search | 14.6% ±0.8 | 5.66 | 10.3% ±2.0 | 92.2% ±0.6 | 77.7 |
| Look-ahead search | 14.4% ±0.8 | 5.67 | 9.9% ±1.9 | **93.1%** ±0.6 | 78.7 |
| Fixed letter order | 13.6% ±0.8 | 5.72 | 10.6% ±2.0 | 13.6% ±0.8 | 0.0 |
| Random letters | 0.2% ±0.1 | 5.99 | 0.6% ±0.5 | 0.2% ±0.1 | 0.0 |

What the columns mean:

- **Unseen words:** the player never learned from these words. This decides the
  winner, because it shows whether a player learned English or just a word list.
- **Avg wrong guesses:** on unseen words. Lower is better.
- **Unseen, no relatives:** a harder test, using only the 932 test words with no
  close relative in training. "Sniper" doesn't count, because training has
  "snipe". The rule for spotting relatives is rough.
- **Knows all the words:** the player is allowed to learn from the test words too.
- **Gap:** "knows all" minus "unseen". A big gap means it relies on memory.
- **±** is the margin of error, from which words happened to be in the test.

"GRU, first version" is the network this project had before it moved to a GPU. Its
score is kept so you can see what the later changes added.

**We had an open question:** can any approach beat the memoriser's 92.2% when it
knows all the words? Yes, narrowly. Search that thinks ahead gets 93.1%. Nothing
that learns gets there, because the networks never memorise the list perfectly.

**Short words are the hard ones.** A 12-letter word gives you plenty of clues and
many letters to hit. A 3-letter word gives you almost nothing. Even the ensemble
wins only 14% of unseen 3-letter words, against 97% of 12-letter ones.

![Win rate by word length](visuals/figures/by_length.png)


## Setup

You need Python 3.12 or newer. We used 3.13.

    git clone https://github.com/natsu-git-hub/hangman.git
    cd hangman
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

The networks train on a Mac's GPU through PyTorch's MPS backend, or on an NVIDIA GPU
if you have one. With neither, they fall back to the CPU, which works but is slower.
You don't have to change any code. To force one, set `HANGMAN_DEVICE=cpu`. We've only
run it on a Mac.

These are the versions we used: numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1,
joblib 1.6.0, torch 2.16.0, matplotlib 3.11.2.


## Reproducing the results

One command runs everything in the right order:

    sh run_all.sh

It took about 7 hours 40 minutes on an M4 Pro MacBook with 24 GB of memory. It's safe
to stop and start again, because the experiments skip anything that's already finished.

**This repo comes with our results,** so a fresh clone counts those experiments as finished
and only trains the networks it needs for the final scores. To redo everything from
nothing, delete `results/experiments/` and `results/models/` first. The trained networks
aren't included because they take up 268 MB. They're saved in `results/models/` as you
train them.

You can also run one step at a time, from the `hangman` folder. Each `players`
command adds its scores to `results/results.json`, and each experiment saves its
numbers in `results/experiments/`. The networks' numbers inside
`visuals/reading_the_board.html` come from `python3 -m experiments.explainer_data`, which
`run_all.sh` doesn't run.

| Command | What it does | Time* |
|---|---|---|
| `python3 -m players.games` | Checks that the fast GPU games follow the same rules | under 1 min |
| `python3 -m players.search` | Random, fixed order and search | under 1 min |
| `python3 -m players.lookahead` | Search that thinks ahead | under 1 min |
| `python3 -m players.ngram` | N-gram player | under 1 min |
| `python3 -m experiments.architectures` | Trains 22 networks to choose their settings | 1 h 47 min |
| `python3 -m players.neural` | Final scores for the MLP, CNN, GRU and transformer | 1 h 11 min |
| `python3 -m players.ensemble` | Chooses the voting shares, then scores the ensemble | 1 min |
| `python3 -m experiments.rl_methods` | Compares RL methods and tests fine-tuning | 1 h 40 min |
| `python3 -m players.rl` | Final scores for all six RL players | 2 h 14 min |
| `python3 -m experiments.more_words` | How much a longer word list helps | 22 min |
| `python3 -m experiments.device_speed` | CPU against GPU | under 1 min |
| `python3 -m players.logistic` | Logistic regression | 16 min |
| `python3 -m experiments.feature_sets` | Few features vs many (prints only, saves nothing) | 6 min |
| `python3 -m experiments.paired` | Compares players word by word | under 1 min |
| `python3 -m experiments.figures` | Draws every figure from the saved results | under 1 min |

*On the same M4 Pro. Logistic regression needs the most memory, so it runs last and
on its own. The ensemble is quick because it reuses networks that are already trained.

The order matters in a few places. `experiments.architectures` chooses the settings
that `players.neural` uses, the ensemble and the fine-tuned player start from those
networks, and `experiments.rl_methods` chooses a setting for `players.rl`.

To see the leaderboard at any time:

    python3 -c "from arena import leaderboard; leaderboard()"

Everything uses fixed random seeds, so search, look-ahead and the n-gram reproduce
exactly. The networks may differ slightly on another machine or library version. We
saw about 0.2 points between random seeds for the CNN.


## How the project is organised

    hangman/
    ├── arena.py            game rules, word split, scoring and leaderboard
    ├── run_all.sh          runs every step in order
    ├── players/            one file per approach
    │   ├── search.py       random, fixed order and search
    │   ├── lookahead.py    search that thinks ahead
    │   ├── ngram.py
    │   ├── logistic.py
    │   ├── networks.py     the MLP, CNN, GRU and transformer
    │   ├── neural.py       trains and scores them
    │   ├── ensemble.py     networks and n-gram voting together
    │   ├── rl.py           five RL methods, plus fine-tuning
    │   └── games.py        plays thousands of games at once on the GPU
    ├── experiments/        side experiments, and figures.py, which draws the figures
    ├── visuals/            two interactive explainers (open in a browser) and figures/
    ├── data/               words.txt, its copyright notice and the script that built it
    └── results/            scores, experiment numbers and every game played

To add a new player, write a class with a `guess(pattern, guessed)` method that
returns a letter. For example, `pattern` could be `"_a__a_"` and `guessed` could
be `{"a", "e"}`. Then pass it to `compete()` from `arena.py`. Players never see
the secret word.


## How we keep the test fair

The 36,835 words are split once, always the same way:

| Group | Words | Used for |
|---|---|---|
| Fit | 26,522 | Learning |
| Validation | 2,946 | Choosing settings (a practice exam) |
| Test | 7,367 | The final score only |

Fit and validation together make up the 29,468 training words. If we chose
settings using the test words, the score would flatter us, so we don't. Players learn
from the fit words while we choose settings, then from all the training words for
their final test score.

Some fixed settings, such as logistic regression's penalty strength, came from
earlier tests on validation words that the scripts don't rerun.

**Is one player really better, or was it lucky?** The ± on the leaderboard is about 1
point, so two players 1 point apart look tied. There's a sharper test. Everyone
plays the same words, so we can go word by word and look only at the words where two
players disagree. If the CNN wins 708 words that the GRU loses, and the GRU wins 566
that the CNN loses, that's a real lead. This is a **paired comparison**
(`experiments/paired.py`):

| Compared on unseen words | Lead (points) | Only the first won | Only the second won | Verdict |
|---|---|---|---|---|
| Ensemble vs fine-tuned CNN | +4.4 ±0.9 | 748 | 423 | ahead |
| Fine-tuned CNN vs CNN | +0.4 ±0.9 | 551 | 520 | too close to call |
| CNN vs GRU | +1.9 ±0.9 | 708 | 566 | ahead |
| GRU vs transformer | +0.7 ±1.0 | 664 | 616 | too close to call |
| Transformer vs n-gram | +1.2 ±1.1 | 928 | 838 | ahead, just |
| N-gram vs logistic regression | +2.1 ±1.1 | 875 | 723 | ahead |
| Logistic regression vs MLP | +0.4 ±1.1 | 926 | 899 | too close to call |

**Was the training itself lucky?** A network starts from random numbers, so training
it twice gives two different players. We trained the best CNN with three random
seeds and got 67.6%, 67.7% and 67.5% on validation words. We only checked this for the
CNN, so treat differences of a point or so between other networks with care.


## What we've learned

### 1. Search: 14.6%

Keep the dictionary words that still fit the board, then guess the letter found in
the most of them.

- It's excellent when the answer is in its list (92.2%), and nearly useless when
  it isn't. It can only look up whole words, so it has learned nothing about English.
- On unseen words it ran out of matching words in 84% of games, usually after
  about 2 wrong guesses.
- It only just beats **fixed letter order**, which ignores the board and always
  guesses `e s i a r n t o l d ...`, the letters ranked by how many training words
  contain them.

### 2. Thinking ahead: 93.1% when it knows the words

Search is **greedy**: it takes the letter most likely to be right now. But the goal is
to win the game, and those aren't always the same thing.

Take the board `_e_t`, where nine words fit and a second wrong guess loses. The
likeliest letter is `a`, which is in five of them (beat, feat, heat, meat, peat). But
guessing `a` leads to only 3 wins, because you're then left choosing between five words
that look the same. The letter `p` is in only three words, yet guessing it leads to 5
wins, because its answer splits the words better. `players/lookahead.py` plays out each
promising letter to the end of the game, counts how many words it would go on to win,
and picks the best. This is **planning**.

![Greedy against look-ahead by word length](visuals/figures/lookahead.png)

- It gains 0.9 points when it knows all the words: it wins 196 words that search loses,
  and loses 130 that search wins.
- The help is on short words, where many words fit the same board. With the full word
  list, it lifts 4-letter words from 53.0% to 56.4%. By 11 letters, plain search already
  wins every game.
- The figure uses test words only, and just 101 of those have 3 letters, so the dip there is
  probably luck. Over every 3-letter word in the list, look-ahead wins more (47.5% against
  43.3%).
- On unseen words it's no help (14.4%). The answer isn't in the list it plans with.

You can try this board yourself in part 3 of
[`visuals/reading_the_board.html`](visuals/reading_the_board.html). GitHub only shows the
code of that page, so open it from your own copy.

### 3. N-grams: 66.3%

New words are still made of familiar chunks, so count short chunks instead of whole
words. The chunk `q_` was filled by `u` 430 times out of 430. Every chunk around a
blank votes, and each extra letter doubles a chunk's vote.

![N-gram score by chunk length](visuals/figures/ngram_length.png)

- Longer chunks help a lot, then level off around 5 to 6 letters.
- Its weakness is that it only uses chunks with a single blank. In `s___er`, the
  middle blank gets no useful context.
- 87% of test words have a close relative in training, which helps all learning
  players. That's why the "no relatives" score of 42.1% is the more honest test.

### 4. Logistic regression: 64.3%

Describe each board as a long checklist of clues, and give each letter a scorecard
of points per clue. The model learns the points by practising on made-up games.

- **Feature engineering** is picking those clues by hand. We use chunks (which can
  now hold several blanks), length, blank positions, wrong letters and whether a
  vowel is showing.
- The input size stays fixed, however long the word is. Each clue has one slot,
  set to 1 if it's on the board and 0 if not.
- "Learned" didn't automatically mean "better": it narrowly lost to the n-gram.
  Each clue only adds its own points, so clues can't combine. More practice was
  still improving it when we stopped.

**More features or fewer?** Results on validation words, at 8 practice games per word:

| Feature set | Slots | Unseen | Practised | Gap (points) |
|---|---|---|---|---|
| No letters at all | 61 | 20.0% | 18.9% | −1.0 |
| Letter at each position | 355 | 25.8% | 27.5% | 1.8 |
| Chunks up to 2 characters | 117 | 29.6% | 30.2% | 0.7 |
| Chunks up to 3 characters | 1,658 | 42.4% | 43.0% | 0.6 |
| Chunks up to 4 characters | 18,553 | 52.0% | 60.1% | 8.1 |
| Chunks up to 6 characters | 270,880 | 59.0% | 69.4% | 10.4 |
| Chunks up to 6, rare ones removed | 35,614 | 55.7% | 64.5% | 8.8 |

The biggest set memorises the most (**overfitting**), yet still wins on new words.
So a gap isn't bad in itself; what matters is the unseen score. Good clues also
beat a low slot count.

### 5. Deep learning: 70.1%

A neural network reads the raw letters and builds its own clues, so we don't have
to write any. The first version here was a **bidirectional GRU**. Choosing its memory
size on validation words gave:

| Memory size | Unseen | Practised | Gap (points) |
|---|---|---|---|
| 64 | 57.0% | 71.2% | 14.2 |
| 128 | 61.1% | 85.1% | 24.0 |

That was below the n-gram's 65.6% on the same words. Asking a better question and trying
other kinds of network got us past it.

**Ask a better question.** The first GRU looked at the whole board and answered 26
yes/no questions: is there an `a` hidden, is there a `b` hidden, and so on. Instead, we
can go to each blank and ask "which letter is here?". That's a fill-in-the-gap
exercise, and it's how language models like BERT are trained. It teaches more per
board, because the network is told where each letter goes as well as whether it's there.

To pick a guess, we combine the blanks. If `n` has a 50% chance in one blank and 20% in
another, the chance it's in neither is 0.5 × 0.8 = 0.4, so the chance it's hidden
somewhere is 60%. This treats the blanks as independent, which isn't quite true but
works well.

![The same networks with each question](visuals/figures/question.png)

All four networks improved, by 1.6 to 4.2 points, with nothing else changed.

**Try other networks.** They differ in how one position gets to hear about the others:

| Network | How it reads the board | Weights | Validation | Test |
|---|---|---|---|---|
| **MLP** | Lays all 12 positions end to end and wires everything to everything | 8.4M | 59.2% | 63.9% |
| **GRU** | Reads one position at a time, in both directions, keeping a running memory | 0.6M | 65.3% | 68.2% |
| **Transformer** | Every position looks at every other and learns which to listen to | 0.5M | 64.9% | 67.5% |
| **CNN** | Slides a 3-letter window along the word; 5 layers let each blank see 5 letters either way | 1.3M | 67.6% | 70.1% |

- **The CNN wins** because its shape suits the problem. It uses the same weights at
  every position, so once it learns `_ng` it knows it everywhere. You can think of it as
  an n-gram that learns which chunks matter and can handle several blanks at once.
- **The MLP has the most weights and does worst.** It doesn't know that positions 3 and 4
  are neighbours, so it must learn `ing` separately for every place it can appear. It
  has the biggest gap (25.5 points) and only 29.0% on words with no relatives.
- **The transformer isn't a fair fight.** It was the slowest to train, so we gave it a
  narrower network (128 instead of 256). It was still improving with more training, so it
  might catch up with a larger one. It has the smallest gap of the four.
- The GRU and transformer are too close to call on the test words.

Test scores are higher than validation scores partly because the final players learn from
more words: 29,468 instead of 26,522.

**What does it see?** Here is the board the n-gram struggles with. The CNN has an opinion
about every blank, including the middle one. It never trained on "sniper".

![The CNN's expectations for each blank of s___er](visuals/figures/network_eyes.png)

`visuals/reading_the_board.html` lets you step through whole games like this, and shows
which letters each blank listens to. With its 5-letter reach, the CNN can miss something
further away: on `_r_tt__g`, covering up the final `g` changes its view of the first
blank by exactly nothing.

**Overfitting, up close.** As training goes on, the score on practised words keeps
climbing while the score on unseen words flattens out. The space between the lines is
memorising.

![Learning curves for four networks](visuals/figures/learning_curves.png)

**Dropout** is the usual cure. It hides a random share of the network's signals during
training so it can't lean on any one of them. It did reduce memorising every time, but it
didn't reliably help on unseen words:

![Dropout against win rate](visuals/figures/dropout.png)

A little (0.1) helped the MLP and transformer, none was best for the CNN and GRU, and 0.3
was too much for the CNN, GRU and transformer. This is the same lesson as the feature
table above: a smaller gap isn't the goal.

**Twice as much training** (60 epochs instead of 30) helped the GRU (63.7% to 65.3%) and
the transformer (62.3% to 64.9%), made little difference to the MLP (58.6% to 59.2%), and
hurt the CNN (67.6% to 65.8%). Each network keeps the setting that
did best on validation words.

**Is it honest?** When a network says it's 70% sure, is it right 70% of the time? That's
called **calibration**, and you check it by grouping guesses by how sure it said it was:

![Calibration of the CNN](visuals/figures/calibration.png)

The CNN is overconfident. When it says about 97%, it's right 88% of the time, and when it
says about 85%, it's right 71%. It learned from words it could partly memorise, so it
expects new words to be as easy. Being overconfident doesn't cost it much here, because a
guess only depends on which letter comes first, and the more confident guesses are still
right more often.

### 6. The ensemble: 75.0%

Different players make different mistakes, so ask all of them and average their answers.
Averaging just the three best networks took the validation score from 67.6% to 70.4%.
Then we added the n-gram, which scores lower than any of the three on the test words:

![Win rate by the n-gram's share of the vote](visuals/figures/ensemble.png)

Giving it half the vote was best, at 73.6%. The networks were all trained the same way on
the same words, so they tend to be wrong together. The n-gram works in a completely
different way, and a weaker player with different mistakes can help a team more than
a strong one that agrees with everybody.

On the test words the ensemble beats the CNN by 4.8 points, and it has the best score on
words with no relatives too (48.3%).

### 7. Reinforcement learning: 49.4% from nothing

Instead of learning from an answer key, the player learns from wins and losses. Its
question changes from "which letter is most likely hidden?" to "which guess gives
me the best chance of winning?". It could learn things the others can't, such as the
planning in section 2, but it gets much less information per game.

We tried five methods. Each one fixes a problem with an earlier one, so they're easiest to
understand in this order:

- **REINFORCE** is the simplest. If a game was won, make every guess in it a bit more
  likely, and if it was lost, a bit less. The trouble is that a good guess in a lost game
  gets blamed along with the bad ones.
- **Actor-critic** adds a second part, the critic, which forecasts the chance of winning
  from each board. Now each guess is judged by whether things went better or worse than
  forecast. [`visuals/actor_critic.html`](visuals/actor_critic.html) shows this step by
  step.
- **PPO** wants to learn several times from each batch of games, to waste less. But the
  games were played by the old version of the player, so learning too hard from them goes
  wrong. PPO puts a limit on how far one batch can change any guess.
- **PPO with hints** gives half the reward for winning and half for letters found along the
  way. Waiting until the end for a single yes or no is slow, and this gives feedback on
  every guess. It's called **reward shaping**. The risk is that the player learns to
  collect hints at the cost of winning.
- **DQN** has no actor. It learns to predict the chance of winning after each of the 26
  letters, then takes the best one. It also keeps a memory of 400,000 past turns and keeps
  relearning from them, where the others throw each batch away.

Each one started from nothing, used the same kind of GRU and played about 1 million games:

![Learning curves for five RL methods](visuals/figures/rl_curves.png)

| Method | Unseen words (test) |
|---|---|
| DQN | 49.4% |
| PPO with hints | 46.5% |
| PPO | 41.7% |
| Actor-critic | 38.3% |
| REINFORCE | 34.5% |

- **Each method beat the one before it in that list,** and the paired comparison calls
  every gap in this table a real lead. That covers luck with the words. We trained each
  method once, so it doesn't cover luck in training.
- **Hints were worth 4.7 points** over plain PPO, and the player didn't sacrifice wins
  to collect them.
- **DQN came first,** probably because it reuses its old games so much. Early on it was
  among the slowest, since it starts by guessing almost at random.
- **All of them are far behind the answer key.** The same kind of GRU, taught with the
  answers, got 61.2% on validation words from about 0.8 million games. The best RL
  method got 46.6% there from 1 million. The answer key says which letters were hidden
  on every board. A win or a loss is one yes or no for the whole game.
- **They barely memorise.** Plain PPO's gap is 1.9 points, against 18.1 for the CNN.
  They were still learning the basics when we stopped.

The earlier from-scratch run in this project, stopped at 600 updates, had reached 19.2%.
Here the actor-critic was at 26.7% after 600 updates and 39.1% after 2,000.

**Check results that look too good.** While moving RL to the GPU, we saw one player winning
far more than it should. Games that were already lost kept guessing until the word was
complete, then got counted as wins. The learning code was fine and the scorekeeping was
wrong, so check the scorekeeping first.

### 8. Fine-tuning with RL: no clear gain

Starting from nothing is hard, so why not start from the trained CNN and let RL improve it?
This is **fine-tuning**, and it's how chatbots are trained too: first learn from examples,
then improve with rewards.

Two things matter here. We let the critic practise alone for the first 50 updates, because
bad forecasts would push a good player in the wrong direction. We also used much smaller
steps, to limit how much it forgets.

On the test words it went from 70.1% to 70.5%. That looks like progress, but the paired
comparison says it's too close to call (551 words against 520). When it knew all the words,
it got worse, from 88.2% to 86.2%, and that drop is real. So it still forgot some of the
words it had memorised.

**Why didn't it help?** Our guess was that it had too few mistakes to learn from, since the
CNN already wins most games on words it trained on. So we tested that. We trained a CNN on
80% of the words, then let RL practise either on the same words or on the 20% it had never
seen:

![What RL adds to a trained network](visuals/figures/fine_tuning.png)

Both gained about 1 point, less than the margin of error on these words (about ±1.7), and
fresh words were no better than familiar ones. So our guess wasn't supported. Another
possibility is that there's little left to gain this way. In section 2, planning
added only 0.9 points even when it knew every word.

### 9. More words help, and the CNN needs them more

![Win rate by number of words learned from](visuals/figures/more_words.png)

With few words, counting chunks beats deep learning easily: 41.3% against 31.1% on 1,326
words. The CNN only overtakes with the full list. Going from half the words to all of them
gave the CNN 11.3 points and the n-gram 5.3, and neither line has levelled off.

So with little data, start with the simple method. (The CNN practised longer on the
smaller lists to make up for having fewer words, but not enough to match the full amount
on the two smallest.)


## What we learned about using a Mac's GPU

- **The GPU is 2 to 4 times faster.** It trained the GRU 4.3 times as fast as the CPU,
  and the other three about twice as fast. These are small networks, and GPUs shine on
  big ones.
- **Moving the games to the GPU mattered too.** The first version played its practice
  games one at a time in Python. `players/games.py` keeps thousands of boards in one big
  table and plays them all at once, so the network and the games never wait for each
  other. We checked it against the original rules in `arena.py`, and both give the same
  results.
- **Usual advice can be wrong on new hardware.** PyTorch has a tool for skipping the
  padding on short words (`pack_padded_sequence`). It made our GRU 1.2 times slower on
  this GPU here, and up to 4 times slower with other settings. Writing the CNN's sliding
  window as a plain linear layer gives the same sums as `Conv1d` and ran 1.7 times as
  fast. Time both ways before you trust a tip, including ours.
- **Watch the memory.** PyTorch keeps GPU memory it has finished with, in case it needs
  it again. Our boards come in many different sizes, so the pile grew to 8.5 GB while
  only 0.05 GB was in use, and the Mac started to hang. `free_memory()` now hands it
  back after every epoch.
- **Don't run two heavy jobs at once.** Logistic regression copies its data for every
  letter it fits at the same time, so it now runs alone, two letters at a time. If you
  have more memory, set `HANGMAN_JOBS=8` to speed it up.

![Training speed on CPU and GPU](visuals/figures/device_speed.png)


## What this doesn't tell you

- The transformer was smaller than the other networks, and the networks have different
  numbers of weights. This compares these particular versions and doesn't settle which
  kind is best in general.
- We checked luck with several random seeds for the CNN only.
- Every RL method got the same number of games, and we did little tuning of their
  settings. Their scores were still rising slowly, so longer runs would change the
  numbers and perhaps the order.
- Many test words are relatives of training words. The "no relatives" column is the
  better guide to truly new words, but it has only 932 words, so its margin is about ±3
  points.


## What to try next

1. **More words.** Both lines in section 9 are still climbing, so a longer list would
   probably raise the score.
2. **A full-size transformer, trained for longer.**
3. **Longer RL runs.** The from-scratch methods were still improving slowly after 1 million
   games.
4. **Look-ahead for the networks.** Planning helps when you know the word list. A network
   could suggest likely words, and the planner could search over those.


## Where the words come from

`data/words.txt` holds 36,835 common English words, 3 to 12 letters long, from the
[SCOWL word list](http://wordlist.aspell.net/), copyright 2000-2018 by Kevin Atkinson. Its
full notice is in `data/SCOWL_COPYRIGHT.txt`. You don't need to rebuild the list. If you want to, download SCOWL and run:

    python3 data/make_wordlist.py /path/to/scowl-2020.12.07/final
