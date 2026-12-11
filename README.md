# Connections RL

Four different agents that try to solve [NYT Connections](https://www.nytimes.com/games/connections), the game where you sort sixteen words into the four groups of four that belong together, played against 717 real archived puzzles.

I play Connections most mornings, and I was learning reinforcement learning at the time, so I wanted to combine the two. I was curious how a frontier model like Opus 5.5 would do, tried it, and it solved them. That's when the smaller models got interesting: if it's easy for a big model, how far can a small one get, and how much of that can training buy?

Connections is a good place to ask. There are 1,820 legal moves on a fresh board, the feedback you get back is thin, and because a person can solve the puzzle you can usually tell *why* an agent failed.

The four agents share one environment, one data split and one scoreboard, and differ only in how they pick a guess: hand-written clue rules, those rules plus pretrained word vectors, a small neural network trained with supervised learning and then reinforcement learning, and a language model playing the same game as a reference point.

What came out of it: the limit is what the agent's inputs can represent, not how long it trains. More on that below.

## The replay app

I built a web app so I could watch the agents play instead of reading result tables. It runs locally, browses every saved puzzle, and replays an agent solving it one guess at a time: the board, the agent's reasoning for that guess, the NYT-style "one away" nudge, and groups dropping in with their real color. It can also run an agent live against a puzzle you pick.

![The replay app stepping through a solve: the agent guesses four words, gets told "one away", recovers, and finishes the puzzle](docs/assets/replay.gif)

That run is `deepseek-reasoner` on the puzzle for June 30, 2024. It opens with ASH · CHERRY · CHESTNUT · EBONY, reasoning "types of wood", and is told it is one away. Rather than guess again at the same group, it banks a different one it is sure of (hot tub components), then comes back with CHESTNUT swapped for GUM and takes the rest of the board apart: trees, old sayings, grill fuels. One mistake, four groups.

[Running it](webapp/README.md) takes two terminals and no API key, unless you want to watch a live solve.

## How it works

A puzzle is sixteen words plus the four groups they actually belong to. The environment holds those groups and never shows them to the agent, which is what makes this a game rather than a sorting exercise: the only way to learn anything about the answer is to guess and be graded. It shuffles the words, takes one guess at a time, and replies the way the real game does: correct (revealing that group's color and category), **one away** (exactly three of your four belong together, the strongest hint in the game), or wrong. Four mistakes and the game is over.

```mermaid
flowchart LR
    E["<b>Environment</b><br/>the 16 words<br/>the hidden answer<br/>4 mistakes allowed"]
    A["<b>Agent</b><br/>scores all 1,820<br/>legal guesses"]
    E -->|"observation"| A
    A -->|"guess of 4 words"| E
```

The observation is the words still in play, how many mistakes are left, the full history of guesses and what each one scored.

Every agent sees exactly the same observation and none of them can see the groups. What differs is how each one turns 1,820 legal four-word combinations into a single guess:

| Agent | How it picks |
| --- | --- |
| **Rule baseline** | Hand-written clue rules: shared WordNet synsets and hypernyms, shared prefixes/suffixes, one-letter edits. No learning. |
| **+ fastText vectors** | The same rules, plus cosine similarity from pretrained fastText word vectors. |
| **Trained network** | A 321,793-parameter scorer over pooled word vectors, clue summaries and the game history. Supervised warm start on real groups, then DQN updates from playing training puzzles. |
| **Language model** | A language model given the same observation in prose, replying with a four-word JSON guess. Not an RL agent, but a reference point and an upper bound. |

The 717 puzzles are split chronologically: 476 for training (through September 2024), 141 for validation (October 2024 – February 2025), and **100 held-out test puzzles that no agent has played**. Every number here is a validation number.

One thing does touch the test puzzles. I built the fastText vector cache from the words in every puzzle, test included. That covers the displayed words, the category titles and the WordNet definitions of the words. The cache holds only pretrained vectors for those words, not which words go together.

## Results

![Puzzles won out of 141: rule baseline 6, plus fastText vectors 10, trained network 19.0 on average across three seeds, the same network with feedback rules 27.7, language model 45.7 on average across three runs](docs/assets/wins-by-agent.svg)

The first three agents all work the same way underneath. Each one describes a candidate guess with a handful of hand-chosen measurements, called features: do these four words share a WordNet category, a prefix, a similar word vector? Then it scores the guess from those numbers. All three lose most of their games. The rule baseline wins 6 of 141. Adding vectors buys four more wins. Training a network on top of those same features roughly triples the baseline, to 19 wins on average. That is real progress, and still a loss rate above 85%. The language model wins 45.7 on average, about a third of the board, playing the identical game through the identical environment.

The fourth bar is the same trained network with two feedback rules added at play time, and no retraining: 27.7 wins on average. [Feedback rules](#feedback-rules) below explains them.

The 45.7 comes from three runs of an earlier version of the language-model agent (commit `0070907`). That was before it got the one-away hint (`0356b88`) and before it returned a reason with each guess (`75b26d2`). No saved 141-puzzle run uses the current version.

### The purple problem

Connections colors its categories by difficulty: yellow is the gentlest, purple is usually wordplay (hidden words, homophones, "___ CHIP") rather than meaning.

![Share of groups solved by color. Rule baseline: yellow 19%, green 27%, blue 12%, purple 7%. Plus vectors: 26, 30, 16, 9. Trained network: 46, 40, 22, 15. Trained network with feedback rules: 50, 43, 28, 22. Language model: 71, 55, 41, 35](docs/assets/solve-rate-by-color.svg)

This is the finding the whole project turns on. Every agent degrades from yellow to purple, which is expected, since that is what the colors mean. What is not expected is the *shape* of the fall. The feature-based agents collapse: the trained network solves 46% of yellow groups and 15% of purple ones, and before its first guess only 4, 2 and 0 of the 141 purple groups rank in its top ten candidates, depending on the seed. The language model holds 35% on purple.

That gap is not a learning gap. WordNet and word vectors encode what words *mean*; purple groups are built on how words are *spelled and sounded*. The clue features simply do not represent the thing being asked about, so no amount of training on them recovers it. Better inputs, not a bigger learner.

### More RL helps, then stops

![Validation wins after 0, 1, 2 and 3 RL passes across three seeds: mean 14.3, 18.7, 21.0, 21.0](docs/assets/rl-passes.svg)

Resuming three supervised checkpoints and replaying all 476 training puzzles gains most of its ground in the first pass, a little more in the second, and nothing in the third. Individual puzzles moved in both directions throughout. Crucially, extra RL did *not* improve purple recognition. It got slightly worse, which is the same message from a different angle.

These are separate runs from the 19.0 above, so one pass here gives 18.7 (22 / 18 / 16) rather than 19.0 (16 / 22 / 19). The first runs went from supervised training straight into RL with the same optimizer. These restarted from the saved supervised checkpoints with a fresh one.

### Feedback rules

A wrong guess still tells you something. The trained network mostly ignored it (see "couldn't take a hint" below). Two rules follow from the feedback exactly:

- After a plain wrong guess, no group can share three or more of its words. If one did, the game would have said "one away".
- After a "one away", one group holds three of its words and another group holds the fourth. So no group can share exactly two of its words.

I added these rules as a mask: a filter that hides every guess the feedback has already ruled out, so the agent picks its best guess from the rest. Nothing is retrained. The `--feedback-rules` switch turns the mask on, and every new report records whether it was on.

| 141 validation puzzles | Rules off | Rules on |
| --- | ---: | ---: |
| Trained network (supervised, then DQN), seeds 7 / 17 / 27 | 16 / 22 / 19, mean 19.0 | 27 / 24 / 32, mean 27.7 |
| Supervised warm start only, same seeds | 14 / 12 / 17, mean 14.3 | 29 / 24 / 28, mean 27.0 |
| Rule baseline | 6 | 6 |
| + fastText vectors | 10 | 11 |

The supervised-only network already reaches about 27 wins with the rules. So most of what DQN seemed to add (14.3 to 19.0) was this logic, learned only in part. The rule baselines barely move, because they already skipped guesses that a plain wrong guess ruled out. Only the one-away rule is new to them.

Two cautions. I found these rules while looking at validation games, so validation is not a clean test of them. And with 141 puzzles, a difference of less than about 4 wins is noise. The held-out test puzzles are still unplayed.

### What else came out of it

- **The network couldn't take a hint.** A "one away" proves three of your four words belong together. Across a seed-7 validation run the network kept three of the four on only 24 of 180 follow-up guesses, and 41 of its 54 one-group losses contained a one-away it then walked away from. Masking out the guesses that feedback has ruled out, with no retraining, lifted the three seeds from 19.0 to 27.7 wins ([Feedback rules](#feedback-rules)).
- **RL did learn to use negative feedback.** The share of follow-ups reusing three or more words from a guess already known to be wrong fell from 326/643 to 69/612 after DQN. That inference is free and the network picked it up.
- **One language-model run tells you very little.** Three runs of the same model on the same 141 puzzles won 51, 38 and 48. Only 21 puzzles were won every time; 72 were won at least once. Any comparison of two configurations needs repeats to mean anything.
- **It's cheap.** A full 141-puzzle validation run with `deepseek-chat` costs about $0.11.

Full method, per-seed tables and per-turn traces: [baselines and the network](docs/baselines-and-network.md), [the language-model agent](docs/llm-agent.md), [the puzzle data](docs/data.md), [the environment](docs/environment.md). Every number above is regenerated from the JSON in `reports/` by `scripts/make_charts.py`.

## Run it

Set up and play one puzzle with the rule baseline:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[wordnet]'
.venv/bin/python -m nltk.downloader -d .venv/nltk_data wordnet
.venv/bin/python -m connections_rl.demo --show-top 3
```

That solves a small synthetic puzzle and prints the clues behind each guess: a smoke test for the environment, not evidence of anything. Run the tests with `python3 -m unittest discover -s tests`.

For the replay app, see [webapp/README.md](webapp/README.md). For the heavier paths (building the fastText vector cache, training the network, running the language model against the benchmark), see the docs linked above. A language-model run calls a paid API and costs money; start with `--limit`.

## Credits

The puzzles are The New York Times'. Connections is created and owned by the NYT; this is an independent personal research project, is not affiliated with or endorsed by them, and is not sold, monetized or ad-supported. The archived puzzles live here so the experiments are reproducible. If you enjoy the game, [play it at the source](https://www.nytimes.com/games/connections).

Also used: [fastText](https://fasttext.cc/docs/en/crawl-vectors.html) pretrained English vectors (CC BY-SA 3.0, downloaded separately and kept out of Git), [NLTK's WordNet corpus](https://www.nltk.org/howto/wordnet.html), and the [Eyefyre answer archive](https://github.com/Eyefyre/NYT-Connections-Answers), used to cross-check the ingested puzzles.
