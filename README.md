# Texas hold'em (holdem)

[中文](README.zh-CN.md)

No-limit Texas hold'em you can play on the command line: you against 1~5 rule-based bots. On your turn it shows the actions you can take, the pot odds and some advice.
This is Phase 1 of "building a hold'em AI from scratch": first get the engine and the first generation of bots right, then train an AI (CFR) on the same engine.

Everything uses only the Python standard library.

## How to play

```bash
pnpm poker                         # from the repo root; same as uv run poker
pnpm poker --bots tl               # skip the questions: one tight-aggressive + one loose-aggressive
pnpm poker --bots a                # heads-up against the Blueprint AI (trained in Phase 3, one-on-one only)
pnpm poker --bots ppppp            # a six-player table against five pro clones (Phase 5; the letter p mixes with c / t / l)
pnpm poker:deep play               # heads-up against the Network AI (Phase 4, needs PyTorch; same as poker --bots n)
pnpm poker --seed 7 --fast         # fixed deal order, bots do not pause
pnpm poker --help                  # all options (chips, blinds, hints off, record directory...)
pnpm poker:web                     # web table, http://localhost:8020 (see web/README.md)
```

The web table is live at <https://poker.ligangyan.com>: the same Python runs in the browser (Pyodide), with nothing to install.

Commands during a hand:

| Input | What it does |
|---|---|
| `f` | Fold |
| `c` | Check / call |
| `r 12` (or just `12`) | Bet / raise **to** 12 (your total for this betting round, not 12 more) |
| `h` / `p` / `a` | Half pot / pot / all-in |
| `t` | Turn hints on or off |
| `n` / `q` | New game / quit |

## Rules

- No-limit hold'em. By default everyone starts with 200 chips and the blinds are 1/2 (100 bb); the blinds do not go up.
- Heads-up, the button is the small blind and acts first preflop; after the flop the big blind acts first. With more players the standard positions apply.
- Minimum raise = the size of the last full raise; an all-in for less than that does not reopen the betting.
- The part of a bet nobody called is returned; after an all-in, side pots are split by how much each player put in; when a pot is split, the odd chip goes to the first winner to the left of the button.
- You cannot fold when nobody has bet (checking for free is never worse than folding).
- A game ends when you lose all your chips, win all the bots' chips, or type `q`.

## The numbers in the hints

- **Pot odds / the equity you need at least**: `to call ÷ (pot + to call)`. Pot 18, 6 to call → at least 25%.
- **Estimated equity**: fill in the undealt board cards and the opponents' hole cards at random 4000 times and count how often you win.
  It assumes the opponents hold **random cards**, so when an opponent bets big your real equity is lower. The advice line takes this into account; the number itself does not.
- **EV of calling**: `equity × (pot + to call) − to call`. A positive number means calling earns more than folding in the long run.
- **The next card can improve it to**: of the cards not yet seen, which ones move your hand up one hand category (only improvements that use your hole cards count).

## Bots (first generation)

They do not learn. Every decision does just one thing: estimate equity and compare it with the pot odds. The three styles are the same code with different parameters (`STYLES` in `bots.py`):

| Style | What it is like |
|---|---|
| `c` Calling station | Rarely folds, rarely raises |
| `t` Tight-aggressive | Throws away bad hands preflop, raises when it has a hand, respects big bets from opponents |
| `l` Loose-aggressive | Plays many hands, likes to raise, bluffs |

Results of 3000 heads-up hands each (every hand starts from 200 chips). The number is how many chips the row player wins per hand on average:

| | vs Random | vs Calling station | vs Loose-aggressive |
|---|---|---|---|
| Calling station | +9.8 | | |
| Tight-aggressive | +7.5 | +3.4 | +2.9 |
| Loose-aggressive | +10.6 | +4.5 | |

## Code layout

```text
src/holdem/
  cards.py   Cards and hand strength comparison: evaluate() squeezes 5~7 cards into one comparable integer
  game.py    Engine: dealing, betting rounds, side pots, payouts. Prints nothing, reads no input
  odds.py    Monte Carlo equity, pot odds, draws, advice
  bots.py    Rule-based bots in three styles + a random bot for stress tests
  cli.py     Command line: only displays things and reads input
  toy/       Phases 2 and 3: small games and the algorithms on them (see below)
  preflop.py Phase 3: the 169 classes of starting hands and the preflop equity table (the table is in data/preflop_equity.json)
  betting.py Phase 3: betting abstraction (a betting tree that only knows about bets, not cards)
  hunl.py    Phase 3: scaled-down heads-up no-limit hold'em (real cards + betting tree, written to the small games' common interface)
  abstraction.py Phase 3: card abstraction (hand strength, bucket cut lines, a deal pool dealt in advance, the scaled-down hold'em with buckets plugged in)
  blueprint.py Phase 3: blueprint training (train by time, snapshots, resume, an exploiter as the yardstick)
  agent.py   Phase 3: blueprint bot (a spot at the real table ↔ an infoset in the blueprint); like the rule-based bots it only implements act(view);
             the parts that find the position and turn actions back into chips live in TreeBot, which the network bot uses too
  arena.py   Phase 3: arena (two bots play heads-up on the real engine, duplicate deals, statistical significance)
  deep/      Phase 4: every module that needs PyTorch is here (uv run --group ml)
    strength.py  Step 1: a network that looks at cards and guesses hand strength (data, two networks, training loop, checking on unseen cards)
    cfr.py       Step 2: minimal Deep CFR (infoset encoding, sample memory, regret network, policy network); depends only on the toy/base.py interface
    pushfold.py  Step 3: push/fold with real cards (1326 two-card hands, not merged into 169 classes); card encoders and two networks; exploitability for real cards
    hunl.py      Step 4: a hold'em infoset (real cards + action string) becomes the network's input; teach it to read cards first; network and tabular AI play at the same table; measure speed
    train.py     Step 5: the real training run (by time, resumable); saving and loading models; two yardsticks (the curve against the tabular AI, an exploiter)
    agent.py     Step 6: network bot (shares TreeBot with the blueprint bot, only swaps "look up the table" for "ask the network"); the model is in data/policy.pt
    clone.py     Phase 5 step 1: imitation, training a network that copies the players of a hand-history file (examples, training, export, style numbers)
  clone.py   Phase 5: the pro clone at the table in plain Python (View -> inputs, the network computed by hand, output -> chips); weights in data/clone.json.gz
  phh.py     Phase 5: reads public hand histories (PHH files) and replays them on game.py, giving the View and the action of every decision
```

The human, the bots and the later AIs all go through the same interface:

```python
while not game.hand_over:
    view = game.view(game.to_act)   # only what this seat can see
    game.apply(player.act(view))    # validate and advance
```

Two rules that must hold, both covered by tests:

1. **No peeking**: bots and hints only get a `View`, which has no one else's hole cards and no undealt cards
   (`test_bot_and_hint_cannot_see_hidden_cards`: swap the opponent's hole cards, and the decision and the hint must be exactly the same).
2. **Chips are conserved**: 10K hands of random play (2 / 3 / 6 players), the total number of chips never changes and every hand finishes (`test_soak_random_play`).

## Phase 2: learning CFR on small games (done)

Hold'em is too big: if the algorithm is wrong, you cannot tell. So first learn CFR on poker games small enough to walk the whole tree, match the known theoretical answers, and only then scale up.

| Step | What | Status |
|---|---|---|
| 1 | Kuhn poker rules, 12 infosets, playable on the command line | Done |
| 2 | The yardstick: exploitability (how much the opponent who exploits you best can win from you per hand) | Done |
| 3 | CFR plays against itself and converges to the optimal solution | Done |
| 4 | Understand the learned strategy, plot the convergence curve | Done |
| 5 | Leduc poker (6 cards, two betting rounds), CFR code unchanged | Done |

```bash
pnpm poker:kuhn --list              # list the 12 infosets
pnpm poker:kuhn                     # play against a random opponent
pnpm poker:kuhn --opponent answer   # play against the textbook optimal solution
pnpm poker:kuhn --measure           # measure the exploitability of a few strategies
pnpm poker:kuhn --measure honest    # also show the strategy that best exploits "honest"
pnpm poker:kuhn --train             # train with CFR for 100K iterations (about 3 seconds), save the learned strategy
pnpm poker:kuhn --opponent cfr      # play against the strategy CFR learned
pnpm poker:kuhn --show              # see what it learned: comparison with the textbook, bluffing experiment, training curve

pnpm poker:leduc --list             # the same commands for Leduc: 288 infosets, by default only the 18 of the first round are listed
pnpm poker:leduc --list --all       # list all of them
pnpm poker:leduc --measure          # exploitability of random / maniac / calling station
pnpm poker:leduc --train            # train with CFR for 10K iterations (about 17 seconds)
pnpm poker:leduc --show             # first-round strategy, strategy after the board card is turned, training curve
pnpm poker:leduc --opponent cfr     # play against the learned strategy
```

**Kuhn poker**: 3 cards J < Q < K, 1 card each, each player antes 1, a single betting round, and every bet is exactly 1.
If nobody bets, the showdown winner wins 1; after a bet is called, the showdown winner wins 2; a player who folds loses 1. It is the smallest poker game that still needs bluffing.

**Infoset (decision point)**: everything a player can see when it is their turn = their own card + the public actions so far, written as `K:xb`
(holding K, the first player checks x, the second player bets b). If the opponent's card differs but what you see is the same, it is the same infoset, and you can only use one strategy there.
Kuhn has 12 in total: 6 for the first player, 6 for the second.

`toy/base.py` defines the common interface for small games (`root / player / chance / actions / next / payoff / infoset`).
The CFR and exploitability code that follows depends only on this interface, so switching to Leduc needs no change to the algorithms.

**Exploitability (`toy/exploit.py`)**: after the opponent has read your whole strategy table, they use the strategy that beats you most (the best response); exploitability is how much they win from you per hand on average.
Smaller is better, and 0 is a Nash equilibrium. From now on every AI is measured with this one number, instead of playing tens of thousands of hands and trusting luck.

| Strategy | Exploitability |
|---|---|
| Random: every action half and half | 0.458 |
| Maniac: always bet, always call | 0.333 |
| Honest: bet and call only with K | 0.250 |
| Textbook optimal solution | 0.000 |

Checking the yardstick itself (`tests/test_exploit.py`): the best response matches the result of "trying all 64 fixed strategies one by one"; 11/24 for random play is a published, known value.

**CFR (`toy/cfr.py`)**: starts from random play and plays against itself. In every iteration, at every infoset, it works out "how much more each action would have earned than the current strategy".
That difference is called regret, and it is added up; in the next iteration actions are played in proportion to their positive regret (the more you regret not doing something, the more often you do it).
The strategy of each single iteration swings back and forth; what converges to the optimal solution is the **average strategy** over all iterations.

| Iterations | Exploitability | First player's average per hand |
|---|---|---|
| 1 | 0.45833 | +0.12500 |
| 10 | 0.09621 | −0.03519 |
| 100 | 0.02567 | −0.05599 |
| 1000 | 0.00727 | −0.05556 |
| 10000 | 0.00232 | −0.05555 |
| 100000 | 0.00068 | −0.05555 |

The theoretical value is that the first player loses 1/18 ≈ 0.05556 per hand. Nobody taught it, yet the shape it learned matches the textbook: the first player bluffs with J about 20% of the time
and bets K 3 times as often as that; the second player with J bluffs 1/3 of the time after the opponent checks (`tests/test_cfr.py`).
This is the most basic CFR. The error falls roughly as 1/√iterations, so making it 10 times smaller takes 100 times as many iterations.
The training result is saved in `data/strategies/kuhn-cfr.json` (not in git).

**Why the bluff is exactly 1/3** (the experiment in `--show`): after the opponent bets 1 the pot is 3, you must add 1 to call, so you need at least 25% equity.
The second player always bets K and bets J 1/3 of the time, so bluffs make up exactly (1/3) ÷ (1 + 1/3) = 25% of their bets: with Q, calling and folding are worth the same to you.
Replace 1/3 with any other number and exploitability is above 0 at once: bluff too little (0% → 0.056) and the opponent always folds Q; bluff too much (100% → 0.111) and the opponent always calls.

**The strategy of each iteration does not converge; the average strategy does**: after 1000 iterations of training, "how often the second player bluffs with J in this iteration" still swings between 0 and 1,
while the average stays close to 1/3 (`test_each_round_swings_but_the_average_settles`). So the result must be taken from `average()`.

Evidence that the rules are right (`tests/test_kuhn.py`): playing the textbook optimal solution, the first player loses exactly 1/18 per hand on average; when both sides play at random, the first player wins 1/8 per hand.

## Hand records

After every hand one line is appended to `data/hands/<start time>.jsonl` (not in git). Its content is `Game.record()`:
starting stacks, everyone's hole cards, the board, every action, the winners of each pot and each player's net result. Later review and training both use it.

## Tests

```bash
pnpm test:poker
```

### Leduc poker (`toy/leduc.py`)

One size up from Kuhn, and it already has the skeleton of hold'em: two betting rounds, one board card, and raising.

- 6 cards: two each of J, Q, K. Each player gets 1 hole card and antes 1.
- Bets are 2 in the first round, then 1 board card is turned, and bets are 4 in the second round; at most one bet and one raise per round.
- Showdown: a hole card that pairs the board card wins; if nobody pairs, the higher card wins; equal hole cards split the pot.

The biggest difference from Kuhn is that **the strength of a card changes**: J starts out as the lowest, but if the board card is a J it becomes the best.

| | Kuhn | Leduc |
|---|---|---|
| Infosets | 12 | 288 (936 if the 6 cards are counted as all different) |
| Outcomes | 30 | 1116 |
| Most won or lost in a hand | 2 | 13 |
| Exploitability of random play | 0.458 | 2.374 |
| First player per hand at the optimal solution | −1/18 ≈ −0.056 | about −0.086 |

The point of this step: `cfr.py`, `exploit.py` and `base.py` were **not changed by a single line** (`test_cfr_and_yardstick_know_nothing_about_leduc`).
Leduc's rules were just written to the same interface, and training worked right away.

| Iterations | Exploitability | First player's average per hand |
|---|---|---|
| 1 | 2.37361 | −0.07813 |
| 10 | 0.92702 | −0.03676 |
| 100 | 0.17303 | −0.09161 |
| 1000 | 0.03981 | −0.09121 |
| 10000 | 0.01070 | −0.08763 |
| 40000 | 0.00510 | −0.08680 |

What it learned (`pnpm poker:leduc --show`): with a pair it bets or raises 84% of the time and never folds; without a pair, the lower the card the more it folds;
an unpaired J bets more than a Q does (bluffing); with a pair it often checks first and raises after the opponent bets (trapping). Nobody taught it any of this.

Evidence that the rules are right (`tests/test_leduc.py`): the results of 16 outcomes are checked one by one; the simplified state that only records ranks
gives the same result as "treating the 6 cards as all different and walking all 120 deals"; the exploitability of random play, 2.3736, equals the published value (half of 4.747, which adds the two seats together).

### What to know before scaling up to hold'em

10K iterations of Leduc take 17 seconds, because every iteration walks the whole tree. Heads-up no-limit hold'em has an astronomical number of infosets and the whole tree cannot be walked,
so the next phase needs two new things: **abstraction** (merging similar cards and similar bet sizes into one class) and **sampling** (MCCFR: each iteration walks only a small part of the tree).

## Phase 3: scaling up to heads-up no-limit hold'em (done)

Goal: a heads-up no-limit hold'em AI that plugs into the Phase 1 command line, plays the three rule-based bots and beats them (100 bb; the strategy is still a table, no neural network).
The idea: real hold'em is too big → shrink it to a version we can compute (abstraction) → train on the scaled-down version with sampled CFR → plug the strategy back into the real table.

| Step | What | When it counts as done | Status |
|---|---|---|---|
| 1 | Sampled CFR (MCCFR): each iteration walks only a small part of the tree | Verified on Leduc with exploitability; on a bigger tree it beats the original in the same time | Done |
| 2 | The first real hold'em problem: short-stack preflop "push/fold" | Learns a 13×13 starting hand chart and compares it with the published answer chart | Done |
| 3 | Betting abstraction: only fold, call, half pot, pot and all-in are allowed | The scaled-down hold'em plays a full hand through the `base.py` interface; count how big the tree is | Done |
| 4 | Card abstraction: 169 classes preflop, buckets by equity after the flop | You can see which hands get merged into one class; infosets drop to a size we can compute | Done |
| 5 | Train on the scaled-down version and save the strategy table | The training curve falls steadily; the strategy can be saved and loaded | Done |
| 6 | Plug it back into the command line as a new opponent | Play tens of thousands of hands against each of the three rule-based bots and win with statistical significance | Done |

The yardstick changes in step 6: even the scaled-down hold'em is too big to compute exploitability, so we can only play it out and look at the average win per hand and how reliable that number is.
Deep CFR with PyTorch (a network in place of this table) is left for Phase 4.

### Step 1: sampled CFR (`toy/mccfr.py`)

```bash
pnpm poker:leduc --train --algo mccfr      # train with sampled CFR for 500K iterations (about 20 seconds)
pnpm poker:leduc --show --algo mccfr       # see what it learned
pnpm poker:leduc --opponent cfr --algo mccfr
pnpm poker:leduc --race 20                 # run both algorithms for 20 seconds each and compare whose exploitability is lower in the same time
pnpm poker:leduc --deck 13 --race 20       # compare again on the big tree with 13 ranks
```

The original CFR walks the whole tree in every iteration. The sampled version (external sampling) lets the two players take turns being "the learner", and walks like this:

- at a **deal**: sample just one deal and go on;
- at the **opponent's** turn: sample one action from their strategy for this iteration and go on, adding their strategy to the cumulative strategy on the way;
- at the **learner's** turn: try every action, because only then do you know "how much more another action would have earned" (the regret).

One iteration sees only one sample, so luck is involved; but the sampling is fair, the luck cancels out over many iterations, and the average strategy still converges to the optimal solution.
One more difference: the regret table is built as the walk reaches each place, so there is no need to count all the infosets in advance (in hold'em they cannot be counted).

Verified on Leduc (500K iterations, about 20 seconds): exploitability 2.37 → 0.022, first player's average per hand −0.088 (theoretical value about −0.0856).

**Each iteration is cheaper, but on a small tree it is not faster.** To see what happens as the tree grows, `Leduc(cards=...)` can switch the deck to 6 or 13 ranks
(same rules, still two cards of each rank; the default 3 ranks behave as before). Same machine, 20 seconds each:

| Deck | States in the tree | Original walks per iteration | Sampled walks per iteration | Original, 20 seconds | Sampled, 20 seconds |
|---|---|---|---|---|---|
| 3 ranks | 1936 | 1936 | 43 | **0.0096** | 0.0223 |
| 6 ranks | 16291 | 16291 | 35 | 0.0186 | 0.0195 |
| 13 ranks | 166336 | 166336 | 33 | 0.1032 | **0.0385** |

The tree is 86 times bigger, the original's cost per iteration goes up 86 times with it, and 20 seconds is only enough for 142 iterations; the sampled version's cost per iteration stays the same (it depends only on how deep a hand goes
and how many actions you have to choose from), so it still runs 560K iterations. The hold'em tree is astronomically bigger than this, and the original could not finish even one iteration, so sampling is the only way.

A speed measured along the way: pure Python walks about 1M states per second. This is the basis for estimating the training time in step 5 (each state in hold'em will cost more, because hands must be compared and buckets looked up).

The evidence is in `tests/test_mccfr.py`: on Kuhn it learns the 1/3 bluff and −1/18 for the first player; on Leduc exploitability falls with the number of iterations;
one iteration touches only a small part of the infosets; going from 3 to 13 ranks, the number of states walked per iteration does not grow; the deal probabilities with the new decks match an algorithm where "every card is different and hands are dealt one by one".

### Step 2: push/fold (`preflop.py`, `toy/pushfold.py`)

```bash
pnpm poker:pushfold --list                     # 338 infosets, laid out as 13×13
pnpm poker:pushfold --train --algo mccfr       # 10 bb each, sampled CFR for 5M iterations (about 20 seconds)
pnpm poker:pushfold --show --algo mccfr        # two 13×13 charts, then a comparison with the published answer
pnpm poker:pushfold --measure maniac           # the strategy that best exploits "all-in with any hand"
pnpm poker:pushfold --train --algo mccfr --stack 20    # switch to 20 bb (also pass --stack 20 with --show)
uv run python -m holdem.preflop AKs QQ         # look up the all-in equity between two hand classes (run from the repo root)
```

The first hold'em problem that uses real cards. Heads-up, 10 bb each: the small blind (first to act) can only go all-in or fold, and after the small blind goes all-in the big blind can only call or fold.
With very short stacks, real heads-up play is close to this, and it is small enough to solve exactly; published sources have the answer.

**The 169 classes of starting hands (`preflop.py`)**: there are 1326 two-card hands, but preflop the suits themselves have no ranking and only "suited or not" matters,
so they can be merged without loss into 169 classes: 13 pairs, 78 suited (AKs) and 78 offsuit (AKo). This is the first card abstraction in hold'em, and it loses no information at all.

**The preflop equity table**: for any two hand classes all-in to the end, who wins how often. Monte Carlo with the Phase 1 hand evaluator, 100K runs per pair, 14196 pairs in all;
it took about 10 minutes on 10 cores, and the result is saved in `src/holdem/data/preflop_equity.json` (in git; the error in each cell is about 0.15 percentage points).
To rebuild it: `uv run python -m holdem.preflop --build`. A few numbers everyone knows by heart check out: AA vs KK 82%, AKs vs QQ 46%,
AA vs a random hand 85.2%, 72o vs a random hand 34.6% (`tests/test_preflop.py`).

**The game (`toy/pushfold.py`)**: again written to the `base.py` interface, 338 infosets (169 classes × small blind / big blind).
The deal is a single step (28561 combinations of "which class for the small blind, which class for the big blind"), and after a call the result is turned straight into an average with the equity table, with no board cards dealt one by one.
`cfr.py` and `exploit.py` were not changed; the interface gained an optional `draw(s, rng)` (when there are too many deals, sample one directly instead of listing them all), which sampled CFR uses.

| Algorithm | Iterations | Time | Exploitability (bb) |
|---|---|---|---|
| Sampled CFR | 1M | 4 seconds | 0.0016 |
| Sampled CFR | 5M | 21 seconds | 0.0004 |
| Original CFR | 300 | 14 seconds | 0.0022 |

What it learned (10 bb): the small blind goes all-in with 58.1% of hands, the big blind calls with 37.4%; the first player loses 0.046 bb per hand on average.
A few things nobody taught it: any hand with an A or a K and all pairs go all-in; with the same K2o, it dares to go all-in itself but folds when facing someone else's all-in,
because the player who moves first has one more way to win (the opponent folds), while the caller can only win at showdown; suited connectors (such as 65s) go all-in while Q5o does not, because when called the former's equity is not bad.

**Comparison with the published answer** (the Nash push / call range charts on pokerstrategy.com, with data from the holdemresources.net calculator):

| bb each | Exploitability of the published answer on our yardstick | All-in: classes out of 169 that agree | Call: classes out of 169 that agree |
|---|---|---|---|
| 10 | 0.0010 | 165 | 165 |
| 15 | 0.0000 | 166 | 167 |
| 20 | 0.0001 | 162 | 169 |

The hardest evidence is the second column: put the published answer as it is into our rules and yardstick, and it can hardly be exploited. This does not depend on any solver,
and it shows that the rules, the equity table and the yardstick are all right (`test_public_answer_is_an_equilibrium_in_this_model`).
The few cells that do not match are all borderline hands: going all-in and folding are about equally good, and each side picked one.

**One place did not match**: in the 5 bb row, the published calling range is wider than ours (68.6% vs 62.2%), and on the yardstick it scores 0.0046.
The extra hands (T6o, J3o, 87o and so on) have 38%-40% equity against the published all-in range, while a call needs at least 40% (add 4 to win 10);
this number comes out the same whether computed from the equity table or by simulating deals directly. So under the rules here they should fold. That chart may use a different convention at shallow stacks; the reason was not tracked down.

### Step 3: betting abstraction (`betting.py`, `hunl.py`)

```bash
pnpm poker:tree                 # how big each of several betting schemes is
pnpm poker:tree --hand          # walk one random hand with the default scheme: what can be done at each step, how many chips it is, how infosets are named
pnpm poker:tree --speed         # sampled CFR on each scheme: states walked per iteration, iterations per second
pnpm poker:tree --sizes thp --cap 2 --hand    # try another scheme
```

In the real engine a raise can be any integer: the small blind's very first preflop action alone has 199 options (fold, call, raise to 4-200).
Betting abstraction says each bet must be picked from a few sizes. The default is 5 options:

| Letter | Action | Notes |
|---|---|---|
| f / x / c | Fold / check / call | |
| h | Half pot | First match what there is to call, then add half of the pot at that moment |
| p | Pot | First match, then add one pot. A pot-sized open by the small blind preflop = raise to 3 bb |
| a | All-in | Allowed at any time, not limited by the raise count |

In addition, each street allows at most 3 sized bets / raises. Other sizes available are t (one-third pot), q (three-quarters pot) and d (double pot).

**The betting tree (`betting.py`)** only knows about bets, not cards: a betting state is fully determined by the string of actions before it.
For example `pc/xh` = preflop the small blind raises pot and the big blind calls; on the flop the big blind checks and the small blind bets half pot.
Chip units are the same as in the Phase 1 engine (200 each, big blind 2, that is 100 bb).

| Scheme (sizes / max raises per street) | Preflop | Flop | Turn | River | Total betting infosets | States walked per sampled CFR iteration | Iterations per second |
|---|---|---|---|---|---|---|---|
| All-in only | 4 | 4 | 4 | 4 | 16 | 21 | 34,800 |
| p/1 | 8 | 24 | 72 | 216 | 320 | 45 | 14,700 |
| p/3 | 16 | 88 | 320 | 872 | 1,296 | 69 | 9,200 |
| hp/1 | 12 | 60 | 300 | 1,500 | 1,872 | 74 | 7,400 |
| hp/2 | 28 | 364 | 3,052 | 15,548 | 18,992 | 173 | 3,100 |
| **hp/3 (default)** | 60 | 1,028 | 6,924 | 28,980 | 36,992 | 213 | 2,400 |
| thp/3 | 108 | 5,724 | 70,188 | 428,252 | 504,272 | 703 | 510 |
| thqpd/3 | 496 | 32,656 | 344,256 | 1,889,696 | 2,267,104 | 1,459 | 200 |

Add one more size and the tree is over ten times bigger; the tree grows mainly on the later streets (the river is more than half of it).
The cost per iteration of sampled CFR grows much more slowly (the tree is 1700 times bigger, an iteration only 21 times dearer), because it tries every action only on "its own" turns.

**The scaled-down hold'em (`hunl.py`)** puts real cards and the betting tree together. It is again written to the `toy/base.py` interface, and sampled CFR runs on it without changing a line.
Two differences from the small games: the possible deals cannot be listed, so only `draw()` is provided, which means the original CFR and exploitability, which walk the whole tree, cannot be used here;
all 9 cards are dealt at the start and stored in the state, board cards are only turned over as play reaches each street, and no more dealing happens in the middle of a hand.

**What this step has not solved yet**: the cards are not abstracted. Infoset = "the cards you can see" + "the string of betting actions". With the default scheme and no card abstraction there are about 1,600T infosets;
sampled CFR runs but learns nothing (almost every infoset is seen only once, `test_cards_plug_decides_how_many_infosets`).
Merging the post-flop cards into 50 buckets gives 1.86M, and 200 buckets gives 7.4M. How to merge is step 4, which plugs into the `HeadsUp(cards=...)` parameter.
Which betting scheme to train with is decided in step 5: hp/3 does about 8.6M iterations an hour, and if that is not enough we fall back to p/3.

Evidence that it is right (`tests/test_betting.py`, `tests/test_hunl.py`): 6 configurations each walk 300 random hands, and every step is replayed as it is in the real Phase 1 engine.
The player to act is the same, every action is legal, and the final result is the same; the tree counts match an honest walk over every node.

### Step 4: card abstraction (`abstraction.py`)

```bash
pnpm poker:buckets                                  # bucket cut lines, what kind of hands are in each bucket, how far the infoset count drops
pnpm poker:buckets --hand "9h 8h" "7h 6h 2c Ks Ad"  # one hand's hand strength and bucket on every street
pnpm poker:buckets --try 30                         # trial training for 30 seconds on a small betting scheme, to see the strategy each bucket learns
pnpm poker:buckets -k 50                            # switch to 50 buckets
pnpm poker:buckets --build 400000                   # deal the deal pool again and set the cut lines again (about 9 minutes on 10 cores)
```

After step 3 there are still 1,600T infosets, because an infoset spells out every single card. This step merges hands that "play about the same" into one bucket:

- **Preflop needs no merging**: the 1326 starting hands are only 169 classes anyway, with no information lost.
- **After the flop, bucket by hand strength.** Hand strength = your equity against an opponent holding two random cards, with the undealt board cards dealt at random (a tie counts as half).
  On the river all 990 opponent hands are compared (exact); on the flop and turn it is estimated from 500 samples (the standard deviation of the error is about 0.02).
- **Line up and cut**: line up all possible hands from the lowest hand strength to the highest and cut them into k buckets of equal size (10 by default). `b0` is the worst 10%, `b9` is the best 10%.
- The infoset changes from `7c7d|Ah8s2c:pc/x` to `b3:pc/x`: it only says which bucket the hand is in on the current street. Each street is bucketed again, and the previous street's bucket is not remembered.

| Bucket | Hand strength on the flop | Hand strength on the turn | Hand strength on the river |
|---|---|---|---|
| b0 | 0%-25% | 0%-19% | 0%-10% |
| b3 | 37%-42% | 34%-41% | 30%-40% |
| b6 | 54%-60% | 55%-64% | 60%-71% |
| b9 | 80%-100% | 85%-100% | 91%-100% |

The later the street, the more hand strength spreads out: on the flop everyone still has a chance, on the river the result is settled. Example: 98♥ on 7♥6♥2♣ has both a flush draw and an open-ended straight draw, hand strength 62% (bucket 7);
the turn brings K♠ and misses, 45% (bucket 4); the river A♦ misses again, 13% (bucket 1).

**How far the infoset count drops** (betting scheme hp/3): no card merging 1,637T → 10 buckets 379K, 20 buckets 749K, 50 buckets 1.86M.

**Why deal a pool in advance**: computing hand strength once takes 1-3 milliseconds, and one hand needs 6 of them (two players × three streets), over twenty times slower than a training iteration.
So 400K hands are dealt first, with their hand strengths computed and saved to a file (`data/deal_pool.bin`, 8 MB, not in git); training samples from it, and finding the bucket is just a table lookup.
The pool stores hand strength, not buckets, so changing the number of buckets needs no recomputation. The cut lines derived from the pool (999 per-mille points per street) are in `src/holdem/data/strength_cuts.json`,
which is in git: with it, any hand can have its bucket computed on the spot during play (`Buckets(k).bucket(hole, board)`), with no need for the pool.

**Training speed** (sampled CFR, single core):

| Betting scheme / number of buckets | Infosets | Iterations per second | Infosets reached in 10 seconds of training |
|---|---|---|---|
| p/3, 10 buckets | 15,504 | 14,300 | 15,493 (almost all) |
| hp/3, 10 buckets | 379,460 | 4,200 | 333,928 (88%) |
| hp/3, 50 buckets | 1,856,740 | 3,500 | 1,105,491 (60%) |

Faster than step 3 (hp/3 goes from 2,400 to 4,200 iterations per second), because the same hand is compared only once and finding the bucket is just a table lookup.

**Do the buckets mean anything**: trial training for 30 seconds on the smallest betting scheme (pot + all-in, at most 1 raise per street, 4,472 infosets);
the strategy learned on the river after it was checked all the way:

| Bucket | Big blind acts first: bet | Small blind facing a pot-sized bet: call |
|---|---|---|
| b0 (worst) | 36% | 3% |
| b2 | 15% | 3% |
| b4 | 0% | 51% |
| b6 | 80% | 95% |
| b8 | 100% | 100% |

Nobody taught it, and it learned "bet the two ends, check the middle" by itself: good hands bet for value, the worst hands bet as a bluff (they cannot win at showdown anyway), and medium hands check to showdown;
facing a bet, the better the hand the more it calls. Over 20K hands against a random opponent it wins 2.8 bb per hand on average. This only confirms that the buckets are useful; the real training is step 5.

**Simplifications in this step that step 5 may have to come back and change**:

- Hand strength is a single number and cannot tell "strong now" from "may be strong later": at the same 50%, a medium pair and a big draw are merged into one bucket.
- Every bucket is the same size, so within the best 10% "the nuts" and "top pair with a good kicker" cannot be told apart; in big pots at 100 bb this difference matters a lot. We could add buckets, or cut the top more finely.
- The pool is a finite 400K hands, so what is learned is "the strategy on these 400K hands". Learning by bucket does not memorise specific cards, so the bias is small; if it is not enough, more can be dealt.

### Step 5: training the blueprint (`blueprint.py`)

```bash
pnpm poker:blueprint                      # how far training has got, the training curve, the learned preflop chart and river strategy
pnpm poker:blueprint --train 16           # train 16 more minutes (resumes if there is a checkpoint; add --fresh to start over)
pnpm poker:blueprint --curve              # train an exploiter for every snapshot and plot the training curve
pnpm poker:blueprint --sizes p --cap 3    # switch betting scheme (-k switches the number of buckets); each scheme is saved separately
```

The deal pool must exist first (`pnpm poker:buckets --build`). The trainer is `toy/mccfr.py` from step 1, not changed by a single line;
the trained table of "infoset → probability of each action" is called the **blueprint**.

**The files** are all in `data/blueprints/<scheme>/` (not in git). The default scheme is `hp3-k10`:

| File | What it is | Size (hp3-k10) |
|---|---|---|
| `strategy.json.gz` | The latest strategy: `{"b6:pc/x": {"x": 310, "h": 690}}`; the numbers are parts per thousand, and 0 is not stored | 3 MB |
| `snapshots/*.json.gz` | One copy saved at 15 seconds, 30 seconds, 1 minute, 2 minutes... of training (doubling each time) | 3 MB each |
| `checkpoint.pkl` | The training state (regret table, cumulative strategy, random number state), used to resume | 34 MB |
| `curve.json` | The training curve measured by `--curve` | |

**The yardstick changed.** Exploitability in the small games needs a walk over the whole tree, which is impossible here. Instead: **freeze** the blueprint,
train a separate opponent built to exploit it (`Exploiter`: only slightly different from sampled CFR, the opponent does not learn and always plays the blueprint),
then let the two play 200K hands (each deal is played twice with the seats swapped, to cancel card luck) and see how many bb the exploiter wins per hand on average.
This number means "it can be beaten for at least this much": an exploiter that has not trained long enough underestimates it, but every snapshot's exploiter gets the same number of iterations, so the numbers can be compared with each other.

**Training curve** (default scheme hp3-k10, 379,460 infosets; each exploiter trains 300K iterations):

| Blueprint trained for | Iterations | Infosets reached | Loss per hand when exploited (bb) |
|---|---|---|---|
| Untrained (random play) | 0 | | 13.20 |
| 15 seconds | 54,700 | 91% | 4.52 |
| 30 seconds | 108,450 | 95% | 2.77 |
| 1 minute | 212,550 | 98% | 1.59 |
| 2 minutes | 387,000 | 99% | 0.83 |
| 4 minutes | 674,950 | 100% | 0.38 |
| 8 minutes | 1,177,200 | 100% | 0.12 |
| 16 minutes | 2,131,850 | 100% | −0.05 (can no longer be measured) |

Every doubling of training time roughly halves the loss when exploited. The last point is negative: an exploiter trained for 300K iterations can no longer find a leak and loses a little instead.
This **does not mean there are no leaks**; it only means this yardstick has reached its limit. Let the exploiter train longer and it measures more:

| Exploiter trained for | Loss per hand of the 16-minute blueprint when exploited |
|---|---|
| 300K iterations | −0.05 ±0.03 |
| 1M iterations (about 6 minutes) | 0.26 ±0.03 |
| 3M iterations (about 16 minutes) | 0.34 ±0.03 |

So the honest statement is: in the scaled-down game this blueprint can be beaten for **at least** 0.34 bb per hand, and the real number is somewhat larger.
The numbers on the training curve can only be compared with each other (same yardstick); they are not an absolute level.

The coarse scheme p3-k10 used for comparison (only pot and all-in, 15,504 infosets) ran 9.2M iterations in the same 16 minutes, and a 300K-iteration exploiter could measure nothing after the 4-minute mark;
an exploiter trained for 2M iterations still measured only 0.05 bb per hand. With 24 times fewer infosets it converges much faster, but it also has fewer actions to choose from. Both blueprints are kept; step 6 plays them against the rule-based bots for real and then decides which to use.

**What it learned** (`pnpm poker:blueprint` shows the full charts):

- Preflop: the small blind plays almost every hand, and mostly raises with aces and big cards; facing a raise, the big blind re-raises with pairs and strong aces and folds weak offsuit low cards.
- River (both earlier streets checked through): the same as in the step 4 trial training, "bet the two ends, check the middle": the worst bucket bets 63% (bluffing), buckets 2-5 almost never bet, and buckets 6 and up bet 80%-90%;
  facing a bet, buckets 0-3 mostly fold and buckets 6 and up mostly call.
- The preflop chart still has a lot of noise (frequencies of neighbouring hands jump around): 169 hand classes × only a few thousand visits each, so the sampling luck has not fully cancelled out yet. More training will smooth it.

**Not done yet / left for later**:

- It was trained for only 16 minutes, enough to show "the framework runs end to end". To make it stronger, train more: `--train 60` resumes for an hour.
- Sampled CFR here is the plainest version, pure Python on a single core, 2,000-4,000 iterations per second. It could be swapped for a variant that converges faster (for example one that weights later iterations more),
  use arrays instead of dicts, or use several cores; none of this was done.
- This yardstick only measures inside the **scaled-down game**: it answers "in a world where you can only bet half pot, pot or all-in, and cards come in only 10 buckets, how hard is the blueprint to exploit".
  In real hold'em the opponent can bet any amount and sees every card exactly, and the loss caused by the abstraction itself cannot be measured here. That is what playing for real in step 6 has to answer.

### Step 6: back to the table (`agent.py`, `arena.py`)

```bash
pnpm poker --bots a                 # you play heads-up against the Blueprint AI
pnpm poker:arena                    # blueprint vs the three rule-based bots, 20K deals × 2 each (about 2 minutes)
pnpm poker:arena --hero bp:hp3-k10  # switch to another blueprint you trained (a directory name under data/blueprints/)
pnpm poker:arena --hero t --vs c,l  # rule-based bots can play each other too
```

**Results** (real engine, every hand starts again at 100 bb; unit: bb/100 won ± standard error):

| Opponent | Blueprint p3-k10 (shipped with the code) | Blueprint hp3-k10 |
|---|---|---|
| Calling station | +136.2 ±8.2 | +113.5 ±8.6 |
| Tight-aggressive | +50.8 ±4.9 | +43.8 ±5.8 |
| Loose-aggressive | +120.5 ±8.8 | +140.2 ±10.1 |
| Random | +188.0 ±10.2 | +228.9 ±11.2 |

Every number is 20K deals × 2 = 40K hands. A mean must be more than 2 times the error before it counts as not luck; even the closest match (against Tight-aggressive) is more than 7 times.
The goal of Phase 3, **beating the three rule-based bots**, is reached. The two blueprints are about equally strong (each wins some, and the gaps are within two or three times the error),
so the one shipped with the code is the small one: `src/holdem/data/blueprint.json.gz`, 111 KB, playable on another machine without training again.

**The blueprint bot does three things on every action** (`BlueprintBot.act(view)`, the same interface as the rule-based bots, and it only sees a `View`):

1. **Find the position**: map the public actions of this hand, one by one, to actions the blueprint knows, and arrive at a node in the betting tree.
   The opponent's raise can be any amount, so it is converted to the nearest size by "what fraction of the pot was added". The boundaries are not the midpoints: between half pot and pot it is 0.71 of the pot,
   and between pot and all-in it is 2.85 pots (the bigger the bet, the more slowly the opponent's required equity grows, so big bets are more easily read as the bigger size).
2. **Look up the table**: preflop it uses the 169 classes; after the flop it computes hand strength on the spot (1-3 milliseconds), finds the bucket, builds the infoset and samples an action from the blueprint's probabilities.
3. **Turn it back into chips**: half pot and pot are computed from the **real** pot and clamped into the legal range.

It remembers nothing itself: the position is walked again from `view.history` every time.

**What happens when play leaves the blueprint**: the real table has spots the blueprint does not, for example more than 3 raises on one street (the 4th can only be treated as an all-in,
and after a call the blueprint thinks it is time for showdown when in fact play goes on). It then falls back to simple, conservative rules: check when it can see a card for free; when it has to call, call only if hand strength is 10 points above the pot odds.
Against the three rule-based bots this happens less than 0.1% of the time; against the random opponent about 3%-4% (it bets any amount).

**Duplicate deals** (`arena.py`): every deal is played twice, and the second time the two players swap hole cards and seats. Good cards and bad cards, first to act and second to act, each side gets them once,
so what remains is mostly the difference in strategy, and the error is much smaller for the same number of hands.

**Honest limits**:

- It beat three rule-based bots that **never change their play**. They have fixed faults (the calling station never folds, the loose-aggressive one bluffs too much), and the blueprint wins without having to exploit them.
  This does not show that it can beat people who know how to play: 16 minutes of training, 10 buckets of hand strength and two or three bet sizes are all very coarse.
- Every hand resets the stacks to 100 bb. On the command line the stacks carry over from hand to hand, and once one side gets short or deep the blueprint still plays the strategy it learned for 100 bb.
- A very small bet from the opponent (say one-tenth of the pot) is treated as half pot or pot, and the blueprint folds some hands that should really call. A human can take advantage of this.

## Phase 4: a neural network in place of the strategy table (done)

Two limits of the tabular method: with too many infosets the table cannot be stored; and every cell learns on its own, so similar spots cannot borrow from each other, which is why cards must first be merged into buckets by hand.
This phase replaces the table with a neural network (Deep CFR) that looks at the real cards directly. Sampling, regret and playing in proportion to regret all stay the same. Only one thing changes:
regret is no longer kept in a table; instead every "spot + regret" reached is stored in a sample memory, and a network is trained regularly to fit it.

Goal: a heads-up hold'em AI that does not rely on hand strength buckets, plugs into the same table and clearly beats the three rule-based bots; and, if possible, does not lose to the Phase 3 tabular AI (no promise).

| Step | What | When it counts as done | Status |
|---|---|---|---|
| 1 | PyTorch basics: train a network that looks at cards and guesses hand strength | On unseen cards, the guess is less than 3 points from the true hand strength on average | Done |
| 2 | Minimal Deep CFR: a network in place of the regret table on Kuhn and Leduc | Measured with the Phase 2 exploitability, close to the tabular version | Done (close on Kuhn; 2.5 times worse on Leduc, cause known) |
| 3 | The network looks at the two cards directly and learns "push/fold" | The 13×13 chart is compared with the published answer | Done |
| 4 | Encode hold'em cards and the betting sequence as network input, measure speed | It trains on a small scheme, and training is fast enough | Done |
| 5 | The real training run on the scaled-down hold'em (cards no longer bucketed) | The training curve is steady; the model can be saved and loaded | Done |
| 6 | Back to the table, playing the rule-based bots and the tabular AI for real | Clearly beats the three rule-based bots; reports the result against the tabular AI | Done (clearly beats all three; loses 14 bb/100 to the tabular AI) |

All code that needs PyTorch is under `src/holdem/deep/`, and the dependency is in a separate group (`uv run --group ml ...`; `pnpm poker:net` already includes it).
The game, the rule-based bots and the tabular AI still use only the standard library, and tests guard this.

### Step 1: the first neural network: look at cards, guess hand strength (`deep/strength.py`)

```bash
pnpm poker:net --train                       # train the cards network: 24 passes over the data, about 2 minutes
pnpm poker:net --train 24 --model flat       # train the flat network used for comparison, about 1 minute
pnpm poker:net                               # the two networks' errors, training curves, a few example hands
pnpm poker:net --hand "9h 8h" "7h 6h 2c"     # one hand: the computed value and the network's guess
pnpm poker:net --truth                       # how accurate the answers themselves are
```

The deal pool must exist first (`pnpm poker:buckets --build 400000`). This step has nothing to do with CFR; it is only for learning the basics of PyTorch.

**The task**: given two hole cards and 3-5 board cards, guess the hand strength (equity against a random opponent, the number computed in Phase 3 step 4).
The samples are ready-made: 400K hands in the deal pool, two players and three streets per hand = 2.4M "cards → hand strength" pairs.

**Five words**:

- **Sample**: one question paired with one answer. Here the question is 7 numbers (2 hole cards + 5 board card slots, with 52 for cards not dealt yet) and the answer is the hand strength.
- **Network**: a function with tens to hundreds of thousands of adjustable numbers (parameters). A hand goes in, a number from 0 to 1 comes out. At first the parameters are random and every guess is around 50%.
- **Loss**: how far the guess is from the answer (the difference squared, averaged). Smaller is better.
- **Training**: take a batch of samples (4096) → guess → compute the loss → work out which way to move each parameter to make the loss smaller (the gradient) → move a small step. Repeat.
  Going through all the samples once is called a "pass" (epoch).
- **Test**: the last 10% of the deals (40K hands, 240K samples) are not looked at during training and are only used to measure the error.
  A network that memorises the questions it has seen has learned nothing; what counts is guessing well on **unseen cards**. The split is by deal, so the six samples of one hand never end up half on each side.

**Two ways of handing the cards to the network**. The networks are about the same size, and the results are very different:

| Encoding | Parameters | Training | Average test error | Flop | Turn | River |
|---|---|---|---|---|---|---|
| `flat`: 104 values of 0/1 (which two are hole cards, which are board cards) | 93K | 24 passes, 65 seconds | 2.13 points | 1.93 | 2.08 | 2.38 |
| `cards`: one vector per card = card + rank + suit | 186K | 24 passes, 117 seconds | **1.46 points** | 1.69 | 1.69 | 1.00 |

(1 point = a difference of 0.01 in equity. Learning nothing and always guessing the mean gives 21 points.)

`flat` has to discover by itself that "♠A and ♥A have the same rank" and "these three cards are the same suit"; in `cards` the rank and suit vectors are shared by all cards,
which amounts to telling the network in advance that "cards have ranks and suits", and it learns much faster from the same data: `cards` on pass 2 (2.91) is already close to `flat` on pass 12 (2.72).
**How you hand the problem to the network matters more than how big the network is**. Step 4 uses this lesson when encoding hold'em spots.

**No rote memorisation**: on the last pass the average error is 1.41 on training data and 1.46 on the test, almost the same.

**The network is more accurate than the answers it learned from**: the flop and turn answers are estimated from 500 samples and have their own error. Take 300 test samples and compute a much more exact hand strength from 20K samples to compare:
the answers in the pool are 1.60 points away from it on average, and the network's guesses are **0.65 points** away on average.
The reason: the error in each answer is sometimes positive and sometimes negative, the network has seen a great many similar hands, and what it learns is their average, so the noise cancels out.
So the flop and turn test error being stuck around 1.7 is not the network's fault; the answers on the test paper are only that accurate. The river answers are exact, and the error goes all the way down to 1.0.

**Where it is inaccurate**: rare kinds of hands. For example 9♥8♥ on 7♥6♥2♣ (a straight flush draw): the exact hand strength is about 66.8%, and `cards` guesses 70.6%.

**Speed**: `cards` takes about 33 microseconds per hand; computing hand strength exactly once takes 1-3 milliseconds.

### Step 2: minimal Deep CFR (`deep/cfr.py`)

```bash
pnpm poker:deep kuhn --train                 # 300 iterations, about 1 minute
pnpm poker:deep leduc --train                # 300 iterations, about 3 minutes
pnpm poker:deep leduc                        # comparison with the tabular version, the learned strategy, the training curve (same for kuhn)
pnpm poker:deep leduc --train --steps 3000   # more training steps per iteration: more accurate, slower
pnpm poker:leduc --opponent cfr --algo deep  # play a game against it
```

It is done on Kuhn and Leduc first, because exploitability can be measured in these two games and right or wrong shows at a glance.

**Compared with tabular sampled CFR (`toy/mccfr.py`), only one thing changed: where regret is kept.** The sampling walk and the way regret is computed did not change.

| | Tabular version | Network version |
|---|---|---|
| After a regret has been computed | Add it to this infoset's cell in the table | Store it as a sample (infoset → regret of each action) in the **sample memory** |
| At the end of every iteration | Nothing to do | Train a **regret network** to fit the samples in the memory |
| When the next iteration needs regrets | Look up the table | Ask the network |
| The average strategy wanted at the end | Another table adds up each iteration's strategy | Each iteration's strategy is also stored in a memory, and at the end a **policy network** is trained to fit it |

What the network learns is "the average regret of each action at this infoset", which equals the number in the table divided by the number of iterations; playing by regret only looks at proportions, so the effect is the same.

**A few parts**:

- **Encoding** (`KeyEncoder`): the name of an infoset (such as `KQ:bc/x`) is split by position into one row of 0/1: what the 1st card is, what the 2nd card is,
  what the 1st action is, and so on. Infosets with the same cards or the same first few actions share part of their input, and this is how the network generalises. Leduc is 29 cells.
  The network sees only the infoset's name, so by construction it cannot peek at the opponent's card.
- **Sample memory** (`Memory`): once it is full (200K samples), a new sample replaces a random old one (reservoir sampling), so the memory is always a fair sample of everything seen.
- **Weighting by iteration**: samples from iteration t have weight t, so later iterations count more.
- **Network**: two hidden layers of 64 units each. 4868 parameters for Kuhn, 6405 for Leduc.

**Results** (3 runs each, with different random seeds):

| Game | Random | Network Deep CFR | Tabular sampled CFR, same number of traversals | Network time | Tabular time |
|---|---|---|---|---|---|
| Kuhn (300 iterations × 100 traversals per player) | 0.458 | 0.009 / 0.009 / 0.010 | 0.007 / 0.004 / 0.003 | 58 seconds | 0.3 seconds |
| Leduc (300 iterations × 300 traversals per player) | 2.374 | 0.135 / 0.116 / 0.111 | 0.052 / 0.044 / 0.046 | 190 seconds | 4 seconds |

On Kuhn the learned strategy matches the textbook line by line (the second player bluffs with J 31% of the time, the answer is 1/3; the first player averages −0.055 per hand, theoretical value −0.0556).
Leduc drops from 2.37 for random play to about 0.12, 2.5 times worse than the tabular version; the patterns it learned are right (aggressive with a pair, folding more the lower the card without a pair, bluffing more with J than with Q).

**On small games the network version is both slow and less accurate than the table, and this was expected**: a table for 288 infosets only has to hold 672 numbers, and a table lookup has no error.
This step only confirms that "a network in place of the table" is a workable road. The network is useful when the table does not fit and spots have to borrow from each other.

**Where the gap comes from**: average the same samples exactly (which equals a table) and change nothing else, and Leduc at 300 iterations gives 0.06-0.08.
So the rest of the gap is the network not fitting accurately enough. When the strategy is near optimal, the regrets of all actions are close to 0, and a small error changes the strategy.
Three things that measurably helped in experiments (Leduc, 300 iterations):

| Approach | Exploitability |
|---|---|
| Fixed learning rate, 300 training steps per iteration | 0.37 |
| Learning rate decreasing gradually to near 0, 1000 training steps from scratch per iteration, play the action with the largest regret when no action has positive regret | 0.087 |
| Same as above, but each iteration continues training the previous iteration's network | 0.12 |

(This table is from single runs during development, and the final strategy there is computed from the exact average of the samples, so the numbers are a little lower than the official results above.)

- **The learning rate must decrease gradually**: regret samples carry a lot of luck, and with steps that stay the same size the network swings along with the last few batches. On Kuhn a fixed learning rate got stuck at 0.03; decreasing it reached 0.015.
- **Train from scratch every iteration** (as the paper does): the errors of different iterations are unrelated and cancel out when averaged; continuing from the previous iteration carries the same bias along forever.
- **When no action has positive regret, play the largest one, not a uniform mix** (as the paper does): −0.01 and +0.01 are really no different, yet a "uniform mix" rule would give completely different strategies.
  In an offline comparison, this alone halved the gap between the strategy the network produces and the exact average.

**What else could close the gap** (Leduc, same random seed; the default setting gives 0.135 in 190 seconds):

| What changes | Exploitability | Time |
|---|---|---|
| 3000 training steps per iteration (`--steps 3000`), still 300 iterations | 0.095 | 422 seconds |
| Run 1000 iterations (`--train 1000`), still 1000 steps per iteration | 0.097 | 545 seconds |

Both roads buy only about a 30% improvement for two or three times the time, and are still about double the tabular version's 0.05.
On small games it is not worth chasing further; on hold'em (step 5), where there are too many infosets for a table, the balance tips the other way.

### Step 3: the network looks at the two cards directly and learns "push/fold" (`deep/pushfold.py`)

```bash
pnpm poker:deep pushfold --train               # cards network, 10 bb each, 30 iterations, about 1 minute
pnpm poker:deep pushfold --train --model flat  # comparison: tell the network nothing
pnpm poker:deep pushfold                       # comparison with the tables, whether it learned "suits do not matter", the 13×13 chart, the published answer
pnpm poker:deep pushfold --train --stack 20    # switch to 20 bb (also add --stack 20 when viewing)
pnpm poker:pushfold --show --algo deep         # the original command line can also show the 13×13 it learned
```

**This step is the first time the network shows its use.** When Phase 3 learned "push/fold", it first merged the 1326 two-card hands into 169 classes.
The knowledge that "suits themselves have no ranking, only suited or not matters" was told to the program by a human. Here it is not told:
the game deals two real cards (`RawPushFold`), and the name of an infoset is just those two cards (`AsKd:` is the small blind, `AsKd:p` is the big blind facing an all-in),
1326 × 2 = 2652 in all. The algorithm is `DeepCFR` from step 2, not changed by a single line; only the encoder and the network were swapped.

**Results** (10 bb each, 3 runs each; exploitability is in bb, and random play is 0.499):

| | 100K traversals | 300K traversals | Average strategy difference between hands of the same class with different suits | Time |
|---|---|---|---|---|
| Network `cards` (8851 parameters) | 0.009-0.010 | **0.0032-0.0036** | 4.5%-5.1% | 42 seconds |
| Network `flat` (7811 parameters) | 0.030-0.035 | 0.026-0.028 | about 10% | 37 seconds |
| Table, real cards, 2652 cells (each learns on its own) | 0.043-0.046 | 0.018-0.020 | about 23% | 2 seconds |
| Table, merged by hand into 169 classes (338 cells) | 0.008-0.010 | 0.0034-0.0042 | 0 (they are merged) | 1.5 seconds |

- **The network looking at real cards is as accurate as the table with hand-merged classes, and 5 times more accurate than the table without merging.** Every cell of a table learns on its own:
  what A♠K♠ learns cannot help A♥K♥, and every hand has to collect enough samples for itself. The network's parameters are shared by all hands, and it discovered by itself which hands should be treated the same.
- **It really did learn that "suits do not matter"**: in 80% of the classes, hands with different suits differ by less than 5% in strategy (for example all 4 kinds of AKs are 100%, all 12 kinds of 72o are 0%).
  The ones that differ a lot are all borderline hands: going all-in and folding are about equally good, and either choice costs nothing. The difference between suited and offsuit (Q5s goes all-in around 90% of the time, Q5o 10% to 30%) is also something it learned by itself.
- **Comparison with the published answer** (averaging the hands of each class into a 13×13 chart): the small blind goes all-in with 57.6% (answer 56.6%), the big blind calls with 37.7% (answer 38.5%),
  and in each seat 164 of the 169 classes agree; the ones that do not are all borderline hands. At 20 bb: all-in 40.4% / call 21.5% (answer 40.9% / 21.7%), exploitability 0.0056.
- Run to 1M traversals (100 iterations, about 2 minutes): network 0.0020, real-card table 0.0070, 169-class table 0.0016.

**Once again, how the cards are handed to the network matters more than anything else.** Four approaches, everything else exactly the same (300K traversals):

| How the two cards are handed to the network | Exploitability | Notes |
|---|---|---|
| `flat`: 52 cells of 0/1, which two cards are in hand | 0.026-0.028 | Even "A♠ and A♥ have the same rank" has to be discovered by itself |
| Each card = rank vector + suit vector, the two cards **added** | 0.011-0.013 | Learned 22 wrong (see below) |
| Same as above, the two cards **side by side** (higher card first) | 0.0042-0.0046 | |
| Same as above, **added, plus "the difference squared"** (the current `cards`) | **0.0032-0.0036** | Level with the 169-class table |

With addition only, "is it a pair" has to be learned separately for every rank. 22 is only 0.45% of all hands and also looks like the other junk hands with a 2,
so the network folded it as junk (the right play is all-in): **generalising can also generalise wrongly**. The difference part is exactly 0 when the ranks are the same or the suits are the same,
so pairs and suited hands show at a glance, and 22 comes out right. Remember this in step 4 when encoding hold'em's 5-7 cards: just adding the card vectors together loses the relations between cards.

**The yardstick** (`Yardstick`): exploitability for real cards, computed exactly with a big 1326 × 1326 table (numpy, no sampling).
When the strategy ignores suits, it reads exactly the same as the Phase 3 exploitability (there is a test).

**Still missing**: with few samples (3 iterations, 30K traversals) the network scores 0.07, worse than the 169-class table's 0.02; that is too few iterations and has nothing to do with the network.
In this game each player makes only one decision; real hold'em has four streets, which is the business of steps 4 and 5.

### Step 4: handing hold'em infosets to the network, measuring speed (`deep/hunl.py`)

```bash
pnpm poker:deep holdem                                    # how an infoset becomes a row of numbers; how big the network is
pnpm poker:deep holdem --spot "As Kd" "7h 6h 2c" pc/xp    # look at another infoset
pnpm poker:deep holdem --reader                           # teach it to read cards first (about 20 seconds), saved to data/models/reader.pt
pnpm poker:deep holdem --speed                            # how long sampling, asking the network and training each take
pnpm poker:deep holdem --try 30                           # small trial training of 30 iterations (about 2 minutes), then play against random and against the tabular AI
pnpm poker:deep holdem --try 30 --scratch                 # comparison: no pre-trained card reader, learn everything from scratch
```

The default betting scheme is `p/3` (pot, all-in, at most 3 raises per street), because the tabular AI shipped with the code uses this scheme and the two can play at the same table;
`--sizes hp --cap 3` switches scheme. `--reader` and `--try` need the deal pool first (`pnpm poker:buckets --build 400000`).

The game is still the scaled-down heads-up hold'em from Phase 3, only the cards are no longer bucketed: an infoset spells out every card you can see,
for example `AsKd7h6h2c:pc/xp` (`raw_game`). There are about 5×10¹³ such infosets on p/3, and no table can hold them.

**An infoset becomes a row of numbers** (`StateEncoder`, 95 numbers in all on p/3):

| Part | How many numbers | What it is |
|---|---|---|
| Cards | 7 | The ids of 2 hole cards + 5 board card slots, with 52 for cards not dealt yet (the step 1 format). Turning ids into vectors is the network's job |
| Betting sequence | 4 streets × 5 positions × 4 kinds of action = 80 | What the n-th action on which street is; the matching cell is set to 1 (the step 2 method), with no information lost |
| Ready-made numbers | 8 | Which street (4 cells), which seat, how big the pot is (as a logarithm), what fraction of the pot a call costs, how much is left in hand |

The network (`HoldemNet`, 97K parameters): in the card part each card first becomes a vector, the vectors are added up by hole cards / flop / turn / river, and go through two layers;
the betting part goes through one layer; the two sides are joined and go through two more layers, giving one number per action.

This step measured three things, and each directly decides how step 5 is done.

**1. Questions to the network should be asked in batches.** Asking the network once takes 41 microseconds, while a table lookup takes under 1 microsecond; asking about 1000 infosets at once takes only 0.5 milliseconds.
So `DeepCFR(batched=True)` uses a different walk (`_sweep`): 1000 traversals go down together, the states in the same layer where it is the opponent's turn are collected into one batch
and the network is asked once; the learner's own infosets wait until everything has been walked and are then asked in one batch. What it computes is the same as the original one-by-one walk (`_walk`),
and this was checked on Kuhn, Leduc and push/fold (Leduc 0.1235 vs 0.1238, push/fold 0.0033 vs 0.0034).

| Walk (p/3) | Per state | Traversals per second |
|---|---|---|
| Network, asked one at a time | 27 microseconds | 1,900 |
| Network, asked in batches | 3.6 microseconds | 13,700 |
| Table (cards in 10 buckets) | 0.7 microseconds | 39,400 |

**2. Learning to read cards from scratch is too slow.** Deep CFR trains the regret network from scratch every iteration (measured in step 2: continuing is worse).
But "understanding 7 cards" takes a long time to train by itself. Take the step 1 test question (look at cards, guess hand strength) and train it the per-iteration way; the average error on unseen cards:

| Training steps (512 samples per step) | 1000 | 3000 | 10000 |
|---|---|---|---|
| Average error (points) | 7.2 (river 11.2) | 3.5 | 2.2 |

At 1000 steps per iteration the network cannot even tell what hand it has on the river, let alone learn from regret samples that are few and noisy.
The things that helped in step 3, "comparing cards pair by pair", counting how many of each rank and suit, and passing each card through a layer first, were all tried here: with 7 cards they do not help (2.1-2.4, the same as without them).

**3. The fix: teach it to read cards first.** `train_reader` uses the step 1 test question to train the card-reading half of the network (10K steps, 18 seconds, error 1.95 points) and saves it.
After that, every iteration's new network gets this half installed and frozen, and only learns from scratch "how to play once the cards are understood" (61K parameters).
The cards are still not bucketed: that half outputs 128 numbers, not a bucket.

On p/3, train 30 iterations each with 3000 traversals per player per iteration (90K in all, about 2 minutes), then play 10K deals against the tabular AI shipped with the code (10 buckets, trained 9.2M iterations),
each deal twice with the seats swapped. Average bb lost per hand (less is better):

| | vs tabular AI, per hand |
|---|---|
| Network, real cards, learning to read cards from scratch | −1.62 ±0.14 |
| Table (cards in 10 buckets), the same 90K traversals | −0.79 to −0.99 ±0.12 |
| **Network, real cards, card reader trained first** (3 runs) | **−0.24 to −0.48 ±0.09** |

Two more comparisons were made while investigating (20K deals, ±0.06-0.11):

| Traversals | Table (10 buckets) | Network, learning to read cards from scratch | Network, input replaced by ready-made buckets | Card reader trained first, then trained further | Card reader trained first, frozen |
|---|---|---|---|---|---|
| 30K | −1.47 | −1.98 | −0.84 | −1.17 | −0.56 |
| 90K | −0.95 | −1.68 | −0.57 | −1.01 | −0.31 |
| 300K | −0.66 | −1.21 | −0.64 | −0.51 | −0.23 |
| 1M | −0.20 | | | | |

- **The network itself is fine**: with the input replaced by ready-made buckets, it is even better than the table at the same number of traversals. The whole gap is in "learning to read cards from scratch".
- **Frozen is better than training further**, and also faster (one training step takes 0.6 milliseconds, against 1.0 milliseconds from scratch).
- **The pre-trained card reader is better than 10 buckets**: at the same 90K traversals, −0.31 vs −0.57. The table needs 300K-1M traversals to reach this level.
- Making the network bigger (width 256) or training more per iteration (3000 steps) did not help "learning to read cards from scratch".

Against the random opponent every strategy wins 2-4 bb per hand; that column is only used to confirm "it is learning" and cannot rank them.

**Where the time goes** (p/3, 30 iterations × 3000 traversals per player): sampling 68 seconds, training the regret network 55 seconds. The better the play, the deeper one traversal goes
(regret samples rise from 9 per traversal to over 12), so sampling time grows with the number of iterations.

**Still missing, left for step 5**: it trained for only 2 minutes on p/3 and is still 0.3 bb per hand behind the tabular AI; the only yardstick is "playing the tabular AI";
the sample memory stores 95 numbers per sample (about 380 MB for 1M samples), and before the real training run the card part could be replaced by the 128 precomputed numbers to save time;
saving and loading models is not done yet.

### Step 5: the real training run (`deep/train.py`)

```bash
pnpm poker:deep train              # see how far it has got: training table, curve, exploiter result, preflop strategy
pnpm poker:deep train 16           # train 16 more minutes (resumes from last time; add --fresh to start over)
pnpm poker:deep train --curve      # every snapshot plays 20K hands each against the random opponent and the tabular AI
pnpm poker:deep train --exploit    # train an exploiter against it (100K iterations by default), and measure the tabular AI the same way
```

The deal pool and the pre-trained card reader must exist first (`pnpm poker:buckets --build 400000`, `pnpm poker:deep holdem --reader`).
The default scheme is still `p/3`, and `--sizes hp --cap 3` switches scheme; each scheme's files go in their own directory.

The algorithm has nothing new: `DeepCFR` from step 2 (asked in batches), the encoder and network from step 4 (the card-reading half trained first and frozen).
What this step adds is the three things needed to "train for a long time", all under `data/models/<scheme>-deep/` (not in version control):

| File | What it is |
|---|---|
| `checkpoint.pkl` | The training state: three sample memories, two regret networks, the random number state (`DeepCFR.state()` / `restore()`). Next time it resumes from where it stopped, and the result is exactly the same as training in one go (there is a test). About 1.3 GB when the sample memories are full |
| `policy.pt` | The model: the average strategy network, 400 KB. The file carries the betting scheme and the network size, and `load_policy(path)` reads it back as a strategy ready to sit at the table, with no other file needed |
| `snapshots/` | One copy of the model kept at 30 seconds, 1 minute, 2 minutes... of training (doubling each time), used to draw the curve |
| `training.json`, `curve.json`, `exploit.json` | The training table and the results of the two yardsticks |

Training time counts only sampling and training the regret network; taking a snapshot (training the policy network once) is counted separately, about a minute and a half each time.

**Two yardsticks**

1. **The curve** (`--curve`): every snapshot plays tens of thousands of hands each against the random opponent and the tabular AI shipped with the code, each deal twice with the seats swapped.
   The result against the tabular AI is the main yardstick: it is a fixed, strong enough reference, and every snapshot along the way is compared with it.
2. **Being exploited** (`--exploit`): freeze the model and train an exploiter against it (`Exploiter`, the Phase 3 method,
   with the network now as the side being exploited), and see how much it can win per hand on average. An exploiter is trained against the tabular AI with the same method and the same number of iterations, and the two are put side by side.
   The exploiter itself sees cards in 10 buckets and learns with a table, so it finds only part of the leaks and this number is a lower bound; the numbers can only be compared when the iteration counts are the same.

**How the training settings were chosen**

First, five settings were tried with 4 minutes of training each (against the tabular AI, 40K hands each, standard error 0.04-0.05; in this round the policy network still used 512 samples per step):

| Traversals per player per iteration | Regret network steps | Iterations in 4 minutes | Loss per hand to the tabular AI |
|---|---|---|---|
| 3,000 | 1,000 | 50 | 0.28 |
| 10,000 | 1,000 | 28 | 0.28 |
| 10,000 | 2,000 | 24 | 0.25 |
| 10,000 | 4,000 | 17 | 0.39 |
| 30,000 | 2,000 | 12 | 0.39 |

The first three cannot be told apart, and the first one stayed at 0.28 all the way from 1 minute to 4 minutes. To find where it was stuck, the third setting's training state was examined:

| Same training state, a different way of getting the strategy | Loss per hand to the tabular AI |
|---|---|
| Policy network: 20K steps, 512 samples per step (the original way) | 0.25 |
| Policy network: 60K steps, 512 per step | 0.21 |
| Policy network: 10K steps, 4,096 per step | 0.19 |
| Policy network: 20K steps, 4,096 per step | 0.13 |
| Policy network: 5K steps, 16,384 per step | 0.14 |
| No policy network, play directly from the last iteration's regret network | 0.14 |

**The weak link is the policy network at the end, not the training before it**: with the same samples, letting it see several times more samples per step halves the loss.
Policy samples are a record of each iteration's strategy, and the same kind of spot has different answers in different iterations; when each step sees few of them, the network swings along with that small batch.
So the default settings became: 10K traversals per player per iteration, 2,000 steps for the regret network (512 per step), 20K steps for the policy network (4,096 per step).

Two other things that were tried and did not help:

- Cutting off actions with very small probability when playing (threshold 5%-30%): once the policy network is well trained, it is between 0.12 and 0.16 with or without the cut, and no difference shows.
- Also raising the regret network to 2,048 samples per step: the same 4 minutes only fit 9-15 iterations and it loses 0.44-0.60, which is worse. The regret network is retrained every iteration, so the number of iterations matters more.

**Results** (`p/3`, single core, 16 minutes of training, plus 6 snapshots taking about 13 minutes in total):

| Trained for | Iterations | Traversals (per player) | vs Random, per hand | vs tabular AI, per hand |
|---|---|---|---|---|
| 34 seconds | 5 | 50K | +3.63 | −0.80 |
| 62 seconds | 8 | 80K | +3.17 | −0.57 |
| 2 minutes | 16 | 160K | +2.23 | −0.34 |
| 4 minutes | 33 | 330K | +1.89 | −0.15 |
| 8 minutes | 65 | 650K | +1.93 | −0.22 |
| 16 minutes | 130 | 1.3M | +1.86 | −0.11 |

40K hands each; the standard error of the tabular AI column is 0.04-0.06. The curve goes down all the way, and the ups and downs between the last two or three points are within the error.
The network trained for 16 minutes loses 0.11 bb per hand to the tabular AI (which had also trained for 16 minutes at the time, 9.2M iterations); after 2 minutes of training in step 4 it was 0.24-0.48.
It is normal for the random column to shrink with training: what a random opponent fears most is constant raising, and a strategy closer to equilibrium actually wins less from it.

**Being exploited** (each exploiter trains 100K iterations, then plays 40K hands; average bb won from the target per hand):

| Target | Won from it per hand |
|---|---|
| Network (real cards, trained 16 minutes) | 0.77 ±0.07 |
| Tabular AI (cards in 10 buckets) | −0.43 ±0.05 (the exploiter loses instead) |
| Random | 11.83 ±0.17 |

**This yardstick says something different from the previous one**: head to head, the network is only a little worse than the tabular AI; but an exploiter trained against it for 100K iterations wins 0.77 bb per hand,
while the same budget finds nothing to gain from the tabular AI. In other words the network's strategy has leaks that the tabular AI's play never runs into, but that can be found by looking for them on purpose.
Possible reasons (not checked one by one): in spots that are rarely reached the network is "guessing", while every cell of the table that was reached holds numbers actually accumulated there;
the policy network still has fitting error; and noise shows in the preflop 13×13 chart too (for example 82s raises 37%).
This is the first thing to investigate next, and it is also why one yardstick is not enough.

**Still missing**: it trained for only 16 minutes on `p/3`, on a single core; the cause of the exploited number has not been investigated; taking snapshots is too slow (training the policy network once takes a minute and a half,
and most of the time goes into passing the cards through the frozen card reader again at every step, which could be precomputed and stored); it has not yet played the rule-based bots at the real table (step 6).

**Loading it for use** (this is what step 6 relies on to get back to the table):

```python
from holdem.deep.train import load_policy, spot

meta, player = load_policy(path)          # the description (scheme, how long it trained...) and a strategy ready to sit at the table
spot(player, "AsKd7h6h2c:pc/xp")          # the probability of each action at this infoset
```

Evidence that it is right (`tests/test_deep_train.py`): train 2 iterations, save, load and train 2 more, and every number in the sample memories and the networks is the same as training 4 iterations in one go
(both walks, one at a time and in batches, are tested); a loaded model gives the same answers as the network during training; resuming goes by the settings saved last time;
when the opponent folds at every chance, the exploiter learns to bet every hand.

### Step 6: back to the table (`deep/agent.py`)

```bash
pnpm poker:deep arena                          # network vs the three rule-based bots and the tabular AI, 20K deals × 2 each (about a minute and a half)
pnpm poker:deep arena --vs random --deals 2000 # another opponent, fewer hands
pnpm poker:deep arena --hero net:p3-deep       # use a model you trained (a directory name under data/models/)
pnpm poker:deep play                           # you play heads-up against the network (same as poker --bots n)
```

`deep arena` is the Phase 3 arena (`arena.py`) that also knows two more kinds of bot, `net` and `net:name`, with the default hero switched to the network.

**Results** (real engine, every hand starts again at 100 bb, the same 20K deals × 2; unit: bb/100 won ± standard error):

| Opponent | Network (p/3, trained 16 minutes) | Tabular AI (p3-k10, the Phase 3 numbers) |
|---|---|---|
| Calling station | +97.6 ±8.7 | +136.2 ±8.2 |
| Tight-aggressive | +52.1 ±5.6 | +50.8 ±4.9 |
| Loose-aggressive | +122.0 ±9.5 | +120.5 ±8.8 |
| Random | +144.5 ±9.2 | +188.0 ±10.2 |
| The two against each other | −14.3 ±5.6 | |

The goal of this phase, **clearly beating the three rule-based bots without hand strength buckets**, is reached: even the closest match (against Tight-aggressive) is more than 9 times the error.
"If possible, not losing to the tabular AI" was not achieved, though not by much: head to head it loses 14 bb/100 (2.5 times the error, which counts as significant), the same number as the
0.11 bb per hand measured at the scaled-down table in step 5; it ties against Tight-aggressive and Loose-aggressive, and wins less against Calling station and Random, the two opponents that "do not fold much" (39 and 44 bb/100 less).
Why exactly these two opponents was not investigated.

**What the network bot does on every action** (`NetBot.act(view)`) is the same three things as the blueprint bot, and only the 2nd differs.
So the 1st and 3rd, and "the conservative play when nothing matches", were pulled out of `BlueprintBot` and put into `TreeBot`, which both share:

```python
class NetBot(TreeBot):
    def key(self, view, node):                 # the visible cards go into the infoset as they are: "QsJdQh8c3d:pc/x"
        return raw_cards(view.hole, view.board) + ":" + node.history

    def probs(self, view, node):               # ask the network: how often to play each action available at this node
        return self.player.ask(self.key(view, node), self.tree.expand(node).actions)
```

| | Tabular AI | Network |
|---|---|---|
| How it reads cards after the flop | Computes hand strength on the spot and finds which of the 10 buckets it is | Computes nothing; every card goes to the network as it is |
| How long one action takes | 2 microseconds preflop, about 900 microseconds after the flop (computing hand strength) | About 50 microseconds everywhere |
| When it has no answer | The infoset is not in the table (about 0% against the rule-based bots) | Never: it has an answer for any cards |
| Leaving the betting tree | Less than 0.1% against the rule-based bots, 2%-4% against the random one | The same |
| File shipped with the code | `data/blueprint.json.gz`, 111 KB | `data/policy.pt`, 393 KB |

**The rule of not depending on PyTorch still holds**: `arena.py` and `cli.py` load `holdem.deep.agent` only when the network is really used,
and without PyTorch installed everything else works as usual (`poker --bots n` tells you how to run it). The test that "the other modules do not load torch" was not changed.

Evidence that it is right (`tests/test_deep_agent.py`): walk 200 random hands in the training game and replay the same hands on the real engine, and at every infoset the name the bot builds
is exactly the same as in training (what the network sees at the table is what it saw in training); the actions the network gives become legal chip amounts; the network is not asked when play leaves the betting tree;
swapping the opponent's hole cards and the undealt cards does not change the decision; the model shipped with the code plays 150 hands against the rule-based bots with no engine error and chips conserved; over 1500 deals against the random opponent it clearly wins.

**Honest limits** (the three from Phase 3 step 6 still apply: the opponents never change their play, every hand resets to 100 bb, very small bets are read as bigger):

- Head to head it is only a little behind, but step 5 measured that it is **easier to exploit** (an exploiter wins 0.77 bb per hand from it, while the same budget finds nothing to gain from the tabular AI).
  The rule-based bots do not exploit anyone, so the numbers in this step do not show this difference; an opponent that learns would be another matter.
- It trained for only 16 minutes, on a single core, on `p/3` (only two raise sizes, pot and all-in). The network's advantages, no hand-made buckets and room for any number of infosets,
  only show with finer betting schemes and longer training; here the tabular AI is still slightly stronger in the same time.
- The web version (`web/`) runs Pyodide in the browser and has no PyTorch, so for now it cannot invite the Network AI.
  To invite it, the network's forward pass would have to be rewritten in numpy (the mahjong project did the same thing).

**Phase 4 ends here.** What could be done next: find out why it can be exploited; train longer (several cores, precomputing the frozen card reader); finer betting schemes;
export the model to numpy for the web version.

Outside this phase, places where the tabular version could still get stronger cheaply: more training, CFR variants that converge faster, expanding hand strength from one number to two ("strong now" / "may be strong later"), and cutting more buckets.

## Phase 5: opponents that play like people (started)

The AIs of phases 3 and 4 only know the two raise sizes of their betting tree (pot and all-in) and only play heads-up, so they feel like machines.
This phase goes the other way: **learn from hands real people played**, to get opponents with human habits, at a six-player table.
The goal here is character, not strength.

### Step 1: a clone of the professionals (`phh.py`, `deep/clone.py`)

```bash
git clone --depth 1 https://github.com/uoftcprg/phh-dataset data/phh/phh-dataset   # 10,000 public hands, 43 MB, not in git
uv run python -m holdem.phh        # replay them on our engine and check the final stacks
pnpm poker:clone --train           # train a clone of the professionals (about 5 seconds); --who pluribus or --who MrBlue for others
pnpm poker:clone --style           # style numbers: the real players next to six clones playing each other
pnpm poker:clone --personas        # style numbers of the five characters (step 3)
pnpm poker:clone --export          # write the trained clone as src/holdem/data/clone.json.gz (the file the game ships)
pnpm poker --bots ppppp            # sit down at a six-player table with five of them (the letter p mixes with c / t / l; no PyTorch needed)
```

**The data.** The 10,000 hands Pluribus played against 13 professionals (Brown and Sandholm 2019; six players, 100 bb, every hole card visible),
from the public [PHH dataset](https://github.com/uoftcprg/phh-dataset). The professionals appear under code names (MrBlue, Eddie, ...).

**The idea** is called behavior cloning, and it is the same kind of learning as phase 4 step 1 (examples with known answers), not CFR:

```text
  a hand from the file                          one example per decision
  ┌──────────────────────┐   replay on    ┌──────────────────────────────────────────────┐
  │ p4 raises to 210     │   our engine   │ input:  what p4 saw (his View)               │
  │ p1 calls             │ ─────────────► │         2 hole cards, board, pot, stacks,    │
  │ flop 7d 5h 9d ...    │   (phh.py)     │         position, the betting so far         │
  └──────────────────────┘                │ answer: what he did (raise, 0.45-0.6 pot)    │
                                          └──────────────────────────────────────────────┘
                                                              │ 68,000 of these
                                                              ▼
       View at our table ──► network ──► chance of each of 11 actions ──► draw one ──► chips
                                         fold, check/call, 8 raise sizes, all-in
```

Nobody tells the network what wins. It is shown a spot, guesses what the player did, is told the real answer, and adjusts; after enough spots
its guesses match how often these players really fold, call and raise in such a spot. Playing is then just "guess what they would do, and do that",
so it copies their habits, including the bad ones.

Three choices worth knowing:

- **Replay instead of parsing.** `phh.replay()` feeds each hand to `game.py` and takes `game.view(seat)` before every action. So the network trains on the very
  object a bot gets at our table, and nothing has to be translated at play time. Check: the engine's final stacks equal the file's in 9,992 of 10,000 hands (the other 8 are left out).
- **Raise sizes are classes, not a tree.** A raise is "call, then add a fraction of the pot"; the fraction falls into one of 8 classes (below 0.3 pot ... above 2.5 pot) or all-in,
  and at play time the chips are drawn inside the class. Any size can come out, and no betting tree limits the number of raises.
- **The card reader is borrowed.** 68,000 decisions are far too few to learn to read seven cards, so the card half of the network is the one pre-trained in phase 4 step 4
  (`data/models/reader.pt`), frozen. The rest of the input is 34 numbers computed from the View (street, position, pot, cost to call, stacks, raises and callers so far, who raised last).

**Results** (professionals pooled, 15 passes over the data, 5 seconds; every 10th hand held out):

| | Loss on held-out hands | Right kind of action (fold / check-call / raise) |
|---|---|---|
| Never looks at its cards (counts by street and betting only) | 1.006 | 68.6% |
| The clone | 0.569 | 86.3% |

It cannot reach 100%: the players mix on purpose, so the same spot has several right answers.
The better test of "does it play like them" is style. Six clones played 3,000 hands against each other:

| | Real professionals | Six clones | Real Pluribus |
|---|---|---|---|
| Plays the hand | 26.3% | 26.2% | 26.4% |
| Raises preflop | 17.5% | 17.5% | 17.7% |
| 3-bets when facing one raise | 7.9% | 7.7% | 7.3% |
| Typical opening raise | 2.25 bb | 2.31 bb | 2.25 bb |
| Bets when checked to, after the flop | 32.4% | 31.9% | 33.7% |
| Folds to a bet, after the flop | 51.8% | 50.7% | 48.0% |
| Bets and raises per call, after the flop | 2.26 | 2.22 | 2.34 |
| Typical bet after the flop | 0.50 pot | 0.58 pot | 0.50 pot |
| Bets bigger than the pot | 8.5% | 10.1% | 10.6% |

Heads-up in the arena (a table size it never saw), over 10,000 hands each, in bb/100: +53 ±10 against the calling station, +19 ±9 against tight-aggressive,
+80 ±14 against loose-aggressive, +100 ±16 against random (`pnpm poker:arena --hero clone`).

**Honest limits**

- These players are all strong professionals, and they are alike: between the 13 of them "plays the hand" only ranges from 21% to 31% and 3-bets from 6% to 11%.
  So this data gives one character (a solid professional), not a cast of different ones. A wild or a passive character needs other data, where such players exist.
- Style is matched on averages. Whether it bluffs in the same spots as a person was not measured.
- The sizes inside a class are drawn evenly, so it does not prefer the round amounts people like; the typical bet after the flop is a little too big (0.58 against 0.50 pot).
- Imitation has no notion of winning. Off the paths the professionals walked (a very odd bet from you, short stacks) it has seen few examples and may play nonsense.

### Step 2: the clone on the web table, without PyTorch (`clone.py`)

The web page runs our Python in the browser, where PyTorch does not exist. Training still needs it; playing does not have to:

```
trained network (PyTorch, data/models/clone-pros.pt)
      |  clone --export: write every weight as a plain number
      v
src/holdem/data/clone.json.gz (337 KB, committed)
      |  holdem/clone.py: look up 7 card vectors, then 6 layers of "multiply, add, keep what is positive"
      v
the same probabilities, in plain Python: command line, arena and browser
```

A network is only arithmetic: about 90,000 multiplications for one decision here. PyTorch does that fast and can also work out
how to change the weights (training); for a single decision of a small network plain Python is enough.
`holdem/clone.py` holds everything used at the table (what a `View` becomes, the arithmetic, turning the output back into chips)
and `deep/clone.py` imports it for training, so the network is shown the same inputs in both places.

- **Same answers**: over 597 decisions the largest difference to PyTorch in any probability is 0.00001 (the file keeps 6 digits); a test compares the two.
- **Speed**: 0.9 ms per decision on the command line (not timed inside the browser; the table shows no delay).
- **The web table now asks for a level instead of single opponents**, and starts as a six-player table at the first one:
  **Pro** seats opponents that learned the game (pro clones, since step 3 each with a character; heads-up the Blueprint AI, which is stronger one-on-one),
  **Casual** seats the three rule-based styles, drawn at random per seat and revealed when the game ends.
  The random bot is no longer offered on the web; it stays in the code as a yardstick.

### Step 3: one network, five characters (`PERSONAS` in `clone.py`)

The clone copies 13 professionals who all play alike, so a table of clones was five copies of one solid player.
Until there is data with really different people in it, characters are made by leaning the one network we have:

```
network: one score per action  ->  + the persona's fixed numbers  ->  probabilities  ->  roll the dice
                                     Maniac:  fold -2, every raise +2, bigger sizes up to +3
                                     Rock:    fold +2
```

Adding 1 to a score makes that action 2.7 times more likely against the others, whatever the cards. So which hands are good
and which spots are dangerous is still the professionals' judgement; the persona only leans it. A maniac still folds 7-2 more
often than aces. These numbers are **set by hand, not learned from anyone**; they were tuned with the style yardstick until
each character's numbers looked like its name (`pnpm poker:clone --personas`, one persona at a table with five solid pros, 3,000 hands each):

| | Solid pro | Maniac | Calling station | Rock | Gambler |
|---|---|---|---|---|---|
| Plays the hand | 26% | 46% | 49% | 17% | 25% |
| Raises preflop | 18% | 42% | 17% | 12% | 20% |
| 3-bets | 9% | 41% | 2% | 5% | 18% |
| Bets when checked to, after the flop | 34% | 60% | 4% | 27% | 28% |
| Folds to a bet, after the flop | 52% | 37% | 17% | 65% | 43% |
| Typical bet after the flop | 0.57 pot | 0.75 pot | 0.65 pot | 0.55 pot | 1.14 pot |
| Bets bigger than the pot | 9% | 34% | 13% | 9% | 59% |

The Maniac and the Gambler may also size a raise up to 8 pots (the others stop at 4), so opening raises of 10 or 20 big blinds
now happen, rarely: 2 of the Gambler's 362 opens in 3,000 hands were 10 bb or more, the largest 20 bb; the solid pro never opened above 4.1 bb.

On the web, each Pro seat draws a character (the solid pro is twice as likely as each of the others) and, as at the Casual level,
it is revealed only when the game ends.

Honest limits: the characters are caricatures drawn with five numbers, the same lean on every street and in every spot; a real
loose player is not loose in the same way everywhere. How strong each one is was not measured (the Maniac and the Calling station surely lose chips). They differ only by the dice, not by character.

**Next**: the large online collection in the same dataset (36 million hands of ordinary players from 2009, including six-player tables), grouped by style
(loose, tight, passive, wild), one clone per group. Two things have to be checked in the files first: whether a player keeps one id across hands, and how much of the hole cards is visible.
