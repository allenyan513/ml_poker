# Phase 2: learning CFR on small games (done)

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


## Leduc poker (`toy/leduc.py`)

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

## What to know before scaling up to hold'em

10K iterations of Leduc take 17 seconds, because every iteration walks the whole tree. Heads-up no-limit hold'em has an astronomical number of infosets and the whole tree cannot be walked,
so the next phase needs two new things: **abstraction** (merging similar cards and similar bet sizes into one class) and **sampling** (MCCFR: each iteration walks only a small part of the tree).

