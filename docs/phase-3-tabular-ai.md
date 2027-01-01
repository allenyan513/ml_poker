# Phase 3: scaling up to heads-up no-limit hold'em (done)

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

## Step 1: sampled CFR (`toy/mccfr.py`)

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

## Step 2: push/fold (`preflop.py`, `toy/pushfold.py`)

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

## Step 3: betting abstraction (`blueprint/betting.py`, `blueprint/game.py`)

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

**The betting tree (`blueprint/betting.py`)** only knows about bets, not cards: a betting state is fully determined by the string of actions before it.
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

**The scaled-down hold'em (`blueprint/game.py`)** puts real cards and the betting tree together. It is again written to the `toy/base.py` interface, and sampled CFR runs on it without changing a line.
Two differences from the small games: the possible deals cannot be listed, so only `draw()` is provided, which means the original CFR and exploitability, which walk the whole tree, cannot be used here;
all 9 cards are dealt at the start and stored in the state, board cards are only turned over as play reaches each street, and no more dealing happens in the middle of a hand.

**What this step has not solved yet**: the cards are not abstracted. Infoset = "the cards you can see" + "the string of betting actions". With the default scheme and no card abstraction there are about 1,600T infosets;
sampled CFR runs but learns nothing (almost every infoset is seen only once, `test_cards_plug_decides_how_many_infosets`).
Merging the post-flop cards into 50 buckets gives 1.86M, and 200 buckets gives 7.4M. How to merge is step 4, which plugs into the `HeadsUp(cards=...)` parameter.
Which betting scheme to train with is decided in step 5: hp/3 does about 8.6M iterations an hour, and if that is not enough we fall back to p/3.

Evidence that it is right (`tests/test_blueprint_betting.py`, `tests/test_blueprint_game.py`): 6 configurations each walk 300 random hands, and every step is replayed as it is in the real Phase 1 engine.
The player to act is the same, every action is legal, and the final result is the same; the tree counts match an honest walk over every node.

## Step 4: card abstraction (`blueprint/abstraction.py`)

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

## Step 5: training the blueprint (`blueprint/train.py`)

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

## Step 6: back to the table (`blueprint/bot.py`, `arena.py`)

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

