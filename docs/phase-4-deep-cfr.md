# Phase 4: a neural network in place of the strategy table (done)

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

All code that needs PyTorch is in the training directories (`src/holdem/nets/` and `src/holdem/deepcfr/` for this phase; it was `src/holdem/deep/` until the code was regrouped by training method on 2026-12-31), and the dependency is in a separate group (`uv run --group ml ...`; `pnpm poker:net` already includes it).
The game, the rule-based bots and the tabular AI still use only the standard library, and tests guard this.

## Step 1: the first neural network: look at cards, guess hand strength (`nets/strength.py`)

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

## Step 2: minimal Deep CFR (`deepcfr/cfr.py`)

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

## Step 3: the network looks at the two cards directly and learns "push/fold" (`deepcfr/pushfold.py`)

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

## Step 4: handing hold'em infosets to the network, measuring speed (`deepcfr/game.py`, `nets/reader.py`)

```bash
pnpm poker:deep holdem                                    # how an infoset becomes a row of numbers; how big the network is
pnpm poker:deep holdem --spot "As Kd" "7h 6h 2c" pc/xp    # look at another infoset
pnpm poker:deep holdem --reader                           # teach it to read cards first (about 20 seconds), saved to data/models/nets/reader.pt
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

## Step 5: the real training run (`deepcfr/train.py`)

```bash
pnpm poker:deep train              # see how far it has got: training table, curve, exploiter result, preflop strategy
pnpm poker:deep train 16           # train 16 more minutes (resumes from last time; add --fresh to start over)
pnpm poker:deep train --curve      # every snapshot plays 20K hands each against the random opponent and the tabular AI
pnpm poker:deep train --exploit    # train an exploiter against it (100K iterations by default), and measure the tabular AI the same way
```

The deal pool and the pre-trained card reader must exist first (`pnpm poker:buckets --build 400000`, `pnpm poker:deep holdem --reader`).
The default scheme is still `p/3`, and `--sizes hp --cap 3` switches scheme; each scheme's files go in their own directory.

The algorithm has nothing new: `DeepCFR` from step 2 (asked in batches), the encoder and network from step 4 (the card-reading half trained first and frozen).
What this step adds is the three things needed to "train for a long time", all under `data/models/deepcfr/<scheme>-deep/` (not in version control):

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
from holdem.deepcfr.train import load_policy, spot

meta, player = load_policy(path)          # the description (scheme, how long it trained...) and a strategy ready to sit at the table
spot(player, "AsKd7h6h2c:pc/xp")          # the probability of each action at this infoset
```

Evidence that it is right (`tests/test_deepcfr_train.py`): train 2 iterations, save, load and train 2 more, and every number in the sample memories and the networks is the same as training 4 iterations in one go
(both walks, one at a time and in batches, are tested); a loaded model gives the same answers as the network during training; resuming goes by the settings saved last time;
when the opponent folds at every chance, the exploiter learns to bet every hand.

## Step 6: back to the table (`deepcfr/bot.py`)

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
| File shipped with the code | `data/blueprint.json.gz`, 111 KB | `data/deepcfr.pt`, 393 KB |

**The rule of not depending on PyTorch still holds**: `arena.py` and `cli.py` load `holdem.deepcfr.bot` only when the network is really used,
and without PyTorch installed everything else works as usual (`poker --bots n` tells you how to run it). The test that "the other modules do not load torch" was not changed.

Evidence that it is right (`tests/test_deepcfr_bot.py`): walk 200 random hands in the training game and replay the same hands on the real engine, and at every infoset the name the bot builds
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

