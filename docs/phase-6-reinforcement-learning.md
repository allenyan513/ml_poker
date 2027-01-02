# Phase 6: reinforcement learning (in progress)

[Back to the README](../README.md)

The goal: one neural network that plays tables of 2 to 9 players and adapts to whoever sits there, trained by
reinforcement learning. The Pro AI (phase 5) is the baseline in three ways: the yardstick (the new model among Pro AIs
in the ring arena), the starting weights, and the first training opponents. Built in small steps; each step below is one.

```
uv run python -m holdem.rl.env                    # step 1: a learner picking random legal actions, against Pro AIs
uv run --group ml python -m holdem.rl.train     # step 2: a fresh network and a copy of the Pro AI, same test
uv run --group ml python -m holdem.rl.train collect        # step 3: what one batch of experience looks like
uv run --group ml python -m holdem.rl.train learn fresh    # step 4: a blank network learning against Pro AIs (6 minutes)
uv run --group ml python -m holdem.rl.train learn pro      # step 4: the same rule starting from the Pro AI
uv run --group ml python -m holdem.rl.train critic         # step 5: what the critic learns and how much luck it removes
uv run --group ml python -m holdem.rl.train learn fresh critic     # step 5: step 4's runs with the critic
uv run --group ml python -m holdem.rl.train learn pro big          # step 6: 40,000 hands per batch on every core (4 minutes)
uv run --group ml python -m holdem.rl.train learn pro big ppo      # step 7: the same with PPO; saves data/models/rl/pro-ppo.pt
uv run --group ml ring --table "rl:pro-ppo,clone*5"               # step 7: seat the saved policy in the ring arena
uv run --group ml python -m holdem.rl.train models                 # step 9: every saved policy with its record
uv run --group ml python -m holdem.rl.train learn v1 big ppo vs=pro,pro,t,l,c   # step 9: go on from a saved model
```

## Step 1: the table as an environment (`rl/env.py`)

```
state, mask = env.reset()                     deal a hand, play the opponents up to the learner's first decision
state, mask, reward, done = env.step(cell)    play the learner's action, then the opponents until its next turn
```

- **State**: the row the Pro AI already reads (7 card ids + 34 numbers about the betting), so its network can be reused.
- **Action**: one of the Pro AI's 11 cells (fold, check/call, 8 raise sizes by pot fraction, all-in); `mask` marks the legal ones.
- **Reward**: 0 until the hand ends, then the big blinds won or lost. One hand is one episode.
- **Opponents are part of the environment**: `step` plays them itself. Every hand draws a table size from 2 to 9
  and a button position; all stacks start at 100 bb.

A learner that picks any legal action loses 343 bb/100 to a table of Pro AIs (2,000 hands). That is the floor.

## Step 2: the policy (`rl/train.py`)

A policy looks at a state and picks an action. Here: the Pro AI's network (`HoldemNet`), scores of illegal cells pushed
down, softmax, and the action drawn from those probabilities (drawn, not the likeliest: poker needs mixing, and
learning needs to try things).

| Learner | bb/100 against Pro AIs, tables of 2 to 9, 4,000 hands |
|---|---|
| Random legal actions | −343 |
| Fresh network (random weights) | −276 ±57 |
| Copy of the Pro AI (`Policy.from_pro`) | +13 ±14 |

Starting from the Pro AI is worth about 290 bb/100 before any learning. The standard error after 4,000 hands is 14
bb/100, so a training gain has to be clearly larger than that to count.

## Step 3: experience (`collect`)

`collect(policy, env, hands)` plays hands with the policy as it is and returns a `Batch`: one row per decision
(state, mask, action) plus the result of the hand that decision belonged to, copied onto every row of the hand.

2,000 hands of the Pro AI's copy give 3,128 decisions, 1.6 per hand. 45% of the hands end at exactly 0 (folded before
putting chips in). The average result is −0.06 bb and the standard deviation 8.3 bb: the signal is about a hundred
times smaller than the noise, which is why poker needs far more experience than a lander game.

## Step 4: the first learning rule, plain policy gradient (`reinforce`, `train`)

After each batch: make every action that was followed by a better-than-average result a little more likely, and
every action followed by a worse one a little less likely.

```
better = returns - returns.mean()                 # compared with this batch's average hand
loss   = -(log(probability of the action taken) * better).mean()
```

One gradient step per batch, then the changed network plays the next batch. 30 batches of 2,000 hands against Pro
AIs (about 6 minutes), tested before and after on the same 4,000 hands:

| Start | Before | After |
|---|---|---|
| Fresh network (learning rate 1e-3) | −178 ±58 | −55 ±20 |
| Copy of the Pro AI (1e-4) | +14 ±14 | −13 ±16 |

- The blank network learns, and what it learns first is to fold: its share of folds goes from 8% to 54% of its
  decisions. −55 is about what folding nearly everything costs in blinds; it has not learned to win yet.
- From the Pro AI nothing measurable happens (the change is inside the error). The Pro AI's mistakes are small, and
  2,000 hands per batch are far too few to see small things through 8 bb of noise per hand.

So the rule works but wastes most of its experience: one gradient step per batch, and all of the luck of each hand
left in the signal. Steps 5 onward address both.

## Step 5: a critic (`Critic`), and why it helps so little here

A critic is a second network that never plays: from a state it guesses how the hand will end on average ("this spot
is worth +3 bb"). The learning rule then compares each hand with the critic's guess for that spot instead of with
the average hand, so being dealt aces does not count as having played well. This is the standard next step after the
plain policy gradient, and PPO needs one.

Measured on the Pro AI's own play (16,000 hands studied, 4,000 others as the exam):

| Compared with | Noise left per decision (squared bb) |
|---|---|
| The average hand | 228 |
| The critic's guess, best point of its training | 216 (−5%) |
| The critic trained longer | 226 to 277 (it starts memorizing its hands) |

The critic removes about 5% of the noise. In a lander game the state says nearly everything about what comes next;
in poker most of a hand's result is decided after the decision, by cards still to come and by cards the others hold,
and no guess made from the learner's own view can know those. The spots it does learn are sensible (a full house on
the river: +80 bb; 5-4 offsuit before the flop: −1).

Same training as step 4 with the critic, one run each:

| Start | Before | After, no critic | After, with critic |
|---|---|---|---|
| Fresh network | −178 ±58 | −55 ±20 | −165 ±32 |
| Copy of the Pro AI | +14 ±14 | −13 ±16 | +4 ±12 |

No gain: the fresh run is worse (one seed; runs differ a lot from one another), the Pro AI's copy still does not
move. The critic stays in the code because PPO builds on it, but it is not what will make this learn. What should:
far more hands per update (collection is the bottleneck, about 80 hands a second on one core, most of it the
opponents' plain-Python networks), and removing luck with what the environment knows but the learner does not (when
players are all-in, score the hand by its winning chances instead of by the cards that happened to fall).

## Step 6: speed (`fast_pros`, `Collector`)

A profile of `collect` showed 91% of the time inside the opponents: the shipped Pro AI is plain Python (0.9 ms per
decision) so that the web page needs no PyTorch. Training does not have that constraint.

| Collecting hands against Pro AIs | Hands per second |
|---|---|
| Plain-Python opponents, one core | 165 |
| The same network through PyTorch (`fast_pros`), one core | 1,077 |
| PyTorch opponents, 9 worker processes (`Collector`) | 5,742 |

Both changes leave the game unchanged: the PyTorch opponents give the same probabilities, and a copy of the Pro AI
among them scores −3.3 ±3.8 bb/100 over 60,000 hands, as it should.

With that, the same plain policy gradient as step 4 (no critic), 30 batches of 40,000 hands instead of 2,000, four
minutes, tested on 100,000 hands before and after:

| Start | Before | After |
|---|---|---|
| Copy of the Pro AI | −2 ±3 | +11 ±4 |
| Fresh network | −308 ±11 | −25 ±1 |

- **The first measurable gain over the Pro AI**, and it repeats. Three more runs with other seeds, each tested on
  100,000 hands at the tables used before training and on 100,000 at tables never used:

  | Seed | Before | After, same tables | After, other tables |
  |---|---|---|---|
  | 2 | −1.8 ±2.9 | +15.6 ±3.9 | +11.0 ±4.0 |
  | 3 | −7.5 ±2.9 | +6.1 ±3.5 | +5.4 ±3.5 |
  | 4 | −4.7 ±2.8 | +13.6 ±4.0 | +17.5 ±4.0 |

  On tables it never saw the trained network averages +11.3 ±2.2 bb/100 against −4.7 ±1.7 before: a gain of about
  16 bb/100 from four minutes of the plainest learning rule. It is a gain against Pro AIs only; whether it holds
  against other opponents is not measured.
- **Zero is not quite zero in this environment.** A copy of the Pro AI scores about −4 here, not 0: hands in which
  everyone folds to the learner's big blind are dealt again (there is nothing to decide), so those free wins are not
  counted. Before and after are measured the same way, so the gain stands; the ring arena remains the yardstick for
  absolute numbers.
- **The fresh network gets stuck**: it ends up folding 95% of its decisions and loses exactly the blinds. Folding
  everything is much better than playing badly, the rule finds that first, and once it almost never plays a hand it
  no longer sees what playing one could win. A local optimum; keeping some exploration alive is what PPO's entropy
  bonus is for.

## Step 7: PPO (`ppo`), and what training against one opponent buys

The plain rule may use a batch once. PPO reuses it (4 passes in pieces of 4,096 decisions, about 60 updates per
batch instead of 1) and stays honest with a limit: the ratio "probability now / probability when the hand was
played" is only credited within 0.8 to 1.2. It also pays a small bonus for entropy, so the network keeps trying
things. Same 30 batches of 40,000 hands, four minutes:

| Start | Rule | bb/100 against Pro AIs, 100,000 hands at unseen tables |
|---|---|---|
| Copy of the Pro AI | plain policy gradient (step 6) | +11.3 ±2.2 |
| Copy of the Pro AI | PPO, learning rate 1e-4 / 3e-5 | +44.5 ±5.1 / +48.0 ±4.5 |
| Fresh network | plain policy gradient (step 6) | −25 (folds 95%) |
| Fresh network | PPO, entropy 0.01 | +105.3 ±7.5 |
| Fresh network | PPO, entropy 0.05 | still about −16 after 30 batches (slower) |

A network that knew nothing four minutes earlier beats the Pro AI by 105 bb/100. Too good, so it was checked with
independent code: saved policies (`Policy.save`, `RLBot`, arena spec `rl:<name>`) seated in the ring arena, on the
real engine with duplicate deals against the shipped plain-Python Pro AI. 9,000 hands per table, bb/100:

| One player among five ... | Pro AIs | Tight bots | Passive bots | Loose bots |
|---|---|---|---|---|
| Pro AI | 0 | +23 ±12 | +93 ±18 | |
| PPO from the Pro AI | +34 ±15 | −132 ±25 | −191 ±35 | −92 ±31 |
| PPO from scratch | +62 ±37 | −906 ±51 | −1,695 ±78 | −1,404 ±65 |

So the numbers are real, and they mean something narrow. What the policies do, as shares of their decisions:

| | Fold | Call | Raise up to pot | Overbet | All-in |
|---|---|---|---|---|---|
| Pro AI | 50% | 30% | 18% | 2% | 0% |
| PPO from the Pro AI | 37% | 12% | 41% | 9% | 1% |
| PPO from scratch | 14% | 10% | 26% | 48% | 3% |

The Pro AI folds too often to big bets (it copied professionals who rarely faced a player betting twice the pot with
nothing), and the learner found that: bet huge with almost anything. Against bots that simply call, that loses a
stack every few hands. Reinforcement learning maximizes reward **in the environment it is given**; with one kind of
opponent in the environment, the result is the best answer to that opponent, not a good poker player. The Pro AI's
copy lost its good habits the same way, only more slowly.

This is the reason for the next steps, not a failure of PPO: the opponents have to vary (rule bots, Pro AIs, earlier
versions of the learner), and the exam has to be several tables, with the worst one counting.

## Step 8: mixed training tables (and faster rule bots to afford them)

Mixed tables (`mixed`: each seat a Pro AI two times in five, otherwise one of the three rule bots) and a four-table
exam (`exam`: the learner alone among Pro AIs, Tight bots, Loose bots and Passive bots; the worst table counts) are
written. A first training on them was stopped: mixed tables ran at 915 hands a second, six times slower than
tables of Pro AIs, because a rule bot simulates 300 deals for every decision.

61% of that was before the flop, where the answer depends only on the starting hand and the number of opponents.
`preflop.crowd()` is that table (`src/holdem/data/preflop_crowd.json`, 8 KB: the 169 starting hands against 1 to 8
random hands, 200,000 simulations each, rebuilt in 3.5 minutes with `python -m holdem.preflop --crowd`), and
`odds.quick_equity` reads it and draws the simulation's noise on top, so a bot still plays borderline hands
sometimes, as before. After the flop nothing changed.

| Collecting hands, 9 workers | Before | After |
|---|---|---|
| Six rule bots on one core (ring arena) | 49 | 215 |
| Mixed tables | 915 | 2,196 |
| Tight bots / Passive bots | | 2,730 / 974 |
| Pro AIs | 5,742 | 5,503 |

The bots play as before, within the error (same 2,000 duplicate deals, bb/100): Tight bot among Pro AIs −24 ±10 →
−31 ±10, Loose bot −60 ±17 → −95 ±18 (−89 when it was first measured), Passive bot −131 ±15 → −116 ±15; the three
of them at one table 233 / 93 / −326 → 198 / 124 / −322 (±27). The web's Easy and Medium opponents are these same
bots, so they got faster in the browser too.

The exam on the policies of step 7 (30,000 hands per table):

| | Pro AIs | Tight bots | Loose bots | Passive bots |
|---|---|---|---|---|
| Pro AI | +4 ±5 | +16 ±7 | +34 ±10 | +117 ±11 |
| PPO from the Pro AI, trained on Pro AIs | +63 ±9 | −120 ±15 | −92 ±20 | −176 ±24 |

The Pro AI's row is the bar: no table lost.

**Training on mixed tables.** Same PPO, same 30 batches of 40,000 hands (8 to 10 minutes now), only the opponents
changed. The exam, 30,000 hands per table, bb/100:

| | Pro AIs | Tight bots | Loose bots | Passive bots |
|---|---|---|---|---|
| Pro AI | +2 ±5 | +26 ±8 | +41 ±10 | +99 ±11 |
| PPO from the Pro AI, trained on Pro AIs (step 7) | +63 ±9 | −120 ±15 | −92 ±20 | −176 ±24 |
| **PPO from the Pro AI, mixed tables** (`rl:pro-mixed`, since step 9 `rl:v1`) | +13 ±8 | +114 ±11 | +257 ±15 | +622 ±23 |
| PPO from scratch, mixed tables (`rl:fresh-mixed`) | +7 ±9 | +3 ±9 | +46 ±16 | +121 ±27 |

Checked in the ring arena (real engine, duplicate deals, the shipped Pro AI; six players, 9,000 hands per table):

| One player among five ... | Pro AIs | Tight bots | Loose bots | Passive bots | 2 Pro AIs + one of each bot |
|---|---|---|---|---|---|
| Pro AI | 0 | +23 ±12 | | +93 ±18 | +40 ±8 |
| `rl:pro-mixed` | +21 ±12 | +78 ±18 | +234 ±24 | +658 ±36 | +206 ±22 |
| `rl:fresh-mixed` | −2 ±14 | +7 ±14 | +73 ±24 | +126 ±42 | +22 ±25 |

- **The environment decides what is learned.** Nothing in the algorithm changed between step 7 and this table.
  With one kind of opponent the learner became a specialist that lost everywhere else; with four kinds it wins at
  every table.
- **From the Pro AI it keeps what it knew and adds what the Pro AI never did**: taking far more from weak players
  (six times as much from the Passive bot), while no longer losing to anyone.
- **From scratch, eight minutes reach about the Pro AI's level** on all four tables, with no human hand ever shown
  to it. The Pro AI needed 10,000 hands of professionals.

Limits: all four opponents of the exam were also in training, and the three rule bots never change, so part of the
gain is knowing these particular bots. How it does against a player it has never met (a person, the Blueprint AI
heads-up, an earlier version of itself) is not measured. Its own weaknesses are not measured either: the step-7
experiment (train a fresh learner against it) is the way to look for them.

## Step 9: named models, and looking for v1's holes

**Models have names and a record.** `Policy.save(name, record)` writes the record into the file (parent, training
opponents, batches, rule, date, the four exam numbers) and refuses a name that exists; `python -m holdem.rl.train
models` lists them, the numbered line first. The best policy of step 8 (`rl:pro-mixed`) is now **`rl:v1`**, same
weights. Training can start from any saved model and against any seats, written as text:

```
python -m holdem.rl.train learn v1 big ppo vs=pro,pro,t,l,c        # saved as the next version (v2)
python -m holdem.rl.train learn fresh big ppo vs=rl:v1 name=probe   # every opponent a copy of v1
```

`Seats("pro,pro,t,l,c")` draws each seat on its own from the list (`pro`, `t`, `l`, `c`, `rl:<name>`).

**The probe.** Step 7 found the Pro AI's hole by training a learner against it. The same against v1: every
opponent a copy of v1, PPO, 30 batches of 40,000 hands (3 minutes; v1 as an opponent is as fast as the Pro AI).

| Learner | Against five... v1, before | after | ring arena, among five v1 |
|---|---|---|---|
| Fresh network (`rl:fresh-vs-v1`) | −460 ±12 | +177 ±8 | +221 ±32 |
| v1 itself (`rl:v1-vs-v1`) | +6 ±5 | +90 ±5 | +85 ±14 (heads-up +125 ±25) |

A network that knew nothing three minutes earlier takes 177 bb/100 from v1. v1 is far from unexploitable. What
the players do at a table of v1 (shares of decisions):

| | Fold | Call | Raise up to pot | Overbet | All-in |
|---|---|---|---|---|---|
| v1 | 42% | 28% | 26% | 3% | 1% |
| Fresh probe | 14% | 22% | 15% | 45% | 5% |
| v1 trained against v1 | 32% | 11% | 43% | 12% | 1% |

The same hole as the Pro AI's, inherited: v1 folds too much to very large bets. Its training tables had nobody who
overbets (the rule bots bet 0.4 to 1 pot, the Pro AI overbets 2% of the time), so nothing ever taught it to defend.

The two probes at the four-table exam:

| | Pro AIs | Tight bots | Loose bots | Passive bots |
|---|---|---|---|---|
| v1 | +13 ±8 | +114 ±11 | +257 ±15 | +622 ±23 |
| Fresh probe | +35 ±14 | −827 ±23 | −1,318 ±36 | −1,516 ±37 |
| v1 trained against v1 | +69 ±8 | +54 ±13 | +83 ±18 | +438 ±24 |

- The fresh probe is a specialist again: it beats v1 and the Pro AI and is destroyed by anything that calls.
- **v1 trained against itself is the interesting one**: it never saw a rule bot in those three minutes and still
  wins at all four tables (less from the bots than v1, more from the Pro AI), and it beats v1 by 85 to 125.
  Starting from a sound policy, a round against itself moved it without wrecking it. At one table with every
  kind of player (ring arena, 9,000 hands) the two are level: v1 +141 ±21, v1-vs-v1 +123 ±25, Pro AI +38.

What this says about the exam: four fixed opponents measure how well a policy handles those four. They do not
measure how hard it is to beat. That needs the probe ("how much does a fresh learner take from it in three
minutes": Pro AI 105, v1 177), which is this project's stand-in for exploitability from phases 2 to 4.

## Step 10: one report per model (`report`)

Before training anything new, the two yardsticks of step 9 became one command, so that every later model is judged
the same way:

```bash
uv run --group ml python -m holdem.rl.train report pro v1 v1-vs-v1     # about eight minutes per model
```

```text
a saved model ──▶  exam:  what it wins alone at each of the four fixed tables     higher is better
                   probe: what a blank network takes from it after studying       lower is better
                          only it for 30 batches (done twice, two students)
```

`probe(target, seed)` trains a fresh network with PPO against copies of the target only and plays 100,000 fresh
hands against them; `report(target)` is the exam plus two probes with different seeds, so the line also shows how
far two students disagree. Nothing is saved and no model is changed.

| | Pro AIs | Tight bots | Loose bots | Passive bots | Worst table | Probe takes (two students) |
|---|---|---|---|---|---|---|
| Pro AI | +2 ±5 | +26 ±8 | +41 ±10 | +99 ±11 | +2 | +106, +83 |
| v1 | +8 ±8 | +128 ±11 | +238 ±15 | +674 ±23 | +8 | +206, +207 |
| v1 trained against v1 | +74 ±8 | +38 ±13 | +50 ±18 | +521 ±24 | +38 | +1,115, +1,200 |

What it shows:

- **The exam and the probe disagree, and the probe is the one to believe.** By the exam alone, v1 trained against
  itself looks like the most balanced of the three (best worst table, beats the Pro AI by 74). The probe says it is
  by far the easiest to beat: a student takes more than 1,100 bb/100 from it, five times what it takes from v1.
- **How the student does it** (checked on 40,000 more hands): it wins 88% of its hands, 20 bb on average, and
  loses 59 bb in the other 12%. It raises 60% of its decisions, at every size, and almost never folds (3%). So
  the target puts chips in and then gives up to further pressure. Against v1 the student instead overbets (42% of
  its decisions are raises of 1.6 pots or more) and wins 78% of hands at 9 bb.
- **So one round of self-play made the model much easier to beat**, although it beat its parent by 90. Step 9
  called that model "the interesting one"; it had only been examined, not probed. This is the circling that
  training against the current self alone is known for, now measured here.
- **The order is Pro AI, v1, v1 trained against v1**: each training step so far bought exam points and paid for
  them with a larger hole.
- **How steady the ruler is**: two students differ by 23 on the Pro AI, 1 on v1 and 85 on the third, against a
  stated error of about ±9 each. The stated error only covers the 100,000 test hands, not the luck of the
  student's own training. Differences of several hundred between models are far outside that; a difference of
  20 or 30 between two models would need more students.

The goal for what follows, in these terms: a training recipe where more time moves the probe's take down while
the worst exam table does not fall.

## Step 11: the probes join the training table (v2)

v1 folds too much to very large bets because nobody at its training tables bet that way. The students that found
the hole do bet that way, so they were kept and seated among the training opponents:

```bash
uv run --group ml python -m holdem.rl.train probe v1 probe-v1-a 1      # a student of v1, saved (takes +174 ±8 from v1)
uv run --group ml python -m holdem.rl.train probe v1 probe-v1-b 2      # a second one (takes +181 ±8)
uv run --group ml python -m holdem.rl.train learn v1 big ppo vs=pro,pro,t,l,c,rl:probe-v1-a,rl:probe-v1-b name=v2
uv run --group ml python -m holdem.rl.train report v2
```

`probe(..., keep=NAME)` saves the student with a record that says whose probe it is. v2 is v1 after 30 batches
of 40,000 hands at that table (7 minutes); two seats in seven are a probe.

| | Pro AIs | Tight bots | Loose bots | Passive bots | Worst table | Probe takes (two students) |
|---|---|---|---|---|---|---|
| v1 | +8 ±8 | +128 ±11 | +238 ±15 | +674 ±23 | +8 | +206, +207 |
| v2 | −20 ±10 | +29 ±14 | +187 ±19 | +489 ±24 | **−20** | **−27, −10** |

Playing alone against the two old students, and against Pro AIs (60,000 hands each):

| | against probe a | against probe b | against Pro AIs | its check / call share there |
|---|---|---|---|---|
| v1 | −74 ±7 | −88 ±7 | +14 ±6 | 25% |
| v2 | +447 ±13 | +498 ±12 | −21 ±7 | 35% |

- **The hole that was found is closed.** The players that took 180 from v1 now lose about 450 to v2, and two new
  students that study only v2 end up losing to it.
- **That does not show v2 has no hole.** A new student of v2 ends its 30 batches folding 86% of its decisions: it
  did not find a way in and retreated to giving up the blinds, the local optimum of step 6. So the probe has a
  floor: a blank network with three minutes is a weak attacker, and "about zero" means "no hole this cheap", not
  "hard to beat".
- **It cost exam points, and one table is now lost.** v2 loses 20 to Pro AIs (v1 won 8) and wins far less from
  tight bots (+29 against +128). It calls more (35% of its decisions against Pro AIs, v1 25%), which is what
  defending against huge bets looks like when carried over to players who do not make them. The acceptance set
  before the run was "probe clearly below 206 and the worst table not below zero": the first is met, the second is
  not.
- **The ruler moves by about 30 from run to run**: the same two seeds took 206 and 207 inside `report` and 174 and
  181 when run as `probe` on their own (worker processes are numbered onward within one run, so their dice differ).

## Step 12: stacks of any depth (`Table(stacks=...)`, `depths`)

Until here every hand started with 100 big blinds for everybody, so no model ever began a hand short or deep, or
against a stack unlike its own. At the web table chips carry over from hand to hand, so those spots come up all
the time (the user's observation, together with the direction for what follows: make the environment as varied as
the real game, in table size, opponents and stacks, and scale the training time).

```text
before:  every player, every hand: 100 bb
now:     Table(opponents, stacks=(10, 300))   each player, each hand: its own stack between 10 and 300 bb,
                                              drawn evenly on a log scale (10-20 as often as 100-200)
```

`Table(..., stacks=None)` deals exactly the hands it dealt before, so earlier numbers stand. `Collector` and
`evaluate` pass `stacks` on. The state already carried the learner's stack and the largest stack it can be played
for, so the network needed no change. Not yet used for training: this step only measures.

```bash
uv run --group ml python -m holdem.rl.train depths pro v1 v2
```

What each model wins at the mixed table of step 8 (60,000 hands per cell, bb/100), all of them trained at 100 only:

| Stacks | Pro AI | v1 | v2 |
|---|---|---|---|
| 15 bb each | +0 ±2 | +38 ±2 | +35 ±3 |
| 40 bb each | +13 ±3 | +107 ±5 | +79 ±6 |
| 100 bb each | +22 ±6 | +209 ±10 | +169 ±12 |
| 250 bb each | +68 ±10 | +356 ±19 | +238 ±23 |
| 10 to 300, each player its own | +18 ±4 | +104 ±6 | +80 ±7 |

- **Nothing breaks at depths they never saw.** All three keep winning from 15 to 250 big blinds and the order
  stays the same. The stack inputs come from the Pro AI's training hands, where stacks did vary during a hand.
- **The numbers grow with the stacks** simply because there is more to win per hand, so rows cannot be compared
  with each other, only columns.
- **What this cannot show** is how much is left on the table at 15 or 250: that needs a model trained with
  varied stacks, compared cell by cell with these. That is the next step.

## Step 13: training with varied stacks (one thing changed)

`learn` and `train` take the stacks too (`stacks=10-300`; the record keeps it). The test changes one thing only:
the recipe that made v1 (from the Pro AI, PPO, 30 batches of 40,000 hands at the mixed table), with every player's
stack drawn between 10 and 300 big blinds each hand instead of 100 for all. Table sizes and opponents are drawn as
before: 2 to 9 players, each seat on its own from Pro AI (two in five), tight, loose and passive bot.

```bash
uv run --group ml python -m holdem.rl.train learn pro big ppo vs=pro,pro,t,l,c stacks=10-300 name=v1-stacks
uv run --group ml python -m holdem.rl.train depths v1-stacks
```

| Stacks at the mixed table | v1 (trained at 100) | v1-stacks (trained at 10 to 300) |
|---|---|---|
| 15 bb each | +38 ±2 | +39 ±3 |
| 40 bb each | +107 ±5 | +96 ±5 |
| 100 bb each | +209 ±10 | +218 ±10 |
| 250 bb each | +356 ±19 | +301 ±18 |
| 10 to 300, each player its own | +104 ±6 | +93 ±6 |

The exam at 100 big blinds: +2 / +124 / +249 / +572 (v1: +8 / +128 / +238 / +674).

- **No gain, at equal training time.** Every cell is within about two standard errors of v1's; where they differ
  (250 big blinds, passive bots) v1 is ahead. Having seen short and deep stacks did not make the model better at
  them than a model that never had.
- **No harm at 100 either**, so varied stacks can stay switched on as part of a wider environment at no cost.
- Read together with step 12: stack depth was a gap in what training covered, not in what the models could do.
  The inputs already described the stacks well enough. What limits these models is elsewhere (who they train
  against, step 11).

## Step 14: rounds, a pool that grows by itself (and why its first recipe goes downhill)

The direction from here on is the user's: one general model, trained in an environment as varied as the real game
(2 to 9 players, many kinds of opponents, stacks of any depth), made stronger by nothing but more training time.
A fixed list of opponents would be outgrown, so the list has to grow with the learner. One round does that:

```text
   ┌──────────────────────────────────────────────────────────────┐
   ▼                                                              │
 ① train the current model at a table drawn from the pool         │
 ② save it as the next version (v3, v4 ...)  ──▶ joins the pool   │
 ③ train a probe against the new version     ──▶ joins the pool   │
 ④ print the round's numbers ─────────────────────────────────────┘
```

```bash
uv run --group ml python -m holdem.rl.train rounds v1 3        # about ten minutes per round
```

- `Seats` understands groups: lists joined by `|`; a seat draws a group first, then a kind from it, so a group keeps
  its share of the seats however long it gets.
- `pool()` builds the table from what is saved: the fixed kinds twice (half the seats: Pro AI two in five, tight,
  loose, passive bot), the numbered versions (a quarter), every probe (a quarter). First round:
  `pro,pro,t,l,c|pro,pro,t,l,c|rl:v1,rl:v2|rl:probe-v1-a,rl:probe-v1-b`.
- `round_(start)`: 30 batches of 40,000 hands of PPO at that table with stacks of 10 to 300 big blinds, the exam,
  100,000 hands alone among copies of its parent, then a probe of the new version, kept as `probe-<version>`.

Three rounds from v1:

| Round | Version | Pro AIs | Tight bots | Loose bots | Passive bots | Worst table | Against its parent | Its probe takes |
|---|---|---|---|---|---|---|---|---|
| 0 | v1 | +8 | +128 | +238 | +674 | +8 | | +206 |
| 1 | v3 | −12 ±10 | −23 ±14 | +178 ±19 | +363 ±21 | −23 | −90 ±7 | −4 ±6 |
| 2 | v4 | +14 ±12 | −92 ±16 | +119 ±24 | +474 ±26 | −92 | −64 ±11 | +94 ±11 |
| 3 | v5 | −6 ±14 | −92 ±18 | +72 ±26 | +574 ±29 | −92 | −55 ±14 | +228 ±16 |

All three things the run was meant to show fail: the worst table falls, every version loses to the one before it,
and the probe's take comes back up. The model got worse round by round.

Why, measured: each version alone against each group of the pool, under training conditions (40,000 hands each,
stacks 10 to 300):

| | Fixed kinds | Old versions (v1, v2) | Old probes |
|---|---|---|---|
| v1 | +115 ±8 | +24 ±6 | −83 ±6 |
| v3 | +74 ±9 | −9 ±8 | +253 ±11 |
| v4 | +87 ±10 | −26 ±10 | +555 ±16 |
| v5 | +70 ±12 | −33 ±11 | +699 ±18 |

- **Training worked exactly as asked.** Averaged over the seats, the reward went from about +43 to about +200 per
  100 hands. All of it came from the probes.
- **The probes are the richest players at the table.** A probe knows one trick against one model and is hopeless
  otherwise (step 9: −827 against tight bots). Once its trick is answered it gives away hundreds of big blinds,
  so learning to take a little more from the probes pays far better than staying sound against everybody else,
  and the model gives up 40 against the fixed kinds and 57 against old versions to get it.
- It is the lesson of step 7 again (reinforcement learning maximizes the reward of the environment it is given),
  now inside the pool: a quarter of the seats handed to players who can be milked is a quarter of the table
  paying for bad habits.

So the loop itself is sound and cheap to run; what is wrong is who gets the seats. Not tried yet:

- seat opponents by how the learner does against them (more of those it loses to, few of those it already beats
  by hundreds), instead of fixed shares;
- probes that are sound players with one extra trick (started from the target's parent and trained at a mixed
  table that contains the target) instead of blank networks that know nothing else;
- judging a round by the worst group rather than the average.

The versions and probes of these rounds (`v3` to `v5`, `probe-v3` to `probe-v5`) stay saved; `pool()` will seat
them in later rounds.

## Step 15: seats by need (`Needs`)

Step 14's fault was fixed shares: a probe kept its seats after its trick was answered. Now the seats follow the
results. After every batch the learner's winnings are counted per kind of opponent, and the more it wins from a
kind, the fewer seats that kind gets in the next batch.

```python
score[kind]  = bb/100 the learner won in this batch's hands where `kind` sat   # averaged with the batches before
weight[kind] = max(0.05, 0.5 ** (max(0, score[kind]) / 100))                   # halves per 100 won, never below 5%
kind = rng.choices(kinds, weights)                                             # how a seat is drawn
```

- Every bot `Seats` makes carries its `kind`; `collect` notes who sat at each hand (`Batch.seated`).
- `Needs(kinds)` holds the scores: `see(batch)` updates them, `weights()` turns them into seat weights.
- `train(..., needs=Needs(seats.kinds))` sends the weights to the workers with every batch. The groups of the
  spec are ignored then: every kind starts with the same weight.
- A hand is credited to every kind at the table, so the scores are rough: they cost no extra hands, but a kind
  sitting next to a generous one looks generous too.
- `round_` uses it by default (`by_need=False` gives step 14's fixed shares); the final scores go into the
  model's record and `rounds` prints them.

Three rounds from v1 again (the pool now also holds step 14's v3 to v5 and their probes, so the table is more
varied than last time; not an identical comparison):

| version | worst exam table | against its parent | its probe takes | fixed kinds | old versions | old probes |
| ------- | ---------------- | ------------------ | --------------- | ----------- | ------------ | ---------- |
| v1      | +8               |                    | 206             | +115        | +24          | −83        |
| v6      | −3               | −58 ±7             | −13             | +94         | +21          | +206       |
| v7      | +4               | −0 ±9              | +8              | +83         | +22          | +332       |
| v8      | −7               | +8 ±10             | −45             | +88         | +6           | +391       |

(The last three columns are the measurement of step 14: the version alone against each group, stacks 10 to 300,
40,000 hands, ±8 to ±12.)

Against what was set before the run:

- **Worst exam table not below −10: met.** −3, +4, −7 where step 14 fell to −92.
- **Not losing to the parent (−20 or better): met in rounds 2 and 3, not in round 1.** v6 still loses 58 to v1;
  v7 and v8 are level with their parents.
- **Fixed kinds not falling: not met**, though by less: +115 to about +88, where step 14 ended at +70. Old
  versions hold at about +20 until v8 (+6).

So the slide is stopped, but the model does not climb: three rounds leave it about where it was, a little below
v1 against ordinary players, and no longer open to the overbet (its probes take about nothing, with the floor of
step 11 in mind). What the scores show:

- The two first probes kept scoring +150 to +250 and so kept a quarter of a full weight or less; seats by need
  did what it was built for.
- Every other kind scored between +32 and +115, so their weights hardly differ (0.45 to 0.8). Because a hand is
  credited to everyone at the table, the scores are pulled together; the rule cannot tell the learner's hardest
  opponent from an average one.
- The first round's loss to v1 is not explained by seats. v1 had two seats in fourteen and the learner "won"
  +67 in hands where v1 sat, yet alone against v1 it loses 58: winning at a table is not beating each player at it.

Not tried: scoring a kind only from hands the learner played against it alone or heads-up after the flop; a
sharper rule (halving per 50); judging a round by the worst group.

## Step 16: is the network too small? (one experiment)

The network of every model so far is the Pro AI's: 90,635 weights, five layers (card reader 128 wide, then two
layers of 128). The question was whether a larger one would learn more from the same training.

`HoldemNet(..., trunk=, depth=)` sets the width and the number of the layers after the card reader (the reader
keeps its size, so the pre-trained one still loads); model files keep both numbers. `clone --train EPOCHS --trunk
512 --depth 4 --name pros-big` trains a clone of that shape and `learn pro:pros-big ...` starts from it.

- **Large:** trunk 512, four layers, 1,175,051 weights (13 times the small one).
- **Same start.** Copying the professionals, the large network overfits: held-out loss 0.561 after 6 passes and
  0.656 after 15 (the small one: 0.569 after 15). Six passes were used, so both start level: +37 and +38 bb/100
  at the mixed table.
- **Same recipe, same day, same code:** v1's (PPO, 30 batches of 40,000 hands at `pro,pro,t,l,c`, 100 bb), once
  from each start. The small run is the control; v1 itself is not used, see below.

| model  | weights   | mixed table after | Pro AIs | Tight | Loose | Passive | probes take |
| ------ | --------- | ----------------- | ------- | ----- | ----- | ------- | ----------- |
| small1 | 90,635    | +235 ±8           | +1 ±9   | +107  | +265  | +716    | 103, 91     |
| big1   | 1,175,051 | +212 ±8           | +9 ±8   | +120  | +234  | +642    | 151, 103    |

No gain from thirteen times the weights: the two are level at the tables where the opponents are sound, the small
one wins more from the weak ones, the probes take a little more from the large one, and its training took 15%
longer. The curves have the same shape batch by batch. So at this amount of training (1.2 million hands) the
size of the network is not what holds the model back. It says nothing about much longer training, where a small
network must fill up at some point, nor about what the network is shown (no opponent identity, a summary of the
betting instead of its course), which is a separate question.

A by-product worth more than the answer: small1 is v1's recipe run again, and its probes take 103 and 91 where
v1's take 206 and 207. The same recipe on another day gives a model twice as hard to probe, so one training run
is one draw; differences of this size between two recipes need more than one run each before they mean anything.

## Step 17: sessions and a notebook on every opponent (nothing fed to the network yet)

To the network every opponent is the same player: nothing in its 34 numbers says who is sitting there. Before it
can be told, two things are needed, and this step builds only those.

- **Sessions.** `Table(..., session=100)` keeps the same players in the same seats for 100 hands before a new
  table is drawn (`None`, the default, is a new table every hand: the very same hands as before). Hands in which
  everybody folds to the learner's big blind count too.
- **A notebook** (`rl/notes.py`, standard library only). `Table.notes` has one `Page` per seat, and every finished
  hand is added from its public actions only (`view.history`): no hole cards, nothing a person at the table could
  not write down. A new table starts a new notebook.

```python
if at > PREFLOP and owes > 0:                 # the player faces a bet after the flop
    page.faced += 1
    page.folded += kind == "fold"
if kind == "raise":
    page.raises += 1
    page.large += to - highest > pot + sum(bets.values()) + owes     # call first, then add more than the pot
```

`Page.rates()` gives five numbers: hands seen, `vpip` (put chips in by choice before the flop), `pfr` (raised
before the flop), `folds` (share of the bets faced after the flop that were folded to), `big` (share of its own
bets and raises larger than the pot).

`python -m holdem.rl.train notes [HANDS]` prints the average page per kind after one session, and how far single
pages lie from it. 40 tables of six, v1 in the learner's seat, 100 hands each:

| kind          | vpip     | pfr      | folds to a bet | big bets |
| ------------- | -------- | -------- | -------------- | -------- |
| Pro AI        | 21% ±16  | 15% ±15  | 41% ±26        | 12% ±10  |
| Tight bot     | 18% ±20  | 10% ±8   | 24% ±23        | 1% ±2    |
| Loose bot     | 30% ±19  | 19% ±10  | 13% ±11        | 1% ±1    |
| Passive bot   | 29% ±13  | 3% ±2    | 7% ±6          | 0% ±0    |
| v1            | 39% ±19  | 29% ±18  | 46% ±28        | 13% ±10  |
| probe of v1   | 91% ±10  | 76% ±21  | 26% ±20        | 68% ±18  |

- The kinds have different pages: the probe stands out on every column, the passive bot never raises, the loose
  bot and the passive bot hardly fold, only the Pro AI and v1 fold to half the bets and make big ones.
- Single pages overlap: a tight bot and a Pro AI cannot be told apart by `vpip` alone after 100 hands. Several
  columns together do better, which is what a network would use.
- The spread does not shrink with longer sessions (300 hands: about the same), so it is not counting noise. A
  player's numbers depend on who else is at the table: next to a probe that raises three hands in four, everybody
  enters fewer pots. The page describes how a player behaves at this table, which is what matters at this table.

The network, the models and every number before this step are unchanged. Next: feed the pages to the network and
measure whether it helps (two runs per side, after step 16).

## Step 18: the notebook as network inputs (does knowing the opponent help?)

`notes.profile(notes, view)` turns the notebook into ten numbers for the decision at hand: the page of the player
whose bet or raise the learner faces (zeros when nobody has bet), then the average page of the other players
still in the hand. A page is its four rates and a trust number, `hands / (hands + 20)`.

- `Table(..., session=100, profiled=True)` adds them to every state (34 + 10 numbers after the cards).
- `Policy.widen()` gives the network ten more inputs whose weights start at zero, so a Pro AI or a saved model
  plays exactly as before until training moves them:

```python
first = state["bets.0.weight"]                                   # (128, 34): the first layer of the betting part
state["bets.0.weight"] = torch.cat([first, torch.zeros(first.shape[0], PROFILE)], 1)      # ten new columns of zeros
```

- `learn ... session=100 [profile] [seed=N]`; `train`, `evaluate`, `exam` and `Collector` take `session`, and a
  widened policy is given a profiled table by itself.
- As an opponent (`RLBot`) a widened policy keeps no notebook yet and reads zeros: it plays as if it knew nobody.
  So the probe is not part of this step.

**The experiment** is step 11's (v2): training tables where two seats in seven are the probes of v1, which v2
learned to answer at the price of exam points because it could not tell a probe from anyone else. Both sides play
sessions of 100 hands and differ only in the ten inputs; two runs per side with the same two seeds.

From v1 (what step 11 did). v1 itself: training table +20, probes −76, Pro AIs +6.

| run        | training table | probes | Pro AIs | exam: Pro AIs | Tight | Loose | Passive |
| ---------- | -------------- | ------ | ------- | ------------- | ----- | ----- | ------- |
| plain 1    | +363           | +477   | −13     | −33           | +17   | +204  | +531    |
| plain 2    | +389           | +470   | −26     | −38           | +1    | +173  | +459    |
| profiled 1 | +417           | +529   | −13     | −32           | +11   | +283  | +598    |
| profiled 2 | +399           | +494   | −10     | +2            | +51   | +250  | +571    |

From the Pro AI (run first, by mistake for v2's recipe; a fair pair all the same):

| run        | training table | probes | Pro AIs | worst exam table |
| ---------- | -------------- | ------ | ------- | ---------------- |
| plain 1    | +660           | +1100  | −31     | −77              |
| plain 2    | +619           | +1144  | −25     | −110             |
| profiled 1 | +722           | +1253  | −24     | −61              |
| profiled 2 | +716           | +1133  | −35     | −71              |

(Training table, probes and Pro AIs: 60,000 hands in sessions, ±7 to ±21. Exam: 30,000 hands per table in sessions.)

- **The network uses the pages.** At the training table the profiled side is ahead in all four pairs of numbers:
  by about 80 from the Pro AI, where the two runs of a side differ by 6 and 41, and by about 30 to 50 from v1,
  where they differ by 18 and 26 (the check at the end of training says +458 / +414 against +340 / +405).
- **It keeps more of what it had against weak players.** From v1 the profiled runs lose less at the loose and
  passive tables (+283 / +250 and +598 / +571 against +204 / +173 and +531 / +459): a gap of about 80 and 90,
  more than the runs of one side differ.
- **It does not clearly remove the price against sound players.** At the Pro AI exam table three of the four
  runs from v1 fall to about −35, as v2 did; one profiled run stays at +2. Against Pro AIs in sessions all four
  lose 10 to 26. One run in two is not a result.

So knowing the opponent is worth having (about a tenth more at a mixed table, at no cost in training time), but
it is not by itself what lets a model answer the probes and stay sound. Possible reasons, not tested: a Pro AI
and a probe differ most in the `big` and `vpip` columns, which the network can already guess from the bet in
front of it; thirty batches may be too few to learn a rule as sharp as "call this one, fold to that one"; and
the average page of the other players blurs a table with one probe in it.

The runs are saved locally as `plain-1`, `prof-1`, `v1plain-1`, `v1prof-1` and their `-2` twins.

## Step 19: a ruler that does not move (`panel`)

The exam has four tables of bots, and the probe trains a new student every time and moves by 30 between runs. To
compare models, and later to draw a curve over training time, one number is needed that is the same every time
it is measured.

**Dealing no longer depends on the process.** A worker used to seed its table from its process number, which
counts up during a run, so the same test dealt other cards at another moment. Now every share of a batch carries
its own seed and makes its table from it:

```python
seeds = [(self.seed * 1_000_003 + self.calls) * 1000 + piece for piece in range(self.workers)]
...
return collect(Policy(net, seed), Table(opponents, sizes, seed, stacks, session, profiled), hands)
```

A new collector asked the same question deals the very same hands (tested). Training runs started from now on use
other dice than before; nothing measured earlier is changed by that.

**The panel.** `panel(policy)` seats the learner alone among each of eight groups of saved opponents, tables of 2
to 9, every stack 10 to 300 big blinds, 100,000 hands a group. `grade(result)` is the worst group: the model's
score. `python -m holdem.rl.train panel v1 v2 ...` prints a line per model (five minutes each).

| group        | who                                                      | at training tables |
| ------------ | -------------------------------------------------------- | ------------------ |
| Pro AIs      | `pro`                                                    | yes                |
| Tight bots   | `t`                                                      | yes                |
| Loose bots   | `l`                                                      | yes                |
| Passive bots | `c`                                                      | yes                |
| v1           | `rl:v1`                                                  | yes                |
| Probe A      | `rl:probe-v1-a`                                          | yes                |
| Probe B \*   | `rl:probe-v1-b`                                          | never              |
| Unseen \*    | `clone:pluribus`, `rl:v1-vs-v1`                          | never              |

The last two are held out (`HELD_OUT`; `pool()` leaves them out, and `Seats` learned the kind `clone:<who>`):
a model can learn the first six by heart, and these show whether what it learned carries over.

| model  | Pro AIs | Tight | Loose | Passive | v1  | Probe A | Probe B \* | Unseen \* | score | worst group |
| ------ | ------- | ----- | ----- | ------- | --- | ------- | ---------- | --------- | ----- | ----------- |
| Pro AI | −4      | +8    | +11   | +50     | −11 | −14     | −17        | −23       | −23   | Unseen      |
| v1     | +12     | +64   | +94   | +302    | −2  | −80     | −83        | −27       | −83   | Probe B     |
| small1 | +14     | +65   | +104  | +318    | −7  | −51     | −52        | −27       | −52   | Probe B     |
| big1   | +17     | +69   | +95   | +300    | +8  | −59     | −60        | −20       | −60   | Probe B     |
| v2     | +12     | +21   | +105  | +219    | −19 | +219    | +240       | +15       | −19   | v1          |
| v5     | +47     | −21   | +11   | +272    | −10 | +651    | +797       | +187      | −21   | Tight bots  |
| v8     | +38     | +17   | +89   | +239    | +13 | +324    | +397       | +86       | +13   | v1          |

(±2 to ±12. v1 was measured twice: the two lines are identical.)

- **It repeats.** Same model, same eight numbers.
- **It changes the verdict on step 15.** There v8 looked level with v1 or a little below, judged by the four bot
  tables at 100 big blinds. Here v1 is last (anyone who overbets takes 80 from it) and v8 is the only model that
  wins from every group: it gave up points against the tight and passive bots (+17 and +239 where v1 has +64 and
  +302) and gained against the Pro AI (+38 from +12), against v1 itself, and against everything it had not seen.
  Three rounds of seats by need took the score from −83 to +13.
- **The held-out groups agree with the seen ones.** Probe B follows Probe A for every model, and the unseen
  styles rank the models as the rest does, so the gains are not the six training groups learned by heart.
- **The worst group is a hard judge.** v5, which step 14 showed to be lopsided (+797 from one probe, −21 from
  tight bots), still scores above v1, because v1's hole is deeper than any of v5's. The line of eight numbers
  has to be read with the score.
- The network-size answer of step 16 stands: small1 −52, big1 −60.

What it does not measure: holes nobody has found yet (a fresh probe, kept for milestones), the luck of a single
training run, and play against people.

## Step 20: a first long run, measured as it goes (`long`, `curve`)

Question: does the score go up when the same method simply runs longer? Nothing about the method changes:
a round is step 15's round (1.2 million hands at the pool, seats by need, stacks 10 to 300, then a probe of the
new version joins the pool). What is new is the bookkeeping.

```python
def long(start, count):
    for name in lineage(start): measure(name)      # the versions it came from are the curve's first points
    for _ in range(count):
        start = round_(start)["name"]              # train, save the next version, probe it
        measure(start)                             # the panel, written to data/models/rl/curve.json at once
```

`measure(name)` runs the panel once per model and keeps the point (training hands behind the model with its
ancestors', the eight groups, the score); `python -m holdem.rl.train long v8 4` runs it and
`python -m holdem.rl.train curve` prints the points, also while a run is going.

Four rounds from v8 (a trial of the procedure before a longer run). Columns as in step 19; * = never at a
training table.

| model | hands | Pro AIs | Tight | Loose | Passive | v1 | Probe A | Probe B * | Unseen * | score |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 1.2M | +12 | +64 | +94 | +302 | -2 | -80 | -83 | -27 | **-83** |
| v6 | 2.4M | +15 | +14 | +98 | +214 | -6 | +229 | +248 | +29 | **-6** |
| v7 | 3.6M | +22 | +14 | +113 | +220 | +5 | +308 | +345 | +63 | **+5** |
| v8 | 4.8M | +38 | +17 | +90 | +239 | +13 | +324 | +397 | +86 | **+13** |
| v9 | 6.0M | +36 | +24 | +102 | +253 | +21 | +293 | +335 | +72 | **+21** |
| v10 | 7.2M | +39 | +23 | +103 | +259 | +18 | +247 | +297 | +65 | **+18** |
| v11 | 8.4M | +38 | +25 | +104 | +264 | +33 | +232 | +264 | +72 | **+25** |
| v12 | 9.6M | +48 | +13 | +105 | +260 | +29 | +242 | +272 | +90 | **+13** |

```text
 score
  +25 |                         v11
  +21 |               v9
  +18 |                    v10
  +13 |          v8                  v12
   +5 |     v7
   -6 | v6
      +------------------------------------ training hands
       2.4M  3.6M  4.8M  6.0M  7.2M  8.4M  9.6M
```

What it shows:

- The procedure works: each point is on disk as soon as it is measured, and the whole run needed no attention.
- Up to v11 the score climbs (-6, +5, +13, +21, +18, +25); v12 falls back to +13. The fall is one group, the
  tight bots (+25 to +13, each ±5), while v12 is the best so far against the Pro AIs (+48) and the unseen
  players (+90). With the worst group deciding, one group's wobble is the score's wobble: about ±10 from round
  to round, so four rounds cannot tell a rise from a plateau.
- The limiting group changed. For six versions it was v1; against v1 the line went from -6 to about +30, and
  from v11 on the tight bots are the worst group. Seats by need did what it is for.
- The held-out groups move with the seen ones (Probe B follows Probe A, Unseen rises with the Pro AIs), so the
  gain is not memorized sparring partners.
- The takings from the probes fall (Probe A +324 to +242) as their seats go to others; they stay far above
  everything else.
- A round took 23 minutes, not the 15 planned: the pool is longer, so training and the probe are slower.

Not answered yet: whether the score keeps rising over a run several times this long, and whether the tight
bots' number is a limit of the method (it was +64 for v1) or noise.

## Not done yet

A sharper score per opponent, sounder probes, and a stronger probe as a ruler (the blank one gives up
against anything that defends). Then luck removal at all-ins, opponent profiles in the state. Open design questions
are collected at the end of issue #23.
