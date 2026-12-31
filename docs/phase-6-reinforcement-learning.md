# Phase 6: reinforcement learning (in progress)

[Back to the README](../README.md)

The goal: one neural network that plays tables of 2 to 9 players and adapts to whoever sits there, trained by
reinforcement learning. The Pro AI (phase 5) is the baseline in three ways: the yardstick (the new model among Pro AIs
in the ring arena), the starting weights, and the first training opponents. Built in small steps; each step below is one.

```
uv run python -m holdem.env                    # step 1: a learner picking random legal actions, against Pro AIs
uv run --group ml python -m holdem.deep.rl     # step 2: a fresh network and a copy of the Pro AI, same test
uv run --group ml python -m holdem.deep.rl collect        # step 3: what one batch of experience looks like
uv run --group ml python -m holdem.deep.rl learn fresh    # step 4: a blank network learning against Pro AIs (6 minutes)
uv run --group ml python -m holdem.deep.rl learn pro      # step 4: the same rule starting from the Pro AI
uv run --group ml python -m holdem.deep.rl critic         # step 5: what the critic learns and how much luck it removes
uv run --group ml python -m holdem.deep.rl learn fresh critic     # step 5: step 4's runs with the critic
uv run --group ml python -m holdem.deep.rl learn pro big          # step 6: 40,000 hands per batch on every core (4 minutes)
```

## Step 1: the table as an environment (`env.py`)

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

## Step 2: the policy (`deep/rl.py`)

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

## Not done yet

Repeating the gain over several seeds, luck removal at all-ins, PPO, opponent profiles in the state, self-play. Open design
questions are collected in issue #20.
