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

## Not done yet

A critic and PPO, opponent profiles in the state, self-play. Open design
questions are collected in issue #20.
