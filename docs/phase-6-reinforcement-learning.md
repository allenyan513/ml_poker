# Phase 6: reinforcement learning (in progress)

[Back to the README](../README.md)

The goal: one neural network that plays tables of 2 to 9 players and adapts to whoever sits there, trained by
reinforcement learning. The Pro AI (phase 5) is the baseline in three ways: the yardstick (the new model among Pro AIs
in the ring arena), the starting weights, and the first training opponents. Built in small steps; each step below is one.

```
uv run python -m holdem.env                    # step 1: a learner picking random legal actions, against Pro AIs
uv run --group ml python -m holdem.deep.rl     # step 2: a fresh network and a copy of the Pro AI, same test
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

## Not done yet

Collecting experience, the first learning rule, PPO, opponent profiles in the state, self-play. Open design
questions are collected in issue #20.
