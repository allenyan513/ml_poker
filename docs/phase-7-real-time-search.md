# Phase 7: real-time search (a first experiment)

[Back to the README](../README.md)

Every AI in this project plays a strategy it worked out in advance. The strong poker programs (Libratus, Pluribus,
ReBeL) add a second part: when a spot comes up at the table, they solve that spot again, on the spot. This phase
starts as an experiment on a small game, where the result can be measured exactly, to see what search is worth before
deciding whether the project's main line should turn to it. The backlog it comes from is issue #24.

```bash
pnpm poker:search             # Leduc: blueprints of several training lengths, before and after solving round 2 again
pnpm poker:search --deck 6    # the same on a bigger deck (two minutes)
```

## Step 1: solve one part of the game again (`search/subgame.py`)

A **blueprint** is a finished strategy for the whole game. A **subgame** is what can still happen from one public
situation on. In Leduc the natural cut is the moment the board card is turned:

```text
 the whole game                                          one subgame
 ┌──────────┐   ┌─────────┐   ┌───────┐   ┌─────────┐     ┌────────────────────────────────────┐
 │ deal the │ → │ round 1 │ → │ board │ → │ round 2 │     │ board Q, round 1 went "bet, call"  │
 │  cards   │   │ betting │   │ card  │   │ betting │     │ who can be here? then: round 2     │
 └──────────┘   └─────────┘   └───────┘   └─────────┘     └────────────────────────────────────┘
      the blueprint covers all of it, roughly                15 of these in Leduc, each solved alone
```

In plain words: the blueprint had to spread its effort over the whole game, so every part of it is a little off.
Once the board card is known and round 1 is over, most of the game can no longer happen. Solving only what is left
is a much smaller job, so the same effort gives a much more exact answer for that part.

The one thing the small job needs from the blueprint is **who can be here**. Both players followed the blueprint in
round 1, so from it we can work out how likely each hole card is for each player at this point (their *ranges*; a
player who bet and was called rarely holds the worst card). The subgame starts by "dealing" from those ranges, and
below that it is the real game, unchanged.

How it is built, and why it is 30 lines:

- `roots(game, strategy, starts, public)` walks the blueprint and collects, for every public situation where a
  subgame begins, the real states behind it and how likely each is.
- `Subgame(game, begins)` is a game of its own with the interface of `toy/base.py`: its first state is a chance node
  over those states, and every other question is passed to the real game. So the unchanged `CFR` of `toy/cfr.py`
  solves it, and `exploitability` can measure it.
- Infosets keep their names, so `resolve(...)` just writes the answers over that part of the blueprint's table.

### Result

The blueprint is plain CFR on the whole game, stopped early to make it rough or run longer to make it good. Each of
the round-2 subgames is then solved again with 1,000 iterations, and the combined strategy is measured on the
**whole** game. Exploitability is what a perfect opponent wins per hand; 0 is unbeatable.

| Blueprint trained | 3 ranks: blueprint | solved again | 6 ranks: blueprint | solved again |
|---|---|---|---|---|
| 10 iterations | 0.927 | 0.615 (-34%) | 0.943 | 0.354 (-62%) |
| 30 | 0.384 | 0.091 (-76%) | 0.373 | 0.138 (-63%) |
| 100 | 0.173 | 0.103 (-40%) | 0.143 | 0.055 (-62%) |
| 300 | 0.082 | 0.094 (+14%) | 0.060 | 0.035 (-41%) |
| 1,000 | 0.040 | 0.123 (+209%) | 0.027 | 0.023 (-15%) |
| 3,000 | 0.022 | 0.080 (+263%) | 0.013 | 0.018 (+41%) |

Solving the 15 subgames of the 3-rank game takes 1.6 s, the 30 of the 6-rank game 14 s.

Two things to read from it:

1. **On a rough blueprint, search is worth a lot.** It removes a third to three quarters of the exploitability, for
   less work than training the blueprint further. This is the situation a real hold'em AI is always in: its blueprint
   is rough because the game is far too big.
2. **On a good blueprint, this version makes things worse**, and the result stops improving at around 0.08 to 0.12
   (3 ranks) whatever the blueprint. More iterations in the subgame do not help (100 / 1,000 / 5,000 iterations on
   the 3,000-iteration blueprint: 0.179 / 0.080 / 0.117).

Why the second happens: this version is called **unsafe** subgame solving. It trusts the ranges. The new round-2
strategy is the best answer to an opponent who played round 1 exactly as the blueprint does. A perfect opponent does
not: they change how they play round 1, arrive at round 2 with other hands than assumed, and the new strategy was
never made for those. It was checked that this is the cause and not a mistake in the code: measured inside each
subgame with the ranges held fixed, the new strategy is always better than the blueprint (worst subgame 0.083 for the
blueprint, 0.044 solved again, on the 3,000-iteration blueprint); only on the whole game is it worse.

Evidence that it is right (`tests/test_search_subgame.py`): Leduc has 15 round-2 subgames and a strategy that never
folds reaches them with total probability 1; a subgame below its top is the real game (same infosets, same actions);
the solution beats the blueprint inside every subgame; re-solving changes only round-2 infosets; a rough blueprint
gets at least 40% better on the whole game; a subgame nobody reaches keeps the blueprint.

## Step 2: safe subgame solving (`resolve_safe`, `Gadget`)

Step 1 went wrong because my new strategy was the best answer to one particular opponent: the one who played round 1
exactly as the blueprint does. The fix is to stop assuming anything about how the opponent got here.

```text
 step 1 (unsafe)                            step 2 (safe): one decision added at the top
 ┌───────────────────────────┐              ┌────────────────────────────────────────────────────┐
 │ deal both players' cards  │              │ deal my card from my range, theirs as the deck gives│
 │ from the blueprint ranges │              └──────────────────────────┬─────────────────────────┘
 └─────────────┬─────────────┘                    the opponent, seeing their own card, chooses
               ▼                                   ┌────────────┴────────────┐
        play the subgame                         "take"                    "play"
                                           a fixed amount: what        the subgame, against
                                           this card earned them       my new strategy
                                           against the blueprint
```

In plain words: for each card the opponent can hold, write down what the blueprint already lets that card win here
when they play their best (`conceded`). Then let them choose, card by card, between that amount and playing against
my new strategy. They play on only with the cards for which my new strategy is *softer* than the blueprint was, so
every such card costs me. The only way to do well in this game is a strategy that holds **every** card of theirs
down to what the blueprint conceded. Such a strategy exists (the blueprint is one), so the answer is never worse than
the blueprint, and it is better wherever the blueprint was wasting something. Because this holds card by card, it
no longer matters how often the opponent arrives with each card: they can play round 1 any way they like.

Each player's half of the subgame is solved this way in turn, with the other player as "the opponent". In the code
the added decision is a small subclass: `Gadget(Subgame)` overrides what happens at the top, and the unchanged CFR
solves it. `roots` now keeps the probability of reaching a state as three factors (the deal, the first player's
actions, the second player's), so that the opponent's own actions can be left out (`weigh(begins, without=...)`).

### Result

Same blueprints as in step 1, 3 ranks, 1,000 iterations per subgame:

| Blueprint trained | Blueprint | Solved again, unsafe | Solved again, safe |
|---|---|---|---|
| 10 iterations | 0.927 | 0.615 (-34%) | 0.629 (-32%) |
| 30 | 0.384 | 0.091 (-76%) | 0.231 (-40%) |
| 100 | 0.173 | 0.103 (-40%) | 0.131 (-24%) |
| 300 | 0.082 | 0.094 (+14%) | 0.070 (-14%) |
| 1,000 | 0.040 | 0.123 (+209%) | 0.034 (-15%) |
| 3,000 | 0.022 | 0.080 (+263%) | 0.028 (+28%) |

6 ranks, 30 subgames, also 1,000 iterations per subgame:

| Blueprint trained | Blueprint | Solved again, unsafe | Solved again, safe |
|---|---|---|---|
| 10 iterations | 0.943 | 0.354 (-62%) | 0.750 (-20%) |
| 30 | 0.373 | 0.138 (-63%) | 0.265 (-29%) |
| 100 | 0.143 | 0.055 (-62%) | 0.104 (-27%) |
| 300 | 0.060 | 0.035 (-41%) | 0.047 (-22%) |
| 1,000 | 0.027 | 0.023 (-15%) | 0.027 (+2%) |
| 3,000 | 0.013 | 0.018 (+41%) | 0.021 (+66%) |

On this bigger game 1,000 iterations are too few for the safe version on the best blueprint: with 5,000 iterations
per subgame it gives 0.0121 against the blueprint's 0.0125.

How much work goes into each subgame matters for the safe version. On the two best 3-rank blueprints:

| Iterations per subgame | 300 | 1,000 | 3,000 | 10,000 | unsafe at 10,000 |
|---|---|---|---|---|---|
| Blueprint 0.040 (1,000 iterations) | 0.061 | 0.034 | 0.027 | 0.027 | 0.129 |
| Blueprint 0.022 (3,000 iterations) | 0.044 | 0.028 | 0.020 | 0.018 | 0.107 |

What to read from it:

1. **The safe version does what it promises, if the subgame is solved precisely enough.** Then it is better than
   the blueprint at every level (3 ranks: 0.022 -> 0.018 on the best one, where the unsafe version is five times
   worse; 6 ranks: 0.0125 -> 0.0121). The rows of the tables where it is worse are subgames solved less precisely
   than the blueprint itself. The gain on an already good blueprint is small: search cannot repair round 1.
2. **The price of safety: it is cautious on rough blueprints.** There the unsafe version gains more (-76% against
   -40% at 30 iterations). The safe version only promises "not worse than the blueprint, card by card", and when the
   blueprint concedes a lot, that promise is easy to keep without improving much.
3. So the two are not rivals: unsafe solving is a bet that the ranges are about right, safe solving is insurance.
   The strong programs use refinements that sit between them (share the slack between the opponent's cards instead
   of only not losing any: "maxmargin" and "reach" subgame solving).

It costs about three times the unsafe version (4.4 s against 1.6 s for the 15 subgames, 38 s against 14 s for the 30): two solves per subgame, one
per player, plus a best response to set the conceded amounts.

Evidence that it is right (`tests/test_search_subgame.py`): the weights leave the right player's actions out; the
gadget adds exactly one decision, seen through the opponent's own card, and "take" pays the conceded amount; the
conceded amounts, weighted over the opponent's cards, add up to their best-response value in the subgame; only
round-2 infosets change and no new keys appear; on a good blueprint unsafe solving more than doubles exploitability
while safe solving lowers it.

## Not done yet

- A refinement between the two versions (maxmargin / reach subgame solving), to keep safety and gain more on rough
  blueprints.
- Solving from a spot in the middle of a round, and solving again after every action (nested solving).
- Hold'em: river and turn subgames, with the blueprint or a network valuing what is not reached.
