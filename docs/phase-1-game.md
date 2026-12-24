# Phase 1: the game, the hints and the rule-based bots (done)

No-limit Texas hold'em you can play on the command line: you against 1~5 rule-based bots. On your turn it shows the actions you can take, the pot odds and some advice.
This is where "building a hold'em AI from scratch" starts: first get the engine and the first generation of bots right, then train an AI (CFR) on the same engine.

Everything in this phase uses only the Python standard library.

```bash
pnpm poker                         # same as uv run poker; asks how many bots and which styles
pnpm poker --bots tl               # skip the questions: one tight-aggressive + one loose-aggressive
pnpm poker --seed 7 --fast         # fixed deal order, bots do not pause
pnpm poker --help                  # all options (chips, blinds, hints off, record directory...)
```

## Commands during a hand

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

## One interface for everyone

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

## Hand records

After every hand one line is appended to `data/hands/<start time>.jsonl` (not in git). Its content is `Game.record()`:
starting stacks, everyone's hole cards, the board, every action, the winners of each pot and each player's net result. Later review and training both use it.
