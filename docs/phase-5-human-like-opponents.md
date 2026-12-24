# Phase 5: opponents that play like people (started)

The AIs of phases 3 and 4 only know the two raise sizes of their betting tree (pot and all-in) and only play heads-up, so they feel like machines.
This phase goes the other way: **learn from hands real people played**, to get opponents with human habits, at a six-player table.
The goal here is character, not strength.

## Step 1: a clone of the professionals (`phh.py`, `deep/clone.py`)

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

## Step 2: the clone on the web table, without PyTorch (`clone.py`)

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

## Step 3: one network, five characters (`PERSONAS` in `clone.py`)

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
