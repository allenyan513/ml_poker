# Phase 5: opponents that play like people (started)

The AIs of phases 3 and 4 only know the two raise sizes of their betting tree (pot and all-in) and only play heads-up, so they feel like machines.
This phase goes the other way: **learn from hands real people played**, to get opponents with human habits, at a six-player table.
The goal here is character, not strength.

## Step 1: a clone of the professionals (`clone/phh.py`, `clone/train.py`)

```bash
git clone --depth 1 https://github.com/uoftcprg/phh-dataset data/phh/phh-dataset   # 10,000 public hands, 43 MB, not in git
uv run python -m holdem.clone.phh        # replay them on our engine and check the final stacks
pnpm poker:clone --train           # train a clone of the professionals (about 5 seconds); --who pluribus or --who MrBlue for others
pnpm poker:clone --style           # style numbers: the real players next to six clones playing each other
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
  (`data/models/nets/reader.pt`), frozen. The rest of the input is 34 numbers computed from the View (street, position, pot, cost to call, stacks, raises and callers so far, who raised last).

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

## Step 2: the clone on the web table, without PyTorch (`clone/bot.py`)

The web page runs our Python in the browser, where PyTorch does not exist. Training still needs it; playing does not have to:

```
trained network (PyTorch, data/models/clone/pros.pt)
      |  clone --export: write every weight as a plain number
      v
src/holdem/data/clone.json.gz (337 KB, committed)
      |  holdem/clone/bot.py: look up 7 card vectors, then 6 layers of "multiply, add, keep what is positive"
      v
the same probabilities, in plain Python: command line, arena and browser
```

A network is only arithmetic: about 90,000 multiplications for one decision here. PyTorch does that fast and can also work out
how to change the weights (training); for a single decision of a small network plain Python is enough.
`holdem/clone/bot.py` holds everything used at the table (what a `View` becomes, the arithmetic, turning the output back into chips)
and `clone/train.py` imports it for training, so the network is shown the same inputs in both places.

- **Same answers**: over 597 decisions the largest difference to PyTorch in any probability is 0.00001 (the file keeps 6 digits); a test compares the two.
- **Speed**: 0.9 ms per decision on the command line (not timed inside the browser; the table shows no delay).
- **The web table now asks for a level instead of single opponents**, and starts as a six-player table at the first one:
  **Pro** seats opponents that learned the game (pro clones, since step 3 each with a character; heads-up the Blueprint AI, which is stronger one-on-one),
  **Casual** seats the three rule-based styles, drawn at random per seat and revealed when the game ends.
  The random bot is no longer offered on the web; it stays in the code as a yardstick.

## Step 3: one network, five characters (removed 2026-12-30)

> The characters were taken out of the code on 2026-12-30 to keep it simple: one Blueprint AI, one Pro AI, the rule
> bots. `PERSONAS`, `clone --personas` and the specs `clone:<persona>` no longer exist; the Solid pro below is the
> Pro AI (`clone`). This step and the character rows in step 4 stay as a record of what was measured. The web levels
> are now Hard = Pro AI (heads-up also the Blueprint AI), Medium = Tight bot, Easy = Loose bot and Passive bot.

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
loose player is not loose in the same way everywhere. How strong each one is was not measured at the time (step 4 did it). They differ only by the dice, not by character.

## Step 4: a yardstick for full tables (`ring.py`)

Everything measured so far was heads-up. The goal is six players, and nothing said who is strong there. `ring.py` is the
arena for that: several bots share one table on the real engine, and card luck is pushed down with duplicate deals as
before. The cards of a deal stay with the seats; the deal is played once per seat with the players moving one seat
round each time, so every player holds every hand of the deal, in that position, exactly once. All stacks start again
at 100 bb every hand.

```
pnpm poker:ring --seats 4                # random tables drawn from the Pro AI and the three rule bots
pnpm poker:ring --table "t,clone*5"       # one fixed table: the tight bot among five Pro AIs
pnpm poker:ring --pool t,l,c,clone --seats 3 --deals 2000
```

The Blueprint AI and the Phase 4 network are refused: they were trained for two players.

**Result 1, a mixed table** (20,000 duplicate deals, 120,000 hands, 4 minutes on 10 cores). Each deal seats six of the
eight characters at random, which is what the web table does. bb/100:

| Player | bb/100 | Web level today |
| --- | --- | --- |
| Tight bot | +82.9 ±6.4 | Medium |
| Loose bot | +79.5 ±9.6 | Easy |
| Solid pro | +37.9 ±4.8 | Hard |
| Rock | +18.0 ±3.5 | Hard |
| Gambler | +8.3 ±6.6 | Hard |
| Passive bot | −43.4 ±8.8 | Easy |
| Calling station | −56.0 ±9.3 | Easy |
| Maniac | −126.6 ±10.8 | Medium |

**Result 2, a table of solid pros** (4,000 duplicate deals each): one character among five Solid pros, so nobody at the
table gives chips away. bb/100 of the one character:

| Player | bb/100 |
| --- | --- |
| Rock | −6.2 ±3.5 |
| Gambler | −10.2 ±6.4 |
| Tight bot | −27.4 ±7.1 |
| Maniac | −30.0 ±13.4 |
| Loose bot | −89.4 ±13.6 |
| Calling station | −97.7 ±10.7 |
| Passive bot | −118.6 ±10.0 |

What the two tables say together:

- The two aggressive rule bots top the mixed table because three of the eight players there hand out chips (the Maniac
  and the two callers) and the rule bots collect them best. Among solid pros the same bots lose; the Loose bot loses
  almost as much as a calling station. They are good at punishing bad players, not good players.
- The Solid pro is the only character that wins in both settings: nobody beats five of it, and it is third at the mixed table.
- The web levels were set from heads-up play against the Blueprint AI and do not match six-player play in two places:
  the Loose bot is listed as Easy and wins at a mixed table, and the Maniac is listed as Medium and is the biggest
  loser by far. Not changed yet.
- A number from random tables depends on who is in the pool. It ranks the players among each other; it is not an
  absolute strength.

**Result 3, every table size** (24,000 hands per cell). The same test as result 2 at tables of 2 to 9: one character
among Solid pros, bb/100 of that character. Standard errors: Rock about 3, Gambler and Tight bot 6 to 8, Calling station
and Passive bot about 10, Loose bot and Maniac 9 to 16, so the Maniac's row is only good for its trend.

| Player | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rock | −15 | −14 | −16 | −10 | −6 | +3 | +2 | −1 |
| Gambler | −3 | +4 | −5 | −13 | +7 | −8 | −3 | −9 |
| Maniac | +5 | +20 | +9 | −18 | 0 | −34 | −16 | −58 |
| Tight bot | −25 | −16 | −26 | −22 | −26 | −20 | −24 | −21 |
| Loose bot | −35 | −53 | −54 | −67 | −67 | −90 | −91 | −105 |
| Calling station | −18 | −59 | −70 | −92 | −84 | −95 | −102 | −85 |
| Passive bot | −39 | −115 | −110 | −110 | −105 | −113 | −91 | −81 |

The three groups hold at every size: Rock and Gambler stay close to the Solid pro, the Tight bot sits near −20, and the
Loose bot and the two callers are far behind. Two things move with the size: the Rock gets better as the table fills
(waiting for good hands pays more with more players), and the Maniac goes from slightly ahead at 2 to 4 players to
clearly behind at 9.

The Solid pro playing copies of itself, to see whether its own style follows the table size (it was trained on
six-player hands only):

| Players | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VPIP % | 30 | 39 | 35 | 30 | 26 | 23 | 20 | 18 |
| PFR % | 27 | 25 | 23 | 20 | 18 | 16 | 14 | 12 |

From 3 to 9 players it tightens as the table fills, which is the right direction. Heads-up is wrong: it should be the
loosest table of all and is tighter than three-handed.

**A fix without retraining, tried.** `clone.numbers` encodes the seat as the distance from the button, which only means
the same thing at six players: heads-up the big blind lands in the slot for "small blind", at four or five players the
seats before the button land in the early-position slots, and at seven to nine players four seats share one slot. Two
re-mappings were tested by editing the row before the network reads it: A, count the seats so that button, blinds and
the two seats before the button keep their slot at any size; B, the same plus the "players at the table" number pinned
to six, the only value seen in training. Measured as one new bot among old ones, bb/100 for the new one:

| Players | 2 | 3 | 4 | 5 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | +3.0 ±1.3 | −4.7 ±3.8 | −3.5 ±3.7 | −4.2 ±3.8 | −5.9 ±4.1 | −1.3 ±4.1 | −2.8 ±3.8 |
| B | +2.2 ±1.3 | +1.6 ±3.7 | +1.6 ±3.8 | −4.1 ±3.9 | −2.5 ±4.1 | −5.2 ±3.9 | +2.3 ±3.7 |

So the guess was mostly wrong. Heads-up the fix helps a little (90,000 duplicate deals; VPIP goes from 30% to 38%, still
far too tight). At every other size neither version is better, and A is if anything slightly worse. Only the heads-up
part was kept: the player off the button gets the big blind's slot. The Solid pro's heads-up play is limited by what it
was trained on, not by how the seat is written down; it needs hands from small tables.

**Small tables from the hands we have, tried.** Every training decision made after someone had folded was copied with
the table rewritten as if only the players still in the hand sat there (the seat slot and the "players at the table"
number; chips, pot and cards unchanged): 55,138 copies (24,000 as two players, 12,100 as three, 9,800 as four, 9,200
as five) on top of the 68,468 six-player decisions, same 15 epochs. One new bot among old ones, bb/100 for the new one:

| Players | 2 | 3 | 4 | 5 | 6 | 7 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New among old | +1.8 ±1.7 | +9.5 ±3.6 | +0.4 ±3.5 | +8.6 ±3.9 | −0.5 ±2.8 | +2.3 ±4.1 | −1.5 ±3.8 |

Six players is unchanged, as hoped, and the held-out loss on six-player hands goes from 0.569 to 0.584. Three to five
players may gain a little (+6 ±2 taken together). Heads-up, the thing it was meant to fix, does not move: VPIP 38% to
41%, and no measurable gain in chips. A six-player hand with two players left is not a heads-up hand; nobody in it
opens four hands out of five from the button. Not adopted; the shipped clone is the same file as before. Heads-up play
needs heads-up hands.

**The large online collection was looked at and set aside** (2026-12-28). The 36 million HandHQ hands in the same dataset have tables of 2 to 10 players
(4.3 million heads-up) and stable obfuscated player ids (33,764 players with 1,000 hands or more), but hole cards are only shown at showdown: 12% of
the decisions have visible cards, and of those 42 million only 31,000 are folds, so cloning from it directly would teach a network never to fold.
One site (8 million hands) records no stack sizes. The files were deleted; the next step is reinforcement learning instead.
