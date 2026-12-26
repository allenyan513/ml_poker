# Texas hold'em · web table

[中文](README.zh-CN.md)

The web version of the command-line table (`pnpm poker`): pick your opponents and start a game; dealing, blinds,
bot actions and splitting pots all run by themselves. When it is your turn only the legal buttons appear, with pot odds
and a hint next to them. Rules, bots and hints use the same Python (`src/holdem/`), run directly in the browser
with [Pyodide](https://pyodide.org); there is no server logic. Live at <https://poker.ligangyan.com>.

## How to run

```bash
pnpm poker:web        # in the repo root; then open http://localhost:8020
```

This is the same as `uv run python -m web.server --port 8020`; in Claude's preview it is the launch configuration `poker`.
The first visit downloads Pyodide from a CDN (about 10 MB, served from the browser cache afterwards), so you need to be online.
After editing the Python or the page files, refresh the page and the change is live (the server zips the code on every
request and caches nothing).

Going live (purely static: a Cloudflare Worker that only serves files, configured in `wrangler.jsonc`):

```bash
pnpm deploy:poker     # in the repo root: python -m web.build generates dist/, then wrangler deploy
```

`dist/` (not in git) holds the page's four files plus a pre-built `holdem.zip`; the package the local server zips on the fly
comes from the same `package_zip()`. A file newly added to the page must be listed in `PAGE` in `web/build.py` (a test checks
that every local file the page refers to is in `dist/`).

## How to play

- **Starting a game**: you pick how good each opponent is, not who it is. The form has one row per level (Hard, Medium,
  Easy) with a minus / count / plus stepper, one to five opponents in all; it opens heads-up against one Medium
  opponent. Who actually sits in each seat is drawn at random from that level's pool when the game starts. The table
  shows only the level under each bot's name; the characters are revealed in the results when the game ends.
  - **Hard**: Solid pro, Rock, Gambler (pro clones), and heads-up also the Blueprint AI, which only knows heads-up play.
  - **Medium**: Maniac (pro clone), Tight bot (rule bot).
  - **Easy**: Calling station (pro clone), Loose bot, Passive bot (rule bots).

  The levels are measured, not guessed: how many big blinds per 100 hands the Blueprint AI wins from each character
  heads-up over 20,000 duplicate-deal hands (Hard up to 25, Medium up to 60, Easy more). Heads-up only: how they rank
  at a six-player table has not been measured.
  Stack, blinds and the rebuy rule are folded under "Options"; its header shows what is set.
  Starting stack 50 / 100 / 200 bb (default 100), blinds 1/2, 5/10, 25/50 (default 1/2). The settings are saved in
  the browser and are still there next time.

- **Rebuy** (a rule chosen when the game starts, allowed by default): a player who is out of chips gets a fresh starting
  stack before the next hand. It applies to you and the bots, nobody goes out, and play goes on until you click "End";
  when you run out, the game stops and waits for you to click "Rebuy". The number of buy-ins goes into the results, and
  wins and losses are counted against everything you bought in.
  Without it things work as before: a bot that is out of chips is no longer dealt in, and the game ends when you run out
  or win everyone else's chips.
- **The game runs by itself**: bots pause before each move ("Pace" in Settings: slow / normal / fast). When a hand
  ends, the next one is dealt after a short wait (2.4 s without a showdown, 4.2 s with one, times the pace; the button
  shows a progress bar, click it or press Space to deal now). Rest the mouse on the "Next hand" button and the
  countdown stands still so you can look at the table; move away and it carries on. Settings can turn the automatic
  deal off.
- **Settings** (the button in the top bar): sound effects, voice callouts, automatic next deal, pace, and Restart /
  End for the current game. Everything applies at once and is remembered in the browser.
- **Sound effects**: dealing, the flop, blinds, check, call, raise, fold, all-in, your turn, showdown, collecting
  chips and rebuy each have their own synthesised sound.
- **Voice callouts** (off by default): the browser's speech synthesis says each action out loud ("Fold", "Check",
  "Call", "Bet", "Raise", "All in"), for you and for the bots. The voice is whatever English voice the browser
  has, so it sounds different from one browser to the next; there are no audio files.
- **Your turn**: fold / check / call / bet or raise. The amount is always "raise to" (your total bet on this street);
  choose it with the slider, the number box or "Min / Half pot / Pot / All-in". Buttons for illegal actions do not appear.
- **Hint** (can be turned off): advice and the reason, estimated equity and "the least equity you need", pot odds, the
  expected value of a call, your current hand category, and how many next cards would improve it.
  Equity is simulated assuming opponents hold random cards, so it is optimistic when an opponent bets big.
  **Heads-up, the Blueprint AI's strategy comes first**: with it sitting in your seat, the share of each action (for example
  "Raise to 6 53% / Call 2 45% / Fold 2%"); clicking a raise row sets the amount to it. The blueprint picks its actions at
  random in fixed proportions, so this is a set of shares rather than the one answer; the advice worked out from pot odds
  moves to the second line. At a multi-player table, or when the hand has gone beyond what the blueprint trained on, there
  is only the advice worked out from pot odds, with the reason given.
- **Showdown**: only players who did not fold show their cards; the middle of the table and the "Hand log" spell out who
  won how much from each pot.
- **Chips carry over from hand to hand**. "Restart" (same settings, stacks reset) and "End" (see the results) in the top
  bar both need a second click to confirm.
- **Shortcuts**: `F` fold, `C` check / call, `R` bet / raise the current amount, `M` `H` `P` `A` set the amount to
  min / half pot / pot / all-in, `Space` deal the next hand now, `T` toggle the hint.

## How it is put together

```
Browser                                  Python (in Pyodide, same code as the command line)
main.js ── JSON string ──▶ holdem/webapi.py: Session ──▶ game.py (engine)
   ▲                           │                     ├─▶ bots.py / agent.py (a bot only gets its own View)
   └──── JSON string ──────────┘                     └─▶ odds.py (hints, only gets your View)
```

| File | What it does |
| --- | --- |
| `src/holdem/webapi.py` | The adapter, the only Python that talks to the page. Standard library only; the rules of play are all in the engine, and this adds just one table rule: rebuy. |
| `web/server.py` | Local development server: serves the static files under `web/`; `/holdem.zip` is `src/holdem` zipped on the fly (the code + the blueprint and tables in `data/`). No game logic. |
| `web/main.js` | Starts Pyodide, unpacks `holdem.zip`, creates a `Session`; draws the replies, plays events at pace, turns clicks into actions. |
| `web/sound.js` | Sound effects. No audio files: every sound is synthesised on the spot with Web Audio (noise + sine waves), one function per name in `SOUNDS`; to switch to recordings later, change only this. |
| `web/index.html` `web/style.css` | Page skeleton and styles. The page keeps the site's "editorial" tokens (paper-coloured background, serif headings, vermilion accent, values copied from `src/styles/global.css`); the table has its own look (an oval table with dark green felt). |
| `tests/test_webapi.py` `tests/test_web_server.py` | Tests for the adapter and the packaging. |

### The Session interface

JSON strings in and out; a request that cannot be done returns `{"ok": false, "error": "the reason"}` and the game state stays unchanged.

| Method | What it does |
| --- | --- |
| `options()` | Which opponents can be picked, and the default settings. The setup form is drawn from it. |
| `new_game(config)` | `{"bots": ["?", "t"], "stack": 200, "sb": 1, "bb": 2, "rebuy": true}`; starts a game and deals the first hand. `?` is a random style (drawn from c / t / l at multi-player tables, plus a when heads-up). |
| `step()` | Lets the bot make one move when it is its turn; does nothing when it is your turn or the hand is over. |
| `act(action)` | Your action: `{"kind": "fold" \| "check" \| "call" \| "raise", "amount": what to raise to}`. |
| `hint()` | The hint when it is your turn (the result of `odds.hint`). One more item, `blueprint`: heads-up it is `{"mix": [{kind, amount, label, share}, …]}`, the share of each action the blueprint plays in this spot (using the blueprint bot's `locate` / `probs` / `realize`; abstract actions that land on the same real action are merged); when nothing can be looked up `mix` is `null` and `why` is `table` (not heads-up) / `off_tree` / `unseen`. |
| `next_hand()` | Deals the next hand; with rebuy allowed, players who are out of chips first get a fresh starting stack (`rebuy` events). |
| `end()` | Ends this game: no more actions after this, and only now do the drawn styles and characters appear in `seats`. |
| `state()` | The current state, without advancing the game. |

Every method that advances the game returns the same kind of reply:

- `waiting`: what the page should do next. `bot` (wait a moment, then call `step`) / `you` (show the buttons) / `next_hand` / `game_over`.
- `events`: what newly happened in this call (`hand` / `rebuy` / `blind` / `action` / `street` / `refund` / `showdown` / `win`).
  Each event carries a one-line `text` and a `table`: the stacks, bets this round, pot, board and who is still in
  **after this event**. The page plays the events one by one and never counts chips itself.
- `legal`: what you can do when it is your turn, along with the amounts for "Min / Half pot / Pot / All-in".
- `seats` `button` `hole` `result` `stats` `game_over` and so on: the seats, your hole cards, this hand's result, this game's results.
  `busted`: you are out of chips but can still rebuy (the page does not auto-deal here); `buyins`: how many times each seat has rebought.

The pauses live on the page side: Python returns after every step, and `show(reply)` in `main.js` plays the events and
then looks at `waiting`; if it is `bot` it waits 0.7 s (times the pace) and calls `step()`. Every game has a number; a
pause left sleeping from an old game wakes up, sees the number no longer matches and quits, so you can restart at any time.

### How the table is laid out and animated (`main.js` + `style.css`)

- **Seats stay inside the box**: the `.table` box holds everything on the table, and the felt is a little smaller than it. Each
  seat has just two numbers from 0 to 1 (`--x` `--y`: its position in the box, left to right and top to bottom), which the
  stylesheet converts to `left = x × (box width − seat width) + seat width / 2`, so 0 and 1 sit exactly on the edge and never
  go outside. A seat's height is fixed (the slot for cards is always reserved), so folding or showing cards does not make it
  taller or shorter.
- **Two layouts**: in landscape, seats are spread evenly on an ellipse (`wideSpot`); in portrait (width ≤ 720px) the board is
  almost as wide as the table, so opponents go above and below it, one column on each side (the `TALL` table in `tallSpot`,
  one row each for 2~6 players). Both sets of coordinates are written on the seat (`--x/--y` and `--px/--py`); the
  stylesheet's media query decides which is used.
- **One fixed screen on wide windows** (at least 900px wide and 620px tall): the page is exactly as tall as the window and
  never scrolls. The table takes whatever height is left between the top bar and the action bar; the hint and the hand log
  sit in a right column and scroll inside their own boxes (the log stays on its newest line, also when the hint grows and
  squeezes it: a `ResizeObserver` in `main.js`). Under 820px of height the shortcut list is hidden to make room.
- **Range table** (heads-up, preflop): a collapsible 13×13 chart in the hint showing what the Blueprint AI does with every
  starting hand at the spot you are in. Pairs run down the diagonal, suited hands above it, offsuit below; each square is
  split by the share of all-in / raise / check or call / fold, your own hand has an outline, and pointing at a square
  reads out its numbers. It is this site's AI, trained for 16 minutes at 100 big blinds, not a solver's answer.
- **Phones always get the horizontal layout.** Held sideways (a screen at most 520px tall), the table fills the left
  and a narrow right column holds the two top-bar buttons and the action bar, with its buttons stacked; the text size
  follows the screen height, so everything shrinks together. Held upright, the whole page is turned a quarter (CSS
  `rotate(90deg)` on `body`), so it reads correctly once the phone is turned sideways, even with the phone's rotation
  lock on. The hint and the hand log are a full-screen sheet opened with "Hint & log". Known limits: the browser's own
  pop-ups (the "Pace" menu, the keyboard) are not turned, and none of this was tried on a real phone yet.
- **One fixed screen on other narrow windows** (under 900px wide, at least 640px tall: a narrow desktop window, a tablet
  upright): top bar, table, action bar, and nothing scrolls; the hint and the log are the same sheet.
- **The action bar has one fixed height** (7.5rem; 11.75rem on a phone), the height of its tallest state, so the table
  above it does not move when your turn comes.
- **Very low windows** (a phone on its side, a desktop window under 620px) cannot hold the table and keep the old scrolling
  page with the hint and the log below the table.
- **Seats are built once**: at the start of each game a few pieces are built (cards, name plate, what was said, the bet in
  front), and after that `put()` only changes the piece whose content changed, so a running animation is not cut off by
  the next redraw.
- **Animation** (Web Animations API): cards are dealt one by one from the middle of the table to the seats; board cards turn
  over; a bet slides from the name plate to the front of the seat; when a street is over, the bets fly into the pot
  (`sweep`); the winner receives a `+N` chip from the pot and the stack number rolls to its new value; folding tosses the
  cards towards the middle; at showdown face-down cards flip face up; the name plate of whoever's turn it is has a
  breathing ring, and a thinking bot shows three bouncing dots. Animation is only for looks: every event carries the table
  "after it happened", and animation takes no part in any calculation; with the system's "Reduce motion" on, none of it plays.

### Invariants (all tested)

1. **The page cannot get cards it should not see**: replies are built only from your seat's `View` and public events.
   Other players' hole cards appear only after the showdown event; folded cards and undealt board cards never appear.
   The tests go through every reply of whole games; the source of `webapi.py` is also not allowed to contain the names of
   the attributes where the engine keeps hole cards and the deck.
2. **Hints use only your `View`**: what `hint()` passes to `odds.hint` and to the blueprint is exactly `game.view(0)`; while styles are secret, their names cannot be found in the hint reply either.
3. **Chips are conserved**: in the `table` on every event, all stacks + the pot = starting stack × (number of players + total number of rebuys); the `table` derived from events equals the real state in the engine, item by item.
4. **Errors do not change state**: a wrong amount, acting out of turn, invalid JSON or invalid settings only return the reason.
5. **A drawn style or character does not leak early**: until the game is over, the seat's `key` in replies is `?`, its `style` is empty, and none of the style or character names can be found in any text. Only the heads-up Blueprint AI, which is not drawn, is named from the start.
6. **No PyTorch, no numpy**: a subprocess test plays a default game through `Session` and checks that neither was imported.

`game.py` `odds.py` `bots.py` `agent.py` `cli.py` were not changed by a single line; `webapi.py` borrows a few ready-made
things from `cli.py` (`_make_bot`, the action wording `Table.action_text`, and `Table.pot_size`, which sizes a bet as a
fraction of the pot), so both sides say the same words and compute the same numbers.

## Known simplifications

- Python runs on the page's main thread: measured, a hint (4000 simulations, 6-player table) takes about 36 ms, and bots and the Blueprint AI take a few milliseconds per move. That is enough, so there is no Web Worker.
- The game lives only in memory: refresh the page and it is gone; unlike the command line, hands are not saved as jsonl.
- The Blueprint AI was trained at 100 bb; once chips carry over between hands the stack depth changes. It still plays, but those are not the situations it trained on. The same goes for the blueprint's strategy in the hint: the further the stack depth is from 100 bb the less reliable it is, and it only knows two raise sizes (pot and all-in) and sorts hand strength after the flop into just 10 buckets. It is a reference, not the standard answer.
- The sound effects are synthesised, not recordings of real chips and cards; the voice callouts use the browser's speech synthesis, not recorded dealers.
- Rebuys are unlimited, and a bot that is out of chips always rebuys.
- The interface is English only. A 6-player table fits on a phone, but the seats are small (name plates 90px wide), and when the screen is under about 650px tall you have to scroll a little to see all the buttons.
- The animations have no automated tests (they were only watched in a browser, with the seats measured to stay inside the box and not overlap); a bet is a number label, not a picture of a stack of chips.
- Pyodide is loaded from the jsdelivr CDN; if that cannot be reached the page does not start.
