# ml_poker

[中文 (older snapshot)](README.zh-CN.md)

A Texas hold'em AI built from zero, one small step at a time: a game engine, rule-based bots, CFR on toy games,
a tabular blueprint for heads-up no-limit, Deep CFR, and clones of professional players. Every step is written up
with what was measured, including the things that did not work.

**Play it in your browser: <https://poker.ligangyan.com>** (nothing to install; the same Python runs in the page through Pyodide).

![The web table: six players, with the hint panel and hand log on the right](docs/images/web-table.png)

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. The game, the bots and the tabular AI use only the standard library.

```bash
git clone https://github.com/allenyan513/ml_poker && cd ml_poker
uv run poker                    # command-line table against rule-based bots
uv run python -m web.server     # the web table at http://localhost:8020
```

`package.json` only holds shortcuts (`pnpm poker` is `uv run poker`, and so on); pnpm is optional. The phase write-ups use the `pnpm` names.

## Who you can play against

| Opponent | How it was made | Table | Command |
|---|---|---|---|
| Rule bots: calling station, tight-aggressive, loose-aggressive | Equity against pot odds, three sets of parameters | 2 to 6 players | `uv run poker --bots tl` |
| Blueprint AI | Tabular MCCFR on an abstracted game, 16 minutes on one core | Heads-up | `uv run poker --bots a` |
| Network AI | Deep CFR on raw cards (PyTorch) | Heads-up | `uv run --group ml poker --bots n` |
| Pro AI (a clone of professional players) | Imitation of the public Pluribus-vs-professionals hands; runs without PyTorch | 2 to 6 players | `uv run poker --bots ppppp` |

Results heads-up on the real engine, 40,000 hands each with duplicate deals, in big blinds per 100 hands:

| | vs calling station | vs tight-aggressive | vs loose-aggressive | vs random |
|---|---|---|---|---|
| Blueprint AI | +136 ±8 | +51 ±5 | +121 ±9 | +188 ±10 |
| Network AI | +98 ±9 | +52 ±6 | +122 ±10 | +145 ±9 |

The network loses 14 ±6 bb/100 to the blueprint. Six pro clones playing each other match the real professionals' style
numbers within about one point (VPIP 26.2 against 26.3, 3-bet 7.7 against 7.9).

## The journal

Each phase has its own page: the plan, the commands, the numbers, and what was tried and dropped.

| Phase | What it covers | Status |
|---|---|---|
| [1. The game](docs/phase-1-game.md) | Engine, rules, hints, the three rule-based bots | Done |
| [2. CFR on small games](docs/phase-2-cfr-on-small-games.md) | Kuhn and Leduc poker, exploitability, vanilla CFR | Done |
| [3. A tabular AI](docs/phase-3-tabular-ai.md) | MCCFR, push/fold, betting and card abstraction, the blueprint, the arena | Done |
| [4. Deep CFR](docs/phase-4-deep-cfr.md) | A network in place of the table, on raw cards | Done |
| [5. Human-like opponents](docs/phase-5-human-like-opponents.md) | Cloning professionals, the clone in plain Python, a yardstick for full tables | In progress |
| [6. Reinforcement learning](docs/phase-6-reinforcement-learning.md) | One network for 2 to 9 players that adapts to its opponents | In progress |
| [7. Real-time search](docs/phase-7-real-time-search.md) | Solving one part of the game again at the table; a first experiment on Leduc | In progress |

The web table has its own page: [web/README.md](web/README.md).

## Code map

```text
src/holdem/
  cards.py  game.py  odds.py  preflop.py  bots.py the game: evaluator, engine, hints, starting hands, rule bots
  cli.py  webapi.py  arena.py  ring.py            playing (command line, web page) and measuring (heads-up, full table)
  toy/                                            small games (Kuhn, Leduc, push/fold) and CFR, MCCFR, exploitability
  blueprint/                                      tabular CFR on a scaled-down heads-up game -> the Blueprint AI
  deepcfr/                                        Deep CFR, a network instead of the table (PyTorch)
  clone/                                          imitating professionals' hands -> the Pro AI (bot.py plays without PyTorch)
  rl/                                             reinforcement learning from the Pro AI (PyTorch)
  search/                                         solving a subgame again on top of a blueprint (Leduc so far)
  nets/                                           the card-reading network the three neural AIs share (PyTorch)
  data/                                           strategies, weights and tables shipped with the code
web/                                              the static page (Pyodide), local server, build script
tests/                                            uv run --group ml pytest -q
```

Inside a training directory the names repeat: `train.py` trains, `bot.py` is the player at the table
(`act(view)`). PyTorch is needed with `uv run --group ml ...` only.

Humans, bots and AIs all play through the same three calls, and tests check that a player never sees hidden cards
and that chips are conserved over 10,000 random hands:

```python
while not game.hand_over:
    view = game.view(game.to_act)   # only what this seat can see
    game.apply(player.act(view))    # validate and advance
```

## What's next

- [#23](https://github.com/allenyan513/ml_poker/issues/23) Reinforcement learning: one network for tables of 2 to 9 players (the main line)
- [#19](https://github.com/allenyan513/ml_poker/issues/19) Web: a hint that beginners can read
- [#18](https://github.com/allenyan513/ml_poker/issues/18) Web: show the bots' hole cards after a hand, replay it face up
- [#12](https://github.com/allenyan513/ml_poker/issues/12) Blueprint: the preflop chart is noisy
- [#24](https://github.com/allenyan513/ml_poker/issues/24) The CFR line, parked: exploitability of the network, real-time search, longer training, more than two players

The long-term goal is a strong six-player AI. Issues and pull requests are welcome.

## License and credits

[Apache-2.0](LICENSE). The shipped pro-clone weights were trained on the public Pluribus-vs-professionals hands from the
[PHH dataset](https://github.com/uoftcprg/phh-dataset); the hands themselves are not in this repository.
