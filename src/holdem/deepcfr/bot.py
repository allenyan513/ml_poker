"""Phase 4, step 6: the network bot. It takes the policy network trained in step 5 to the real table of Phase 1.

Same approach as the tabular AI (BlueprintBot in holdem/agent.py), sharing TreeBot:

    1. Locate           map this hand's public actions onto the betting tree (an opponent's raise is converted by "what fraction of the pot was added" to the nearest size)
    2. Get probabilities   this step differs, see below
    3. Back to chips    pot and all-in use the real pot, clamped to the legal range
    When it doesn't fit   off the betting tree, a cautious simple rule is used (check when free, call only with enough hand strength)

How step 2 differs:

    Tabular AI   postflop it first computes hand strength (1-3 ms), finds the bucket, then looks up the table; if the table lacks this infoset it has no answer.
    Network      the visible cards are written into the infoset as is ("AsKd7h6h2c:pc/xp") and the network is asked; no hand strength needed, and it answers for any cards.

A model ships with the code (data/deepcfr.pt, p/3, the one trained for 16 minutes in step 5), so it can play without training your own:

    uv run --group ml deep arena                 # network vs three rule-based bots and the tabular AI, 20,000 hands each (each deal played twice)
    uv run --group ml deep arena --vs random     # another opponent; --hero net:p3-deep uses your own data/models/deepcfr/p3-deep/
    uv run --group ml deep play                  # play it heads-up yourself (that is poker --bots n)
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..blueprint.bot import TreeBot
from ..blueprint.betting import Node
from ..game import View
from .game import NetPlayer, raw_cards
from .train import load_policy, tag

SHIPPED = Path(__file__).parents[1] / "data" / "deepcfr.pt"   # the one shipped with the code (p/3, trained 16 minutes)
_LOADED: dict = {}                                            # each model file is read only once per process


def policy_path(name: str | None = None) -> Path:
    """Find the model file: with no name, the shipped one; with a name, your own data/models/deepcfr/<name>/policy.pt."""
    if name:
        from ..nets.strength import default_dir as models
        return models() / "deepcfr" / name / "policy.pt"
    return SHIPPED


class NetBot(TreeBot):
    def __init__(self, player: NetPlayer, seed: int | None = None):
        encoder = player.encoder
        super().__init__(encoder.rules, seed, tree=encoder.tree)
        self.player = player
        self.name = tag(encoder.rules)

    @classmethod
    def load(cls, path: Path | str | None = None, seed: int | None = None) -> "NetBot":
        path = Path(path) if path else SHIPPED
        if path not in _LOADED:
            if not path.exists():
                raise FileNotFoundError(f"No model file: {path}. Train first: deep train MINUTES")
            torch.set_num_threads(1)   # small network, one infoset per ask: threads only slow it down, and processes in a match would fight over cores
            _LOADED[path] = load_policy(path)[1]
        return cls(_LOADED[path], seed)

    def key(self, view: View, node: Node) -> str:
        return raw_cards(view.hole, view.board) + ":" + node.history

    def probs(self, view: View, node: Node) -> dict:
        return self.player.ask(self.key(view, node), self.tree.expand(node).actions)
