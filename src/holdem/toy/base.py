"""The common interface for toy games, plus a few helpers that depend only on it.

A game provides these methods (Kuhn is the first implementation):

    root()            the start: nothing dealt yet
    is_over(s)        is this hand finished
    player(s)         whose turn: 0 / 1, or CHANCE (the "dealer" acts)
    chance(s)         at a chance node: every deal and its probability [(deal, probability), ...]
    draw(s, rng)      (optional) at a chance node, sample one deal directly. For games with too many
                      deals to list; it is all the sampling algorithms need
    actions(s)        the actions available to the player to act
    next(s, a)        the new state after action a (states are immutable, a new one is returned)
    payoff(s)         at the end, each player's net win (the two sum to 0)
    infoset(s)        everything the current player can see, packed into one string

The infoset (decision point) is the key idea: if two states look exactly the same to the current
player (same own cards, same public actions, only the opponent's cards differ), they belong to the
same infoset, and the player has to use the same strategy in both.
CFR and the exploitability calculation use only this interface, so a new game needs no change to them.
"""

from __future__ import annotations

import random

CHANCE = -1

# Strategy: at each infoset, the probability of each action. {"K:xb": {"f": 0.0, "c": 1.0}, ...}
Strategy = dict[str, dict[str, float]]


def infosets(game) -> dict[str, tuple[int, tuple[str, ...]]]:
    """Walk the whole tree and collect every infoset: {infoset: (player to act, available actions)}."""
    found: dict[str, tuple[int, tuple[str, ...]]] = {}
    stack = [game.root()]
    while stack:
        s = stack.pop()
        if game.is_over(s):
            continue
        p = game.player(s)
        if p == CHANCE:
            stack.extend(game.next(s, a) for a, _ in game.chance(s))
            continue
        acts = game.actions(s)
        found.setdefault(game.infoset(s), (p, acts))
        stack.extend(game.next(s, a) for a in acts)
    return found


def terminals(game) -> list:
    """Every possible ending."""
    out = []
    stack = [game.root()]
    while stack:
        s = stack.pop()
        if game.is_over(s):
            out.append(s)
        elif game.player(s) == CHANCE:
            stack.extend(game.next(s, a) for a, _ in game.chance(s))
        else:
            stack.extend(game.next(s, a) for a in game.actions(s))
    return out


def size(game) -> int:
    """How many states the whole tree has (chance, decision and ending states all count). Vanilla CFR visits all of them every iteration."""
    count = 0
    stack = [game.root()]
    while stack:
        s = stack.pop()
        count += 1
        if game.is_over(s):
            continue
        if game.player(s) == CHANCE:
            stack.extend(game.next(s, a) for a, _ in game.chance(s))
        else:
            stack.extend(game.next(s, a) for a in game.actions(s))
    return count


def uniform(game) -> Strategy:
    """Random play: every action equally likely at every infoset."""
    return {key: {a: 1 / len(acts) for a in acts} for key, (_, acts) in infosets(game).items()}


def expected_value(game, strategy: Strategy, state=None) -> tuple[float, float]:
    """Both players follow strategy: how much each wins per hand on average. Exact, from a full tree walk, not sampled."""
    s = game.root() if state is None else state
    if game.is_over(s):
        return game.payoff(s)
    if game.player(s) == CHANCE:
        branches = game.chance(s)
    else:
        probs = strategy[game.infoset(s)]
        branches = [(a, probs[a]) for a in game.actions(s)]
    v0 = v1 = 0.0
    for a, p in branches:
        if p == 0:
            continue
        a0, a1 = expected_value(game, strategy, game.next(s, a))
        v0 += p * a0
        v1 += p * a1
    return v0, v1


def reach(game, strategy: Strategy) -> dict[str, float]:
    """When both players follow strategy, the probability that each infoset comes up. 0 = never reached."""
    out = {key: 0.0 for key in infosets(game)}

    def walk(s, prob: float) -> None:
        if game.is_over(s) or prob == 0:
            return
        if game.player(s) == CHANCE:
            branches = game.chance(s)
        else:
            key = game.infoset(s)
            out[key] += prob
            branches = [(a, strategy[key][a]) for a in game.actions(s)]
        for a, p in branches:
            walk(game.next(s, a), prob * p)

    walk(game.root(), 1.0)
    return out


def sample(options, rng: random.Random):
    """Sample one by probability: options is [(item, probability), ...]."""
    r = rng.random()
    acc = 0.0
    for item, p in options:
        acc += p
        if r < acc:
            return item
    return options[-1][0]


def draw(game, s, rng: random.Random):
    """Sample one deal at a chance node. Games with too many deals can provide their own draw(s, rng) instead of listing them all."""
    if hasattr(game, "draw"):
        return game.draw(s, rng)
    return sample(game.chance(s), rng)


def deal(game, rng: random.Random):
    """From the start, play out the chance nodes at random and stop at the first state where a player has to decide."""
    s = game.root()
    while not game.is_over(s) and game.player(s) == CHANCE:
        s = game.next(s, draw(game, s, rng))
    return s


def play_out(game, strategy: Strategy, rng: random.Random) -> tuple[float, float]:
    """Play one random hand following strategy and return both players' results."""
    s = game.root()
    while not game.is_over(s):
        if game.player(s) == CHANCE:
            a = draw(game, s, rng)
        else:
            a = sample(list(strategy[game.infoset(s)].items()), rng)
        s = game.next(s, a)
    return game.payoff(s)
