"""The poker table as a reinforcement-learning environment: reset() and step(action), one hand = one episode.

The learner sits in seat 0; the other seats are filled by ordinary bots (anything with act(view)), which the
environment plays by itself between the learner's decisions. So from the learner's side the opponents are part of
the environment, like gravity in a lander game.

    state    the same row the Pro AI reads (holdem/clone.py encode): 7 card ids + numbers about the betting
    action   one of 11 cells: fold, check/call, 8 raise sizes, all-in (clone.py OUTPUTS); `mask` says which are legal
    reward   0 until the hand ends, then the big blinds won or lost in the hand

Standard library only.

    uv run python -m holdem.env          # a learner that picks legal actions at random, against Pro AIs
"""

from __future__ import annotations

import math
import random

from ..bots import RandomBot
from ..clone.bot import OUTPUTS, CloneBot, allowed, encode, realize
from ..game import Game
from .notes import Notes, profile

STACK, SB, BB = 200, 1, 2     # every hand starts at 100 big blinds, as in the arenas
HERO = 0                      # the learner's seat; its position changes because the button is drawn every hand


class Table:
    def __init__(self, opponents, sizes=(2, 9), seed: int | None = None, stacks: tuple[float, float] | None = None,
                 session: int | None = None, profiled: bool = False):
        """opponents(rng) -> one bot. sizes: fewest and most players at the table, drawn anew every hand.
        stacks: (fewest, most) big blinds a player starts a hand with, drawn anew for every player and every hand;
        None = everyone has 100, as before.
        session: how many hands the same players stay together before a new table is drawn (None = a new table
        every hand, as before). During a session `notes` keeps a page on every seat (rl/notes.py), built from the
        public actions of the hands played so far; a new table starts a new notebook.
        profiled: add what the notebook says about the current opponents to every state (notes.profile, PROFILE
        more numbers); needs a session."""
        if profiled and not session:
            raise ValueError("A profiled table needs sessions: nobody can be known after one hand.")
        self.opponents, self.sizes, self.stacks, self.rng = opponents, sizes, stacks, random.Random(seed)
        self.session, self.left, self.notes, self.profiled = session, 0, None, profiled
        self.game = self.view = self.bots = None

    def reset(self) -> tuple[list[float], list[bool]]:
        """Deal a new hand and play it up to the learner's first decision. Returns (state, mask)."""
        while True:
            if self.left > 0:                    # the session goes on: same players, same seats
                n = len(self.bots)
            else:
                n = self.rng.randint(*self.sizes)
                self.bots = [None] + [self.opponents(self.rng) for _ in range(n - 1)]
                if self.session:
                    self.left, self.notes = self.session, Notes(n)
            self.left -= 1
            self.game = Game([str(i) for i in range(n)], stack=STACK, sb=SB, bb=BB, button=self.rng.randrange(n))
            if self.stacks:
                self.game.stacks = [self._stack() for _ in range(n)]
            cards = self.rng.sample(range(52), 2 * n + 5)
            self.game.start_hand(holes={i: cards[2 * i:2 * i + 2] for i in range(n)}, board=cards[2 * n:])
            self._others()
            if not self.game.hand_over:      # everyone folded to the learner's big blind: nothing to decide, deal again
                return self._observe()
            self._note()

    def step(self, cell: int) -> tuple[list[float] | None, list[bool] | None, float, bool]:
        """Play the learner's action, then the opponents until it is the learner's turn again or the hand is over.
        Returns (state, mask, reward, done); state and mask are None once the hand is over."""
        self.game.apply(realize(self.view, cell, self.rng))
        self._others()
        if self.game.hand_over:
            self._note()
            return None, None, self.game.result.deltas[HERO] / BB, True
        return (*self._observe(), 0.0, False)

    def _stack(self) -> int:
        """Chips for one player. Drawn evenly on a log scale, so 10 to 20 big blinds come up as often as 100 to 200."""
        lo, hi = self.stacks
        return round(BB * math.exp(self.rng.uniform(math.log(lo), math.log(hi))))

    def _note(self) -> None:
        """The hand is over: what everyone could see of it goes into the notebook."""
        if self.notes:
            self.notes.see(self.game.view(HERO).history, self.game.button, SB, BB)

    def _others(self) -> None:
        game = self.game
        while not game.hand_over and game.to_act != HERO:
            game.apply(self.bots[game.to_act].act(game.view(game.to_act)))

    def _observe(self) -> tuple[list[float], list[bool]]:
        self.view = self.game.view(HERO)      # the learner sees exactly what every bot sees: a View, no hidden cards
        state = encode(self.view)
        if self.profiled:
            state += profile(self.notes, self.view)
        return state, allowed(self.view)


def pros(rng: random.Random):
    """The default opponents: the shipped Pro AI in every other seat."""
    return CloneBot.load(rng.random())


def randoms(rng: random.Random):
    """Opponents that pick any legal action: the weakest table there is, and a fast one for tests."""
    return RandomBot(seed=rng.random())


def main() -> None:
    env, rng = Table(pros, seed=1), random.Random(1)
    total, hands = 0.0, 2000
    for hand in range(hands):
        state, mask = env.reset()
        done, steps = False, 0
        while not done:
            cell = rng.choice([c for c in range(OUTPUTS) if mask[c]])     # no brain yet: any legal action
            state, mask, reward, done = env.step(cell)
            steps += 1
        total += reward
        if hand < 5:
            print(f"hand {hand + 1}: {env.game.n} players, {steps} decisions, reward {reward:+.1f} bb")
    print(f"random learner over {hands:,} hands: {100 * total / hands:+.0f} bb/100")


if __name__ == "__main__":
    main()
