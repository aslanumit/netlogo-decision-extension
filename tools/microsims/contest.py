"""Contested grass: states in which a sheep can land on two different grass patches that other sheep can
reach with different chances.

Only the first sheep on a patch eats its grass. A sheep that does not avoid contested grass gathers with
others on the same patches and finds less food (docs/reports/2026-12-24-food-gap.md). Such choices are
rare in the collected sets, so dataset.py can add them from the worlds of a trained model
(sets.train.contested in the config).
"""

import math

from tools.microsims import textview


def ends(x, y, heading):
    """The patches on which a sheep at this place with this heading can land, one per move."""
    angles = [math.radians(heading + turn) for turn in textview.TURNS.values()]
    return [textview.patch_of(x + math.sin(a), y + math.cos(a)) for a in angles]


def rivals(view, heading):
    """For each move (left, straight, right) a pair: whether it lands on grass, and how many other
    sheep are to be expected there if each of them takes each of its moves with the same chance.
    Second, the patches the moves land on."""
    grass = {tuple(p) for p in view["grass"]}
    mine = ends(*view["offset"], heading)
    others = [patch for x, y, h in view["sheep"] for patch in ends(x, y, h)]
    return [(p in grass, others.count(p) / len(textview.TURNS)) for p in mine], mine


def is_contested(view, heading, gap):
    """Whether the sheep can choose between grass patches whose expected rivals differ by gap."""
    moves, patches = rivals(view, heading)
    on_grass = {p: n for (green, n), p in zip(moves, patches, strict=True) if green}
    counts = on_grass.values()
    return len(on_grass) > 1 and max(counts) - min(counts) >= gap - 1e-9
