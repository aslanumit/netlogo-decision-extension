"""The text view: an animal's surroundings as text, from the view column of a collected row.

Everything is relative to the animal: a position is how many patches ahead of it and to its right
something is (negative: behind it, to its left), a facing is an angle from the way it faces (0 is the
same way, positive is to the right, from -179 to 180). This format is in force since 2026-12-23,
after a run with angles and distances in place of the positions (sheep-text-only). The Decision
model has the same in NetLogo (TEXT-VIEW), for the decisions in the simulation. The two must give
the same text: after a change to either, run `python -m tools.microsims.text_parity`.

Rounding is spelled out so that the NetLogo code can repeat it: halves go up (towards positive
infinity), for the one-decimal positions and for the whole-degree facings. Lists are ordered by the
numbers as they are written, the nearest first and then from left to right, so that the order does
not depend on the last digit of a computed distance.
"""

import math

from tools.microsims import labels

TURNS = dict(zip(labels.LABELS, (-30, 0, 30), strict=True))
GROUND = {"grass": "grass", "bare": "bare ground"}
LANDINGS = "Where each move lands you:"
QUESTION = "Which way do you go: left, straight or right?"
# How an animal names the others: (key in the view, on a landing patch one / many, list title).
NAMES = {
    "sheep": (
        ("wolves", "wolf", "wolves", "Wolves"),
        ("sheep", "other sheep", "other sheep", "Other sheep"),
    ),
    "wolves": (
        ("sheep", "sheep", "sheep", "Sheep"),
        ("wolves", "other wolf", "other wolves", "Other wolves"),
    ),
}


def patch_of(x, y):
    """The patch that holds a point, as NetLogo rounds coordinates (halves go up)."""
    return (math.floor(x + 0.5), math.floor(y + 0.5))


def half_up(value, scale=1):
    """value * scale rounded to a whole number, halves towards positive infinity."""
    return math.floor(value * scale + 0.5)


def one_decimal(tenths):
    """A whole number of tenths written with one decimal; there is no negative zero."""
    sign = "-" if tenths < 0 else ""
    return f"{sign}{abs(tenths) // 10}.{abs(tenths) % 10}"


def direction(degrees):
    """An angle relative to the animal's heading in whole degrees, from -179 to 180."""
    whole = half_up(degrees) % 360
    return whole - 360 if whole > 180 else whole


def distance(dx, dy):
    return math.sqrt(dx * dx + dy * dy)


def position(dx, dy, heading):
    """A world offset as (ahead, right) in tenths, for an animal with this heading (0 = north,
    clockwise)."""
    a = math.radians(heading)
    ahead = dx * math.sin(a) + dy * math.cos(a)
    right = dx * math.cos(a) - dy * math.sin(a)
    return half_up(ahead, 10), half_up(right, 10)


def nearest_first(entry):
    """The order of a list, from the numbers as written: distance, then from left to right."""
    ahead, right, *facing = entry
    return (ahead * ahead + right * right, right, ahead, *facing)


def landings(view, heading):
    """For each label: the ground of the patch the move ends on and the animals on it."""
    ox, oy = view["offset"]
    ground = {tuple(p): "grass" for p in view["grass"]} | {
        tuple(p): "bare" for p in view["bare"]
    }
    result = {}
    for label, turn in TURNS.items():
        a = math.radians(heading + turn)
        patch = patch_of(ox + math.sin(a), oy + math.cos(a))
        result[label] = {
            "ground": ground.get(patch),
            "wolves": sum(patch_of(x, y) == patch for x, y, _ in view["wolves"]),
            "sheep": sum(patch_of(x, y) == patch for x, y, _ in view["sheep"]),
        }
    return result


def animals(view, kind, heading, limit):
    """The nearest others of a kind as (ahead, right, facing), the first two in tenths."""
    ox, oy = view["offset"]
    found = [
        (*position(x - ox, y - oy, heading), direction(h - heading))
        for x, y, h in view[kind]
    ]
    return sorted(found, key=nearest_first)[:limit]


def grass_patches(view, heading, radius):
    """The grass patches with their centre within the radius, as (ahead, right) in tenths."""
    ox, oy = view["offset"]
    found = [
        position(x - ox, y - oy, heading)
        for x, y in view["grass"]
        if distance(x - ox, y - oy) <= radius
    ]
    return sorted(found, key=nearest_first)


def count(n, one, many):
    return f"{n} {one if n == 1 else many}"


def listing(title, found, facing=False):
    """One line with a list: "<title> (ahead, right): 0.4, -0.8; -1.2, 4.1", or "none"."""
    entries = [
        f"{one_decimal(a)}, {one_decimal(r)}" + (f", {f[0]}" if facing else "")
        for a, r, *f in found
    ]
    columns = "ahead, right, facing" if facing else "ahead, right"
    return f"{title} ({columns}): {'; '.join(entries) or 'none'}"


def render(view, heading, species, settings):
    """The text view of one example.

    settings: animal_limit, facing (the kind whose facing is given: "wolves", "sheep", "both" or
    "none") and grass_radius (0: no grass list).
    """
    lines = [LANDINGS]
    for label, spot in landings(view, heading).items():
        parts = [GROUND.get(spot["ground"], "unknown ground")]
        parts += [
            count(spot[k], one, many) for k, one, many, _ in NAMES[species] if spot[k]
        ]
        lines.append(f"{label}: " + ", ".join(parts))
    for kind, _, _, title in NAMES[species]:
        found = animals(view, kind, heading, settings["animal_limit"])
        lines.append(listing(title, found, settings["facing"] in (kind, "both")))
    if settings["grass_radius"]:
        found = grass_patches(view, heading, settings["grass_radius"])
        lines.append(listing("Grass", found))
    return "\n".join(lines)


def insert(prompt, view_text):
    """The prompt with the text view before its closing question."""
    head, sep, tail = prompt.rpartition(QUESTION)
    if not sep or tail.strip():
        raise ValueError(f"the prompt does not end with {QUESTION!r}")
    return f"{head}{view_text}\n{QUESTION}"
