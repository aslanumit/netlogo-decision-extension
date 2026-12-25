"""The whole prompt of an example, built from a collected row and the config.

The Decision model builds the same text in the simulation (DECISION-TEXT); text_parity compares
them. Rows also hold the text that the model wrote when they were collected. It is not used, so that
a changed prompt needs no new collection.
"""

import math
import re

from tools.microsims import textview

TEMPLATES = {"sheep": "sheep", "wolves": "wolf"}  # species: its key under `prompt`


def rules_text(row, config):
    """The species' template with the animal's values and the rule values filled in."""
    species, prompt = row["species"], config["prompt"]
    view = config["text_view"][species]
    vision = float(row["vision"])
    values = {
        "energy": row["energy"],
        "heading": math.floor(float(row["heading"]) + 0.5) % 360,
        "vision": f"{vision:g}",
        "picture-patches": 2 * math.ceil(vision) + 1,
        "listed-animals": view["animal_limit"],
        "grass-radius": f"{view['grass_radius']:g}",
        **prompt["values"][species],
    }
    text = re.sub(
        r"\{([a-z-]+)\}",
        lambda m: str(values.get(m[1], m[0])),
        prompt[TEMPLATES[species]],
    )
    unknown = re.findall(r"\{[a-z-]+\}", text)
    if unknown:
        raise ValueError(f"the prompt template has unknown fields: {unknown}")
    return text


def build(row, config):
    """The prompt as a model gets it, without the picture and the closing "Answer:"."""
    text = rules_text(row, config)
    if not config["text_view"]["enabled"]:
        return text
    if row.get("view") is None:
        raise ValueError(f"example {row['id']} was collected without the view column")
    settings = config["text_view"][row["species"]]
    view = textview.render(row["view"], float(row["heading"]), row["species"], settings)
    return textview.insert(text, view)


def shared_rules(text, config, species):
    """The start of a prompt that all animals of the species share, with its newline: the lines before
    the template's first line with an animal's own value. The Decision model sends it as the
    extension's context (SHARED-RULES), so that the server reads it once."""
    template = config["prompt"][TEMPLATES[species]].splitlines()
    own = [i for i, x in enumerate(template) if "{energy}" in x or "{heading}" in x]
    if not own:
        return ""
    return "".join(text.splitlines(keepends=True)[: own[0]])


def sends_picture(config):
    """Whether a model gets the picture next to the text."""
    return bool(config["snapshot"]["send"])
