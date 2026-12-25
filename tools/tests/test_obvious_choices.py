from collections import Counter

import obvious_choices


def test_every_kind_has_the_same_number_of_situations_and_known_answers():
    kinds = obvious_choices.situations()
    assert {len(cases) for cases in kinds.values()} == {obvious_choices.N}
    for cases in kinds.values():
        for question, state, options, right in cases:
            assert question and state and right and right < set(options)


def test_always_picking_one_option_is_no_better_than_chance():
    for kind, cases in obvious_choices.situations().items():
        by_option = Counter(o for _, _, _, right in cases for o in right)
        assert max(by_option.values()) <= obvious_choices.chance(cases) + 1, kind


def test_the_list_is_worded_as_in_the_demo():
    demo = (
        obvious_choices.Path(__file__).parents[2] / "demo/Wolf Sheep Decision.nlogox"
    ).read_text()
    state = obvious_choices.seen_list({"up": 1}, {"left": 2}, 9)
    assert state.startswith(
        "energy: 9\nup: nearest grass 1, grass count 2, nearest wolf none, wolf count 0\n"
    )
    for words in (
        '"nearest "',
        '" count "',
        "Choose: up, right, down or left.",
        '"energy: "',
    ):
        assert words in demo, words
    assert obvious_choices.SHEEP.split(". ")[1] in demo.replace('"\n    "', "")
