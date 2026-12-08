from collections import Counter

from post_rules import join_object_names, remember_last_holder


def track(first, last, x, cls="book"):
    return {"frames": {i: (x, 0, x + 10, 10) for i in range(first, last + 1)},
            "classes": Counter({cls: last - first + 1})}


def test_nearby_object_soon_after_is_joined():
    mapping = join_object_names({"object_001": track(0, 10, 0), "object_002": track(15, 20, 5)})
    assert mapping["object_002"] == "object_001"


def test_far_late_cooccurring_or_bottle_is_not_joined():
    for other in (track(15, 20, 500), track(60, 70, 0), track(5, 20, 0), track(15, 20, 0, "bottle")):
        mapping = join_object_names({"object_001": track(0, 10, 0), "object_002": other})
        assert mapping["object_002"] == "object_002"


def test_holder_is_remembered_only_up_to_the_limit():
    timeline = [{"status": "HELD", "holder": "person_A"}]
    timeline += [{"status": "UNKNOWN", "holder": None} for _ in range(5)]
    result = remember_last_holder({"object_001": timeline}, 3)["object_001"]
    assert [r["holder"] for r in result] == ["person_A"] * 4 + [None] * 2
