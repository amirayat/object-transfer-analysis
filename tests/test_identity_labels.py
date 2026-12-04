from identity_labels import aligned_labels
from possession_labels import (
    MASKED, SOURCE_UNTRACKED_OBJECT, SOURCE_UNTRACKED_PERSON)

TIMESTAMPS = {f: f / 30 for f in range(151)}
ANNOTATION = {
    "people": [{"person_id": "person_A", "description": "a"}, {"person_id": "person_B", "description": "b"}],
    "objects": [{"object_id": "object_A", "class_name": "book", "description": "c"}],
    "possession_intervals": [
        {"object_id": "object_A", "holder_id": "person_A", "status": "HELD", "start_sec": 0.0, "end_sec": 2.5},
        {"object_id": "object_A", "holder_id": None, "status": "UNKNOWN", "start_sec": 2.5, "end_sec": 3.5},
        {"object_id": "object_A", "holder_id": "person_B", "status": "HELD", "start_sec": 3.5, "end_sec": 5.0},
    ],
}
ENTRY = {
    "person_map": {"person_A": "person_002", "person_B": "person_001"},
    "object_map": {"object_A": [{"tracker_object_id": "object_001", "frames": [0, 116]}]},
}
TRACKED_OBJECTS = {"object_001"}
TRACKED_PERSONS = {"person_001", "person_002"}


def _everything_present():
    return {f: {"object_001", "person_001", "person_002"} for f in TIMESTAMPS}


def test_default_path_without_observed_is_unchanged_and_never_masks_absent_tracks():
    labels = aligned_labels(ANNOTATION, ENTRY, TIMESTAMPS, TRACKED_OBJECTS, TRACKED_PERSONS)
    assert set(labels) == {("object_001", "person_002"), ("object_001", "person_001")}
    for cells in labels.values():
        assert set(cells) == set(range(0, 117))
        assert all(source != SOURCE_UNTRACKED_OBJECT for _, source in cells.values())


def test_observed_mode_masks_frames_where_the_mapped_track_is_absent():
    observed = _everything_present()
    observed[10] = {"person_001", "person_002"}
    observed[20] = {"object_001", "person_001"}
    labels = aligned_labels(ANNOTATION, ENTRY, TIMESTAMPS, TRACKED_OBJECTS, TRACKED_PERSONS, observed=observed)

    assert labels[("object_001", "person_002")][10] == (MASKED, SOURCE_UNTRACKED_OBJECT)
    assert labels[("object_001", "person_001")][10] == (MASKED, SOURCE_UNTRACKED_OBJECT)
    assert labels[("object_001", "person_002")][20] == (MASKED, SOURCE_UNTRACKED_PERSON)


def test_observed_mode_keeps_labels_identical_on_present_frames():
    default = aligned_labels(ANNOTATION, ENTRY, TIMESTAMPS, TRACKED_OBJECTS, TRACKED_PERSONS)
    observed = _everything_present()
    observed[10] = {"person_001", "person_002"}
    observed[20] = {"object_001", "person_001"}
    masked = aligned_labels(ANNOTATION, ENTRY, TIMESTAMPS, TRACKED_OBJECTS, TRACKED_PERSONS, observed=observed)

    for key, cells in default.items():
        for frame, value in cells.items():
            if frame in (10, 20):
                continue
            assert masked[key][frame] == value


def test_observed_mode_never_emits_negative_labels_for_absent_tracks():
    observed = _everything_present()
    observed[30] = set()
    labels = aligned_labels(ANNOTATION, ENTRY, TIMESTAMPS, TRACKED_OBJECTS, TRACKED_PERSONS, observed=observed)
    for cells in labels.values():
        label, source = cells[30]
        assert label == MASKED
        assert source in (SOURCE_UNTRACKED_OBJECT, SOURCE_UNTRACKED_PERSON)
