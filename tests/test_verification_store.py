import json

import pytest

import verification_store as store
from possession_labels import (
    HELD, MASKED, NOT_HELD, SOURCE_NO_FRAGMENT, SOURCE_OBJECT_UNKNOWN_VS_HELD, SOURCE_SHARED_HOLDING,
    SOURCE_UNCOVERED, SOURCE_UNTRACKED_OBJECT, SOURCE_UNTRACKED_PERSON, SOURCE_UNVERIFIED_IDENTITY,
    derive_verified_labels, supervised_examples)

ENTITIES = {
    "tracked_persons": {"person_001", "person_002"},
    "tracked_objects": {"object_001"},
    "max_frame": 150,
    "timestamps": {f: f / 30 for f in range(151)},
}
ANNOTATION = {
    "people": [{"person_id": "person_A", "description": "a"}, {"person_id": "person_B", "description": "b"}],
    "objects": [{"object_id": "object_A", "class_name": "book", "description": "c"}],
    "possession_intervals": [
        {"object_id": "object_A", "holder_id": "person_A", "status": "HELD", "start_sec": 0.0, "end_sec": 2.5},
        {"object_id": "object_A", "holder_id": None, "status": "UNKNOWN", "start_sec": 2.5, "end_sec": 3.5},
        {"object_id": "object_A", "holder_id": None, "status": "UNHELD", "start_sec": 3.5, "end_sec": 5.0},
    ],
}
MAP_ENTRY = {
    "person_map": {"person_A": "person_002", "person_B": "person_001"},
    "object_map": {"object_A": [{"tracker_object_id": "object_001", "frames": [0, None]}]},
}


def _save_all(tmp_path, changes):
    for change in changes:
        store.apply_change(tmp_path, "IMG_TEST", ENTITIES, change)
    return store.load_record(tmp_path, "IMG_TEST")


def test_proposed_identity_is_not_verified_until_confirmed(tmp_path):
    record = store.load_record(tmp_path, "IMG_TEST")
    effective = store.effective_identity(MAP_ENTRY, record, ANNOTATION, ENTITIES["max_frame"])
    assert effective["persons"]["person_A"]["action"] == "proposed"
    assert len(store.unverified_identities(effective)) == 3

    record = _save_all(tmp_path, [lambda rec: store.set_identity_decision(
        rec, "persons", "person_A", "confirmed", "person_002", reviewer="tester")])
    decision = record["identity"]["persons"]["person_A"]
    assert decision["action"] == "confirmed"
    assert decision["tracker_person_id"] == "person_002"
    assert decision["reviewer"] == "tester" and decision["decided_at"]


def test_confirming_without_a_tracked_candidate_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        store.set_identity_decision(store.empty_record("IMG_TEST"), "persons", "person_A",
                                    "confirmed", None, reviewer="tester")


def test_masked_gt_intervals_are_never_converted_and_unknown_is_not_not_held(tmp_path):
    masked_held = {"object_id": "object_A", "holder_id": None, "status": "HELD", "start_sec": 4.0, "end_sec": 4.5}
    annotation = dict(ANNOTATION, possession_intervals=ANNOTATION["possession_intervals"] + [masked_held])
    record = store.load_record(tmp_path, "IMG_TEST")
    states = [state for _, _, state in store.gt_decisions(annotation, record)]
    assert states == ["pending", "pending", "pending", "masked"]
    with pytest.raises(ValueError):
        store.set_gt_state(record, masked_held, "accepted", "tester")

    record = _save_all(tmp_path, [lambda rec: store.set_gt_state(
        rec, ANNOTATION["possession_intervals"][0], "accepted", "tester"),
        lambda rec: store.set_gt_state(rec, ANNOTATION["possession_intervals"][1], "accepted", "tester")])
    accepted = [(iv["status"], iv["scope"], iv["person_id"]) for iv in record["intervals"]]
    assert accepted == [("HELD", "pair", "person_A"), ("UNKNOWN", "object", None)]


def test_contradictory_overlap_is_rejected_and_saved_record_is_unchanged(tmp_path):
    _save_all(tmp_path, [
        lambda rec: store.add_interval(rec, "object", "object_A", None, "UNHELD", 0.0, 2.0, "", "tester"),
    ])
    with pytest.raises(ValueError):
        store.apply_change(tmp_path, "IMG_TEST", ENTITIES, lambda rec: store.add_interval(
            rec, "pair", "object_A", "person_B", "HELD", 1.0, 3.0, "", "tester"))
    saved = store.load_record(tmp_path, "IMG_TEST")
    assert [(iv["scope"], iv["status"], iv["start_sec"], iv["end_sec"]) for iv in saved["intervals"]] == [
        ("object", "UNHELD", 0.0, 2.0)]


def test_shared_holding_overlap_is_saved_and_flagged_not_rejected(tmp_path):
    _save_all(tmp_path, [
        lambda rec: store.add_interval(rec, "pair", "object_A", "person_A", "HELD", 0.0, 2.0, "", "tester"),
        lambda rec: store.add_interval(rec, "pair", "object_A", "person_B", "HELD", 1.0, 3.0, "", "tester"),
    ])
    record = store.load_record(tmp_path, "IMG_TEST")
    summary = store.recording_summary(MAP_ENTRY, ANNOTATION, record, dict(ENTITIES, observed=VERIFIED_OBSERVED))
    assert any("shared holding" in flag for flag in summary["review_flags"])
    assert not summary["training_ready"]


def test_original_ground_truth_is_not_modified(tmp_path):
    before = json.dumps(ANNOTATION, sort_keys=True)
    _save_all(tmp_path, [lambda rec: store.set_gt_state(rec, ANNOTATION["possession_intervals"][0],
                                                        "accepted", "tester")])
    assert json.dumps(ANNOTATION, sort_keys=True) == before


def _pair(person, status, start, end, object_id="object_A"):
    return {"scope": "pair", "object_id": object_id, "person_id": person, "status": status,
            "start_sec": start, "end_sec": end}


def _object(status, start, end, object_id="object_A"):
    return {"scope": "object", "object_id": object_id, "person_id": None, "status": status,
            "start_sec": start, "end_sec": end}


@pytest.mark.parametrize("a,b", [
    (_pair("person_A", "HELD", 0, 2), _pair("person_B", "NOT_HELD", 0, 2)),
    (_pair("person_A", "HELD", 0, 1), _pair("person_A", "NOT_HELD", 1, 2)),
    (_pair("person_A", "UNKNOWN", 0, 2), _pair("person_B", "HELD", 1, 3)),
    (_object("UNHELD", 0, 2), _pair("person_A", "NOT_HELD", 1, 3)),
    (_object("UNKNOWN", 0, 2), _pair("person_A", "NOT_HELD", 1, 3)),
])
def test_compatible_overlaps_are_allowed(a, b):
    store.validate_intervals([a, b])
    assert store.overlap_flags([a, b]) == []


@pytest.mark.parametrize("a,b", [
    (_pair("person_A", "HELD", 0, 2), _pair("person_B", "HELD", 1, 3)),
    (_object("UNKNOWN", 0, 2), _pair("person_A", "HELD", 1, 3)),
])
def test_flagged_overlaps_are_saved_and_listed_for_review(a, b):
    store.validate_intervals([a, b])
    assert len(store.overlap_flags([a, b])) == 1


@pytest.mark.parametrize("a,b", [
    (_pair("person_A", "HELD", 0, 2), _pair("person_A", "NOT_HELD", 1, 3)),
    (_object("UNHELD", 0, 2), _pair("person_A", "HELD", 1, 3)),
    (_object("UNHELD", 0, 2), _pair("person_A", "UNKNOWN", 1, 3)),
    (_object("UNHELD", 0, 2), _object("UNKNOWN", 1, 3)),
])
def test_conflicting_overlaps_are_rejected(a, b):
    with pytest.raises(ValueError):
        store.validate_intervals([a, b])


FRAMES = {f: f * 0.5 for f in range(5)}
OBSERVED = {f: {"person_001", "person_002", "object_001"} for f in FRAMES}
INTERVALS = [
    _pair("person_A", "HELD", 0.0, 1.0),
    _pair("person_B", "NOT_HELD", 0.0, 1.0),
    _object("UNHELD", 1.0, 1.5),
    _object("UNKNOWN", 1.5, 2.0),
]
TRACKS = {"person_A": "person_002", "person_B": "person_001"}
FRAGMENTS = {"object_A": [("object_001", 0, 4)]}


def _labels(intervals=INTERVALS, tracks=TRACKS, fragments=FRAGMENTS, observed=OBSERVED):
    labels = derive_verified_labels(intervals, ["person_A", "person_B"], ["object_A"],
                                    tracks, fragments, observed, FRAMES)
    return {(lab.person_id, lab.frame_index): lab for lab in labels}


def test_overlapping_pair_intervals_label_each_person_and_unknown_is_masked():
    labels = _labels()
    assert [labels["person_A", f].label for f in range(5)] == [HELD, HELD, NOT_HELD, MASKED, MASKED]
    assert [labels["person_B", f].label for f in range(5)] == [NOT_HELD, NOT_HELD, NOT_HELD, MASKED, MASKED]


def test_person_without_pair_interval_is_masked_not_inferred_negative():
    labels = _labels(intervals=[iv for iv in INTERVALS if iv.get("person_id") != "person_B"])
    assert labels["person_B", 0].label == MASKED
    assert labels["person_B", 0].source == SOURCE_UNCOVERED


def test_untracked_frames_are_masked_not_negative():
    observed = {f: set(OBSERVED[f]) for f in FRAMES}
    observed[0] = {"person_001", "object_001"}
    labels = _labels(fragments={"object_A": [("object_001", 0, 1)]}, observed=observed)
    assert labels["person_A", 0].source == SOURCE_UNTRACKED_PERSON
    assert labels["person_B", 2].source == SOURCE_NO_FRAGMENT
    assert labels["person_B", 2].label == MASKED


def test_object_absent_inside_its_verified_fragment_is_masked_as_untracked():
    observed = {f: set(OBSERVED[f]) for f in FRAMES}
    observed[1] = {"person_001", "person_002"}
    labels = _labels(observed=observed)
    assert labels["person_B", 1].label == MASKED
    assert labels["person_B", 1].source == SOURCE_UNTRACKED_OBJECT


def test_shared_holding_masks_both_people_and_unknown_pair_stays_masked():
    intervals = [_pair("person_A", "HELD", 0.0, 1.0), _pair("person_B", "HELD", 0.0, 1.0)]
    labels = _labels(intervals=intervals)
    assert labels["person_A", 0].label == MASKED and labels["person_A", 0].source == SOURCE_SHARED_HOLDING
    assert labels["person_B", 0].label == MASKED and labels["person_B", 0].source == SOURCE_SHARED_HOLDING
    labels = _labels(intervals=[_pair("person_A", "UNKNOWN", 0.0, 1.0)])
    assert labels["person_A", 0].label == MASKED


def test_object_unknown_overlapping_held_is_masked_not_resolved_by_precedence():
    intervals = [_object("UNKNOWN", 0.0, 1.0), _pair("person_A", "HELD", 0.0, 1.0)]
    labels = _labels(intervals=intervals)
    assert labels["person_A", 0].label == MASKED
    assert labels["person_A", 0].source == SOURCE_OBJECT_UNKNOWN_VS_HELD


def test_object_unknown_is_masked_and_excluded_from_supervised_examples():
    labels = _labels(intervals=[_object("UNKNOWN", 0.0, 2.0)])
    assert {lab.label for lab in labels.values()} == {MASKED}
    assert supervised_examples(list(labels.values())) == []


def test_pair_not_held_plus_object_unknown_gives_negative_only_for_that_person():
    intervals = [_object("UNKNOWN", 0.0, 1.0), _pair("person_B", "NOT_HELD", 0.0, 1.0)]
    labels = _labels(intervals=intervals)
    assert labels["person_B", 0].label == NOT_HELD
    assert labels["person_A", 0].label == MASKED
    assert [lab.label for lab in supervised_examples(list(labels.values())) if lab.frame_index == 0] == [
        NOT_HELD]


def _verified_store_record():
    record = store.empty_record("IMG_TEST")
    store.set_identity_decision(record, "persons", "person_A", "confirmed", "person_002", reviewer="tester")
    store.set_identity_decision(record, "persons", "person_B", "confirmed", "person_001", reviewer="tester")
    store.set_identity_decision(record, "objects", "object_A", "confirmed",
                                [{"tracker_object_id": "object_001", "first_frame": 0, "last_frame": 116}],
                                reviewer="tester")
    return record


def test_accepted_gt_object_unknown_keeps_provenance_and_is_masked():
    record = _verified_store_record()
    unknown = ANNOTATION["possession_intervals"][1]
    store.set_gt_state(record, unknown, "accepted", "tester")
    accepted = record["intervals"][0]
    assert accepted["source"] == store.SOURCE_ACCEPTED
    assert accepted["original_key"] == store.original_key(unknown)
    assert accepted["reviewer"] == "tester"
    labels = store.verified_frame_labels(record, ANNOTATION, MAP_ENTRY, dict(ENTITIES, observed=VERIFIED_OBSERVED))
    unknown_frames = [lab for lab in labels if lab.frame_index in range(75, 105)]
    assert unknown_frames and all(lab.label == MASKED for lab in unknown_frames)
    assert supervised_examples(labels) == []


def test_img1586_frames_after_fragment_stay_masked_until_fragment_is_verified():
    map_entry = {"person_map": {"person_A": "person_002", "person_B": "person_001"},
                 "object_map": {"object_A": [{"tracker_object_id": "object_001", "frames": [0, 116]}]}}
    record = store.empty_record("IMG_1586")
    store.add_interval(record, "pair", "object_A", "person_B", "HELD", 3.5, 5.0, "", "tester")
    store.set_identity_decision(record, "persons", "person_A", "confirmed", "person_002", reviewer="tester")
    store.set_identity_decision(record, "persons", "person_B", "confirmed", "person_001", reviewer="tester")
    store.set_identity_decision(record, "objects", "object_A", "confirmed",
                                [{"tracker_object_id": "object_001", "first_frame": 0, "last_frame": 116}],
                                reviewer="tester")
    labels = {(lab.person_id, lab.frame_index): lab
              for lab in store.verified_frame_labels(record, ANNOTATION, map_entry,
                                                     dict(ENTITIES, observed=VERIFIED_OBSERVED))}
    assert labels["person_B", 110].label == HELD
    for frame in range(117, 151):
        assert labels["person_B", frame].label == MASKED
        assert labels["person_B", frame].source == SOURCE_NO_FRAGMENT


def test_unverified_identities_mask_their_labels():
    labels = _labels(tracks={"person_A": None, "person_B": "person_001"})
    assert {lab.source for lab in labels.values() if lab.person_id == "person_A"} == {
        SOURCE_UNVERIFIED_IDENTITY}
    assert all(lab.label == MASKED for lab in _labels(fragments={"object_A": None}).values())


def test_recording_entities_records_per_frame_track_presence():
    rows = {0: {"timestamp_sec": 0.0, "tracks": [
        {"track_id": 1, "class_name": "person", "object_id": "person_001"},
        {"track_id": 2, "class_name": "book", "object_id": "object_001"}]}}
    entities = store.recording_entities(rows)
    assert entities["observed"][0] == {"person_001", "object_001"}


VERIFIED_OBSERVED = {f: {"person_001", "person_002", "object_001"} for f in range(151)}


def test_store_labels_are_masked_until_identities_are_confirmed():
    entities = dict(ENTITIES, observed=VERIFIED_OBSERVED)
    record = store.empty_record("IMG_TEST")
    store.add_interval(record, "pair", "object_A", "person_A", "HELD", 0.0, 1.0, "", "tester")
    unconfirmed = store.verified_frame_labels(record, ANNOTATION, MAP_ENTRY, entities)
    assert {lab.source for lab in unconfirmed} == {SOURCE_UNVERIFIED_IDENTITY}

    store.set_identity_decision(record, "persons", "person_A", "confirmed", "person_002", reviewer="tester")
    store.set_identity_decision(record, "persons", "person_B", "confirmed", "person_001", reviewer="tester")
    store.set_identity_decision(record, "objects", "object_A", "confirmed",
                                [{"tracker_object_id": "object_001", "first_frame": 0, "last_frame": 150}],
                                reviewer="tester")
    labels = {(lab.person_id, lab.frame_index): lab
              for lab in store.verified_frame_labels(record, ANNOTATION, MAP_ENTRY, entities)}
    assert labels["person_A", 0].label == HELD
    assert labels["person_A", 30].source == SOURCE_UNCOVERED
    assert labels["person_B", 0].label == MASKED
    assert labels["person_B", 0].source == SOURCE_UNCOVERED


MAP_TRAINABLE = dict(MAP_ENTRY, training_eligible=True)


def _identity_with_object_fragments(fragments):
    record = store.empty_record("IMG_TEST")
    store.set_identity_decision(record, "persons", "person_A", "confirmed", "person_002", reviewer="tester")
    store.set_identity_decision(record, "persons", "person_B", "confirmed", "person_001", reviewer="tester")
    store.set_identity_decision(record, "objects", "object_A", "confirmed", fragments, reviewer="tester")
    return record


@pytest.mark.parametrize("fragments", [
    [],
    [{"tracker_object_id": "object_999", "first_frame": 0, "last_frame": 150}],
])
def test_confirmed_object_without_observed_frames_is_reviewed_not_tracked(fragments):
    entities = dict(ENTITIES, observed=VERIFIED_OBSERVED)
    record = _identity_with_object_fragments(fragments)
    summary = store.recording_summary(MAP_TRAINABLE, ANNOTATION, record, entities)
    assert summary["identity_verified"] is True
    assert summary["object_tracking"]["object_A"]["status"] == store.STATUS_NOT_TRACKED
    assert summary["object_tracking"]["object_A"]["usable_frames"] == 0
    assert store.MISSING_OBJECT_TRACK in summary["readiness_reasons"]
    assert summary["training_ready"] is False


def test_manual_intervals_on_untracked_object_are_kept_and_masked():
    entities = dict(ENTITIES, observed=VERIFIED_OBSERVED)
    record = _identity_with_object_fragments([])
    store.add_interval(record, "pair", "object_A", "person_A", "HELD", 0.0, 1.0, "", "tester")
    store.add_interval(record, "pair", "object_A", "person_B", "NOT_HELD", 0.0, 1.0, "", "tester")
    labels = store.verified_frame_labels(record, ANNOTATION, MAP_TRAINABLE, entities)
    assert len(record["intervals"]) == 2
    assert {lab.label for lab in labels} == {MASKED}


def test_fully_tracked_recording_counts_usable_positive_and_negative_frames():
    entities = dict(ENTITIES, observed=VERIFIED_OBSERVED)
    record = _identity_with_object_fragments([{"tracker_object_id": "object_001", "first_frame": 0, "last_frame": 150}])
    store.add_interval(record, "pair", "object_A", "person_A", "HELD", 0.0, 1.0, "", "tester")
    store.add_interval(record, "pair", "object_A", "person_B", "NOT_HELD", 0.0, 1.0, "", "tester")
    summary = store.recording_summary(MAP_TRAINABLE, ANNOTATION, record, entities)
    assert summary["object_tracking"]["object_A"]["status"] == "confirmed"
    assert summary["usable_training_frames"]["positive"] == 30
    assert summary["usable_training_frames"]["negative"] == 30
    assert store.MISSING_OBJECT_TRACK not in summary["readiness_reasons"]
    assert summary["training_ready"] is True


def test_usable_frames_count_only_frames_where_the_fragment_is_observed():
    observed = {f: {"person_001", "person_002", "object_001"} for f in range(10)}
    entities = dict(ENTITIES, observed=observed)
    record = _identity_with_object_fragments([{"tracker_object_id": "object_001", "first_frame": 0, "last_frame": 150}])
    summary = store.recording_summary(MAP_TRAINABLE, ANNOTATION, record, entities)
    assert summary["object_tracking"]["object_A"]["usable_frames"] == 10


def test_reviewer_decision_supersedes_only_the_map_training_flag():
    eligible = store.training_eligibility({"training_eligible": False}, {"decision": store.ELIGIBLE})
    assert eligible["effective"] is True and eligible["source"] == "eligibility_decision"
    ineligible = store.training_eligibility({"training_eligible": True}, {"decision": store.NOT_ELIGIBLE})
    assert ineligible["effective"] is False
    assert store.training_eligibility({"training_eligible": True}, None)["source"] == "map"


def test_recording_with_one_class_of_usable_frames_is_not_blocked_by_readiness():
    eligibility = store.training_eligibility(MAP_ENTRY, {"decision": store.ELIGIBLE})
    reasons = store._readiness_reasons(eligibility, [], {HELD: 11, NOT_HELD: 0}, {"object_A": 11})
    assert reasons == []


def test_event_consistency_accepts_the_corrected_img1605_handovers():
    timeline = [
        ("person_A", "HELD", 0.0, 1.3), ("person_C", "HELD", 1.8, 3.3), ("person_B", "HELD", 3.6, 4.5),
    ]
    annotation = {
        "possession_intervals": [
            {"holder_id": holder, "object_id": "object_A", "status": status, "start_sec": s, "end_sec": e}
            for holder, status, s, e in timeline
        ],
        "events": [
            {"event_type": "HANDOVER", "object_id": "object_A", "from_person_id": "person_A",
             "to_person_id": "person_C", "start_sec": 1.3, "end_sec": 1.9},
            {"event_type": "HANDOVER", "object_id": "object_A", "from_person_id": "person_C",
             "to_person_id": "person_B", "start_sec": 3.6, "end_sec": 4.1},
        ],
    }
    result = store.event_consistency(annotation, last_timestamp=4.527)
    assert result["consistent"] is True and result["handover_events"] == 2

    annotation["events"][1]["end_sec"] = 5.5
    broken = store.event_consistency(annotation, last_timestamp=4.527)
    assert broken["consistent"] is False
    assert any("no receiver HELD" in issue for issue in broken["issues"])


def test_event_annotation_must_match_the_video_it_is_checked_against(tmp_path):
    default = {"video_id": "IMG_1605"}
    decision = {"event_annotation_version": "versions.json"}
    assert store.event_annotation_for(tmp_path, "IMG_1605", None, default) is default
    (tmp_path / "versions.json").write_text(json.dumps({"video_id": "IMG_1599"}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        store.event_annotation_for(tmp_path, "IMG_1605", decision, default)


def test_eligibility_file_with_an_invalid_decision_is_rejected(tmp_path):
    payload = {"schema": store.ELIGIBILITY_SCHEMA, "decisions": {"IMG_1605": {"decision": "maybe"}}}
    (tmp_path / store.ELIGIBILITY_FILE).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="decision must be"):
        store.load_eligibility(tmp_path)
