from failure_causes import Frame, Obs, Run, classify_fn

SETTINGS = dict(min_held_frames=5, min_unheld_frames=5, bridge_unknown_frames=2,
                max_transition_sec=1.2, cooldown_sec=0.6)
PERSONS = {"person_A": "person_001", "person_B": "person_002"}
GT_HANDOVER = {"object_id": "object_A", "event_type": "HANDOVER", "from_person_id": "person_A",
               "to_person_id": "person_B", "start_sec": 2.5, "end_sec": 3.5}


def run_with(frames=()):
    return Run(frames=list(frames), events=[], candidates=[], unstable=[], settings=SETTINGS)


def undetected_frames(tid="object_001", detected=False):
    return [Frame(i, round(1.0 + 0.1 * i, 3), frozenset({"person_001", "person_002"}),
                  {tid: Obs("UNKNOWN", None, detected)}) for i in range(31)]


def test_gt_object_without_mapping_is_identity_unmapped():
    report = classify_fn(run_with(), GT_HANDOVER, PERSONS, {}, {}, tol=1.0)
    assert report["primary"]["cause"] == "identity_unmapped"
    assert report["primary"]["certainty"] == "unresolved"


def test_explicit_detection_flag_false_is_confirmed():
    objects = {"object_A": [("object_001", 0.0, 10.0)]}
    report = classify_fn(run_with(undetected_frames()), GT_HANDOVER, PERSONS, objects, {}, tol=1.0)
    assert report["primary"]["cause"] == "object_not_detected"
    assert report["primary"]["evidence"]["basis"] == "detection_flag_false"
    assert report["primary"]["certainty"] == "confirmed"


def test_missing_possession_records_are_probable_not_confirmed():
    objects = {"object_A": [("object_001", 0.0, 10.0)]}
    report = classify_fn(run_with(), GT_HANDOVER, PERSONS, objects, {}, tol=1.0)
    assert report["primary"]["cause"] == "object_not_detected"
    assert report["primary"]["evidence"]["basis"] == "no_possession_record"
    assert report["primary"]["certainty"] == "probable"
