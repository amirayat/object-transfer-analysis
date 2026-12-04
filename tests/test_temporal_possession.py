import json

import pytest
import torch

from identity_labels import SCHEMA, aligned_labels, load_identity_map
from learned_possession import build_record, decide_holder, write_learned_possession
from possession_labels import HELD, MASKED, NOT_HELD, derive_frame_labels
from tcn_possession import (PossessionCheckpointError, PossessionTCN, load_checkpoint,
                            save_checkpoint)
from temporal_features import N_FEATURES, build_pair_sequences, pair_frame_features

PERSON = (0.0, 0.0, 300.0, 800.0)
OBJ = (400.0, 400.0, 450.0, 450.0)


def test_pair_features_have_fixed_shape_and_flag_missing_observations():
    absent_obj = pair_frame_features(None, None, PERSON, [], 1)
    assert absent_obj.shape == (N_FEATURES,)
    assert absent_obj[0] == 1.0 and absent_obj[1] == 0.0 and absent_obj[2] == 0.0

    low_conf = pair_frame_features(OBJ, None, PERSON, [{"x": 420, "y": 420, "confidence": 0.1}], 1)
    assert low_conf[2] == 0.0, "wrists below min confidence must not count as visible"


def test_sequences_reject_non_contiguous_frames():
    frames = {0: {"persons": {}, "objects": {}}, 2: {"persons": {}, "objects": {}}}
    with pytest.raises(ValueError, match="contiguous"):
        build_pair_sequences(frames, {})


def test_tcn_output_shape_and_causality():
    torch.manual_seed(0)
    model = PossessionTCN().eval()
    x = torch.randn(1, N_FEATURES, 120)
    y = model(x)
    assert y.shape == (1, 120)

    x_future = x.clone()
    x_future[:, :, 60:] += 5.0
    y_future = model(x_future)
    assert torch.allclose(y[:, :60], y_future[:, :60], atol=1e-6), "output leaked future frames"


def test_checkpoint_round_trip_and_schema_mismatch(tmp_path):
    model = PossessionTCN()
    path = tmp_path / "tcn.pt"
    save_checkpoint(path, model, {"note": "unit test"})
    loaded, meta = load_checkpoint(path)
    assert meta == {"note": "unit test"}
    x = torch.randn(1, N_FEATURES, 40)
    model.eval()
    assert torch.allclose(model(x), loaded(x), atol=1e-6)

    payload = torch.load(path, weights_only=True)
    payload["feature_version"] = "pair-features-v0"
    bad = tmp_path / "bad.pt"
    torch.save(payload, bad)
    with pytest.raises(PossessionCheckpointError, match="Feature version"):
        load_checkpoint(bad)
    with pytest.raises(PossessionCheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt")


def test_holder_decision_threshold_and_ambiguity():
    assert decide_holder({"person_001": 0.9, "person_002": 0.1}) == ("person_001", "HELD", "holder_score")
    assert decide_holder({"person_001": 0.4})[1:] == ("UNKNOWN", "no_holder_above_threshold")
    assert decide_holder({"person_001": 0.8, "person_002": 0.7})[1:] == ("UNKNOWN", "ambiguous_two_people")


def test_hybrid_score_uses_geometric_candidate():
    rules_rec = {"object_id": "object_001", "class_name": "bottle", "object_detected": True,
                 "candidates": [{"person_id": "person_001", "wrist_gap_px": 5.0, "relative_gap": 0.0},
                                {"person_id": "person_002", "wrist_gap_px": 200.0, "relative_gap": 1.5}]}
    persons = {"person_001": PERSON, "person_002": PERSON}
    rec = build_record(rules_rec, persons, {"person_001": 0.2, "person_002": 0.9},
                       "hybrid", threshold=0.5, margin=0.25, alpha=0.5)
    assert rec["holder_id"] == "person_001"
    assert rec["reason"] == "hybrid_holder_score"
    assert rec["status"] == "HELD"


def test_rules_mode_and_missing_checkpoint_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="mode must be one of"):
        write_learned_possession(tmp_path / "e.jsonl", tmp_path / "r.jsonl",
                                 tmp_path / "out.jsonl", "rules", tmp_path / "x.pt")
    out = tmp_path / "out.jsonl"
    entities = tmp_path / "e.jsonl"
    rules = tmp_path / "r.jsonl"
    entities.write_text(json.dumps({"frame_index": 0, "timestamp_sec": 0.0, "tracks": []}) + "\n")
    rules.write_text(json.dumps({"frame_index": 0, "timestamp_sec": 0.0, "persons": [],
                                 "possessions": []}) + "\n")
    with pytest.raises(PossessionCheckpointError, match="not found"):
        write_learned_possession(entities, rules, out, "tcn", tmp_path / "missing.pt")
    assert not out.exists(), "no output may be written when the checkpoint is unavailable"


def test_frame_labels_infer_negatives_only_inside_held_intervals():
    annotation = {
        "people": [{"person_id": "person_A"}, {"person_id": "person_B"}],
        "objects": [{"object_id": "object_A"}],
        "possession_intervals": [
            {"object_id": "object_A", "start_sec": 0.0, "end_sec": 1.0,
             "status": "HELD", "holder_id": "person_A"},
            {"object_id": "object_A", "start_sec": 1.0, "end_sec": 2.0,
             "status": "UNKNOWN", "holder_id": None},
        ],
    }
    labels = {(lab.frame_index, lab.person_id): lab
              for lab in derive_frame_labels(annotation, {0: 0.5, 1: 1.5, 2: 2.5})}
    assert labels[(0, "person_A")].label == HELD
    assert labels[(0, "person_B")].label == NOT_HELD
    assert labels[(0, "person_B")].source == "inferred_exclusive_holder"
    assert labels[(1, "person_A")].label == MASKED
    assert labels[(1, "person_A")].source == "masked_unknown_interval"
    assert labels[(2, "person_B")].label == MASKED
    assert labels[(2, "person_B")].source == "masked_no_interval"


def test_explicit_unheld_interval_gives_verified_not_held_for_every_person():
    annotation = {
        "people": [{"person_id": "person_A"}, {"person_id": "person_B"}],
        "objects": [{"object_id": "object_A"}],
        "possession_intervals": [
            {"object_id": "object_A", "start_sec": 0.0, "end_sec": 1.0,
             "status": "UNHELD", "holder_id": None},
        ],
    }
    labels = derive_frame_labels(annotation, {0: 0.5})
    assert {(lab.person_id, lab.label, lab.source) for lab in labels} == {
        ("person_A", NOT_HELD, "verified_unheld"),
        ("person_B", NOT_HELD, "verified_unheld"),
    }


ANNOTATION_ONE_HOLDER = {
    "people": [{"person_id": "person_A"}, {"person_id": "person_B"}],
    "objects": [{"object_id": "object_A"}],
    "possession_intervals": [
        {"object_id": "object_A", "start_sec": 0.0, "end_sec": 2.0,
         "status": "HELD", "holder_id": "person_A"},
    ],
}
ENTRY_FRAGMENT = {
    "person_map": {"person_A": "person_001", "person_B": "person_002"},
    "object_map": {"object_A": [
        {"tracker_object_id": "object_001", "source_track": 1, "frames": [1, 2]},
    ]},
}
TIMESTAMPS = {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5}


def test_alignment_only_labels_frames_inside_fragment_ranges():
    labels = aligned_labels(ANNOTATION_ONE_HOLDER, ENTRY_FRAGMENT, TIMESTAMPS,
                            {"object_001"}, {"person_001", "person_002"})
    cells = labels[("object_001", "person_001")]
    assert set(cells) == {1, 2}, "frames outside the fragment must not be labelled"
    assert cells[1] == (HELD, "verified_held")
    assert labels[("object_001", "person_002")][1] == (NOT_HELD, "inferred_exclusive_holder")


def test_alignment_rejects_map_ids_absent_from_entities():
    with pytest.raises(ValueError, match="absent from entities"):
        aligned_labels(ANNOTATION_ONE_HOLDER, ENTRY_FRAGMENT, TIMESTAMPS,
                       set(), {"person_001", "person_002"})


def _write_map(tmp_path, entry):
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"schema": SCHEMA, "videos": {"IMG_TEST": entry}}))
    return path


def test_identity_map_rejects_overlapping_fragments(tmp_path):
    entry = {
        "person_map": {"person_A": "person_001"},
        "object_map": {"object_A": [
            {"tracker_object_id": "object_001", "source_track": 1, "frames": [0, 10]},
            {"tracker_object_id": "object_002", "source_track": 2, "frames": [5, None]},
        ]},
    }
    with pytest.raises(ValueError, match="overlap"):
        load_identity_map(_write_map(tmp_path, entry))


def test_identity_map_rejects_two_gt_persons_on_one_tracker_person(tmp_path):
    entry = {
        "person_map": {"person_A": "person_001", "person_B": "person_001"},
        "object_map": {},
    }
    with pytest.raises(ValueError, match="one tracker person"):
        load_identity_map(_write_map(tmp_path, entry))
