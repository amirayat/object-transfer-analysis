import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from possession_labels import HELD, MASKED, NOT_HELD, FrameLabel
from tcn_possession import PossessionCheckpointError
from tcn_dataset import SOURCE_TRACKER_COLLISION, build_weight_array, class_weights, pair_targets
from tcn_train import DEFAULT_CONFIG, build_model, evaluate_loss, fold_plan, fold_plan_v2, select_inner_validation
from temporal_features import N_FEATURES
from learned_possession import write_learned_possession

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_tcn_dataset import EXCLUDED, select_training_recordings  # noqa: E402


def label(frame, person, value, obj="obj1", source="manual"):
    return FrameLabel(frame_index=frame, object_id=obj, person_id=person, label=value, source=source)


def test_unknown_and_untracked_frames_stay_masked_and_are_never_negative():
    labels = [label(0, "pA", HELD), label(1, "pA", MASKED, source="unknown")]
    targets, counts = pair_targets(labels, {"obj1": [(7, 0, 5)]}, {"pA": 3}, n_frames=6)
    y = targets[(7, 3)]
    assert y[0] == HELD
    assert np.all(y[1:] == MASKED), "UNKNOWN and unlabelled frames must not become NOT_HELD"
    assert counts["unknown"] == 1


def test_different_people_holding_same_object_are_both_kept():
    labels = [label(2, "pA", HELD), label(2, "pB", HELD)]
    targets, _ = pair_targets(labels, {"obj1": [(7, 0, 5)]}, {"pA": 3, "pB": 4}, n_frames=6)
    assert targets[(7, 3)][2] == HELD and targets[(7, 4)][2] == HELD


def test_same_pair_conflicting_labels_are_masked_not_resolved():
    labels = [label(1, "pA", HELD), label(1, "pB", NOT_HELD)]
    targets, counts = pair_targets(labels, {"obj1": [(7, 0, 5)]}, {"pA": 3, "pB": 3}, n_frames=6)
    assert targets[(7, 3)][1] == MASKED
    assert counts[SOURCE_TRACKER_COLLISION] == 1


def test_supervised_label_without_object_track_raises():
    with pytest.raises(ValueError, match="without verified identity"):
        pair_targets([label(9, "pA", HELD)], {"obj1": [(7, 0, 5)]}, {"pA": 3}, n_frames=12)


def test_class_weights_balance_positive_and_negative_mass_within_a_recording():
    y = np.full(110, NOT_HELD, dtype=np.int8)
    y[:10] = HELD
    y[10:20] = MASKED
    targets = {(7, 3): y}
    weights = build_weight_array(targets, class_weights(targets))[(7, 3)]
    assert weights[y == MASKED].sum() == 0
    assert weights[y == HELD].sum() == pytest.approx(weights[y == NOT_HELD].sum())


def test_single_class_recording_gets_unit_weight_per_frame():
    targets = {(7, 3): np.full(20, NOT_HELD, dtype=np.int8)}
    assert class_weights(targets) == {NOT_HELD: 1.0}


def test_leave_one_recording_out_folds_never_leak():
    ids = ["IMG_1586", "IMG_1587", "IMG_1591", "IMG_1592"]
    plans = fold_plan(ids)
    assert sorted(p["held_out"] for p in plans) == ids
    for p in plans:
        assert p["inner_validation"] != p["held_out"]
        assert p["held_out"] not in p["train"] and p["inner_validation"] not in p["train"]
        assert sorted(p["train"] + [p["held_out"], p["inner_validation"]]) == ids
    with pytest.raises(ValueError):
        fold_plan(ids[:2])


def _supports(**counts):
    return {vid: {"positive": pos, "negative": neg} for vid, (pos, neg) in counts.items()}


def test_v2_inner_validation_skips_single_class_and_low_support_recordings():
    ids = ["A", "B", "C", "D"]
    supports = _supports(A=(50, 50), B=(0, 40), C=(9, 40), D=(20, 20))
    # Cyclic scan after A: B has no positives, C has too few positives, so D is chosen.
    assert select_inner_validation(ids, 0, supports) == "D"
    # Cyclic scan after D wraps to A, which qualifies.
    assert select_inner_validation(ids, 3, supports) == "A"


def test_v2_inner_validation_ignores_the_held_out_recordings_own_supports():
    ids = ["A", "B", "C"]
    base = _supports(A=(0, 0), B=(20, 20), C=(20, 20))
    changed = _supports(A=(500, 0), B=(20, 20), C=(20, 20))
    assert select_inner_validation(ids, 0, base) == select_inner_validation(ids, 0, changed) == "B"


def test_v2_inner_validation_raises_when_no_candidate_has_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        select_inner_validation(["A", "B", "C"], 0, _supports(A=(20, 20), B=(20, 0), C=(0, 20)))


def test_v2_folds_are_deterministic_leak_free_and_skip_negative_only_recordings():
    ids = ["IMG_1600", "IMG_1602", "IMG_1604", "IMG_1605"]
    supports = _supports(IMG_1600=(16, 43), IMG_1602=(0, 1782), IMG_1604=(33, 14), IMG_1605=(11, 22))
    plans = fold_plan_v2(ids, supports)
    assert plans == fold_plan_v2(ids, supports)
    by_held = {p["held_out"]: p for p in plans}
    assert by_held["IMG_1600"]["inner_validation"] == "IMG_1604"
    for p in plans:
        assert p["inner_validation"] != "IMG_1602"
        assert p["held_out"] not in p["train"] and p["inner_validation"] not in p["train"]
        assert sorted(p["train"] + [p["held_out"], p["inner_validation"]]) == sorted(ids)


def test_training_selection_rejects_held_out_recordings_and_drops_excluded_ones():
    splits = {"IMG_1586": "development", "IMG_1599": "development", "IMG_1589": "heldout"}
    report = {"training_ready_recordings": ["IMG_1586", "IMG_1599"]}
    assert select_training_recordings(report, splits) == ["IMG_1586"]
    assert "IMG_1599" in EXCLUDED
    with pytest.raises(ValueError, match="non-development"):
        select_training_recordings({"training_ready_recordings": ["IMG_1589"]}, splits)


def test_masked_frames_do_not_contribute_to_the_loss():
    torch.manual_seed(0)
    model = build_model(DEFAULT_CONFIG).eval()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, N_FEATURES, 24)).astype(np.float32)
    y = np.full((2, 24), NOT_HELD, dtype=np.int8)
    w = np.ones((2, 24), dtype=np.float32)
    y[:, 5:10] = MASKED
    w[:, 5:10] = 0.0
    rec = {"video_id": "t", "X": x, "Y": y, "W": w}
    base = evaluate_loss(model, rec)
    rec_flipped = dict(rec, Y=np.where(y == MASKED, HELD, y).astype(np.int8))
    assert evaluate_loss(model, rec_flipped) == pytest.approx(base)


def test_learned_mode_without_checkpoint_fails_loudly(tmp_path):
    with pytest.raises(PossessionCheckpointError):
        write_learned_possession(tmp_path / "e.jsonl", tmp_path / "r.jsonl", tmp_path / "o.jsonl",
                                 "tcn", tmp_path / "missing.pt")
