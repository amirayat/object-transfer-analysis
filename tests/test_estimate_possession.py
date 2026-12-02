import json
import sys

import cv2
import numpy as np
import pytest

from estimate_possession import EvidencePossession, estimate, main

OBJ = [400, 400, 450, 450]
PERSON_A = {"object_id": "person_001", "bbox": {"x1": 0, "y1": 0, "x2": 300, "y2": 800}}
PERSON_A2 = {"object_id": "person_002", "bbox": {"x1": 0, "y1": 0, "x2": 300, "y2": 800}}
PERSON_B = {"object_id": "person_002", "bbox": {"x1": 900, "y1": 0, "x2": 1200, "y2": 800}}


def wrist(x, y, conf=0.9):
    return {"side": "left", "x": x, "y": y, "confidence": conf}


def test_wrist_next_to_object_gives_held():
    holder, status, reason, _ = estimate(OBJ, [PERSON_A], {"person_001": [wrist(380, 425)]})
    assert (holder, status, reason) == ("person_001", "HELD", "wrist_proximity_only")


def test_wrist_far_from_object_is_unknown():
    _, status, reason, _ = estimate(OBJ, [PERSON_A], {"person_001": [wrist(100, 425)]})
    assert (status, reason) == ("UNKNOWN", "wrists_not_near_object")


def test_two_people_at_similar_distance_is_ambiguous():
    wrists = {"person_001": [wrist(380, 425)], "person_002": [wrist(380, 425)]}
    _, status, reason, _ = estimate(OBJ, [PERSON_A, PERSON_A2], wrists)
    assert (status, reason) == ("UNKNOWN", "ambiguous_two_people")


def test_clearly_closer_person_wins_when_other_is_far():
    wrists = {"person_001": [wrist(380, 425)], "person_002": [wrist(1100, 425)]}
    holder, status, _, _ = estimate(OBJ, [PERSON_A, PERSON_B], wrists)
    assert (holder, status) == ("person_001", "HELD")


def test_low_confidence_wrists_are_ignored():
    _, status, reason, _ = estimate(OBJ, [PERSON_A], {"person_001": [wrist(380, 425, conf=0.1)]})
    assert (status, reason) == ("UNKNOWN", "no_visible_wrist")


def test_tracks_from_a_different_frame_rate_stream_are_rejected(tmp_path, monkeypatch):
    # Tracks were produced on a 30 fps proxy; pairing them with a 120 fps source
    # would silently use the wrong frames, so the run must fail instead.
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 120, (64, 64))
    for _ in range(12):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    tracks = tmp_path / "tracks.jsonl"
    rows = [{"video_id": "clip", "frame_index": k, "timestamp_sec": round(k / 30, 6), "tracks": []}
            for k in range(4)]
    tracks.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["estimate_possession.py", "--video", str(video),
                                      "--tracks", str(tracks),
                                      "--output-dir", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="does not match video frame time"):
        main()


PERSON_BIG = {"object_id": "person_001", "bbox": {"x1": 0, "y1": 0, "x2": 900, "y2": 800}}


def object_box(dy=0):
    return [400, 400 + dy, 450, 450 + dy]


def run_tracker(tracker, frames):
    return [tracker.update(k, "object_001", box, people, wrists)
            for k, (box, people, wrists) in enumerate(frames)]


def test_confidence_weight_turns_low_confidence_wrist_far():
    # Raw gap 70 px is within the 80 px limit; a 0.4-confidence keypoint inflated by 1.6x is not.
    low_conf = {"person_001": [wrist(330, 425, conf=0.4)]}
    assert estimate(OBJ, [PERSON_A], low_conf, confidence_weight=0.0)[1] == "HELD"
    assert estimate(OBJ, [PERSON_A], low_conf, confidence_weight=1.0)[2] == "wrists_not_near_object"


def test_carried_object_is_acquired_by_motion_consistency():
    tracker = EvidencePossession(acquire_frames=100)
    frames = [(object_box(10 * k), [PERSON_BIG], {"person_001": [wrist(380, 425 + 10 * k)]})
              for k in range(6)]
    out = run_tracker(tracker, frames)
    first = next(k for k, r in enumerate(out) if r[1] == "HELD")
    assert first == 2  # object must move 12+ px over the window before motion counts
    assert out[first][0] == "person_001"
    assert out[first][2] == "motion_consistent_acquire"
    assert out[first][4]["motion"] == "carried"


def test_static_wrist_needs_sustained_proximity_to_acquire():
    tracker = EvidencePossession(acquire_frames=5)
    frames = [(OBJ, [PERSON_BIG], {"person_001": [wrist(380, 425)]})] * 6
    out = run_tracker(tracker, frames)
    assert [r[1] for r in out] == ["UNKNOWN"] * 4 + ["HELD", "HELD"]
    assert out[3][2] == "acquisition_pending"
    assert out[4][2] == "sustained_proximity_acquire"


def test_object_moving_while_wrist_static_is_inconsistent_not_carried():
    tracker = EvidencePossession(acquire_frames=100)
    frames = [(object_box(10 * k), [PERSON_BIG], {"person_001": [wrist(380, 425)]})
              for k in range(6)]
    out = run_tracker(tracker, frames)
    assert all(r[1] == "UNKNOWN" for r in out)
    assert out[4][4]["motion"] == "inconsistent"


def test_temporary_occlusion_carries_holder_for_grace_frames_then_releases():
    tracker = EvidencePossession(acquire_frames=2, grace_frames=3)
    frames = [(OBJ, [PERSON_BIG], {"person_001": [wrist(380, 425)]})] * 2
    frames += [(OBJ, [PERSON_BIG], {})] * 4  # holder visible, wrists dropped out
    out = run_tracker(tracker, frames)
    assert [r[1] for r in out] == ["UNKNOWN", "HELD", "HELD", "HELD", "HELD", "UNKNOWN"]
    assert out[2][2] == out[4][2] == "temporary_occlusion_carry"
    assert out[5][0] is None


def test_ambiguous_frame_keeps_holder_and_next_frame_is_continuous():
    tracker = EvidencePossession(acquire_frames=2)
    one = {"person_001": [wrist(380, 425)]}
    both = {"person_001": [wrist(380, 425)], "person_002": [wrist(380, 425)]}
    only_first = {"person_001": [wrist(380, 425)], "person_002": [wrist(100, 425)]}
    frames = [(OBJ, [PERSON_A], one), (OBJ, [PERSON_A], one),
              (OBJ, [PERSON_A, PERSON_A2], both), (OBJ, [PERSON_A, PERSON_A2], only_first)]
    out = run_tracker(tracker, frames)
    assert out[2][1:3] == ("UNKNOWN", "ambiguous_two_people")
    assert out[2][0] is None
    assert out[3][:3] == ("person_001", "HELD", "holder_continuity")


def test_holder_change_requires_motion_and_static_closer_person_does_not_steal():
    tracker = EvidencePossession(acquire_frames=2, change_frames=3)
    frames = []
    for k in range(12):
        dy = 0 if k < 8 else 10 * (k - 7)
        w2 = wrist(100, 425) if k < 4 else wrist(420, 425 + dy)
        frames.append((object_box(dy), [PERSON_A, PERSON_A2],
                       {"person_001": [wrist(360, 425)], "person_002": [w2]}))
    out = run_tracker(tracker, frames)
    assert out[1][:3] == ("person_001", "HELD", "sustained_proximity_acquire")
    for k in range(4, 11):  # closer but static person_002 must not take the object
        assert out[k][:3] == ("person_001", "HELD", "holder_continuity_contested")
    assert out[11][:3] == ("person_002", "HELD", "holder_change_confirmed")
