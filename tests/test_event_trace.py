import json

from detect_transfer import build_events, get_observations, load_frames
from event_trace import trace_events, verify_replay

SETTINGS = dict(min_held_frames=5, min_unheld_frames=5, bridge_unknown_frames=2,
                max_transition_sec=1.2, cooldown_sec=0.6)


def write_possession(path, runs):
    """runs: (status, holder_or_None, n_frames) at 10 Hz for one object."""
    lines, idx = [], 0
    for status, holder, n in runs:
        for _ in range(n):
            possession = {"object_id": "object_001", "status": status, "object_detected": True}
            if holder:
                possession["holder_id"] = holder
            lines.append(json.dumps({
                "video_id": "TEST", "frame_index": idx, "timestamp_sec": round(idx * 0.1, 3),
                "persons": [{"person_id": "person_001", "wrists": []},
                            {"person_id": "person_002", "wrists": []}],
                "possessions": [possession]}))
            idx += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_detector_output(path, possession_path):
    """Run the production detector on a possession file and save its output in the same shape."""
    video_id, frames = load_frames(possession_path)
    events, diagnostics = build_events(video_id, get_observations(frames), **SETTINGS)
    path.write_text(json.dumps({"settings": SETTINGS, "events": events, "diagnostics": diagnostics}),
                    encoding="utf-8")
    return path


def test_replay_matches_detector_output(tmp_path):
    possession = write_possession(tmp_path / "TEST_possession.jsonl",
                                  [("HELD", "person_001", 10), ("HELD", "person_002", 10)])
    saved = save_detector_output(tmp_path / "TEST_events.json", possession)
    assert json.loads(saved.read_text())["events"], "fixture must produce at least one event"
    assert verify_replay(possession, saved) == []


def test_verify_replay_reports_tampered_events(tmp_path):
    possession = write_possession(tmp_path / "TEST_possession.jsonl",
                                  [("HELD", "person_001", 10), ("HELD", "person_002", 10)])
    saved = save_detector_output(tmp_path / "TEST_events.json", possession)
    data = json.loads(saved.read_text())
    data["events"][0]["to_person_id"] = "person_001"
    saved.write_text(json.dumps(data), encoding="utf-8")
    assert verify_replay(possession, saved) != []


def test_third_holder_in_gap_is_traced_and_rejected(tmp_path):
    possession = write_possession(tmp_path / "TEST_possession.jsonl",
                                  [("HELD", "person_001", 10), ("HELD", "person_003", 3),
                                   ("HELD", "person_002", 10)])
    _, frames = load_frames(possession)
    result = trace_events("TEST", get_observations(frames), SETTINGS)
    assert result["events"] == []
    assert [c["outcome"] for c in result["candidates"]] == ["third_holder_in_gap"]
