import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "src" / "dashboard" / "live"
sys.path.insert(0, str(LIVE))

import diagnostics  # noqa: E402
import pipeline  # noqa: E402
import session_store as store  # noqa: E402
import timeline as tl  # noqa: E402


def test_upload_rejects_wrong_suffix_empty_and_oversize_files():
    with pytest.raises(store.UploadError):
        store.validate_upload("clip.avi", 10)
    with pytest.raises(store.UploadError):
        store.validate_upload("clip.mov", 0)
    with pytest.raises(store.UploadError):
        store.validate_upload("clip.mov", (store.MAX_UPLOAD_MB * 1024 * 1024) + 1)


def test_rejected_upload_creates_no_session_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "LIVE_ROOT", tmp_path / "live_sessions")
    with pytest.raises(store.UploadError):
        store.create_session("clip.avi", b"not a video")
    assert not (tmp_path / "live_sessions").exists()


@pytest.mark.parametrize("bad_id", ["../etc", "live_zz", "live_0123456789abcd", "IMG_1591"])
def test_session_folder_rejects_non_session_ids(bad_id):
    with pytest.raises(ValueError):
        store.session_folder(bad_id)


def test_stage_commands_reproduce_frozen_config_a(tmp_path):
    folder = tmp_path / "live_0123456789ab"
    (folder / "input").mkdir(parents=True)
    (folder / "input" / "live_0123456789ab.mov").write_bytes(b"x")
    commands = {stage: argv for stage, argv, _ in
                pipeline.stage_commands(folder, folder.name, "python", "ffmpeg")}
    track = " ".join(commands["track"])
    assert "--imgsz 960" in track and "--conf 0.15" in track and "--tracker botsort.yaml" in track
    assert "--classes 0 39 41 73" in track
    possession = " ".join(commands["possession"])
    assert "--pose-imgsz 640" in possession and "--pose-model yolo11n-pose.pt" in possession
    everything = " ".join(" ".join(argv) for argv in commands.values())
    for forbidden in ("--identity-map", "--stitch-max-gap-frames", "--infer-unheld",
                      "--evidence-possession", "--possession-mode"):
        assert forbidden not in everything


def test_pipeline_stops_at_first_failure_and_skips_later_stages(tmp_path):
    folder = tmp_path / "live_0123456789ab"
    folder.mkdir()
    store.write_status(folder, store.initial_status(folder.name, "clip.mov", 5.0))

    def runner(argv, log_path):
        if argv[0] == "fake-ffmpeg":
            Path(argv[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(argv[-1]).write_bytes(b"proxy")
            return 0
        return 1  # the tracking stage fails

    state = pipeline.run_pipeline(folder, runner=runner, python="python", ffmpeg="fake-ffmpeg")
    status = store.read_status(folder)
    assert state == "failed" and status["state"] == "failed"
    assert status["stages"]["convert"]["state"] == "done"
    assert status["stages"]["track"]["state"] == "failed"
    assert all(status["stages"][s]["state"] == "skipped" for s in ("identity", "possession", "report"))


def test_missing_expected_output_counts_as_a_failure(tmp_path):
    folder = tmp_path / "live_0123456789ab"
    folder.mkdir()
    store.write_status(folder, store.initial_status(folder.name, "clip.mov", 5.0))
    state = pipeline.run_pipeline(folder, runner=lambda argv, log: 0, python="python", ffmpeg="fake-ffmpeg")
    status = store.read_status(folder)
    assert state == "failed"
    assert status["stages"]["convert"]["state"] == "failed"
    assert "expected output missing" in status["stages"]["convert"]["error"]


def test_timelines_use_only_saved_events_and_observed_reasons(tmp_path):
    history = {"objects": [
        {"object_id": "o1", "class_name": "backpack", "possession_intervals": [
            {"status": "HELD", "holder_id": "p1", "first_frame": 0, "last_frame": 2,
             "start_sec": 0.0, "end_sec": 0.2},
            {"status": "UNKNOWN", "holder_id": None, "first_frame": 3, "last_frame": 4,
             "start_sec": 0.3, "end_sec": 0.4}]},
        {"object_id": "o2", "class_name": "bag", "possession_intervals": []},
    ]}
    saved_event = {"event_id": "E1", "event_type": "HANDOVER", "object_id": "o1", "from_person_id": "p1",
                   "to_person_id": "p2", "start_time_sec": 0.2, "end_time_sec": 0.3, "confidence": 0.8,
                   "validation_status": "PROVISIONAL"}
    orphan_event = dict(saved_event, event_id="E9", object_id="o9")
    events = {"events": [saved_event, orphan_event]}
    possession = tmp_path / "possession.jsonl"
    rows = [{"frame_index": f, "timestamp_sec": f / 10, "persons": [], "possessions": [
        {"object_id": "o1", "holder_id": None, "class_name": "backpack", "status": "UNKNOWN",
         "object_detected": False, "reason": "object_not_detected", "candidates": []}]} for f in (3, 4)]
    possession.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    timelines = tl.build_object_timelines(history, events, possession)
    assert set(timelines) == {"o1", "o2"}
    assert timelines["o1"]["events"] == [saved_event]
    assert timelines["o1"]["segments"][1]["reason"] == "object_not_detected"
    assert [row["type"] for row in tl.chronology(timelines["o1"])] == ["HELD", "HANDOVER", "UNKNOWN"]


def test_gap_rejection_states_the_measured_gap_and_limit():
    text = diagnostics.rejection_reason({"outcome": "gap_out_of_range", "gap_sec": 2.5},
                                        {"max_transition_sec": 1.2})
    assert "2.500 s" in text and "1.2 s" in text


def test_process_alive_treats_permission_error_as_running(monkeypatch):
    def deny(pid, signal):
        raise PermissionError
    monkeypatch.setattr(store.os, "kill", deny)
    assert store.process_alive(4321) is True


def test_frozen_replay_reproduces_saved_events_exactly():
    run = ROOT / "results" / "experiments" / "A_default" / "IMG_1591"
    possession = run / "interaction" / "IMG_1591_possession.jsonl"
    events = run / "transfer" / "IMG_1591_events.json"
    if not (possession.exists() and events.exists()):
        pytest.skip("frozen Config A outputs are not present")
    assert diagnostics.replay_consistency(possession, events) == []
    saved = json.loads(events.read_text(encoding="utf-8"))
    assert all(e["review_required"] for e in saved["events"])


def test_progress_summary_uses_only_measured_stage_seconds():
    status = store.initial_status("live_000000000000", "clip.mov", 5.0)
    for stage, seconds in zip(store.STAGES, (1.0, 12.0, 0.5, 5.0, 0.1, 0.1, 0.2, 0.1)):
        status["stages"][stage] = {"state": "done", "seconds": seconds, "error": None}
    summary = store.progress_summary(status)
    assert (summary["done"], summary["total"], summary["errors"]) == (8, 8, 0)
    assert summary["stage_seconds"] == pytest.approx(19.0)
    assert summary["percent"] == 100
    assert summary["longest"] == "track"
    assert summary["longest_share"] == pytest.approx(100 * 12.0 / 19.0)
    assert summary["second"] == "possession"


def test_progress_summary_counts_failures_and_ignores_unfinished_stages():
    status = store.initial_status("live_000000000000", "clip.mov", 5.0)
    status["stages"]["convert"] = {"state": "done", "seconds": 1.5, "error": None}
    status["stages"]["track"] = {"state": "failed", "seconds": None, "error": "exit code 1"}
    summary = store.progress_summary(status)
    assert (summary["done"], summary["errors"], summary["percent"]) == (1, 1, 12)
    assert summary["longest"] == "convert"
    assert summary["longest_share"] == pytest.approx(100.0)
    assert summary["second"] is None
