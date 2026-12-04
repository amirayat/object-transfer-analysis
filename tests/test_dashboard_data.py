import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dashboard"))

import comparison_data as data  # noqa: E402


def _write_run(run_dir, video_id, entities_text, possession_rows=None):
    (run_dir / video_id / "tracking").mkdir(parents=True)
    (run_dir / video_id / "tracking" / f"{video_id}_entities.jsonl").write_text(entities_text)
    if possession_rows is not None:
        (run_dir / video_id / "interaction").mkdir(parents=True)
        lines = "".join(json.dumps(row) + "\n" for row in possession_rows)
        (run_dir / video_id / "interaction" / f"{video_id}_possession.jsonl").write_text(lines)


def _patch_runs(monkeypatch, tmp_path):
    rules_run = tmp_path / "rules"
    learned_run = tmp_path / "tcn"
    monkeypatch.setattr(data, "RULES_RUN", rules_run)
    monkeypatch.setitem(data.MODE_RUNS, "rules", ("A", rules_run))
    monkeypatch.setitem(data.MODE_RUNS, "tcn_v2", ("B2", learned_run))
    return rules_run, learned_run


def test_learned_mode_is_unavailable_without_a_run(monkeypatch, tmp_path):
    rules_run, _ = _patch_runs(monkeypatch, tmp_path)
    _write_run(rules_run, "V1", "frame\n", possession_rows=[])
    status = data.mode_status("tcn_v2", "V1")
    assert status["available"] is False
    assert "unavailable" in status["reason"]


def test_learned_mode_rejected_when_upstream_tracking_differs(monkeypatch, tmp_path):
    rules_run, learned_run = _patch_runs(monkeypatch, tmp_path)
    _write_run(rules_run, "V1", "upstream A\n", possession_rows=[])
    _write_run(learned_run, "V1", "upstream B\n", possession_rows=[])
    status = data.mode_status("tcn_v2", "V1")
    assert status["available"] is False
    assert "differs" in status["reason"]


def test_learned_mode_available_only_with_identical_upstream(monkeypatch, tmp_path):
    rules_run, learned_run = _patch_runs(monkeypatch, tmp_path)
    _write_run(rules_run, "V1", "same upstream\n", possession_rows=[])
    _write_run(learned_run, "V1", "same upstream\n", possession_rows=[])
    assert data.mode_status("tcn_v2", "V1") == {"available": True, "reason": ""}


def test_oof_comparison_reads_v1_single_values_and_v2_seed_statistics(monkeypatch, tmp_path):
    def stat(value):
        return {"mean": value, "std": 0.1, "n": 5, "per_seed": [value] * 5}

    def pooled():
        return {"HELD_precision": stat(0.5), "HELD_recall": stat(0.5), "HELD_f1": stat(0.6),
                "NOT_HELD_f1": stat(0.9), "pred_unknown": stat(3)}

    def events(tp):
        return {"TP": tp, "FP": 0, "FN": 1, "precision": 1.0, "recall": 0.5, "f1": 0.7,
                "mean_abs_midpoint_error_sec": 0.2, "identity_correct": tp}

    v1 = {"possession": {"pooled": {k: {"HELD": {"precision": 0.9, "recall": 0.8, "f1": 0.7},
                                        "NOT_HELD": {"f1": 0.95}, "pred_unknown": 1}
                                    for k in ("rules", "tcn", "hybrid")}},
          "events": {"protected_gt": {k: events(2) for k in ("rules", "tcn", "hybrid")}}}
    v2 = {"possession_pooled": {k: pooled() for k in ("tcn", "hybrid")},
          "events": {"protected_gt": {k: {**events(3), "f1": stat(0.6)} for k in ("tcn", "hybrid")}}}
    v1_path, v2_path = tmp_path / "v1.json", tmp_path / "v2.json"
    v1_path.write_text(json.dumps(v1), encoding="utf-8")
    v2_path.write_text(json.dumps(v2), encoding="utf-8")
    monkeypatch.setattr(data, "V1_SUMMARY", v1_path)
    monkeypatch.setattr(data, "V2_AGGREGATE", v2_path)

    rows = {row["mode"]: row for row in data.oof_comparison()}
    assert list(rows) == data.MODE_ORDER
    assert rows["rules"]["possession"]["F1_HELD"] == 0.7
    assert rows["tcn_v2"]["possession"]["F1_HELD"] == stat(0.6)
    assert rows["tcn_v2"]["events"]["f1"] == stat(0.6)
    assert rows["tcn_v1"]["events"]["TP"] == 2


def test_disagreeing_frames_counts_only_shared_frames_with_different_holders():
    def row(frame, holder, status="HELD"):
        return {"frame_index": frame, "possessions": [
            {"object_id": "object_001", "holder_id": holder, "status": status}]}

    rules = {0: row(0, "person_001"), 1: row(1, "person_001"), 2: row(2, None, "UNKNOWN")}
    learned = {0: row(0, "person_001"), 1: row(1, "person_002"), 3: row(3, "person_002")}
    assert data.count_disagreeing_frames(rules, learned) == 1


def test_event_totals_sum_per_video_rows():
    rows = [{"TP": "1", "FP": "0", "FN": "1"}, {"TP": "2", "FP": "1", "FN": "0"}]
    totals = data.event_totals(rows)
    assert (totals["tp"], totals["fp"], totals["fn"]) == (3, 1, 1)
    assert round(totals["precision"], 3) == 0.75
    assert round(totals["recall"], 3) == 0.75
