"""Read-only data access for the three-mode possession comparison dashboard.

Everything here reads precomputed run outputs and verification artefacts.
A learned mode (tcn, hybrid) is available only when its run directory exists
and its upstream tracking outputs are byte-identical to the rules run, so the
same detections and tracks feed every mode. Nothing is simulated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "interaction"))

from identity_labels import default_map_path, load_identity_map  # noqa: E402

RULES_RUN = ROOT / "results" / "experiments" / "A_default"
PILOT_V1_EVAL = ROOT / "results" / "tcn_experiment" / "pilot_v1" / "evaluation"
PILOT_V2_EVAL = ROOT / "results" / "tcn_experiment" / "pilot_v2" / "evaluation"
V1_SUMMARY = PILOT_V1_EVAL / "evaluation_summary.json"
V2_AGGREGATE = PILOT_V2_EVAL / "aggregate" / "aggregate_summary.json"
# Per-recording learned outputs shown in the dashboard come from one fixed seed, chosen before
# the v2 runs. Seed-level variation is reported only through the aggregate mean and sample std.
REPRESENTATIVE_SEED = 0
MODE_RUNS = {
    "rules": ("A: original geometric possession (Config A)", RULES_RUN),
    "tcn_v1": ("B1: TCN v1 possession (out-of-fold)", PILOT_V1_EVAL / "runs" / "tcn"),
    "tcn_v2": (f"B2: TCN v2 possession (out-of-fold, seed {REPRESENTATIVE_SEED})",
               PILOT_V2_EVAL / f"seed_{REPRESENTATIVE_SEED}" / "runs" / "tcn"),
    "hybrid_v1": ("C1: hybrid possession v1 (out-of-fold)", PILOT_V1_EVAL / "runs" / "hybrid"),
    "hybrid_v2": (f"C2: hybrid possession v2 (out-of-fold, seed {REPRESENTATIVE_SEED})",
                  PILOT_V2_EVAL / f"seed_{REPRESENTATIVE_SEED}" / "runs" / "hybrid"),
}
MODE_ORDER = list(MODE_RUNS)
# Which summary supplies each mode's comparison row. Rules is deterministic, so the v1 summary is used.
COMPARISON_SOURCE = {
    "rules": ("v1", "rules"),
    "tcn_v1": ("v1", "tcn"),
    "hybrid_v1": ("v1", "hybrid"),
    "tcn_v2": ("v2", "tcn"),
    "hybrid_v2": ("v2", "hybrid"),
}
ANNOTATIONS = ROOT / "data" / "annotations"
VIDEO_DIR = ROOT / "data" / "processed_videos"
POSSESSION_METRICS = ROOT / "results" / "tcn_experiment" / "rules_possession_vs_verified.json"
EVENT_EVAL = RULES_RUN / "development_event_evaluation.csv"
NO_LEARNED_RUN = ("No out-of-fold TCN/hybrid run exists for this recording (the TCN pilot covers the 10 "
                  "recordings with usable verified supervision). This mode is unavailable and is not simulated.")


def development_video_ids():
    return sorted(load_identity_map(default_map_path(ROOT))["videos"])


def read_jsonl(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["frame_index"]] = row
    return rows


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _possession_path(run_dir, video_id):
    return run_dir / video_id / "interaction" / f"{video_id}_possession.jsonl"


def _entities_path(run_dir, video_id):
    return run_dir / video_id / "tracking" / f"{video_id}_entities.jsonl"


def mode_status(mode, video_id):
    """Return {'available': bool, 'reason': str} for one mode and recording."""
    _, run_dir = MODE_RUNS[mode]
    if not _possession_path(run_dir, video_id).exists():
        reason = (f"Missing rules output for {video_id}" if mode == "rules"
                  else NO_LEARNED_RUN)
        return {"available": False, "reason": reason}
    if mode != "rules":
        same = _sha256(_entities_path(run_dir, video_id)) == _sha256(
            _entities_path(RULES_RUN, video_id))
        if not same:
            return {"available": False,
                    "reason": "Upstream tracking differs from the rules run; comparison invalid."}
    return {"available": True, "reason": ""}


def load_possession(mode, video_id):
    return read_jsonl(_possession_path(MODE_RUNS[mode][1], video_id))


def load_entities(video_id):
    return read_jsonl(_entities_path(RULES_RUN, video_id))


def holders_by_object(possession_row):
    """Return {object_id: {'holder': person_id or None, 'status': str}} for one frame."""
    if not possession_row:
        return {}
    return {
        p["object_id"]: {"holder": p.get("holder_id"), "status": p["status"]}
        for p in possession_row["possessions"]
    }


def video_path(video_id):
    return VIDEO_DIR / f"{video_id}.mp4"


def count_disagreeing_frames(possession_a, possession_b):
    """Count shared frames where the two modes disagree on any object's holder or status."""
    shared = set(possession_a) & set(possession_b)
    return sum(
        1 for frame in shared
        if frame_differences(holders_by_object(possession_a[frame]),
                             holders_by_object(possession_b[frame]))
    )


def frame_differences(holders_a, holders_b):
    """List objects whose holder or status differs between two modes at one frame."""
    diffs = []
    for obj in sorted(set(holders_a) | set(holders_b)):
        a = holders_a.get(obj, {"holder": None, "status": "absent"})
        b = holders_b.get(obj, {"holder": None, "status": "absent"})
        if a != b:
            diffs.append({"object_id": obj, "left": a, "right": b})
    return diffs


def load_events(mode, video_id):
    path = MODE_RUNS[mode][1] / video_id / "transfer" / f"{video_id}_events.json"
    return json.loads(path.read_text(encoding="utf-8"))["events"]


def load_history(mode, video_id):
    path = MODE_RUNS[mode][1] / video_id / "history" / f"{video_id}_history.json"
    return json.loads(path.read_text(encoding="utf-8"))


def gt_intervals(video_id):
    annotation = json.loads((ANNOTATIONS / f"{video_id}.json").read_text(encoding="utf-8"))
    return sorted(annotation["possession_intervals"], key=lambda iv: (iv["object_id"], iv["start_sec"]))


def possession_metrics():
    return json.loads(POSSESSION_METRICS.read_text(encoding="utf-8"))


def _v1_row(summary, key):
    pooled = summary["possession"]["pooled"][key]
    return {
        "precision_HELD": pooled["HELD"]["precision"],
        "recall_HELD": pooled["HELD"]["recall"],
        "F1_HELD": pooled["HELD"]["f1"],
        "F1_NOT_HELD": pooled["NOT_HELD"]["f1"],
        "UNKNOWN_predictions": pooled["pred_unknown"],
    }, summary["events"]["protected_gt"][key]


def _v2_row(summary, key):
    pooled = summary["possession_pooled"][key]
    return {
        "precision_HELD": pooled["HELD_precision"],
        "recall_HELD": pooled["HELD_recall"],
        "F1_HELD": pooled["HELD_f1"],
        "F1_NOT_HELD": pooled["NOT_HELD_f1"],
        "UNKNOWN_predictions": pooled["pred_unknown"],
    }, summary["events"]["protected_gt"][key]


EVENT_FIELDS = ("TP", "FP", "FN", "precision", "recall", "f1", "mean_abs_midpoint_error_sec", "identity_correct")


def oof_comparison():
    """One row per mode for the out-of-fold comparison.

    v1 rows are single-run values. v2 rows hold {mean, std, n, per_seed} dicts over seeds 0-4
    (sample standard deviation). Both kinds are formatted by the caller. Returns None if either
    summary is missing.
    """
    if not (V1_SUMMARY.exists() and V2_AGGREGATE.exists()):
        return None
    summaries = {
        "v1": json.loads(V1_SUMMARY.read_text(encoding="utf-8")),
        "v2": json.loads(V2_AGGREGATE.read_text(encoding="utf-8")),
    }
    extract = {"v1": _v1_row, "v2": _v2_row}
    rows = []
    for mode in MODE_ORDER:
        source, key = COMPARISON_SOURCE[mode]
        possession, events = extract[source](summaries[source], key)
        rows.append({
            "mode": mode,
            "label": MODE_RUNS[mode][0],
            "source": source,
            "possession": possession,
            "events": {field: events[field] for field in EVENT_FIELDS},
        })
    return rows



def event_metrics_rows():
    with EVENT_EVAL.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def event_totals(rows):
    tp = sum(int(r["TP"]) for r in rows)
    fp = sum(int(r["FP"]) for r in rows)
    fn = sum(int(r["FN"]) for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
