"""Writes the reports for one finished live session: events CSV, run summary JSON and report.md.

Runs as the last pipeline stage. It records what the run produced, not how well it matched any
annotation: uploads have no ground truth, so no precision, recall or F1 is written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import diagnostics  # noqa: E402
import session_store as store  # noqa: E402
from pipeline import CONFIG_A  # noqa: E402

HEURISTIC_NOTE = ("Event Evidence Score is a heuristic ranking value from the frozen rule gates. "
                  "It is not a calibrated probability.")
GROUND_TRUTH_NOTE = "No ground-truth annotations exist for uploaded clips; no accuracy metrics are reported."
EVENT_FIELDS = ["event_id", "event_type", "object_id", "from_person_id", "to_person_id",
                "start_time_sec", "end_time_sec", "confidence", "validation_status"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_events_csv(events, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)


def build_summary(folder, status, events_doc, mismatches, rejected):
    video_id = folder.name
    outputs = {}
    for label, rel in {
        "proxy": f"proxy/{video_id}.mp4",
        "tracks": f"tracking/{video_id}_tracks.jsonl",
        "entities": f"tracking/{video_id}_entities.jsonl",
        "possession": f"interaction/{video_id}_possession.jsonl",
        "events": f"transfer/{video_id}_events.json",
        "history": f"history/{video_id}_history.json",
    }.items():
        path = folder / rel
        outputs[label] = {"path": rel, "sha256": sha256(path) if path.exists() else None}
    return {
        "session_id": video_id,
        "source_name": status["source_name"],
        "duration_sec": status["duration_sec"],
        "created_at": status["created_at"],
        "finished_at": status.get("finished_at"),
        "state_before_report": "running",
        "stage_timings_sec": {name: info["seconds"] for name, info in status["stages"].items()},
        "pipeline_flags": {
            "config": "A (frozen)",
            "model": CONFIG_A["model"],
            "tracker": CONFIG_A["tracker"],
            "imgsz": CONFIG_A["imgsz"],
            "conf": CONFIG_A["conf"],
            "classes": CONFIG_A["classes"],
            "pose_model": CONFIG_A["pose_model"],
            "pose_imgsz": CONFIG_A["pose_imgsz"],
            "identity_map": None,
            "stitching": False,
            "infer_unheld": False,
            "evidence_possession": False,
            "possession_mode": "rules",
        },
        "settings": events_doc["settings"],
        "event_count": len(events_doc["events"]),
        "rejected_candidate_count": len(rejected),
        "replay_mismatches": mismatches,
        "outputs": outputs,
        "ground_truth": None,
        "notes": [GROUND_TRUTH_NOTE, HEURISTIC_NOTE],
    }


def write_report_md(summary, events, path):
    lines = [
        f"# Live analysis report: {summary['source_name']}",
        "",
        f"Session `{summary['session_id']}`. Clip length {summary['duration_sec']} s.",
        "",
        "## Pipeline",
        "",
        "Frozen Config A: YOLO11s at 960 px, BoT-SORT, conf 0.15, rules possession (pose 640 px), "
        "no identity map, no stitching, no experimental flags.",
        "",
        "| Stage | Seconds |",
        "|---|---|",
    ]
    for name, seconds in summary["stage_timings_sec"].items():
        lines.append(f"| {name} | {seconds if seconds is not None else '-'} |")
    lines += ["", "## Events", ""]
    if events:
        lines += ["| Event | Type | Object | From | To | Start s | End s | Evidence score | Status |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for ev in events:
            lines.append(f"| {ev['event_id']} | {ev['event_type']} | {ev['object_id']} | "
                         f"{ev.get('from_person_id')} | {ev.get('to_person_id')} | {ev['start_time_sec']} | "
                         f"{ev['end_time_sec']} | {ev['confidence']} | {ev['validation_status']} |")
    else:
        lines.append("No handover events were accepted for this clip.")
    lines += ["", "## Notes", ""] + [f"- {note}" for note in summary["notes"]]
    lines += ["", f"- Replay consistency mismatches: {len(summary['replay_mismatches'])}.",
              f"- Rejected candidate transitions: {summary['rejected_candidate_count']}.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def export(folder):
    folder = Path(folder)
    status = store.read_status(folder)
    video_id = folder.name
    events_json = folder / "transfer" / f"{video_id}_events.json"
    possession = folder / "interaction" / f"{video_id}_possession.jsonl"
    events_doc = json.loads(events_json.read_text(encoding="utf-8"))
    mismatches = diagnostics.replay_consistency(possession, events_json)
    rejected = diagnostics.rejected_candidates(possession, events_json)

    reports = folder / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    write_events_csv(events_doc["events"], reports / "events.csv")
    summary = build_summary(folder, status, events_doc, mismatches, rejected)
    (reports / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report_md(summary, events_doc["events"], reports / "report.md")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    export(args.session_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
