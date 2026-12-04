"""Audit possession supervision for the development recordings only.

Aligns GT possession labels to tracker (object, person) pairs through the
development identity map and writes results/tcn_experiment/supervision_audit.json.
Test-split recordings are never read. Inferred NOT_HELD cells are counted
separately from verified ones; the pilot trains on verified labels only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "interaction"))

from identity_labels import aligned_labels, load_identity_map  # noqa: E402
from possession_labels import (  # noqa: E402
    SOURCE_INFERRED_NOT_HELD,
    SOURCE_VERIFIED_HELD,
    SOURCE_VERIFIED_UNHELD,
    load_annotation,
)

MANIFEST = ROOT / "data" / "splits" / "manifest.csv"
ANNOTATIONS = ROOT / "data" / "annotations"
ENTITIES = ROOT / "results" / "experiments" / "A_default"
IDENTITY_MAP = ROOT / "config" / "identity_verification" / "dev_identity_map.json"
OUTPUT = ROOT / "results" / "tcn_experiment" / "supervision_audit.json"
OBSERVED_OUTPUT = ROOT / "results" / "tcn_experiment" / "v2_observed_only" / "supervision_audit.json"


def read_entities(path):
    """Return frame timestamps and the tracked person / object IDs in the file."""
    timestamps, persons, objects = {}, set(), set()
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            rec = json.loads(line)
            timestamps[int(rec["frame_index"])] = float(rec["timestamp_sec"])
            for track in rec["tracks"]:
                target = persons if track["class_name"] == "person" else objects
                target.add(track["object_id"])
    return timestamps, objects, persons


def read_observed(path):
    """Return {frame_index: set of tracked person and object IDs present in that frame}."""
    observed = {}
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            rec = json.loads(line)
            observed[int(rec["frame_index"])] = {t["object_id"] for t in rec["tracks"] if t.get("object_id")}
    return observed


def main(observed_only=False):
    identity = load_identity_map(IDENTITY_MAP)
    with open(MANIFEST, encoding="utf-8") as source:
        dev = [r for r in csv.DictReader(source) if r["split"] == "development"]
    records, totals = [], {}
    for row in dev:
        vid = row["video_id"]
        entry = identity["videos"][vid]
        ann = load_annotation(ANNOTATIONS / f"{vid}.json")
        entities_path = ENTITIES / vid / "tracking" / f"{vid}_entities.jsonl"
        ts, tracked_objects, tracked_persons = read_entities(entities_path)
        observed = read_observed(entities_path) if observed_only else None
        labels = aligned_labels(ann, entry, ts, tracked_objects, tracked_persons, observed=observed)
        tracker_to_gt = {f["tracker_object_id"]: gt
                         for gt, frags in entry["object_map"].items() for f in frags}
        counts, per_object = {}, {}
        for (tracker_obj, _), cells in labels.items():
            bucket = per_object.setdefault(tracker_to_gt[tracker_obj], {})
            for _label, source_name in cells.values():
                counts[source_name] = counts.get(source_name, 0) + 1
                bucket[source_name] = bucket.get(source_name, 0) + 1
        held_intervals = sum(1 for iv in ann["possession_intervals"] if iv["status"] == "HELD")
        unknown_intervals = sum(1 for iv in ann["possession_intervals"] if iv["status"] == "UNKNOWN")
        record = {
            "video_id": vid,
            "scenario": row["scenario"],
            "training_eligible": entry["training_eligible"],
            "frames": len(ts),
            "held_intervals": held_intervals,
            "unknown_intervals": unknown_intervals,
            "verified_held_cells": counts.get(SOURCE_VERIFIED_HELD, 0),
            "verified_unheld_cells": counts.get(SOURCE_VERIFIED_UNHELD, 0),
            "inferred_not_held_cells": counts.get(SOURCE_INFERRED_NOT_HELD, 0),
            "masked_cells": sum(v for k, v in counts.items() if k.startswith("masked")),
            "label_counts": counts,
            "per_gt_object": per_object,
            "unmapped_tracked_objects": sorted(tracked_objects - set(tracker_to_gt)),
            "unmapped_tracked_persons": sorted(tracked_persons - set(entry["person_map"].values())),
        }
        records.append(record)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value

    summary = {
        "split": "development",
        "recordings": len(records),
        "identity_map": str(IDENTITY_MAP.relative_to(ROOT)),
        "identity_map_human_confirmed": identity["human_confirmed"],
        "recordings_with_verified_held": sum(1 for r in records if r["verified_held_cells"] > 0),
        "recordings_with_verified_unheld": sum(1 for r in records if r["verified_unheld_cells"] > 0),
        "recordings_with_both_verified_classes": sum(
            1 for r in records if r["verified_held_cells"] > 0 and r["verified_unheld_cells"] > 0),
        "label_counts_total": totals,
        "note": ("Cells are (frame, tracked object, tracked person) inside a mapped fragment. "
                 "verified_held and verified_unheld are explicit GT statements. "
                 "inferred_exclusive_holder comes from one-holder-per-HELD-interval semantics and is "
                 "excluded from the pilot loss. Frames without a mapped fragment are masked, never negative."
                 + (" Observed-only: frames where the mapped object or person track is absent are "
                    "also masked, not negative." if observed_only else "")),
    }
    if observed_only:
        summary["observed_only"] = True
    output = OBSERVED_OUTPUT if observed_only else OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as sink:
        json.dump({"summary": summary, "per_recording": records}, sink, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--observed-only", action="store_true",
                        help="Mask frames where the mapped track is absent; writes v2_observed_only/.")
    main(observed_only=parser.parse_args().observed_only)
