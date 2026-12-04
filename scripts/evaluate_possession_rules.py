"""Frame-level possession metrics for the rules estimator on verified development cells.

Scores only cells whose label is verified: verified_held (positive) and
verified_unheld (negative). Inferred and masked cells are excluded. A cell is
predicted HELD when the rules output reports status HELD for that tracked object
with that tracked person as holder. Development recordings only.

Output: results/tcn_experiment/rules_possession_vs_verified.json
"""
from __future__ import annotations

import argparse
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
from audit_possession_supervision import read_entities  # noqa: E402

IDENTITY_MAP = ROOT / "config" / "identity_verification" / "dev_identity_map.json"
ANNOTATIONS = ROOT / "data" / "annotations"
ENTITIES = ROOT / "results" / "experiments" / "A_default"
OUTPUT = ROOT / "results" / "tcn_experiment" / "rules_possession_vs_verified.json"
OBSERVED_OUTPUT = ROOT / "results" / "tcn_experiment" / "v2_observed_only" / "rules_possession_vs_verified.json"


def read_predicted_holders(path):
    """Return {frame_index: {tracked_object_id: holder_id}} for HELD predictions."""
    table = {}
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            rec = json.loads(line)
            table[int(rec["frame_index"])] = {
                p["object_id"]: p["holder_id"]
                for p in rec["possessions"]
                if p["status"] == "HELD" and p.get("holder_id")
            }
    return table


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall else None)
    return {"precision": precision, "recall": recall, "f1": f1}


def read_observed(path):
    """Return {frame_index: set of tracked object IDs present in that frame}."""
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
    totals = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    per_video = []
    for vid, entry in identity["videos"].items():
        ann = load_annotation(ANNOTATIONS / f"{vid}.json")
        entities_path = ENTITIES / vid / "tracking" / f"{vid}_entities.jsonl"
        ts, objects, persons = read_entities(entities_path)
        observed = read_observed(entities_path) if observed_only else None
        labels = aligned_labels(ann, entry, ts, objects, persons, observed=observed)
        predicted = read_predicted_holders(ENTITIES / vid / "interaction" / f"{vid}_possession.jsonl")
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        sensitivity = {"fp": 0, "tn": 0}
        for (tracker_obj, tracker_person), cells in labels.items():
            for frame, (_label, source) in cells.items():
                if source == SOURCE_VERIFIED_HELD:
                    truth = True
                elif source == SOURCE_VERIFIED_UNHELD:
                    truth = False
                elif source == SOURCE_INFERRED_NOT_HELD:
                    guess = predicted.get(frame, {}).get(tracker_obj) == tracker_person
                    sensitivity["fp" if guess else "tn"] += 1
                    continue
                else:
                    continue
                guess = predicted.get(frame, {}).get(tracker_obj) == tracker_person
                key = ("tp" if guess else "fn") if truth else ("fp" if guess else "tn")
                counts[key] += 1
        for key in totals:
            totals[key] += counts[key]
        per_video.append({
            "video_id": vid,
            "training_eligible": entry["training_eligible"],
            **counts,
            **prf(counts["tp"], counts["fp"], counts["fn"]),
            "sensitivity_inferred_negatives_fp": sensitivity["fp"],
            "sensitivity_inferred_negatives_tn": sensitivity["tn"],
        })
    summary = {
        "split": "development",
        "identity_map_human_confirmed": identity["human_confirmed"],
        "scored_cells": sum(totals.values()),
        **totals,
        **prf(totals["tp"], totals["fp"], totals["fn"]),
        "sensitivity_inferred_negatives": {
            "fp": sum(v["sensitivity_inferred_negatives_fp"] for v in per_video),
            "tn": sum(v["sensitivity_inferred_negatives_tn"] for v in per_video),
            "note": "Inferred one-holder negatives. Not verified; reported as a sensitivity check only.",
        },
        "note": ("Only verified_held and verified_unheld cells are scored. Mapping is "
                 "assistant-proposed until a human confirms it. Includes ineligible recordings "
                 "for transparency."),
    }
    if observed_only:
        summary["observed_only"] = True
        summary["note"] += (" Observed-only: cells where the mapped object or person track is "
                            "absent are excluded, not counted as TN or NOT_HELD.")
    output = OBSERVED_OUTPUT if observed_only else OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as sink:
        json.dump({"summary": summary, "per_video": per_video}, sink, indent=2)
    print(json.dumps(summary, indent=2))
    for row in per_video:
        print(row["video_id"], {k: row[k] for k in ("tp", "fp", "fn", "tn")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--observed-only", action="store_true",
                        help="Exclude cells where the mapped track is absent; writes v2_observed_only/.")
    main(observed_only=parser.parse_args().observed_only)
