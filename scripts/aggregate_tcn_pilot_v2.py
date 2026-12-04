"""Aggregate out-of-fold evaluation results for TCN pilot_v2 across seeds 0-4.

Reads each seeds' evaluation_summary.json and writes mean and sample standard
deviation (ddof=1) across seeds, with pilot_v1 as a single-run reference.
Rules is deterministic, so its values are taken from seed 0 after checking that
every seed agrees.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_SUMMARY = ROOT / "results" / "tcn_experiment" / "pilot_v1" / "evaluation" / "evaluation_summary.json"
V2_EVAL = ROOT / "results" / "tcn_experiment" / "pilot_v2" / "evaluation"
SEEDS = [0, 1, 2, 3, 4]
MODES = ["rules", "tcn", "hybrid"]
EVENT_SETS = ["protected_gt", "verified_v2"]
EVENT_METRICS = ["TP", "FP", "FN", "precision", "recall", "f1"]
POSSESSION_METRICS = ["precision_HELD", "recall_HELD", "f1_HELD", "balanced_accuracy"]
POOLED_METRICS = ["macro_f1", "balanced_accuracy"]
DEFAULT_OUT = V2_EVAL / "aggregate"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(values):
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], None
    return statistics.mean(values), statistics.stdev(values)


def summarise(values):
    """Mean and sample std across seeds; undefined (None) values are excluded and counted."""
    defined = [v for v in values if v is not None]
    mean, std = mean_std(defined)
    return {"mean": mean, "std": std, "n": len(defined), "per_seed": values}


def fmt(entry, digits=4):
    if entry["mean"] is None:
        return "undefined"
    if entry["std"] is None:
        return f"{entry['mean']:.{digits}f}"
    return f"{entry['mean']:.{digits}f} ± {entry['std']:.{digits}f}"



def pooled_possession_stats(summaries):
    stats = {}
    for mode in MODES:
        rows = [s["possession"]["pooled"][mode] for s in summaries]
        entry = {}
        for name in ["tp", "fp", "fn", "tn", "pred_unknown"]:
            entry[name] = rows[0][name]
            if any(r[name] != rows[0][name] for r in rows):
                entry[name] = None
        for metric in ["precision", "recall", "f1"]:
            entry[f"HELD_{metric}"] = summarise([r["HELD"][metric] for r in rows])
        for metric in ["precision", "recall", "f1"]:
            entry[f"NOT_HELD_{metric}"] = summarise([r["NOT_HELD"][metric] for r in rows])
        for metric in POOLED_METRICS:
            entry[metric] = summarise([r[metric] for r in rows])
        stats[mode] = entry
    return stats


def per_recording_possession(summaries):
    table = {}
    for mode in MODES:
        by_video = {}
        for summary in summaries:
            for row in summary["possession"]["per_video"]:
                if row["mode"] != mode:
                    continue
                by_video.setdefault(row["video_id"], []).append(row)
        table[mode] = {}
        for video_id, rows in sorted(by_video.items()):
            table[mode][video_id] = {
                "positive_cells": rows[0]["positive_cells"],
                "negative_cells": rows[0]["negative_cells"],
                "tp": summarise([r["tp"] for r in rows]),
                "fp": summarise([r["fp"] for r in rows]),
                "fn": summarise([r["fn"] for r in rows]),
                "precision_HELD": summarise([r["precision_HELD"] for r in rows]),
                "recall_HELD": summarise([r["recall_HELD"] for r in rows]),
                "f1_HELD": summarise([r["f1_HELD"] for r in rows]),
            }
    return table


def event_stats(summaries):
    stats = {}
    for event_set in EVENT_SETS:
        stats[event_set] = {}
        for mode in MODES:
            rows = [s["events"][event_set][mode] for s in summaries]
            entry = {}
            for metric in EVENT_METRICS:
                entry[metric] = summarise([r[metric] for r in rows])
            entry["identity_correct"] = summarise([r["identity_correct"] for r in rows])
            entry["identity_incorrect"] = summarise([r["identity_incorrect"] for r in rows])
            entry["mean_abs_midpoint_error_sec"] = summarise([r["mean_abs_midpoint_error_sec"] for r in rows])
            stats[event_set][mode] = entry
    return stats


def check_rules_deterministic(summaries):
    reference = summaries[0]
    for summary in summaries[1:]:
        if summary["possession"]["pooled"]["rules"] != reference["possession"]["pooled"]["rules"]:
            raise ValueError("rules possession differs across seeds")
        if summary["events"]["protected_gt"]["rules"] != reference["events"]["protected_gt"]["rules"]:
            raise ValueError("rules events differ across seeds")


def v1_reference(v1):
    return {
        "possession_pooled": {mode: v1["possession"]["pooled"][mode] for mode in MODES},
        "event": {
            event_set: {mode: v1["events"][event_set][mode] for mode in MODES} for event_set in EVENT_SETS
        },
    }


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_outputs(out_dir, aggregate):
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "aggregate_summary.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")

    rows = []
    for mode in MODES:
        entry = aggregate["possession_pooled"][mode]
        rows.append([mode, "HELD", fmt(entry["HELD_precision"]), fmt(entry["HELD_recall"]), fmt(entry["HELD_f1"])])
        rows.append([mode, "NOT_HELD", fmt(entry["NOT_HELD_precision"]), fmt(entry["NOT_HELD_recall"]),
                     fmt(entry["NOT_HELD_f1"])])
    for mode in ["tcn", "hybrid"]:
        ref = aggregate["pilot_v1_reference"]["possession_pooled"][mode]
        rows.append([f"{mode} (pilot_v1, single run)", "HELD", f"{ref['HELD']['precision']:.4f}",
                     f"{ref['HELD']['recall']:.4f}", f"{ref['HELD']['f1']:.4f}"])
        rows.append([f"{mode} (pilot_v1, single run)", "NOT_HELD", f"{ref['NOT_HELD']['precision']:.4f}",
                     f"{ref['NOT_HELD']['recall']:.4f}", f"{ref['NOT_HELD']['f1']:.4f}"])
    write_csv(out_dir / "possession_pooled.csv",
              ["mode", "class", "precision_mean_std", "recall_mean_std", "f1_mean_std"], rows)

    rows = []
    for event_set in EVENT_SETS:
        for mode in MODES:
            entry = aggregate["events"][event_set][mode]
            rows.append([event_set, mode, fmt(entry["TP"], 2), fmt(entry["FP"], 2), fmt(entry["FN"], 2),
                         fmt(entry["precision"]), fmt(entry["recall"]), fmt(entry["f1"]),
                         fmt(entry["identity_correct"], 2), fmt(entry["identity_incorrect"], 2),
                         fmt(entry["mean_abs_midpoint_error_sec"])])
        v1 = aggregate["pilot_v1_reference"]["event"][event_set][mode]
        rows.append([event_set, f"{mode} (pilot_v1, single run)", v1["TP"], v1["FP"], v1["FN"],
                     f"{v1['precision']:.4f}", f"{v1['recall']:.4f}", f"{v1['f1']:.4f}",
                     v1["identity_correct"], v1["identity_incorrect"],
                     f"{v1['mean_abs_midpoint_error_sec']:.4f}"])
    write_csv(out_dir / "events_by_mode.csv",
              ["event_set", "mode", "TP", "FP", "FN", "precision", "recall", "f1",
               "identity_correct", "identity_incorrect", "mean_abs_midpoint_error_sec"], rows)

    rows = []
    for mode in MODES:
        for video_id, entry in aggregate["per_recording_possession"][mode].items():
            rows.append([mode, video_id, entry["positive_cells"], entry["negative_cells"],
                         fmt(entry["tp"]), fmt(entry["fp"]), fmt(entry["fn"]),
                         fmt(entry["precision_HELD"]), fmt(entry["recall_HELD"]), fmt(entry["f1_HELD"])])
    write_csv(out_dir / "possession_per_recording.csv",
              ["mode", "video_id", "positive_cells", "negative_cells", "tp", "fp", "fn",
               "precision_HELD", "recall_HELD", "f1_HELD"], rows)


def run(out_dir):
    summaries = [load(V2_EVAL / f"seed_{seed}" / "evaluation_summary.json") for seed in SEEDS]
    check_rules_deterministic(summaries)
    v1 = load(V1_SUMMARY)

    aggregate = {
        "schema": "tcn-pilot-v2-aggregate-v1",
        "seeds": SEEDS,
        "statistics": "mean and sample standard deviation (ddof=1) across seeds; rules is deterministic",
        "recordings": summaries[0]["recordings"],
        "excluded": summaries[0]["excluded"],
        "possession_pooled": pooled_possession_stats(summaries),
        "per_recording_possession": per_recording_possession(summaries),
        "events": event_stats(summaries),
        "pilot_v1_reference": v1_reference(v1),
        "source_summaries": [
            str((V2_EVAL / f"seed_{seed}" / "evaluation_summary.json").relative_to(ROOT)) for seed in SEEDS
        ],
    }
    write_outputs(out_dir, aggregate)
    print(f"wrote {out_dir}")
    for mode in MODES:
        entry = aggregate["possession_pooled"][mode]
        print(f"possession {mode:7s} HELD P/R/F1 {fmt(entry['HELD_precision'])} / "
              f"{fmt(entry['HELD_recall'])} / {fmt(entry['HELD_f1'])}")
    for mode in MODES:
        entry = aggregate["events"]["protected_gt"][mode]
        print(f"events   {mode:7s} TP {fmt(entry['TP'])} FP {fmt(entry['FP'])} FN {fmt(entry['FN'])} "
              f"F1 {fmt(entry['f1'])}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
