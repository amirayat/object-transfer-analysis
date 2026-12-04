"""Replay-based failure attribution for ground-truth transfer events (Phase 3).

Every saved events file is replayed with src/transfer/event_trace.py and must reproduce exactly;
the analysis refuses to run otherwise. Each missed ground-truth event and each unmatched
prediction is attributed to a stage-ordered cause (src/transfer/failure_causes.py). Matching uses
the evaluator's own rule (ev.match_events), and TP/FP/FN are cross-checked against the saved
per-run CSVs before any output is written. Outputs are diagnostic and never modify protected files.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "transfer"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_tcn_pilot as ev  # noqa: E402
import event_trace as trace  # noqa: E402
import failure_causes as fc  # noqa: E402

V1_EVAL = ev.PILOT / "evaluation"
V2_EVAL = ROOT / "results" / "tcn_experiment" / "pilot_v2" / "evaluation"
DEFAULT_OUT = ROOT / "results" / "failure_analysis" / "phase3_v1"
SEEDS = (0, 1, 2, 3, 4)
MODES = ("tcn", "hybrid")
TOL = ev.TOLERANCE_SEC
DEV_VIDEOS = tuple(sorted(
    row["video_id"] for row in csv.DictReader(ev.FROZEN_EVENT_CSV.open(encoding="utf-8"))))
# IMG_1599 has no tracked object fragments, so it is absent from the learned-model evaluation scope.
V2_EXCLUDED = ("IMG_1599",)


@dataclass(frozen=True)
class RunSpec:
    label: str
    family: str
    mode: str
    seed: int | None
    root: Path
    possession_name: str
    csv_path: Path
    scope: tuple


def run_specs() -> list[RunSpec]:
    specs = [RunSpec("rules", "rules", "rules", None, ev.FROZEN, "{v}_possession.jsonl",
                     ev.FROZEN_EVENT_CSV, DEV_VIDEOS)]
    v1_scope = tuple(json.loads((V1_EVAL / "evaluation_summary.json").read_text(encoding="utf-8"))["recordings"])
    for mode in MODES:
        name = "{v}_possession_tcn.jsonl" if mode == "tcn" else "{v}_possession_hybrid.jsonl"
        specs.append(RunSpec(f"v1_{mode}", "v1", mode, None, V1_EVAL / "runs" / mode, name,
                             V1_EVAL / "event_per_video.csv", v1_scope))
    for seed in SEEDS:
        seed_dir = V2_EVAL / f"seed_{seed}"
        scope = tuple(json.loads((seed_dir / "evaluation_summary.json").read_text(encoding="utf-8"))["recordings"])
        for mode in MODES:
            specs.append(RunSpec(f"v2_{mode}_s{seed}", "v2", mode, seed, seed_dir / "runs" / mode,
                                 "{v}_possession.jsonl", seed_dir / "event_per_video.csv", scope))
    return specs


def group_of(spec: RunSpec) -> str:
    return "rules" if spec.family == "rules" else f"{spec.family}_{spec.mode}"


def expected_counts(spec: RunSpec, event_set: str) -> dict:
    """TP/FP/FN per video from the saved CSV, or {} when the CSV has no row for this event set."""
    rows = list(csv.DictReader(spec.csv_path.open(encoding="utf-8")))
    out = {}
    for row in rows:
        if "event_set" in row and (row["event_set"] != event_set or row["mode"] != spec.mode):
            continue
        out[row["video_id"]] = {k: int(row[k]) for k in ("TP", "FP", "FN")}
    return out


def paths_for(spec: RunSpec, vid: str) -> tuple[Path, Path]:
    possession = spec.root / vid / "interaction" / spec.possession_name.format(v=vid)
    events = spec.root / vid / "transfer" / f"{vid}_events.json"
    return possession, events


def verify_all(specs: list[RunSpec]) -> tuple[dict, list[str]]:
    report, problems = {}, []
    for spec in specs:
        report[spec.label] = {}
        for vid in spec.scope:
            possession, events = paths_for(spec, vid)
            if not possession.exists() or not events.exists():
                problems.append(f"{spec.label}/{vid}: missing {possession.name} or events json")
                continue
            mismatches = trace.verify_replay(possession, events)
            report[spec.label][vid] = {"exact": not mismatches, "mismatches": mismatches}
            problems.extend(f"{spec.label}/{vid}: {m}" for m in mismatches)
    return report, problems


def load_run(spec: RunSpec, vid: str) -> tuple[fc.Run, dict]:
    possession, events = paths_for(spec, vid)
    saved = json.loads(events.read_text(encoding="utf-8"))
    settings = {k: saved["settings"][k] for k in trace.SETTING_KEYS}
    replay = trace.replay_possession(possession, settings)
    frames = fc.read_frames(possession)
    run = fc.Run(frames, replay["events"], replay["candidates"], replay["unstable_segments"], settings)
    return run, {"saved_events": len(saved["events"]), "replay_events": len(replay["events"]),
                 "candidates": Counter(c["outcome"] for c in replay["candidates"]),
                 "unstable_segments": len(replay["unstable_segments"])}


def mid(start, end):
    return (float(start) + float(end)) / 2


def cause_fields(report: dict) -> dict:
    primary = report["primary"]
    return {"primary_cause": primary["cause"], "primary_spec": primary["spec"],
            "primary_certainty": primary["certainty"], "primary_label": primary["label"],
            "secondary_causes": ";".join(c["cause"] for c in report["secondary"]),
            "evidence": json.dumps({"primary": primary["evidence"],
                                    "secondary": {c["cause"]: c["evidence"] for c in report["secondary"]}},
                                   sort_keys=True)}


def analyse_run(spec: RunSpec, vid: str, event_set: str, expected: list, ctx: dict):
    run, info = load_run(spec, vid)
    persons, objects = ctx[vid]
    got = run.events
    pairs = ev.match_events(expected, got)
    pred_to_gt = {j: i for i, j in pairs}
    gt_to_pred = {i: j for i, j in pairs}
    event_rows, fp_rows = [], []
    base = {"run_label": spec.label, "group": group_of(spec), "family": spec.family,
            "mode": spec.mode, "seed": "" if spec.seed is None else spec.seed,
            "event_set": event_set, "video_id": vid}
    for i, gt in enumerate(expected):
        row = dict(base, gt_index=i, gt_event_type=gt["event_type"], gt_object_id=gt["object_id"],
                   gt_from=gt.get("from_person_id"), gt_to=gt.get("to_person_id"),
                   gt_start_sec=gt["start_sec"], gt_end_sec=gt["end_sec"])
        if i in gt_to_pred:
            j = gt_to_pred[i]
            pred = got[j]
            gt_mid, pr_mid = mid(gt["start_sec"], gt["end_sec"]), mid(pred["start_time_sec"], pred["end_time_sec"])
            row.update(outcome="TP", pred_event_id=pred["event_id"], pred_from=pred["from_person_id"],
                       pred_to=pred["to_person_id"], pred_start_sec=pred["start_time_sec"],
                       pred_end_sec=pred["end_time_sec"],
                       midpoint_error_sec=round(pr_mid - gt_mid, 3),
                       abs_start_error_sec=round(abs(pred["start_time_sec"] - float(gt["start_sec"])), 3),
                       abs_end_error_sec=round(abs(pred["end_time_sec"] - float(gt["end_sec"])), 3),
                       identity=ev.identity_status(gt, pred, persons, objects),
                       primary_cause="", primary_spec="", primary_certainty="", primary_label="",
                       secondary_causes="", evidence="")
        else:
            report = fc.classify_fn(run, gt, persons, objects, pred_to_gt, TOL)
            row.update(outcome="FN", pred_event_id="", identity="no_prediction",
                       midpoint_error_sec="", abs_start_error_sec="", abs_end_error_sec="",
                       **cause_fields(report))
        event_rows.append(row)
    for j, pred in enumerate(got):
        if j in pred_to_gt:
            continue
        report = fc.classify_fp(run, j, expected, persons, objects, gt_to_pred, TOL)
        fp_rows.append(dict(base, pred_event_id=pred["event_id"], pred_event_type=pred["event_type"],
                            pred_object_id=pred["object_id"], pred_from=pred["from_person_id"],
                            pred_to=pred["to_person_id"], pred_start_sec=pred["start_time_sec"],
                            pred_end_sec=pred["end_time_sec"], **cause_fields(report)))
    counts = {"TP": len(pairs), "FP": len(got) - len(pairs), "FN": len(expected) - len(pairs)}
    return counts, event_rows, fp_rows, info


EVENT_FIELDS = ["run_label", "group", "family", "mode", "seed", "event_set", "video_id", "gt_index",
                "gt_event_type", "gt_object_id", "gt_from", "gt_to", "gt_start_sec", "gt_end_sec", "outcome",
                "pred_event_id", "pred_from", "pred_to", "pred_start_sec", "pred_end_sec",
                "midpoint_error_sec", "abs_start_error_sec", "abs_end_error_sec", "identity",
                "primary_cause", "primary_spec", "primary_certainty", "primary_label",
                "secondary_causes", "evidence"]
FP_FIELDS = ["run_label", "group", "family", "mode", "seed", "event_set", "video_id", "pred_event_id",
             "pred_event_type", "pred_object_id", "pred_from", "pred_to", "pred_start_sec", "pred_end_sec",
             "primary_cause", "primary_spec", "primary_certainty", "primary_label",
             "secondary_causes", "evidence"]


def taxonomy_rows(event_rows: list, fp_rows: list) -> list[dict]:
    """Primary-cause counts per run label, event set, kind and cause, including causes with zero occurrences.

    Event sets are kept separate: verified_v2 re-scores IMG_1605 under a different GT, so its FNs are
    not additional misses of the protected ground truth.
    """
    counts = Counter()
    for r in event_rows:
        if r["outcome"] == "FN":
            counts[(r["run_label"], r["group"], r["seed"], r["event_set"], "FN", r["primary_cause"])] += 1
    for r in fp_rows:
        counts[(r["run_label"], r["group"], r["seed"], r["event_set"], "FP", r["primary_cause"])] += 1
    rows = []
    for label_key in sorted({(r["run_label"], r["group"], r["seed"], r["event_set"]) for r in event_rows + fp_rows}):
        for kind in ("FN", "FP"):
            for cause, (spec, label, certainty) in sorted(fc.CAUSES.items(), key=lambda kv: (kv[1][0], kv[0])):
                rows.append({"run_label": label_key[0], "group": label_key[1], "seed": label_key[2],
                             "event_set": label_key[3], "kind": kind, "spec": spec, "cause": cause,
                             "label": label, "certainty": certainty,
                             "count": counts[(*label_key, kind, cause)]})
    return rows


def group_stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "sd": None}
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {"mean": round(statistics.mean(values), 3), "sd": None if sd is None else round(sd, 3)}


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": precision, "recall": recall, "f1": f1}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="new versioned output directory")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    specs = run_specs()
    verification, problems = verify_all(specs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replay_verification.json").write_text(
        json.dumps({"runs": verification, "all_exact": not problems, "problems": problems}, indent=2),
        encoding="utf-8")
    if problems:
        print(f"Replay verification failed for {len(problems)} item(s); no attribution written.")
        for p in problems[:20]:
            print("  ", p)
        return 1

    all_vids = sorted({v for s in specs for v in s.scope})
    ctx = ev.load_identity_context(all_vids)
    event_rows, fp_rows, run_summaries, cross_checks, errors = [], [], [], [], []
    for spec in specs:
        totals = {"TP": 0, "FP": 0, "FN": 0}
        per_video = {}
        candidate_totals = Counter()
        for event_set in ev.EVENT_SETS:
            vids = [v for v in spec.scope if event_set == "protected_gt" or v == "IMG_1605"]
            if event_set == "verified_v2" and spec.family == "rules":
                continue
            expected_csv = expected_counts(spec, event_set)
            for vid in vids:
                expected = ev.gt_events(vid, event_set)
                counts, e_rows, f_rows, info = analyse_run(spec, vid, event_set, expected, ctx)
                event_rows.extend(e_rows)
                fp_rows.extend(f_rows)
                candidate_totals.update(info["candidates"])
                if event_set == "protected_gt":
                    per_video[vid] = counts
                    for k in totals:
                        totals[k] += counts[k]
                if vid in expected_csv:
                    same = expected_csv[vid] == counts
                    cross_checks.append({"run_label": spec.label, "event_set": event_set, "video_id": vid,
                                         "computed": counts, "saved_csv": expected_csv[vid], "match": same})
                    if not same:
                        errors.append(f"{spec.label}/{event_set}/{vid}: computed {counts} != csv {expected_csv[vid]}")
                if info["saved_events"] != info["replay_events"]:
                    errors.append(f"{spec.label}/{vid}: replay event count differs")
        run_summaries.append({"run_label": spec.label, "group": group_of(spec), "family": spec.family,
                              "mode": spec.mode, "seed": spec.seed, "videos": list(spec.scope),
                              "totals_protected_gt": totals, **prf(totals["TP"], totals["FP"], totals["FN"]),
                              "per_video": per_video,
                              "candidate_outcomes": dict(sorted(candidate_totals.items()))})
    if errors:
        print("Cross-check against saved outputs failed; no attribution written.")
        for e in errors[:20]:
            print("  ", e)
        return 1

    def write(name, rows, fields):
        ev.write_csv(args.out / name, rows, fields)

    write("per_event_outcomes.csv", event_rows, EVENT_FIELDS)
    write("fn_causes.csv", [r for r in event_rows if r["outcome"] == "FN"], EVENT_FIELDS)
    write("fp_causes.csv", fp_rows, FP_FIELDS)
    tax = taxonomy_rows(event_rows, fp_rows)
    write("taxonomy_counts.csv", tax, ["run_label", "group", "seed", "event_set", "kind", "spec", "cause", "label",
                                       "certainty", "count"])
    write("cross_check.csv", cross_checks, ["run_label", "event_set", "video_id", "computed", "saved_csv", "match"])

    per_group = defaultdict(list)
    for s in run_summaries:
        per_group[s["group"]].append(s)
    group_summary = {}
    for group, members in per_group.items():
        f1 = [m["f1"] for m in members if m["f1"] is not None]
        tp = [m["totals_protected_gt"]["TP"] for m in members]
        fn = [m["totals_protected_gt"]["FN"] for m in members]
        fp = [m["totals_protected_gt"]["FP"] for m in members]
        group_summary[group] = {"runs": len(members), "TP": group_stats(tp), "FP": group_stats(fp),
                                "FN": group_stats(fn), "event_f1": group_stats(f1)}
    (args.out / "summary.json").write_text(json.dumps({
        "tolerance_sec": TOL, "unknown_share_threshold": fc.UNKNOWN_SHARE,
        "event_sets": list(ev.EVENT_SETS), "replay_verified_runs": len(specs),
        "cross_checks_passed": sum(c["match"] for c in cross_checks), "cross_checks_total": len(cross_checks),
        "runs": run_summaries, "groups": group_summary}, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.out}: {len(event_rows)} event rows, {len(fp_rows)} FP rows, "
          f"{sum(c['match'] for c in cross_checks)}/{len(cross_checks)} cross-checks matched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
