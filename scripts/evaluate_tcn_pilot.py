"""Out-of-fold evaluation of the TCN pilot: Rules vs TCN vs Hybrid on the training recordings.

Each recording is scored only by the leave-one-recording-out fold checkpoint that never saw it.
All three modes use the same frozen Config A entities and the same downstream detector and
history stages. Development recordings only. Frozen Config A outputs are read, never written.

Run pilot_v1 (default):  .venv/bin/python scripts/evaluate_tcn_pilot.py
Run one pilot_v2 seed:   .venv/bin/python scripts/evaluate_tcn_pilot.py \
    --checkpoints results/tcn_experiment/pilot_v2/seeds/seed_0/checkpoints \
    --training-summary results/tcn_experiment/pilot_v2/seeds/seed_0/logs/training_summary.json \
    --out results/tcn_experiment/pilot_v2/evaluation/seed_0 --label tcn_pilot_v2_seed_0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dashboard"))
sys.path.insert(0, str(ROOT / "src" / "interaction"))
sys.path.insert(0, str(ROOT / "scripts"))

import comparison_data as data  # noqa: E402
import verification_store as store  # noqa: E402
from build_tcn_dataset import tracker_maps  # noqa: E402
from identity_labels import default_map_path, load_identity_map  # noqa: E402
from learned_possession import (  # noqa: E402
    DEFAULT_AMBIGUITY_MARGIN,
    DEFAULT_HYBRID_ALPHA,
    DEFAULT_THRESHOLD,
    write_learned_possession,
)
from possession_labels import HELD, MASKED  # noqa: E402

PILOT = ROOT / "results" / "tcn_experiment" / "pilot_v1"
DATASET_DIR = PILOT / "dataset"
DEFAULT_CHECKPOINTS = PILOT / "checkpoints"
DEFAULT_OUT = PILOT / "evaluation"
DEFAULT_TRAINING_SUMMARY = PILOT / "logs" / "training_summary.json"
DEFAULT_LABEL = "tcn_pilot_v1"
FROZEN = data.RULES_RUN
FROZEN_EVENT_CSV = FROZEN / "development_event_evaluation.csv"
V2_IMG_1605 = ROOT / "data" / "annotation_versions" / "IMG_1605" / "IMG_1605_v2_user_handover_correction.json"
TOLERANCE_SEC = 1.0
LEARNED_MODES = ("tcn", "hybrid")
EVENT_SETS = ("protected_gt", "verified_v2")
PY = sys.executable
PROTECTED_FILES = [
    data.ANNOTATIONS / "IMG_1605.json",
    FROZEN_EVENT_CSV,
    ROOT / "results" / "tcn_experiment" / "rules_possession_vs_verified.json",
    ROOT / "config" / "identity_verification" / "dev_identity_map.json",
    V2_IMG_1605,
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_cmd(cmd):
    result = subprocess.run([PY, *cmd], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{result.stderr}")


def run_downstream(possession, vid, run_dir):
    """Temporal transfer detector then history, with the arguments used by scripts/run_batch.py."""
    transfer_dir = run_dir / "transfer"
    events = transfer_dir / f"{vid}_events.json"
    history = run_dir / "history" / f"{vid}_history.json"
    history.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    run_cmd(["src/transfer/detect_transfer.py", "--input", str(possession), "--output-dir", str(transfer_dir)])
    t1 = time.perf_counter()
    run_cmd(["src/history/build_history.py", "--possession", str(possession),
             "--events", str(events), "--output", str(history)])
    t2 = time.perf_counter()
    return {"events": events, "history": history, "detect_sec": t1 - t0, "history_sec": t2 - t1}


def rules_rerun_check(vid):
    """Re-run downstream rules stages from the frozen possession and compare bytes with frozen outputs."""
    rules_possession = FROZEN / vid / "interaction" / f"{vid}_possession.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        out = run_downstream(rules_possession, vid, run_dir)
        pairs = {
            "events_json": (out["events"], FROZEN / vid / "transfer" / f"{vid}_events.json"),
            "events_csv": (run_dir / "transfer" / f"{vid}_events.csv", FROZEN / vid / "transfer" / f"{vid}_events.csv"),
            "history_json": (out["history"], FROZEN / vid / "history" / f"{vid}_history.json"),
        }
        result = {name: {"identical": sha256(new) == sha256(old), "sha256": sha256(new)}
                  for name, (new, old) in pairs.items()}
    result["timing_sec"] = {"detect_transfer": out["detect_sec"], "build_history": out["history_sec"]}
    return result


def run_learned(vid, mode, entities, rules_possession, checkpoints, out):
    run_dir = out / "runs" / mode / vid
    possession_out = run_dir / "interaction" / f"{vid}_possession.jsonl"
    tracking_copy = run_dir / "tracking" / f"{vid}_entities.jsonl"
    tracking_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(entities, tracking_copy)
    t0 = time.perf_counter()
    summary = write_learned_possession(entities, rules_possession, possession_out, mode,
                                       checkpoints / f"fold_{vid}.pt")
    possession_sec = time.perf_counter() - t0
    down = run_downstream(possession_out, vid, run_dir)
    return {"possession": possession_out, "events": down["events"], "summary": summary,
            "timing_sec": {"possession": possession_sec, "detect_transfer": down["detect_sec"],
                           "build_history": down["history_sec"]}}


def read_possession(path):
    """Return {frame: {object_id: (status, holder_id)}} from a possession JSONL."""
    table = {}
    with open(path, encoding="utf-8") as src:
        for line in src:
            if line.strip():
                rec = json.loads(line)
                table[int(rec["frame_index"])] = {p["object_id"]: (p["status"], p.get("holder_id"))
                                                  for p in rec["possessions"]}
    return table


def possession_counts(vid, table):
    """Score verified dataset cells. A cell is predicted HELD only if its object's record says HELD with that person."""
    data_npz = np.load(DATASET_DIR / f"{vid}.npz")
    labels, objs, persons = data_npz["Y"], data_npz["object_tracker_ids"], data_npz["person_tracker_ids"]
    counts, statuses = Counter(), Counter()
    for p in range(labels.shape[0]):
        obj, person = str(objs[p]), str(persons[p])
        for t in np.flatnonzero(labels[p] != MASKED):
            truth = int(labels[p, t]) == HELD
            status, holder = table.get(int(t), {}).get(obj, (None, None))
            statuses[status or "NO_RECORD"] += 1
            pred = status == "HELD" and holder == person
            counts[("tp" if pred else "fn") if truth else ("fp" if pred else "tn")] += 1
            counts["pred_unknown"] += int(status == "UNKNOWN")
            counts["no_record"] += int(status is None)
    counts["cells"] = sum(counts[k] for k in ("tp", "fp", "fn", "tn"))
    return counts, statuses


def _ratio(num, den):
    return num / den if den else None


def possession_metrics(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    held = {"precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn)}
    not_held = {"precision": _ratio(tn, tn + fn), "recall": _ratio(tn, tn + fp),
                "f1": _ratio(2 * tn, 2 * tn + fn + fp)}
    f1s = [v for v in (held["f1"], not_held["f1"]) if v is not None]
    recalls = [v for v in (held["recall"], not_held["recall"]) if v is not None]
    return {"cells": c["cells"], "positive_cells": tp + fn, "negative_cells": tn + fp,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "pred_unknown": c["pred_unknown"], "no_record": c["no_record"],
            "HELD": held, "NOT_HELD": not_held,
            "macro_f1": sum(f1s) / len(f1s) if f1s else None,
            "balanced_accuracy": sum(recalls) / len(recalls) if recalls else None}


def mid(start, end):
    return (float(start) + float(end)) / 2


def match_events(expected, got):
    """Same rule as src/evaluation/evaluate_events.py: same type, midpoint within tolerance, greedy one-to-one."""
    pairs = []
    for i, e in enumerate(expected):
        for j, p in enumerate(got):
            if e["event_type"] == p["event_type"]:
                delta = abs(mid(e["start_sec"], e["end_sec"]) - mid(p["start_time_sec"], p["end_time_sec"]))
                if delta <= TOLERANCE_SEC:
                    pairs.append((delta, i, j))
    used_g, used_p, matched = set(), set(), []
    for _, i, j in sorted(pairs):
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            matched.append((i, j))
    return matched


def identity_status(gt, pred, persons, objects):
    checks = []
    for key in ("from_person_id", "to_person_id"):
        if gt.get(key):
            want = persons.get(gt[key])
            if want is None:
                return "unverified"
            checks.append(pred.get(key) == want)
    if gt.get("object_id"):
        frags = objects.get(gt["object_id"])
        if not frags:
            return "unverified"
        checks.append(pred.get("object_id") in {tid for tid, _, _ in frags})
    if not checks:
        return "unverified"
    return "correct" if all(checks) else "incorrect"


def participants(ev):
    return f"{ev.get('object_id')}:{ev.get('from_person_id')}->{ev.get('to_person_id')}"


def gt_events(vid, event_set):
    if event_set == "verified_v2" and vid == "IMG_1605":
        return json.loads(V2_IMG_1605.read_text(encoding="utf-8"))["events"]
    return json.loads((data.ANNOTATIONS / f"{vid}.json").read_text(encoding="utf-8"))["events"]


def score_events(mode, vids, event_set, event_path_of, ctx):
    per_video, matches, fps, fns = [], [], [], []
    for vid in vids:
        expected = gt_events(vid, event_set)
        got = json.loads(event_path_of(vid).read_text(encoding="utf-8"))["events"]
        pairs = match_events(expected, got)
        persons, objects = ctx[vid]
        matched_g = {i for i, _ in pairs}
        matched_p = {j for _, j in pairs}
        for i, j in pairs:
            gt, pred = expected[i], got[j]
            gt_mid, pr_mid = mid(gt["start_sec"], gt["end_sec"]), mid(pred["start_time_sec"], pred["end_time_sec"])
            matches.append({
                "event_set": event_set, "mode": mode, "video_id": vid, "event_type": gt["event_type"],
                "gt": participants(gt), "pred": participants(pred),
                "gt_start_sec": gt["start_sec"], "gt_end_sec": gt["end_sec"],
                "pred_start_sec": pred["start_time_sec"], "pred_end_sec": pred["end_time_sec"],
                "midpoint_error_sec": round(pr_mid - gt_mid, 3),
                "abs_start_error_sec": round(abs(float(pred["start_time_sec"]) - float(gt["start_sec"])), 3),
                "abs_end_error_sec": round(abs(float(pred["end_time_sec"]) - float(gt["end_sec"])), 3),
                "identity": identity_status(gt, pred, persons, objects),
            })
        for j, pred in enumerate(got):
            if j not in matched_p:
                fps.append({"event_set": event_set, "mode": mode, "video_id": vid,
                            "event_type": pred["event_type"], "pred": participants(pred),
                            "pred_start_sec": pred["start_time_sec"], "pred_end_sec": pred["end_time_sec"]})
        for i, gt in enumerate(expected):
            if i not in matched_g:
                fns.append({"event_set": event_set, "mode": mode, "video_id": vid,
                            "event_type": gt["event_type"], "gt": participants(gt),
                            "gt_start_sec": gt["start_sec"], "gt_end_sec": gt["end_sec"]})
        per_video.append({"event_set": event_set, "mode": mode, "video_id": vid,
                          "TP": len(pairs), "FP": len(got) - len(pairs), "FN": len(expected) - len(pairs)})
    return per_video, matches, fps, fns


def event_totals(rows, matches):
    tp = sum(r["TP"] for r in rows)
    fp = sum(r["FP"] for r in rows)
    fn = sum(r["FN"] for r in rows)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    n = len(matches)
    identity = Counter(m["identity"] for m in matches)
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "f1": f1,
            "matched_events": n,
            "mean_abs_midpoint_error_sec": _mean([abs(m["midpoint_error_sec"]) for m in matches]),
            "mean_signed_midpoint_error_sec": _mean([m["midpoint_error_sec"] for m in matches]),
            "mean_abs_start_error_sec": _mean([m["abs_start_error_sec"] for m in matches]),
            "mean_abs_end_error_sec": _mean([m["abs_end_error_sec"] for m in matches]),
            "identity_correct": identity["correct"], "identity_incorrect": identity["incorrect"],
            "identity_unverified": identity["unverified"]}


def _mean(values):
    return round(sum(values) / len(values), 3) if values else None


def load_identity_context(vids):
    videos = load_identity_map(default_map_path(ROOT))["videos"]
    verified_dir = store.default_verified_dir(ROOT)
    ctx = {}
    for vid in vids:
        annotation = json.loads((data.ANNOTATIONS / f"{vid}.json").read_text(encoding="utf-8"))
        record = store.load_record(verified_dir, vid)
        entities = store.recording_entities(data.load_entities(vid))
        effective = store.effective_identity(videos[vid], record, annotation, entities["max_frame"])
        ctx[vid] = tracker_maps(effective)
    return ctx


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS,
                        help="directory holding the fold_<video>.pt out-of-fold checkpoints")
    parser.add_argument("--training-summary", type=Path, default=DEFAULT_TRAINING_SUMMARY,
                        help="training_summary.json recorded for these checkpoints")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="evaluation output directory")
    parser.add_argument("--label", default=DEFAULT_LABEL, help="model label stored in the summary")
    args = parser.parse_args(argv)
    args.checkpoints = args.checkpoints.resolve()
    args.training_summary = args.training_summary.resolve()
    args.out = args.out.resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    checkpoints, out = args.checkpoints, args.out
    manifest = json.loads((DATASET_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    vids = sorted(manifest["recordings"])
    dev_ids = sorted(load_identity_map(default_map_path(ROOT))["videos"])
    missing = [v for v in vids if not (checkpoints / f"fold_{v}.pt").exists()]
    if missing:
        raise SystemExit(f"missing out-of-fold checkpoints: {missing}")
    protected_before = {str(p): sha256(p) for p in PROTECTED_FILES}
    ctx = load_identity_context(dev_ids)

    rules_checks, learned, runtime = {}, {}, {m: {} for m in LEARNED_MODES}
    for vid in vids:
        rules_checks[vid] = rules_rerun_check(vid)
        entities = data._entities_path(FROZEN, vid)
        rules_possession = FROZEN / vid / "interaction" / f"{vid}_possession.jsonl"
        for mode in LEARNED_MODES:
            learned[(mode, vid)] = run_learned(vid, mode, entities, rules_possession, checkpoints, out)
            runtime[mode][vid] = learned[(mode, vid)]["timing_sec"]
        print(f"{vid}: rules rerun identical={all(rules_checks[vid][k]['identical'] for k in ('events_json', 'events_csv', 'history_json'))}"
              f" | tcn/hybrid written", flush=True)

    def possession_path(mode, vid):
        return FROZEN / vid / "interaction" / f"{vid}_possession.jsonl" if mode == "rules" \
            else learned[(mode, vid)]["possession"]

    def events_path(mode, vid):
        return FROZEN / vid / "transfer" / f"{vid}_events.json" if mode == "rules" \
            else learned[(mode, vid)]["events"]

    possession = {"per_video": [], "pooled": {}, "statuses": {}}
    for mode in ("rules",) + LEARNED_MODES:
        pooled, statuses = Counter(), Counter()
        for vid in vids:
            counts, status_counts = possession_counts(vid, read_possession(possession_path(mode, vid)))
            pooled.update(counts)
            statuses.update(status_counts)
            metrics = possession_metrics(counts)
            possession["per_video"].append({"mode": mode, "video_id": vid, **{
                k: metrics[k] for k in ("cells", "positive_cells", "negative_cells", "tp", "fp", "fn", "tn",
                                        "pred_unknown", "no_record")},
                "f1_HELD": metrics["HELD"]["f1"], "precision_HELD": metrics["HELD"]["precision"],
                "recall_HELD": metrics["HELD"]["recall"], "balanced_accuracy": metrics["balanced_accuracy"]})
        possession["pooled"][mode] = possession_metrics(pooled)
        possession["statuses"][mode] = dict(statuses)

    event_rows, event_matches, event_fps, event_fns, events = [], [], [], [], {}
    for event_set in EVENT_SETS:
        for mode in ("rules",) + LEARNED_MODES:
            rows, matches, fps, fns = score_events(mode, vids, event_set,
                                                   lambda v, m=mode: events_path(m, v), ctx)
            event_rows += rows
            event_matches += matches
            event_fps += fps
            event_fns += fns
            events.setdefault(event_set, {})[mode] = event_totals(rows, matches)

    frozen_rows, _, _, _ = score_events("rules", dev_ids, "protected_gt", lambda v: FROZEN / v / "transfer" / f"{v}_events.json", ctx)
    frozen = {}
    with open(FROZEN_EVENT_CSV, encoding="utf-8") as src:
        for row in csv.DictReader(src):
            frozen[row["video_id"]] = (int(row["TP"]), int(row["FP"]), int(row["FN"]))
    reproduced = all(frozen[r["video_id"]] == (r["TP"], r["FP"], r["FN"]) for r in frozen_rows)
    if not reproduced:
        raise RuntimeError("Rules event scorer does not reproduce frozen development_event_evaluation.csv")

    protected_after = {str(p): sha256(p) for p in PROTECTED_FILES}
    unchanged = protected_before == protected_after
    if not unchanged:
        raise RuntimeError("A protected file changed during evaluation")

    summary = {
        "schema": "tcn-pilot-oof-evaluation-v1",
        "recordings": vids,
        "excluded": {"IMG_1599": "object has no tracked fragments; no out-of-fold model for learned modes"},
        "configuration": {
            "label": args.label,
            "checkpoints": {v: {"path": str((checkpoints / f"fold_{v}.pt").relative_to(ROOT)),
                                "sha256": sha256(checkpoints / f"fold_{v}.pt")} for v in vids},
            "threshold": DEFAULT_THRESHOLD, "ambiguity_margin": DEFAULT_AMBIGUITY_MARGIN,
            "hybrid_alpha": DEFAULT_HYBRID_ALPHA, "event_tolerance_sec": TOLERANCE_SEC,
            "possession_scoring": "verified dataset cells (Y != MASKED); HELD iff record HELD with that holder",
        },
        "possession": possession,
        "events": events,
        "frozen_event_reproduction": {"matches_frozen_csv": reproduced},
        "rules_rerun_byte_identity": rules_checks,
        "runtime_sec": runtime,
        "training_runtime": json.loads(args.training_summary.read_text(encoding="utf-8")),
        "protected_files_unchanged": unchanged,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "possession_per_video.csv", possession["per_video"],
              ["mode", "video_id", "cells", "positive_cells", "negative_cells", "tp", "fp", "fn", "tn",
               "pred_unknown", "no_record", "precision_HELD", "recall_HELD", "f1_HELD", "balanced_accuracy"])
    write_csv(out / "event_per_video.csv", event_rows, ["event_set", "mode", "video_id", "TP", "FP", "FN"])
    write_csv(out / "event_matches.csv", event_matches,
              ["event_set", "mode", "video_id", "event_type", "gt", "pred", "gt_start_sec", "gt_end_sec",
               "pred_start_sec", "pred_end_sec", "midpoint_error_sec", "abs_start_error_sec",
               "abs_end_error_sec", "identity"])
    write_csv(out / "event_false_positives.csv", event_fps,
              ["event_set", "mode", "video_id", "event_type", "pred", "pred_start_sec", "pred_end_sec"])
    write_csv(out / "event_false_negatives.csv", event_fns,
              ["event_set", "mode", "video_id", "event_type", "gt", "gt_start_sec", "gt_end_sec"])

    print("\nPossession (verified cells, pooled over OOF recordings)")
    for mode in ("rules",) + LEARNED_MODES:
        m = possession["pooled"][mode]
        print(f"  {mode:7s} cells={m['cells']} P_HELD={m['HELD']['precision']} R_HELD={m['HELD']['recall']} "
              f"F1_HELD={m['HELD']['f1']} F1_NOT_HELD={m['NOT_HELD']['f1']} pred_UNKNOWN={m['pred_unknown']}")
    for event_set in EVENT_SETS:
        print(f"\nEvents ({event_set})")
        for mode in ("rules",) + LEARNED_MODES:
            e = events[event_set][mode]
            print(f"  {mode:7s} TP={e['TP']} FP={e['FP']} FN={e['FN']} P={e['precision']} R={e['recall']} "
                  f"F1={e['f1']} mean|mid err|={e['mean_abs_midpoint_error_sec']} identity={e['identity_correct']}/"
                  f"{e['identity_correct'] + e['identity_incorrect']} correct")
    print("\nFrozen Config A event CSV reproduced:", reproduced, "| protected files unchanged:", unchanged)
    print("Wrote", out / "evaluation_summary.json")


if __name__ == "__main__":
    main()
