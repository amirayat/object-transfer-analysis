"""Transition, gap and failure-mode analysis for TCN pilot_v2 out-of-fold predictions.

Diagnostic only. Reads the per-seed possession JSONL files written by
evaluate_tcn_pilot.py, scores the same verified dataset cells as that evaluator
(its counts are checked for exact agreement), and writes CSV and JSON outputs.
Nothing here feeds back into training, thresholds or model selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "interaction"))

import evaluate_tcn_pilot as ev  # noqa: E402
from learned_possession import DEFAULT_THRESHOLD  # noqa: E402
from possession_labels import HELD, MASKED  # noqa: E402

V2_EVAL = ROOT / "results" / "tcn_experiment" / "pilot_v2" / "evaluation"
DEFAULT_OUT = ROOT / "results" / "tcn_experiment" / "pilot_v2" / "analysis"
SEEDS = [0, 1, 2, 3, 4]
MODES = ["rules", "tcn", "hybrid"]
DIAG_VIDEO = "IMG_1600"
TOL = ev.TOLERANCE_SEC
SHORT_GAP_SEC = 0.5
GAP_BINS = [("le_0.2s", 0.2), ("0.2_to_0.5s", 0.5), ("0.5_to_1.0s", 1.0), ("gt_1.0s", float("inf"))]
FAILURE_CLASSES = ["no_predicted_holder", "wrong_holder", "one_party_only",
                   "both_parties_no_matched_event", "unverified_identity", "no_frames_in_window"]
TRANSITION_FIELDS = ["seed", "mode", "video", "onset_gt", "onset_matched", "offset_gt", "offset_matched",
                     "median_abs_error_sec", "spurious_predicted_transitions"]
POSSESSION_FIELDS = ["seed", "mode", "video", "tp", "fp", "fn", "tn", "held_recall"]
GAP_FIELDS = ["seed", "mode", "video", "object_tracker_id", "person_tracker_id", "start_sec", "end_sec",
              "length_frames", "length_sec", "edge", "pred_label", "fn_linked"]
FN_FIELDS = ["seed", "mode", "video", "event_type", "gt", "gt_start_sec", "gt_end_sec", "failure_class",
             "frames_in_window", "none_frac", "wrong_holder_frac", "giver_frac", "receiver_frac",
             "overlapping_gaps"]


def rnd(value, digits=4):
    return None if value is None else round(float(value), digits)


def mean_std(values):
    present = [v for v in values if v is not None]
    if not present:
        return {"mean": None, "std": None, "n": 0}
    if len(present) == 1:
        return {"mean": rnd(present[0]), "std": None, "n": 1}
    return {"mean": rnd(statistics.mean(present)), "std": rnd(statistics.stdev(present)), "n": len(present)}


def run_path(seed, mode, vid):
    if mode == "rules":
        return ev.FROZEN / vid / "interaction" / f"{vid}_possession.jsonl"
    return V2_EVAL / f"seed_{seed}" / "runs" / mode / vid / "interaction" / f"{vid}_possession.jsonl"


def load_run(path):
    """table[t][obj] = (status, holder); cands[t][obj] = {person: tcn_prob}; times[t] = seconds."""
    table, times, cands = {}, {}, {}
    with open(path, encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            t = int(rec["frame_index"])
            times[t] = float(rec["timestamp_sec"])
            table[t] = {p["object_id"]: (p["status"], p.get("holder_id")) for p in rec["possessions"]}
            cands[t] = {p["object_id"]: {c["person_id"]: c.get("tcn_prob") for c in p.get("candidates", [])}
                        for p in rec["possessions"]}
    return table, times, cands


def frame_rate(times):
    ts = sorted(times.values())
    return 1.0 / float(statistics.median(np.diff(ts)))


def to_sec(times, fps, t):
    return times.get(t, t / fps)


def predicted_held(table, obj, person, n_frames):
    out = np.zeros(n_frames, dtype=bool)
    for t, recs in table.items():
        if t < n_frames and obj in recs:
            status, holder = recs[obj]
            out[t] = status == "HELD" and holder == person
    return out


def true_runs(mask):
    """Inclusive (start, end) index pairs of consecutive True entries."""
    runs, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def gt_boundaries(held):
    """Frame index -> 'onset' or 'offset' at each verified-HELD run boundary.

    Labels come from separate intervals with masked frames in between, so a HELD run's edge is a
    boundary even when its neighbouring frame is masked. The offset frame is the first non-HELD frame.
    """
    out = {}
    for start, end in true_runs(held):
        out[start] = "onset"
        if end + 1 < len(held):
            out[end + 1] = "offset"
    return out


def pred_transitions(state):
    """Frame index -> 'onset' or 'offset' at every change of the predicted state."""
    return {t: ("onset" if state[t] else "offset") for t in range(1, len(state)) if state[t] != state[t - 1]}


def pred_label(table, obj, person, t):
    rec = table.get(t, {}).get(obj)
    if rec is None:
        return "NO_RECORD"
    status, _ = rec
    return "HELD_OTHER_PERSON" if status == "HELD" else status


def window_holders(table, times, tids, t0, t1):
    """Predicted holder of the GT object for each frame inside [t0, t1] (None when no one holds it)."""
    seq = []
    for t in sorted(table):
        if t0 <= times[t] <= t1:
            holder = None
            for tid in tids:
                status, h = table[t].get(tid, (None, None))
                if status == "HELD":
                    holder = h
                    break
            seq.append(holder)
    return seq


def classify_fn(event_type, frm, giver, receiver, seq):
    """Heuristic failure class from the predicted holder over the GT event window."""
    n = len(seq)
    if n == 0:
        return "no_frames_in_window", {}
    if receiver is None or (frm != "None" and giver is None):
        return "unverified_identity", {}
    roles = {r for r in (giver, receiver) if r is not None}
    none_f = sum(h is None for h in seq) / n
    other_f = sum(h is not None and h not in roles for h in seq) / n
    giver_f = sum(h == giver for h in seq) / n if giver is not None else None
    receiver_f = sum(h == receiver for h in seq) / n
    fractions = {"frames_in_window": n, "none_frac": rnd(none_f), "wrong_holder_frac": rnd(other_f),
                 "giver_frac": rnd(giver_f), "receiver_frac": rnd(receiver_f)}
    if none_f >= 0.5:
        cls = "no_predicted_holder"
    elif other_f >= 0.5:
        cls = "wrong_holder"
    elif event_type == "HANDOVER" and (giver_f == 0 or receiver_f == 0):
        cls = "one_party_only"
    else:
        cls = "both_parties_no_matched_event"
    return cls, fractions


def analyse_run(seed, mode, vid, identity, fn_rows):
    persons_map, objects_map = identity
    path = run_path(seed, mode, vid)
    table, times, _ = load_run(path)
    data = np.load(ev.DATASET_DIR / f"{vid}.npz")
    labels = data["Y"]
    objs = [str(x) for x in data["object_tracker_ids"]]
    persons = [str(x) for x in data["person_tracker_ids"]]
    n_frames = labels.shape[1]
    fps = frame_rate(times)
    tol_frames = round(TOL * fps)

    counts = Counter()
    trans = {"onset": {"n": 0, "matched": 0}, "offset": {"n": 0, "matched": 0}}
    errors, spurious, gaps = [], 0, []
    for p in range(labels.shape[0]):
        y = labels[p]
        valid = y != MASKED
        gt = y == HELD
        pred = predicted_held(table, objs[p], persons[p], n_frames)
        counts["tp"] += int((pred & gt & valid).sum())
        counts["fp"] += int((pred & ~gt & valid).sum())
        counts["fn"] += int((~pred & gt & valid).sum())
        counts["tn"] += int((~pred & ~gt & valid).sum())

        gt_tr = gt_boundaries(gt)
        pr_tr = pred_transitions(pred)
        for t, kind in gt_tr.items():
            trans[kind]["n"] += 1
            near = [to_sec(times, fps, u) - to_sec(times, fps, t) for u, k in pr_tr.items() if k == kind]
            near = [d for d in near if abs(d) <= TOL]
            if near:
                trans[kind]["matched"] += 1
                errors.append(min(near, key=abs))
        for u, kind in pr_tr.items():
            if not (valid[u] and valid[u - 1]):
                continue
            if not any(k == kind and abs(to_sec(times, fps, u) - to_sec(times, fps, t)) <= TOL
                       for t, k in gt_tr.items()):
                spurious += 1

        held_segments = true_runs(valid & gt)
        for gs, ge in true_runs(valid & gt & ~pred):
            seg_start, seg_end = next((a, b) for a, b in held_segments if a <= gs <= b)
            label = Counter(pred_label(table, objs[p], persons[p], t) for t in range(gs, ge + 1))
            gaps.append({"video": vid, "object_tracker_id": objs[p], "person_tracker_id": persons[p],
                         "start_sec": rnd(to_sec(times, fps, gs), 3), "end_sec": rnd(to_sec(times, fps, ge), 3),
                         "length_frames": ge - gs + 1, "length_sec": rnd((ge - gs + 1) / fps, 3),
                         "edge": bool(gs - seg_start <= tol_frames or seg_end - ge <= tol_frames),
                         "pred_label": label.most_common(1)[0][0], "fn_linked": False})

    expected, _ = ev.possession_counts(vid, ev.read_possession(path))
    for key in ("tp", "fp", "fn", "tn"):
        if counts[key] != expected[key]:
            raise ValueError(f"{seed}/{mode}/{vid}: {key} {counts[key]} != evaluator {expected[key]}")

    fn_out, windows = [], []
    for row in fn_rows:
        if row["video_id"] != vid:
            continue
        obj_name, rest = row["gt"].split(":", 1)
        frm, to = rest.split("->")
        tids = [f[0] for f in (objects_map.get(obj_name) or [])]
        t0, t1 = float(row["gt_start_sec"]), float(row["gt_end_sec"])
        giver = None if frm == "None" else persons_map.get(frm)
        receiver = persons_map.get(to)
        seq = window_holders(table, times, tids, t0, t1)
        cls, fractions = classify_fn(row["event_type"], frm, giver, receiver, seq)
        windows.append((tids, t0, t1))
        fn_out.append({"seed": seed, "mode": mode, "video": vid, "event_type": row["event_type"],
                       "gt": row["gt"], "gt_start_sec": t0, "gt_end_sec": t1, "failure_class": cls,
                       **fractions, "overlapping_gaps": 0})
    for gap in gaps:
        for i, (tids, t0, t1) in enumerate(windows):
            if gap["object_tracker_id"] in tids and gap["start_sec"] <= t1 and gap["end_sec"] >= t0:
                gap["fn_linked"] = True
                fn_out[i]["overlapping_gaps"] += 1

    return {"video": vid, "counts": counts, "onset": trans["onset"], "offset": trans["offset"],
            "errors": errors, "spurious": spurious, "gaps": gaps, "fn": fn_out, "table": table,
            "times": times, "fps": fps}


def prob_summary(values):
    present = [v for v in values if v is not None]
    if not present:
        return {"frames": len(values), "missing_prob": len(values), "median": None, "p90": None,
                "max": None, "frac_ge_threshold": None}
    return {"frames": len(values), "missing_prob": len(values) - len(present),
            "median": rnd(np.median(present)), "p90": rnd(np.percentile(present, 90)),
            "max": rnd(max(present)),
            "frac_ge_threshold": rnd(sum(v >= DEFAULT_THRESHOLD for v in present) / len(present))}


def img1600_diagnostics(seed, mode):
    """Diagnostic only: TCN probabilities on verified positive and negative frames of IMG_1600."""
    path = run_path(seed, mode, DIAG_VIDEO)
    _, _, cands = load_run(path)
    data = np.load(ev.DATASET_DIR / f"{DIAG_VIDEO}.npz")
    labels = data["Y"]
    objs = [str(x) for x in data["object_tracker_ids"]]
    persons = [str(x) for x in data["person_tracker_ids"]]
    pos_probs, neg_probs, cells = [], [], []
    for p in range(labels.shape[0]):
        y = labels[p]
        valid = y != MASKED
        pos_t = np.flatnonzero(valid & (y == HELD))
        neg_t = np.flatnonzero(valid & (y != HELD))
        pp = [cands.get(int(t), {}).get(objs[p], {}).get(persons[p]) for t in pos_t]
        nn = [cands.get(int(t), {}).get(objs[p], {}).get(persons[p]) for t in neg_t]
        pos_probs += pp
        neg_probs += nn
        present = [v for v in pp if v is not None]
        cells.append({"object_tracker_id": objs[p], "person_tracker_id": persons[p],
                      "positive_frames": len(pos_t), "negative_frames": len(neg_t),
                      "positive_prob_max": rnd(max(present)) if present else None})
    return {"seed": seed, "mode": mode, "threshold": DEFAULT_THRESHOLD,
            "positive": prob_summary(pos_probs), "negative": prob_summary(neg_probs), "cells": cells}


def seed_mode_metrics(results):
    counts = Counter()
    for r in results:
        counts.update(r["counts"])
    errors = [e for r in results for e in r["errors"]]
    gaps = [g for r in results for g in r["gaps"]]
    fns = [f for r in results for f in r["fn"]]
    held_den = counts["tp"] + counts["fn"]
    metrics = {
        "held_recall_pooled": rnd(counts["tp"] / held_den) if held_den else None,
        "held_precision_pooled": rnd(counts["tp"] / (counts["tp"] + counts["fp"])),
        "onset_gt": sum(r["onset"]["n"] for r in results),
        "onset_match_rate": rnd(sum(r["onset"]["matched"] for r in results) / max(1, sum(r["onset"]["n"] for r in results))),
        "offset_gt": sum(r["offset"]["n"] for r in results),
        "offset_match_rate": rnd(sum(r["offset"]["matched"] for r in results) / max(1, sum(r["offset"]["n"] for r in results))),
        "median_abs_transition_error_sec": rnd(statistics.median([abs(e) for e in errors])) if errors else None,
        "mean_signed_transition_error_sec": rnd(statistics.mean(errors)) if errors else None,
        "spurious_predicted_transitions": sum(r["spurious"] for r in results),
        "gap_count": len(gaps),
        "gap_seconds_total": rnd(sum(g["length_sec"] for g in gaps), 3),
        "short_gap_count": sum(g["length_sec"] <= SHORT_GAP_SEC for g in gaps),
        "gap_edge_fraction": rnd(sum(g["edge"] for g in gaps) / len(gaps)) if gaps else None,
        "gap_fn_linked_fraction": rnd(sum(g["fn_linked"] for g in gaps) / len(gaps)) if gaps else None,
        "fn_events": len(fns),
    }
    lower = 0.0
    for name, upper in GAP_BINS:
        metrics[f"gaps_{name}"] = sum(lower < g["length_sec"] <= upper for g in gaps)
        lower = upper
    for cls in FAILURE_CLASSES:
        metrics[f"fn_{cls}"] = sum(f["failure_class"] == cls for f in fns)
    return metrics


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted(p.stem for p in ev.DATASET_DIR.glob("IMG_*.npz"))
    identity = ev.load_identity_context(vids)

    poss_rows, trans_rows, gap_rows, fn_rows_out = [], [], [], []
    per_seed = {mode: {} for mode in MODES}
    img_diag = []
    for seed in SEEDS:
        eval_summary = json.loads((V2_EVAL / f"seed_{seed}" / "evaluation_summary.json").read_text(encoding="utf-8"))
        fn_csv = V2_EVAL / f"seed_{seed}" / "event_false_negatives.csv"
        with open(fn_csv, encoding="utf-8", newline="") as src:
            fn_all = [r for r in csv.DictReader(src) if r["event_set"] == "protected_gt"]
        for mode in MODES:
            fn_rows = [r for r in fn_all if r["mode"] == mode]
            expected_fn = eval_summary["events"]["protected_gt"][mode]["FN"]
            if len(fn_rows) != expected_fn:
                raise ValueError(f"seed {seed} {mode}: FN rows {len(fn_rows)} != evaluator {expected_fn}")
            results = []
            for vid in vids:
                res = analyse_run(seed, mode, vid, identity[vid], fn_rows)
                results.append(res)
                c = res["counts"]
                tp_fn = c["tp"] + c["fn"]
                poss_rows.append({"seed": seed, "mode": mode, "video": vid, "tp": c["tp"], "fp": c["fp"],
                                  "fn": c["fn"], "tn": c["tn"],
                                  "held_recall": rnd(c["tp"] / tp_fn) if tp_fn else None})
                trans_rows.append({"seed": seed, "mode": mode, "video": vid,
                                   "onset_gt": res["onset"]["n"], "onset_matched": res["onset"]["matched"],
                                   "offset_gt": res["offset"]["n"], "offset_matched": res["offset"]["matched"],
                                   "median_abs_error_sec": rnd(statistics.median([abs(e) for e in res["errors"]]))
                                   if res["errors"] else None,
                                   "spurious_predicted_transitions": res["spurious"]})
                gap_rows += [{"seed": seed, "mode": mode, **g} for g in res["gaps"]]
                fn_rows_out += res["fn"]
            per_seed[mode][seed] = seed_mode_metrics(results)
            if mode != "rules":
                img_diag.append(img1600_diagnostics(seed, mode))

    metric_keys = list(per_seed["tcn"][SEEDS[0]])
    across = {mode: {k: mean_std([per_seed[mode][s][k] for s in SEEDS]) for k in metric_keys}
              for mode in MODES}

    write_csv(out / "possession_per_video.csv", poss_rows, POSSESSION_FIELDS)
    write_csv(out / "transitions_per_video.csv", trans_rows, TRANSITION_FIELDS)
    write_csv(out / "gaps.csv", gap_rows, GAP_FIELDS)
    write_csv(out / "fn_failures.csv", fn_rows_out, FN_FIELDS)
    summary = {"seeds": SEEDS, "tolerance_sec": TOL, "short_gap_sec": SHORT_GAP_SEC,
               "gap_bins": [n for n, _ in GAP_BINS], "per_seed": per_seed, "across_seeds": across,
               "img1600_diagnostics": img_diag}
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: {k: across[m][k] for k in ("held_recall_pooled", "onset_match_rate", "offset_match_rate",
                                                     "median_abs_transition_error_sec", "gap_count",
                                                     "gap_fn_linked_fraction", "fn_events")}
                      for m in MODES}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
