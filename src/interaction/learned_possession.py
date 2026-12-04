"""Learned (tcn) and fused (hybrid) possession records in the rules-mode schema.

Upstream tracks, poses and wrists come from the rules-mode possession JSONL.
This module only replaces the holder decision for objects that are detected.
The output keeps the same fields that detect_transfer.py and build_history.py
read, so event matching is unchanged across modes.

Modes:
  tcn     holder score = TCN holding probability.
  hybrid  holder score = alpha * TCN probability + (1 - alpha) * geometric score,
          where geometric score = max(0, 1 - relative_gap) from the rules candidate.

Missing checkpoints or incompatible schemas raise an error. There is no silent
fallback to rules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from temporal_features import build_pair_sequences, read_frame_tracks, read_wrists
from tcn_possession import predict_pair_probabilities, load_checkpoint

LEARNED_MODES = ("tcn", "hybrid")
DEFAULT_THRESHOLD = 0.5
DEFAULT_AMBIGUITY_MARGIN = 0.25
DEFAULT_HYBRID_ALPHA = 0.5
REASON_BY_MODE = {"tcn": "tcn_holder_probability", "hybrid": "hybrid_holder_score"}


def decide_holder(scores, threshold=DEFAULT_THRESHOLD, margin=DEFAULT_AMBIGUITY_MARGIN,
                  reason="holder_score"):
    """Return (holder_id, status, reason) from {person_id: score}."""
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    if not ranked or ranked[0][1] < threshold:
        return None, "UNKNOWN", "no_holder_above_threshold"
    if len(ranked) > 1 and ranked[1][1] >= threshold and ranked[0][1] - ranked[1][1] < margin:
        return None, "UNKNOWN", "ambiguous_two_people"
    return ranked[0][0], "HELD", reason


def build_record(rules_record, frame_persons, object_probs, mode, threshold, margin, alpha):
    """Return the learned possession record for one object in one frame."""
    if not rules_record.get("object_detected"):
        return rules_record
    rel_gap = {c["person_id"]: c["relative_gap"]
               for c in rules_record.get("candidates", []) if "relative_gap" in c}
    wrist_gap = {c["person_id"]: c.get("wrist_gap_px") for c in rules_record.get("candidates", [])}

    candidates, scores = [], {}
    for pid in sorted(frame_persons):
        if pid not in object_probs:
            continue
        tcn_prob = float(object_probs[pid])
        cand = {"person_id": pid, "tcn_prob": round(tcn_prob, 4)}
        if mode == "hybrid":
            geo = max(0.0, 1.0 - rel_gap[pid]) if pid in rel_gap else 0.0
            score = alpha * tcn_prob + (1.0 - alpha) * geo
            cand["geometric_score"] = round(geo, 4)
        else:
            score = tcn_prob
        cand["score"] = round(score, 4)
        if pid in wrist_gap:
            cand["wrist_gap_px"] = wrist_gap[pid]
        if pid in rel_gap:
            cand["relative_gap"] = rel_gap[pid]
        candidates.append(cand)
        scores[pid] = score

    holder, status, reason = decide_holder(scores, threshold, margin, REASON_BY_MODE[mode])
    candidates.sort(key=lambda c: (-c["score"], c["person_id"]))
    return {"object_id": rules_record["object_id"], "holder_id": holder,
            "class_name": rules_record.get("class_name"), "status": status,
            "confidence": None, "object_detected": True, "reason": reason,
            "candidates": candidates, "evidence_source": mode}


def write_learned_possession(entities_path, rules_path, output_path, mode, checkpoint_path,
                             threshold=DEFAULT_THRESHOLD, margin=DEFAULT_AMBIGUITY_MARGIN,
                             alpha=DEFAULT_HYBRID_ALPHA):
    """Write a tcn or hybrid possession JSONL and return a summary dict."""
    if mode not in LEARNED_MODES:
        raise ValueError(f"mode must be one of {LEARNED_MODES}; rules output comes from "
                         "estimate_possession.py")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("hybrid alpha must lie in [0, 1]")
    model, _ = load_checkpoint(checkpoint_path)

    frames = read_frame_tracks(entities_path)
    timestamps = read_timestamps(entities_path)
    with open(rules_path, encoding="utf-8") as src:
        rules_rows = [json.loads(line) for line in src if line.strip()]
    if len(rules_rows) != len(frames):
        raise ValueError(f"Frame count mismatch: entities={len(frames)} rules={len(rules_rows)}")

    sequences = build_pair_sequences(frames, read_wrists(rules_path))
    probs = predict_pair_probabilities(model, sequences)

    held_frames = 0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as dst:
        for row in rules_rows:
            t = int(row["frame_index"])
            if t not in frames:
                raise ValueError(f"Frame {t} missing from entities JSONL")
            if abs(float(row["timestamp_sec"]) - timestamps[t]) > 1e-6:
                raise ValueError(f"Timestamp mismatch at frame {t}")
            records = []
            for rec in row["possessions"]:
                oid = rec["object_id"]
                object_probs = {pid: arr[t] for (o, pid), arr in probs.items() if o == oid}
                new = build_record(rec, frames[t]["persons"], object_probs, mode,
                                   threshold, margin, alpha)
                held_frames += int(new["status"] == "HELD")
                records.append(new)
            out = dict(row)
            out["possessions"] = records
            out["provisional"] = True
            dst.write(json.dumps(out) + "\n")
    return {"mode": mode, "frames": len(rules_rows), "pairs": len(probs),
            "held_object_frames": held_frames, "output": str(output_path)}


def read_timestamps(entities_path):
    """Return {frame_index: timestamp_sec} from the entities JSONL."""
    table = {}
    with open(entities_path, encoding="utf-8") as src:
        for line in src:
            if line.strip():
                rec = json.loads(line)
                table[int(rec["frame_index"])] = float(rec["timestamp_sec"])
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entities", type=Path, required=True, help="Identity-resolved entities JSONL")
    p.add_argument("--possession", type=Path, required=True,
                   help="Rules-mode possession JSONL (source of wrists and geometric candidates)")
    p.add_argument("--mode", choices=LEARNED_MODES, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="Trained TCN checkpoint (.pt)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--ambiguity-margin", type=float, default=DEFAULT_AMBIGUITY_MARGIN)
    p.add_argument("--hybrid-alpha", type=float, default=DEFAULT_HYBRID_ALPHA)
    args = p.parse_args()
    summary = write_learned_possession(args.entities, args.possession, args.output, args.mode,
                                       args.checkpoint, args.threshold, args.ambiguity_margin,
                                       args.hybrid_alpha)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
