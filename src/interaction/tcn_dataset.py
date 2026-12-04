"""Person-object pair datasets for the TCN pilot, built only from reviewer-verified labels.

Each pair is a tracker-ID pair (object_tracker_id, person_tracker_id) observed in one recording.
Features come from temporal_features.build_pair_sequences, the same extractor used at inference.
Targets come from verified GT-keyed labels mapped to tracker IDs. Unsupervised frames stay MASKED.
"""

from __future__ import annotations

import numpy as np

from possession_labels import HELD, MASKED, NOT_HELD

SOURCE_TRACKER_COLLISION = "masked_tracker_collision"


def fragment_tracker_at(fragments, frame):
    """Tracker object ID of the verified fragment covering a frame, or None."""
    return next((tid for tid, lo, hi in fragments if lo <= frame <= hi), None)


def pair_targets(labels, object_fragments, person_tracks, n_frames):
    """Map GT-keyed frame labels to tracker-pair targets.

    Returns (targets, source_counts): targets is {(object_tracker_id, person_tracker_id): int8 array (T,)}
    with HELD=1, NOT_HELD=0 and MASKED=-1. Two supervised labels that land on the same tracker pair and
    frame with different values are masked, not resolved. Missing or untracked frames stay MASKED.
    """
    targets, source_counts = {}, {}
    values = {}
    collisions = set()
    for lab in labels:
        if lab.label == MASKED:
            source_counts[lab.source] = source_counts.get(lab.source, 0) + 1
            continue
        obj_tid = fragment_tracker_at(object_fragments[lab.object_id], lab.frame_index)
        person_tid = person_tracks[lab.person_id]
        if obj_tid is None or person_tid is None:
            raise ValueError(f"supervised label without verified identity at frame {lab.frame_index}")
        cell = ((obj_tid, person_tid), lab.frame_index)
        if cell in values and values[cell] != lab.label:
            collisions.add(cell)
        values.setdefault(cell, lab.label)
        targets.setdefault(cell[0], np.full(n_frames, MASKED, dtype=np.int8))
        targets[cell[0]][lab.frame_index] = values[cell]
    for cell in collisions:
        targets[cell[0]][cell[1]] = MASKED
        source_counts[SOURCE_TRACKER_COLLISION] = source_counts.get(SOURCE_TRACKER_COLLISION, 0) + 1
    return targets, source_counts


def supervised_counts(targets):
    """Positive, negative and masked frame counts across all tracker pairs."""
    pos = sum(int(np.sum(y == HELD)) for y in targets.values())
    neg = sum(int(np.sum(y == NOT_HELD)) for y in targets.values())
    masked = sum(int(np.sum(y == MASKED)) for y in targets.values())
    return {"positive": pos, "negative": neg, "masked": masked}


def class_weights(targets):
    """Per-recording class-balanced weights (T) for each pair.

    Within a recording, positives and negatives each receive the same total weight. A recording with
    only one supervised class gets weight 1 per frame. Each recording's loss is then a weighted mean,
    so recordings with many frames cannot dominate.
    """
    counts = supervised_counts(targets)
    n_sup = counts["positive"] + counts["negative"]
    if n_sup == 0:
        return {}
    classes_present = int(counts["positive"] > 0) + int(counts["negative"] > 0)
    weight_of = {}
    for value, n in ((HELD, counts["positive"]), (NOT_HELD, counts["negative"])):
        if n > 0:
            weight_of[value] = n_sup / (classes_present * n)
    return weight_of


def build_weight_array(targets, weight_of):
    """Per-pair (T,) float32 weights: 0 for masked frames, class-balanced weight otherwise."""
    out = {}
    for key, y in targets.items():
        w = np.zeros(y.shape, dtype=np.float32)
        for value, weight in weight_of.items():
            w[y == value] = weight
        out[key] = w
    return out


def build_recording_dataset(video_id, labels, object_fragments, person_tracks, sequences, n_frames):
    """Assemble features, targets and weights for one recording.

    sequences: {(object_tracker_id, person_tracker_id): float32 (T, F)} from build_pair_sequences.
    Every target key must have a feature sequence; otherwise the labels and features disagree.
    """
    targets, source_counts = pair_targets(labels, object_fragments, person_tracks, n_frames)
    missing = [key for key in targets if key not in sequences]
    if missing:
        raise ValueError(f"{video_id}: labelled tracker pairs without features: {missing[:3]}")
    weight_of = class_weights(targets)
    weights = build_weight_array(targets, weight_of)
    pairs = []
    for key in sorted(targets):
        y = targets[key]
        pairs.append({
            "object_tracker_id": key[0],
            "person_tracker_id": key[1],
            "x": np.ascontiguousarray(sequences[key].T, dtype=np.float32),
            "y": y,
            "w": weights[key],
        })
    return {
        "video_id": video_id,
        "n_frames": n_frames,
        "pairs": pairs,
        "class_weight": {int(k): float(v) for k, v in weight_of.items()},
        "counts": supervised_counts(targets),
        "masked_by_source": source_counts,
    }
