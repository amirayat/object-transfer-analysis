"""Per-(object, person) frame features for the learned possession estimator.

Input is the identity-resolved entities JSONL (boxes) plus the wrist
observations stored in the rules-mode possession JSONL. Geometry is normalised
by the person's box height, so features do not depend on frame size.

Missing observations are encoded as zeros with explicit visibility flags.
Nothing is interpolated or filled from neighbouring frames.
"""
from __future__ import annotations

import json
import math

import numpy as np

FEATURE_VERSION = "pair-features-v1"
FEATURE_NAMES = (
    "person_visible",
    "object_visible",
    "wrist_visible",
    "wrist_gap_norm",
    "wrist_conf",
    "center_dist_norm",
    "box_iou",
    "object_size_norm",
    "object_dx_norm",
    "object_dy_norm",
    "persons_in_frame_norm",
)
N_FEATURES = len(FEATURE_NAMES)
DEFAULT_MIN_WRIST_CONF = 0.35
MAX_PERSONS_CONTEXT = 5


def _box(bbox):
    return (float(bbox["x1"]), float(bbox["y1"]), float(bbox["x2"]), float(bbox["y2"]))


def read_frame_tracks(entities_path):
    """Return {frame_index: {"persons": {id: box}, "objects": {id: box}}}."""
    frames = {}
    with open(entities_path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            rec = json.loads(line)
            persons, objects = {}, {}
            for track in rec["tracks"]:
                oid = track.get("object_id")
                if not oid:
                    continue
                target = persons if track["class_name"] == "person" else objects
                target[oid] = _box(track["bbox"])
            frames[int(rec["frame_index"])] = {"persons": persons, "objects": objects}
    return frames


def read_wrists(possession_path):
    """Return {frame_index: {person_id: [wrist dict, ...]}} from a possession JSONL."""
    wrists = {}
    with open(possession_path, encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            rec = json.loads(line)
            wrists[int(rec["frame_index"])] = {
                p["person_id"]: p.get("wrists", []) for p in rec.get("persons", [])}
    return wrists


def _gap_to_box(x, y, box):
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - x, 0.0, x - x2), max(y1 - y, 0.0, y - y2))


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def pair_frame_features(obj_box, prev_obj_box, person_box, wrists, n_persons,
                        min_wrist_conf=DEFAULT_MIN_WRIST_CONF):
    """Feature vector (N_FEATURES,) for one object/person pair in one frame."""
    feats = np.zeros(N_FEATURES, dtype=np.float32)
    height = person_box[3] - person_box[1]
    if height <= 0:
        return feats
    feats[0] = 1.0
    feats[10] = min(n_persons / MAX_PERSONS_CONTEXT, 1.0)
    if obj_box is None:
        return feats
    feats[1] = 1.0

    px, py = (person_box[0] + person_box[2]) / 2, (person_box[1] + person_box[3]) / 2
    ox, oy = (obj_box[0] + obj_box[2]) / 2, (obj_box[1] + obj_box[3]) / 2
    feats[5] = min(math.hypot(ox - px, oy - py) / height, 3.0)
    feats[6] = _iou(obj_box, person_box)
    area = max(0.0, obj_box[2] - obj_box[0]) * max(0.0, obj_box[3] - obj_box[1])
    feats[7] = min(math.sqrt(area) / height, 2.0)

    if prev_obj_box is not None:
        pox, poy = (prev_obj_box[0] + prev_obj_box[2]) / 2, (prev_obj_box[1] + prev_obj_box[3]) / 2
        feats[8] = float(np.clip((ox - pox) / height, -1.0, 1.0))
        feats[9] = float(np.clip((oy - poy) / height, -1.0, 1.0))

    usable = [w for w in wrists
              if w.get("confidence") is None or w["confidence"] >= min_wrist_conf]
    if usable:
        best = min(usable, key=lambda w: _gap_to_box(w["x"], w["y"], obj_box))
        feats[2] = 1.0
        feats[3] = min(_gap_to_box(best["x"], best["y"], obj_box) / height, 2.0)
        feats[4] = 1.0 if best.get("confidence") is None else float(best["confidence"])
    return feats


def build_pair_sequences(frames, wrists, min_wrist_conf=DEFAULT_MIN_WRIST_CONF):
    """Return {(object_id, person_id): float32 array (T, N_FEATURES)}.

    Frames must be contiguous from 0. A pair is present for every object and
    person that appears somewhere in the video; per-frame absence is encoded
    by the visibility features, not by dropping rows.
    """
    order = sorted(frames)
    if order != list(range(len(order))):
        raise ValueError("Frame indices must be contiguous from 0 to align sequences")
    n_frames = len(order)
    object_ids = sorted({o for f in frames.values() for o in f["objects"]})
    person_ids = sorted({p for f in frames.values() for p in f["persons"]})
    sequences = {(o, p): np.zeros((n_frames, N_FEATURES), dtype=np.float32)
                 for o in object_ids for p in person_ids}

    for t in range(n_frames):
        frame = frames[t]
        prev = frames[t - 1] if t > 0 else {"objects": {}}
        n_persons = len(frame["persons"])
        for oid in object_ids:
            obj_box = frame["objects"].get(oid)
            prev_box = prev["objects"].get(oid)
            for pid in person_ids:
                person_box = frame["persons"].get(pid)
                if person_box is None:
                    continue
                sequences[(oid, pid)][t] = pair_frame_features(
                    obj_box, prev_box, person_box, wrists.get(t, {}).get(pid, []),
                    n_persons, min_wrist_conf)
    return sequences
