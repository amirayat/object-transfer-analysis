"""EXPERIMENTAL post-processing rules, applied before the transfer rules. No training.

Both are OFF unless switched on in detect_transfer.py. See docs/POST_RULES_EXPERIMENT.md.

1. join_object_names: a new object ID that starts soon after another one ended, close
   to where it ended, is treated as the same object (time and position only).
2. remember_last_holder: while possession is UNKNOWN, keep the last actually seen
   holder for a limited number of frames.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter
from pathlib import Path


def read_object_tracks(entities: Path) -> dict[str, dict]:
    """object_id -> {frames: {frame_index: box}, classes: Counter}"""
    objects: dict[str, dict] = {}
    with entities.open(encoding="utf-8") as handle:
        for line in handle:
            frame = json.loads(line)
            for track in frame["tracks"]:
                if track["class_name"] == "person" or not track.get("object_id"):
                    continue
                o = objects.setdefault(track["object_id"], {"frames": {}, "classes": Counter()})
                b = track["bbox"]
                o["frames"][frame["frame_index"]] = (b["x1"], b["y1"], b["x2"], b["y2"])
                o["classes"][track["class_name"]] += 1
    return objects


def _centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def join_object_names(objects: dict[str, dict], max_gap: int = 24,
                      max_dist: float = 1.5) -> dict[str, str]:
    """Return {object_id: joined_id}; closest pairs are joined first.

    max_gap is in frames; max_dist is in diagonals of the earlier object's last box.
    IDs seen in the same frame are never joined; a bottle never joins a book or cup.
    """
    groups = {oid: {"frames": dict(o["frames"]),
                    "bottle": o["classes"].most_common(1)[0][0] == "bottle",
                    "members": [oid]} for oid, o in objects.items()}
    while True:
        best = None
        for a, first in groups.items():
            end = max(first["frames"])
            for b, second in groups.items():
                start = min(second["frames"])
                gap = start - end
                if a == b or first["bottle"] != second["bottle"] or not 0 < gap <= max_gap:
                    continue
                if first["frames"].keys() & second["frames"].keys():
                    continue
                box = first["frames"][end]
                diagonal = math.hypot(box[2] - box[0], box[3] - box[1]) or 1.0
                dist = math.dist(_centre(box), _centre(second["frames"][start])) / diagonal
                if dist <= max_dist and (best is None or (dist, gap) < best[0]):
                    best = ((dist, gap), a, b)
        if best is None:
            break
        _, a, b = best
        groups[a]["frames"].update(groups[b]["frames"])
        groups[a]["members"] += groups[b]["members"]
        del groups[b]
    return {member: gid for gid, group in groups.items() for member in group["members"]}


def apply_joined_names(frames: list[dict], mapping: dict[str, str]) -> list[dict]:
    """Rename object IDs in possession frames; prefer the record where it was detected."""
    renamed = []
    for frame in frames:
        chosen: dict[str, dict] = {}
        for possession in frame.get("possessions", []):
            oid = mapping.get(possession["object_id"], possession["object_id"])
            if oid not in chosen or possession.get("object_detected"):
                chosen[oid] = dict(possession, object_id=oid)
        renamed.append(dict(frame, possessions=list(chosen.values())))
    return renamed


def remember_last_holder(observations: dict[str, list[dict]],
                         max_frames: int) -> dict[str, list[dict]]:
    """UNKNOWN becomes HELD by the last seen holder for at most max_frames frames."""
    result = copy.deepcopy(observations)
    for timeline in result.values():
        last, seen_at = None, 0
        for i, record in enumerate(timeline):
            if record["status"] == "HELD":
                last, seen_at = record["holder"], i
            elif record["status"] == "UNHELD":
                last = None
            elif last and i - seen_at <= max_frames:
                record["status"], record["holder"] = "HELD", last
    return result
