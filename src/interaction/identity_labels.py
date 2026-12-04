"""Align verified GT possession labels to tracker IDs through a dev identity map.

Development recordings only. The identity map is a separate, versioned evaluation
key (config/identity_verification/dev_identity_map.json). It is never read by
Config A (config/identity_maps/ is a different path) and never changes tracking.

A tracker (object, person) pair gets a label only on frames where:
  * the tracker object is a fragment mapped to a GT object, and that fragment's
    frame range covers the frame, and
  * the tracker person is mapped to a GT person.
Frames outside those ranges have no entry, so the trainer treats them as masked.
Nothing is ever converted to NOT_HELD by absence of an annotation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from possession_labels import (
    MASKED,
    SOURCE_UNTRACKED_OBJECT,
    SOURCE_UNTRACKED_PERSON,
    derive_frame_labels,
)

SCHEMA = "dev-identity-map-v1"


def load_identity_map(path):
    with open(path, encoding="utf-8") as source:
        data = json.load(source)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected identity map schema: {data.get('schema')}")
    for video_id, entry in data["videos"].items():
        _validate_entry(video_id, entry)
    return data


def _frame_bounds(frames):
    lo, hi = frames
    return int(lo), (math.inf if hi is None else int(hi))


def _validate_entry(video_id, entry):
    persons = list(entry["person_map"].values())
    if len(set(persons)) != len(persons):
        raise ValueError(f"{video_id}: two GT persons map to one tracker person")
    used = {}
    for gt_obj, fragments in entry["object_map"].items():
        spans = []
        for frag in fragments:
            lo, hi = _frame_bounds(frag["frames"])
            if lo > hi:
                raise ValueError(f"{video_id}: empty frame range for {frag['tracker_object_id']}")
            tid = frag["tracker_object_id"]
            if tid in used and used[tid] != gt_obj:
                raise ValueError(f"{video_id}: {tid} mapped to both {used[tid]} and {gt_obj}")
            used[tid] = gt_obj
            spans.append((lo, hi, tid))
        spans.sort()
        for (_, a_hi, a_id), (b_lo, _, b_id) in zip(spans, spans[1:]):
            if b_lo <= a_hi:
                raise ValueError(f"{video_id}: fragments {a_id} and {b_id} overlap for {gt_obj}")


def tracker_object_ids(entry):
    return sorted({f["tracker_object_id"] for frags in entry["object_map"].values() for f in frags})


def aligned_labels(annotation, entry, timestamps, tracked_object_ids, tracked_person_ids, observed=None):
    """Return {(tracker_object_id, tracker_person_id): {frame: (label, source)}}.

    Raises if a mapped tracker ID does not exist in the entities file, so a
    stale or wrong map cannot silently produce empty labels.

    observed: optional {frame_index: set of tracker IDs present}. When given, a
    frame where the mapped object or person track is absent is masked, never
    NOT_HELD. The default (None) keeps the original frozen behaviour.
    """
    missing_objects = [t for t in tracker_object_ids(entry) if t not in tracked_object_ids]
    if missing_objects:
        raise ValueError(f"Mapped tracker objects absent from entities: {missing_objects}")
    missing_persons = [p for p in entry["person_map"].values() if p not in tracked_person_ids]
    if missing_persons:
        raise ValueError(f"Mapped tracker persons absent from entities: {missing_persons}")

    annotated_people = {p["person_id"] for p in annotation["people"]}
    annotated_objects = {o["object_id"] for o in annotation["objects"]}
    unknown_people = set(entry["person_map"]) - annotated_people
    unknown_objects = set(entry["object_map"]) - annotated_objects
    if unknown_people or unknown_objects:
        raise ValueError(f"Map refers to unannotated IDs: {sorted(unknown_people | unknown_objects)}")

    index = {(fl.frame_index, fl.object_id, fl.person_id): fl
             for fl in derive_frame_labels(annotation, timestamps)}
    labels = {}
    for gt_obj, fragments in entry["object_map"].items():
        for frag in fragments:
            lo, hi = _frame_bounds(frag["frames"])
            for gt_person, tr_person in entry["person_map"].items():
                cell = labels.setdefault((frag["tracker_object_id"], tr_person), {})
                for frame in timestamps:
                    if lo <= frame <= hi:
                        if observed is not None:
                            present = observed.get(frame, set())
                            if frag["tracker_object_id"] not in present:
                                cell[frame] = (MASKED, SOURCE_UNTRACKED_OBJECT)
                                continue
                            if tr_person not in present:
                                cell[frame] = (MASKED, SOURCE_UNTRACKED_PERSON)
                                continue
                        fl = index[(frame, gt_obj, gt_person)]
                        cell[frame] = (fl.label, fl.source)
    return labels


def summarize_alignment(labels):
    counts = {}
    for cells in labels.values():
        for label, source in cells.values():
            counts[source] = counts.get(source, 0) + 1
    return counts


def default_map_path(root: Path) -> Path:
    return root / "config" / "identity_verification" / "dev_identity_map.json"
