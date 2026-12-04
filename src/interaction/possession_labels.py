"""Derive frame-level possession supervision from verified GT intervals (development only).

Labels are keyed by annotated (object, person) pairs, not tracker IDs. Tracker
IDs are not linked to annotated people or objects yet, so these labels can only
be used for training after an explicit identity map is provided.

Rules (documented in docs/TCN_EXPERIMENT.md):
  HELD interval (holder H, object O):    frame label 1 for (O, H).
  Same HELD interval, other annotated
  person P != H:                         label 0 for (O, P). Inferred from the
                                         one-holder-per-interval semantics, not
                                         from absence of an annotation. Flagged.
  UNHELD interval (explicit annotation): label 0 for every annotated person of O.
                                         This is an explicit GT statement, not an
                                         inference from absence of a HELD label.
  UNKNOWN interval:                      masked (-1) for every person of O.
  No interval covering the frame:        masked (-1). Nothing is inferred.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

HELD, NOT_HELD, MASKED = 1, 0, -1
SOURCE_VERIFIED_HELD = "verified_held"
SOURCE_INFERRED_NOT_HELD = "inferred_exclusive_holder"
SOURCE_VERIFIED_UNHELD = "verified_unheld"
SOURCE_UNKNOWN = "masked_unknown_interval"
SOURCE_UNCOVERED = "masked_no_interval"
SOURCE_VERIFIED_NOT_HELD = "verified_not_held"
SOURCE_UNVERIFIED_IDENTITY = "masked_unverified_identity"
SOURCE_UNTRACKED_OBJECT = "masked_untracked_object"
SOURCE_UNTRACKED_PERSON = "masked_untracked_person"
SOURCE_NO_FRAGMENT = "masked_no_verified_fragment"
SOURCE_SHARED_HOLDING = "masked_shared_holding"
SOURCE_OBJECT_UNKNOWN_VS_HELD = "masked_object_unknown_vs_held"
SOURCE_OBJECT_UNHELD_VS_HELD = "masked_object_unheld_vs_held"


@dataclass(frozen=True)
class FrameLabel:
    frame_index: int
    object_id: str
    person_id: str
    label: int
    source: str


def load_annotation(path):
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def _check_intervals(intervals):
    by_object = {}
    for iv in intervals:
        by_object.setdefault(iv["object_id"], []).append(iv)
    for oid, items in by_object.items():
        items.sort(key=lambda iv: iv["start_sec"])
        for a, b in zip(items, items[1:]):
            if b["start_sec"] < a["end_sec"]:
                raise ValueError(f"Overlapping intervals for {oid}: {a} / {b}")


def derive_frame_labels(annotation, timestamps):
    """Return a list of FrameLabel for every (frame, object, person) in the annotation.

    timestamps: {frame_index: timestamp_sec} from the entities JSONL.
    """
    intervals = annotation["possession_intervals"]
    _check_intervals(intervals)
    people = [p["person_id"] for p in annotation["people"]]
    objects = [o["object_id"] for o in annotation["objects"]]
    labels = []
    for t in sorted(timestamps):
        ts = timestamps[t]
        for oid in objects:
            hit = next((iv for iv in intervals if iv["object_id"] == oid
                        and iv["start_sec"] <= ts < iv["end_sec"]), None)
            for pid in people:
                if hit is None:
                    labels.append(FrameLabel(t, oid, pid, MASKED, SOURCE_UNCOVERED))
                elif hit["status"] == "HELD" and pid == hit["holder_id"]:
                    labels.append(FrameLabel(t, oid, pid, HELD, SOURCE_VERIFIED_HELD))
                elif hit["status"] == "HELD":
                    labels.append(FrameLabel(t, oid, pid, NOT_HELD, SOURCE_INFERRED_NOT_HELD))
                elif hit["status"] == "UNHELD":
                    labels.append(FrameLabel(t, oid, pid, NOT_HELD, SOURCE_VERIFIED_UNHELD))
                else:
                    labels.append(FrameLabel(t, oid, pid, MASKED, SOURCE_UNKNOWN))
    return labels


OUTCOME_OK, OUTCOME_FLAG, OUTCOME_REJECT = "ok", "flag", "reject"


def classify_overlap(a, b):
    """Return (outcome, reason) for two intervals on the same object that overlap in time.

    outcome is OUTCOME_OK, OUTCOME_FLAG (saved, the overlap is masked for training)
    or OUTCOME_REJECT. Precedence between conflicting labels is never applied.
    """
    scopes = (a["scope"], b["scope"])
    if scopes == ("object", "object"):
        return OUTCOME_REJECT, "two object-level intervals overlap"
    if "object" in scopes:
        obj = a if a["scope"] == "object" else b
        pair = b if obj is a else a
        key = (obj["status"], pair["status"])
        if key in (("UNHELD", "NOT_HELD"), ("UNKNOWN", "NOT_HELD")):
            return OUTCOME_OK, ""
        if key == ("UNHELD", "HELD"):
            return OUTCOME_REJECT, f"contradiction: object UNHELD overlaps HELD for {pair['person_id']}"
        if key == ("UNKNOWN", "HELD"):
            return OUTCOME_FLAG, f"object UNKNOWN overlaps HELD for {pair['person_id']}"
        return OUTCOME_REJECT, (f"object {obj['status']} overlaps pair {pair['status']} for "
                                f"{pair['person_id']}: no defined meaning")
    if a["person_id"] == b["person_id"]:
        return OUTCOME_REJECT, f"overlapping intervals for {a['person_id']}"
    if a["status"] == "HELD" and b["status"] == "HELD":
        return OUTCOME_FLAG, f"shared holding: {a['person_id']} and {b['person_id']} both HELD"
    return OUTCOME_OK, ""


def _overlaps(a, b):
    return a["start_sec"] < b["end_sec"] and b["start_sec"] < a["end_sec"]


def overlap_flags(intervals):
    """Human-readable review flags for overlaps that are saved but need review."""
    flags = []
    for i, a in enumerate(intervals):
        for b in intervals[i + 1:]:
            if a["object_id"] != b["object_id"] or not _overlaps(a, b):
                continue
            outcome, reason = classify_overlap(a, b)
            if outcome == OUTCOME_FLAG:
                lo = max(a["start_sec"], b["start_sec"])
                hi = min(a["end_sec"], b["end_sec"])
                flags.append(f"{a['object_id']}: {reason} ({lo}-{hi}s, masked)")
    return flags


def _interval_label(frame, oid, pid, covering):
    """Label one (frame, object, person) from the intervals covering it. No precedence is applied.

    Pair intervals describe one person. Object intervals describe the object's
    overall holder state. A label is NOT_HELD only from an explicit statement.
    """
    def masked(source):
        return FrameLabel(frame, oid, pid, MASKED, source)

    pair = next((iv for iv in covering if iv["scope"] == "pair" and iv["person_id"] == pid), None)
    obj = next((iv for iv in covering if iv["scope"] == "object"), None)
    if pair is None:
        if obj is None:
            return masked(SOURCE_UNCOVERED)
        if obj["status"] == "UNHELD":
            return FrameLabel(frame, oid, pid, NOT_HELD, SOURCE_VERIFIED_UNHELD)
        return masked(SOURCE_UNKNOWN)
    if pair["status"] == "NOT_HELD":
        return FrameLabel(frame, oid, pid, NOT_HELD, SOURCE_VERIFIED_NOT_HELD)
    if pair["status"] == "UNKNOWN":
        return masked(SOURCE_UNKNOWN)
    if obj is not None and obj["status"] == "UNHELD":
        return masked(SOURCE_OBJECT_UNHELD_VS_HELD)
    if obj is not None and obj["status"] == "UNKNOWN":
        return masked(SOURCE_OBJECT_UNKNOWN_VS_HELD)
    if any(iv["scope"] == "pair" and iv["status"] == "HELD" and iv["person_id"] != pid
           for iv in covering):
        return masked(SOURCE_SHARED_HOLDING)
    return FrameLabel(frame, oid, pid, HELD, SOURCE_VERIFIED_HELD)


def _verified_label(frame, ts, oid, pid, intervals, fragments, person_tid, present):
    def masked(source):
        return FrameLabel(frame, oid, pid, MASKED, source)

    if fragments is None or person_tid is None:
        return masked(SOURCE_UNVERIFIED_IDENTITY)
    obj_tid = next((tid for tid, lo, hi in fragments if lo <= frame <= hi), None)
    if obj_tid is None:
        return masked(SOURCE_NO_FRAGMENT)
    if obj_tid not in present:
        return masked(SOURCE_UNTRACKED_OBJECT)
    if person_tid not in present:
        return masked(SOURCE_UNTRACKED_PERSON)
    covering = [iv for iv in intervals
                if iv["object_id"] == oid and iv["start_sec"] <= ts < iv["end_sec"]]
    return _interval_label(frame, oid, pid, covering)


def derive_verified_labels(intervals, people, objects, person_tracks, object_fragments, observed, timestamps):
    """Frame labels for reviewer-verified intervals, keyed by GT (object, person) pairs.

    Pair intervals may overlap across people. A label is produced only when both
    identities are verified and both tracks are observed in that frame. Nothing
    is inferred: a person without a pair interval is masked, not NOT_HELD.

    person_tracks: {person_id: tracker person ID, or None if unverified}
    object_fragments: {object_id: [(tracker object ID, first_frame, last_frame)], or None if unverified}
    observed: {frame_index: set of tracker IDs present in that frame}
    timestamps: {frame_index: timestamp_sec}
    """
    labels = []
    for t in sorted(timestamps):
        ts = timestamps[t]
        present = observed.get(t, set())
        for oid in objects:
            fragments = object_fragments.get(oid)
            for pid in people:
                labels.append(_verified_label(t, ts, oid, pid, intervals, fragments,
                                              person_tracks.get(pid), present))
    return labels


def supervised_examples(labels):
    """Only labels that may enter a supervised loss: HELD or NOT_HELD, never MASKED."""
    return [lab for lab in labels if lab.label != MASKED]


def summarize(labels):
    counts = {}
    for lab in labels:
        counts[lab.source] = counts.get(lab.source, 0) + 1
    return counts
