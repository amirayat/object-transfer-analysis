"""Persistence, validation and identity resolution for manual development verification.

Each development recording has one record at data/verified_annotations/<video_id>.json.
The original ground truth in data/annotations/ and the proposed identity map in
config/identity_verification/ are read only and never written here.

A proposed identity is not verified. Only a reviewer action of "confirmed" or
"corrected" makes an identity usable. A missing decision is never evidence of NOT_HELD.
"""
from __future__ import annotations

import copy
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from possession_labels import (
    HELD,
    MASKED,
    NOT_HELD,
    OUTCOME_REJECT,
    classify_overlap,
    derive_verified_labels,
    overlap_flags,
)

SCHEMA = "dev-verified-annotations-v1"
READINESS_SCHEMA = "dev-training-readiness-v1"
PAIR_STATUSES = ("HELD", "NOT_HELD", "UNKNOWN")
OBJECT_STATUSES = ("UNHELD", "UNKNOWN")
IDENTITY_ACTIONS = ("confirmed", "corrected", "uncertain")
VERIFIED_ACTIONS = ("confirmed", "corrected")
GT_STATES = ("accepted", "rejected", "pending")
SOURCE_ACCEPTED = "accepted_original_gt"
SOURCE_MANUAL = "manual_verification"
STATUS_NOT_TRACKED = "reviewed_not_tracked"
MISSING_OBJECT_TRACK = "MISSING_OBJECT_TRACK"
ELIGIBILITY_SCHEMA = "eligibility-decisions-v1"
ELIGIBILITY_FILE = "eligibility_decisions.json"
ELIGIBLE, NOT_ELIGIBLE = "eligible", "not_eligible"
EVENT_TOLERANCE_SEC = 0.5


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_verified_dir(root):
    return Path(root) / "data" / "verified_annotations"


def empty_record(video_id):
    return {
        "schema": SCHEMA,
        "video_id": video_id,
        "identity": {"persons": {}, "objects": {}},
        "intervals": [],
        "rejected_original_keys": [],
        "review_complete": None,
        "updated_at": None,
    }


def load_record(verified_dir, video_id):
    path = Path(verified_dir) / f"{video_id}.json"
    if not path.exists():
        return empty_record(video_id)
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or record.get("video_id") != video_id:
        raise ValueError(f"{path} is not a {SCHEMA} record for {video_id}")
    return record


def save_record(verified_dir, record, entities):
    """Validate the full record against the recording's tracked IDs, then write atomically."""
    validate_intervals(record["intervals"])
    validate_identity(record["identity"], entities["tracked_persons"],
                      entities["tracked_objects"], entities["max_frame"])
    record["updated_at"] = utc_now()
    path = Path(verified_dir) / f"{record['video_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def validate_intervals(intervals):
    """Reject malformed intervals and overlaps that have no defined meaning.

    Flagged overlaps (see possession_labels.overlap_flags) are saved and masked.
    """
    for iv in intervals:
        scope, status = iv.get("scope"), iv.get("status")
        if not iv.get("object_id"):
            raise ValueError("an interval has no object")
        if scope == "pair":
            if status not in PAIR_STATUSES or not iv.get("person_id"):
                raise ValueError(f"{iv['object_id']}: {status} needs a person and one of {PAIR_STATUSES}")
        elif scope == "object":
            if status not in OBJECT_STATUSES or iv.get("person_id"):
                raise ValueError(f"{iv['object_id']}: object-level intervals take {OBJECT_STATUSES} and no person")
        else:
            raise ValueError(f"unknown interval scope {scope!r}")
        start, end = float(iv["start_sec"]), float(iv["end_sec"])
        if not 0 <= start < end:
            raise ValueError(f"{iv['object_id']}: start must be >= 0 and before end")
    for i, a in enumerate(intervals):
        for b in intervals[i + 1:]:
            if a["object_id"] != b["object_id"] or not _overlaps(a, b):
                continue
            outcome, reason = classify_overlap(a, b)
            if outcome == OUTCOME_REJECT:
                raise ValueError(f"{a['object_id']}: {reason}")


def _overlaps(a, b):
    return a["start_sec"] < b["end_sec"] and b["start_sec"] < a["end_sec"]


def validate_identity(identity, tracked_persons, tracked_objects, max_frame):
    persons_seen = {}
    for gt, rec in identity["persons"].items():
        tid = rec["tracker_person_id"]
        if tid is None:
            continue
        if tid not in tracked_persons:
            raise ValueError(f"{gt}: {tid} is not a tracked person in this recording")
        if tid in persons_seen:
            raise ValueError(f"{tid} is assigned to both {persons_seen[tid]} and {gt}")
        persons_seen[tid] = gt
    objects_seen = {}
    for gt, rec in identity["objects"].items():
        spans = []
        for frag in rec["fragments"]:
            tid = frag["tracker_object_id"]
            lo, hi = int(frag["first_frame"]), int(frag["last_frame"])
            if tid not in tracked_objects:
                raise ValueError(f"{gt}: {tid} is not a tracked object in this recording")
            if not 0 <= lo <= hi <= max_frame:
                raise ValueError(f"{gt}: frames {lo}-{hi} are outside 0-{max_frame}")
            if objects_seen.setdefault(tid, gt) != gt:
                raise ValueError(f"{tid} is assigned to both {objects_seen[tid]} and {gt}")
            spans.append((lo, hi, tid))
        spans.sort()
        for (_, a_hi, a_id), (b_lo, _, b_id) in zip(spans, spans[1:]):
            if b_lo <= a_hi:
                raise ValueError(f"{gt}: fragments {a_id} and {b_id} overlap in time")


def _resolve_bounds(frames, max_frame):
    lo, hi = frames
    return int(lo), (max_frame if hi is None else int(hi))


def effective_identity(entry, record, annotation, max_frame):
    """Combine the proposed map entry with saved reviewer decisions.

    Entries without a reviewer decision keep action "proposed" and are not verified.
    """
    proposed_persons = entry["person_map"]
    proposed_objects = entry["object_map"]
    persons = {}
    for person in annotation["people"]:
        gt = person["person_id"]
        saved = record["identity"]["persons"].get(gt)
        if saved:
            persons[gt] = {"action": saved["action"], "tracker_person_id": saved["tracker_person_id"],
                           "proposed_tracker_person_id": saved["proposed_tracker_person_id"]}
        else:
            tid = proposed_persons.get(gt)
            persons[gt] = {"action": "proposed", "tracker_person_id": tid, "proposed_tracker_person_id": tid}
    objects = {}
    for obj in annotation["objects"]:
        gt = obj["object_id"]
        proposed = []
        for frag in proposed_objects.get(gt, []):
            lo, hi = _resolve_bounds(frag["frames"], max_frame)
            proposed.append({"tracker_object_id": frag["tracker_object_id"],
                             "first_frame": lo, "last_frame": hi})
        saved = record["identity"]["objects"].get(gt)
        if saved:
            objects[gt] = {"action": saved["action"], "fragments": saved["fragments"],
                           "proposed_fragments": proposed}
        else:
            objects[gt] = {"action": "proposed", "fragments": proposed, "proposed_fragments": proposed}
    return {"persons": persons, "objects": objects}


def unverified_identities(effective):
    """Names of GT persons and objects whose identity has no confirmed or corrected decision."""
    names = [f"person {gt}" for gt, e in effective["persons"].items() if e["action"] not in VERIFIED_ACTIONS]
    names += [f"object {gt}" for gt, e in effective["objects"].items() if e["action"] not in VERIFIED_ACTIONS]
    return names


def set_identity_decision(record, kind, gt, action, proposed, value=None, reviewer=""):
    """Store one reviewer decision for a GT person ("persons") or GT object ("objects").

    confirmed takes the proposed value. corrected takes value, the reviewer's choice.
    uncertain keeps value, or the proposed candidate, but stays unverified.
    """
    if action not in IDENTITY_ACTIONS:
        raise ValueError(f"unknown identity action {action!r}")
    if kind == "persons":
        if action == "confirmed":
            chosen = proposed
        elif action == "corrected":
            chosen = value
        else:
            chosen = value if value is not None else proposed
        if action != "uncertain" and not chosen:
            raise ValueError(f"{gt}: {action} needs a tracked person")
        record["identity"]["persons"][gt] = {"action": action, "tracker_person_id": chosen,
                                             "proposed_tracker_person_id": proposed,
                                             "reviewer": reviewer, "decided_at": utc_now()}
    elif kind == "objects":
        if action == "confirmed":
            chosen = proposed
        elif action == "corrected":
            chosen = value
        else:
            chosen = value if value is not None else proposed
        if chosen is None:
            raise ValueError(f"{gt}: {action} needs a fragment list")
        record["identity"]["objects"][gt] = {"action": action, "fragments": chosen,
                                             "proposed_fragments": proposed,
                                             "reviewer": reviewer, "decided_at": utc_now()}
    else:
        raise ValueError(f"unknown identity kind {kind!r}")


def clear_identity_decision(record, kind, gt):
    """Return one identity to the unverified proposed state."""
    record["identity"][kind].pop(gt, None)


def original_key(interval):
    return "|".join(str(interval.get(k)) for k in ("object_id", "holder_id", "status", "start_sec", "end_sec"))


def is_convertible(original):
    """True when an original GT interval maps onto a verified pair or object-level label."""
    holder, status = original.get("holder_id"), original["status"]
    if status in ("HELD", "NOT_HELD"):
        return bool(holder)
    return status in OBJECT_STATUSES and not holder


def gt_decisions(annotation, record):
    """Return (original interval, key, state).

    State is accepted, rejected or pending. It is masked when the original interval
    cannot be represented as a verified label. Masked intervals are never NOT_HELD.
    """
    accepted = {iv["original_key"] for iv in record["intervals"] if iv.get("original_key")}
    rejected = set(record["rejected_original_keys"])
    states = []
    for interval in annotation["possession_intervals"]:
        key = original_key(interval)
        if not is_convertible(interval):
            state = "masked"
        else:
            state = "accepted" if key in accepted else "rejected" if key in rejected else "pending"
        states.append((interval, key, state))
    return states


def interval_from_original(original, interval_id, reviewer):
    """Copy one original GT interval into the verified layer, without changing its meaning."""
    if not is_convertible(original):
        raise ValueError(f"{original['object_id']}: cannot accept {original['status']} "
                         f"with holder {original.get('holder_id')}")
    holder, status = original.get("holder_id"), original["status"]
    scope, person = ("pair", holder) if holder else ("object", None)
    return {
        "interval_id": interval_id,
        "scope": scope,
        "object_id": original["object_id"],
        "person_id": person,
        "status": status,
        "start_sec": float(original["start_sec"]),
        "end_sec": float(original["end_sec"]),
        "source": SOURCE_ACCEPTED,
        "original_key": original_key(original),
        "note": "",
        "reviewer": reviewer,
        "created_at": utc_now(),
    }


def next_interval_id(record):
    numbers = [int(iv["interval_id"].split("-")[1]) for iv in record["intervals"]]
    return f"int-{max(numbers, default=0) + 1:03d}"


def add_interval(record, scope, object_id, person_id, status, start_sec, end_sec, note, reviewer):
    interval = {
        "interval_id": next_interval_id(record),
        "scope": scope,
        "object_id": object_id,
        "person_id": person_id,
        "status": status,
        "start_sec": float(start_sec),
        "end_sec": float(end_sec),
        "source": SOURCE_MANUAL,
        "original_key": None,
        "note": note,
        "reviewer": reviewer,
        "created_at": utc_now(),
    }
    validate_intervals(record["intervals"] + [interval])
    record["intervals"].append(interval)
    return interval


def delete_interval(record, interval_id):
    kept = [iv for iv in record["intervals"] if iv["interval_id"] != interval_id]
    if len(kept) == len(record["intervals"]):
        raise KeyError(interval_id)
    record["intervals"] = kept


def set_gt_state(record, original, state, reviewer):
    """Accept, reject or reset one original GT interval. The original annotation is never edited."""
    if state not in GT_STATES:
        raise ValueError(f"unknown GT state {state!r}")
    key = original_key(original)
    record["intervals"] = [iv for iv in record["intervals"] if iv.get("original_key") != key]
    record["rejected_original_keys"] = [k for k in record["rejected_original_keys"] if k != key]
    if state == "accepted":
        record["intervals"].append(interval_from_original(original, next_interval_id(record), reviewer))
    elif state == "rejected":
        record["rejected_original_keys"].append(key)


def apply_change(verified_dir, video_id, entities, change):
    """Apply one reviewer action to a copy of the record and save only if validation passes."""
    working = copy.deepcopy(load_record(verified_dir, video_id))
    change(working)
    save_record(verified_dir, working, entities)
    return working


def recording_entities(rows):
    """Tracked IDs, frame timestamps and per-frame track presence from a recording's entities rows."""
    persons, objects, timestamps, observed = set(), set(), {}, {}
    for frame, row in rows.items():
        timestamps[frame] = row["timestamp_sec"]
        observed[frame] = set()
        for track in row["tracks"]:
            oid = track.get("object_id")
            if oid is None:
                continue
            observed[frame].add(oid)
            (persons if track["class_name"] == "person" else objects).add(oid)
    return {"tracked_persons": persons, "tracked_objects": objects,
            "max_frame": max(rows) if rows else 0, "timestamps": timestamps, "observed": observed}


def verified_frame_labels(record, annotation, map_entry, entities):
    """Frame-level possession labels for the verified record, using only reviewer-verified identities."""
    effective = effective_identity(map_entry, record, annotation, entities["max_frame"])
    persons = {gt: e["tracker_person_id"] if e["action"] in VERIFIED_ACTIONS else None
               for gt, e in effective["persons"].items()}
    objects = {gt: [(f["tracker_object_id"], f["first_frame"], f["last_frame"]) for f in e["fragments"]]
               if e["action"] in VERIFIED_ACTIONS else None
               for gt, e in effective["objects"].items()}
    return derive_verified_labels(
        record["intervals"], [p["person_id"] for p in annotation["people"]],
        [o["object_id"] for o in annotation["objects"]], persons, objects,
        entities["observed"], entities["timestamps"])


def load_eligibility(verified_dir):
    """Versioned reviewer decisions on recording training eligibility, keyed by video ID.

    A decision supersedes only the map's training_eligible flag. Every other readiness check still applies.
    """
    path = Path(verified_dir) / ELIGIBILITY_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != ELIGIBILITY_SCHEMA:
        raise ValueError(f"{path}: expected schema {ELIGIBILITY_SCHEMA!r}")
    decisions = data.get("decisions", {})
    for video_id, decision in decisions.items():
        if decision.get("decision") not in (ELIGIBLE, NOT_ELIGIBLE):
            raise ValueError(f"{path}: {video_id} decision must be {ELIGIBLE!r} or {NOT_ELIGIBLE!r}")
    return decisions


def training_eligibility(map_entry, decision):
    """The map flag and the reviewer decision side by side. A decision, when present, sets the effective value."""
    map_value = bool(map_entry.get("training_eligible", False))
    if decision is None:
        return {"map": map_value, "effective": map_value, "source": "map", "decision": None}
    return {"map": map_value, "effective": decision["decision"] == ELIGIBLE,
            "source": "eligibility_decision", "decision": decision}


def event_annotation_for(verified_dir, video_id, decision, default):
    """Annotation whose HANDOVER events the readiness audit checks.

    A decision may name a reviewed annotation version, relative to verified_dir. Possession
    intervals are always read from the protected GT, so this only changes the event check.
    """
    version = decision.get("event_annotation_version") if decision else None
    if not version:
        return default
    path = (Path(verified_dir) / version).resolve()
    annotation = json.loads(path.read_text(encoding="utf-8"))
    if annotation.get("video_id") != video_id:
        raise ValueError(f"{path}: video_id {annotation.get('video_id')!r} does not match {video_id!r}")
    return annotation


def usable_object_frames(effective, entities):
    """Per GT object: verified fragment frames in which the fragment's tracker ID is observed.

    Unverified objects count zero. Fragment bounds are inclusive, as in verified_frame_labels.
    """
    counts = {}
    for gt, obj in effective["objects"].items():
        fragments = obj["fragments"] if obj["action"] in VERIFIED_ACTIONS else []
        counts[gt] = sum(
            1 for frag in fragments
            for fr in range(frag["first_frame"], frag["last_frame"] + 1)
            if frag["tracker_object_id"] in entities["observed"].get(fr, ())
        )
    return counts


def object_tracking_status(obj, usable):
    """Display status for one GT object. A verified object with no usable frames is not tracked.

    The saved decision is not changed. This is a derived reading of it.
    """
    if obj["action"] in VERIFIED_ACTIONS and usable == 0:
        return STATUS_NOT_TRACKED
    return obj["action"]


def _uncovered_held_flags(annotation, effective, timestamps):
    flags = []
    for iv in annotation["possession_intervals"]:
        if iv["status"] != "HELD":
            continue
        covered = set()
        for frag in effective["objects"].get(iv["object_id"], {}).get("fragments", []):
            covered.update(range(frag["first_frame"], frag["last_frame"] + 1))
        frames = [fr for fr, ts in timestamps.items() if iv["start_sec"] <= ts < iv["end_sec"]]
        missing = [fr for fr in frames if fr not in covered]
        if missing:
            flags.append(f"GT HELD {iv['object_id']} {iv['start_sec']}-{iv['end_sec']}s: "
                         f"{len(missing)} frame(s) not covered by tracked fragments")
    return flags


def review_flags(map_entry, annotation, effective, pending_count, timestamps, usable, eligibility):
    flags = []
    if not eligibility["effective"]:
        flags.append("map: training_eligible is false" if eligibility["source"] == "map"
                     else "eligibility decision: recording is not training-eligible")
    if map_entry.get("assignment_ambiguous"):
        flags.append("map: identity assignment is ambiguous")
    flags += [f"identity not verified: {name}" for name in unverified_identities(effective)]
    for obj in annotation["objects"]:
        gt = obj["object_id"]
        fragments = effective["objects"][gt]["fragments"]
        if not fragments:
            flags.append(f"no tracked fragment for {gt}")
        elif usable[gt] == 0:
            flags.append(f"{gt} fragments are never observed by the tracker")
        elif len(fragments) > 1:
            flags.append(f"{gt} has {len(fragments)} track fragments")
    if pending_count:
        flags.append(f"{pending_count} original GT interval(s) pending review")
    flags += _uncovered_held_flags(annotation, effective, timestamps)
    return flags


def _near(a, b):
    return abs(a - b) <= EVENT_TOLERANCE_SEC + 1e-9


def event_consistency(annotation, last_timestamp):
    """Check HANDOVER events against the GT possession timeline.

    Informational only: events are not training inputs, so this does not change readiness.
    """
    held = [iv for iv in annotation["possession_intervals"] if iv["status"] == "HELD"]
    handovers = [ev for ev in annotation.get("events", []) if ev["event_type"] == "HANDOVER"]
    issues = []
    for ev in handovers:
        label = f"{ev['from_person_id']}->{ev['to_person_id']} {ev['start_sec']}-{ev['end_sec']}s"
        if not 0 <= ev["start_sec"] < ev["end_sec"] <= last_timestamp + EVENT_TOLERANCE_SEC:
            issues.append(f"{label}: outside the tracked timeline")
        giver = [iv for iv in held if iv["object_id"] == ev["object_id"] and iv["holder_id"] == ev["from_person_id"]]
        receiver = [iv for iv in held if iv["object_id"] == ev["object_id"] and iv["holder_id"] == ev["to_person_id"]]
        if not any(_near(iv["end_sec"], ev["start_sec"]) for iv in giver):
            issues.append(f"{label}: no giver HELD interval ends within {EVENT_TOLERANCE_SEC} s of the event start")
        if not any(_near(iv["start_sec"], ev["end_sec"]) for iv in receiver):
            issues.append(f"{label}: no receiver HELD interval starts within {EVENT_TOLERANCE_SEC} s of the event end")
    return {"consistent": not issues, "handover_events": len(handovers),
            "tolerance_sec": EVENT_TOLERANCE_SEC, "issues": issues}


def _readiness_reasons(eligibility, unverified, frames, usable):
    """Training eligibility. Identity review completion is reported separately.

    A recording needs usable frames of at least one class. It does not need both classes itself,
    because the classes are pooled across recordings during training.
    """
    reasons = []
    if unverified:
        reasons.append("identity not fully verified")
    if not any(usable.values()):
        reasons.append(MISSING_OBJECT_TRACK)
    if not eligibility["effective"]:
        reasons.append("map marks recording training-ineligible" if eligibility["source"] == "map"
                       else "eligibility decision marks recording training-ineligible")
    if not frames[HELD] and not frames[NOT_HELD]:
        reasons.append("no usable supervised frame")
    return reasons


def recording_summary(map_entry, annotation, record, entities, decision=None, event_annotation=None):
    effective = effective_identity(map_entry, record, annotation, entities["max_frame"])
    decisions = gt_decisions(annotation, record)
    states = Counter(state for _, _, state in decisions)
    usable = usable_object_frames(effective, entities)
    eligibility = training_eligibility(map_entry, decision)
    flags = review_flags(map_entry, annotation, effective, states["pending"], entities["timestamps"], usable,
                         eligibility)
    flags += overlap_flags(record["intervals"])
    held = [iv for iv in record["intervals"] if iv["scope"] == "pair" and iv["status"] == "HELD"]
    negative = [iv for iv in record["intervals"]
                if (iv["scope"] == "pair" and iv["status"] == "NOT_HELD")
                or (iv["scope"] == "object" and iv["status"] == "UNHELD")]
    frames = Counter(lab.label for lab in verified_frame_labels(record, annotation, map_entry, entities))
    unverified = unverified_identities(effective)
    reasons = _readiness_reasons(eligibility, unverified, frames, usable)
    event_source = event_annotation or annotation
    consistency = event_consistency(event_source, max(entities["timestamps"].values(), default=0.0))
    consistency["annotation_source"] = "eligibility_decision" if event_annotation else "protected_gt"
    seconds = Counter()
    for iv in record["intervals"]:
        seconds[(iv["object_id"], iv["status"])] += iv["end_sec"] - iv["start_sec"]
    return {
        "identity_verified": not unverified,
        "unverified_identities": unverified,
        "training_eligibility": eligibility,
        "event_consistency": consistency,
        "object_tracking": {
            gt: {"action": obj["action"], "usable_frames": usable[gt],
                 "status": object_tracking_status(obj, usable[gt])}
            for gt, obj in effective["objects"].items()
        },
        "usable_training_frames": {"positive": frames[HELD], "negative": frames[NOT_HELD],
                                   "masked": frames[MASKED]},
        "gt_intervals": {state: states[state] for state in GT_STATES + ("masked",)},
        "verified_intervals": len(record["intervals"]),
        "verified_held_intervals": len(held),
        "verified_negative_intervals": len(negative),
        "verified_seconds": {f"{obj}|{status}": round(sec, 3) for (obj, status), sec in sorted(seconds.items())},
        "review_flags": flags,
        "training_ready": not reasons,
        "readiness_reasons": reasons,
    }


def build_readiness_report(map_videos, annotations, records, entities_by_video, eligibility=None,
                           event_annotations=None):
    """Summarise verified data sufficiency per recording. This is not a model evaluation.

    eligibility maps video IDs to decisions from load_eligibility; absent IDs use the map flag.
    event_annotations maps video IDs to reviewed annotation versions from event_annotation_for.
    """
    eligibility = eligibility or {}
    event_annotations = event_annotations or {}
    recordings = {
        video_id: recording_summary(map_videos[video_id], annotations[video_id],
                                    records[video_id], entities_by_video[video_id],
                                    eligibility.get(video_id), event_annotations.get(video_id))
        for video_id in sorted(map_videos)
    }
    return {
        "schema": READINESS_SCHEMA,
        "generated_at": utc_now(),
        "note": ("Data-sufficiency audit of reviewer-verified annotations for development recordings. "
                 "It does not train, fit or evaluate any model. Missing or pending labels are never NOT_HELD. "
                 "Training eligibility is the map flag unless a versioned eligibility decision supersedes it."),
        "training_ready_recordings": [v for v, r in recordings.items() if r["training_ready"]],
        "recordings": recordings,
    }


def write_readiness_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)

