"""Stage-ordered failure attribution for ground-truth transfer events.

A run is a replayed event engine output (see event_trace.py) together with the per-frame
possession records it was built from. classify_fn() explains one missed ground-truth event and
classify_fp() explains one unmatched prediction. Causes are checked in pipeline order (detection,
identity, possession, candidate generation, gates, matching), so the primary cause is the
earliest stage at which the information needed for the match was lost.

The mapping from these stage checks to the 18-cause taxonomy is an interpretive choice documented
in docs/FAILURE_ANALYSIS.md. Thresholds (UNKNOWN_SHARE, the source/target window split) are
analysis choices, not values fitted to any result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

NEG_INF = float("-inf")
POS_INF = float("inf")
UNKNOWN_SHARE = 0.5

# cause key -> (taxonomy number, label, certainty). Certainty: confirmed = read directly from the
# detection flags or the replayed engine trace; probable = inferred from stage evidence;
# unresolved = no check could decide, or the check was not operational.
CAUSES = {
    "player_not_detected": (1, "Player detection failure", "probable"),
    "object_not_detected": (2, "Ball/object detection failure", "confirmed"),
    "object_no_tracked_fragment": (3, "Object tracking failure", "confirmed"),
    "track_fragmentation_split": (4, "Track fragmentation", "confirmed"),
    "identity_unmapped": (5, "Identity-resolution failure", "unresolved"),
    "possession_unknown_dominant": (6, "Incorrect possession classification", "probable"),
    "possession_not_recognised": (6, "Incorrect possession classification", "probable"),
    "event_type_mismatch": (6, "Incorrect possession classification", "probable"),
    "possession_arrives_late": (7, "Delayed possession recognition", "probable"),
    "possession_ends_early": (8, "Premature possession termination", "probable"),
    "interrupted_gap": (9, "Interrupted possession sequence", "confirmed"),
    "spurious_transition": (10, "Spurious possession transition", "probable"),
    "possession_wrong_holder": (11, "Incorrect participant attribution", "probable"),
    "possession_wrong_target": (11, "Incorrect participant attribution", "probable"),
    "participant_misattributed": (11, "Incorrect participant attribution", "probable"),
    "short_possession_run": (12, "Insufficient minimum possession duration", "confirmed"),
    "candidate_not_generated": (13, "Event candidate generation failure", "probable"),
    "gate_rejection": (14, "Event rule rejection", "confirmed"),
    "timing_outside_tolerance": (15, "Event timing mismatch", "confirmed"),
    "event_timing_mismatch": (15, "Event timing mismatch", "confirmed"),
    "greedy_match_conflict": (16, "Event matching failure", "confirmed"),
    "duplicate_prediction": (16, "Event matching failure", "probable"),
    "insufficient_evidence": (18, "Insufficient diagnostic evidence", "unresolved"),
}


@dataclass(frozen=True)
class Obs:
    status: str
    holder: str | None
    detected: bool


@dataclass(frozen=True)
class Frame:
    index: int
    t: float
    persons: frozenset
    poss: dict


@dataclass(frozen=True)
class State:
    tid: str
    t: float
    status: str
    holder: str | None
    detected: bool


@dataclass
class Run:
    frames: list
    events: list
    candidates: list
    unstable: list
    settings: dict

    def __post_init__(self):
        self.event_index = {(e["object_id"], e["start_time_sec"], e["end_time_sec"]): j
                            for j, e in enumerate(self.events)}


def read_frames(path: Path) -> list[Frame]:
    frames = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        poss = {p["object_id"]: Obs(p["status"], p.get("holder_id"), bool(p.get("object_detected")))
                for p in rec.get("possessions", [])}
        persons = frozenset(p["person_id"] for p in rec.get("persons", []))
        frames.append(Frame(int(rec["frame_index"]), float(rec["timestamp_sec"]), persons, poss))
    return frames


def mid(start: float, end: float) -> float:
    return (float(start) + float(end)) / 2


def window_frames(run: Run, t0: float, t1: float, hi_open: bool = False) -> list[Frame]:
    if hi_open:
        return [f for f in run.frames if t0 <= f.t < t1]
    return [f for f in run.frames if t0 <= f.t <= t1]


def object_states(run: Run, fragments: list, t0: float, t1: float, hi_open: bool = False) -> list[State]:
    """Observations of one ground-truth object, restricted to frames inside each tracker fragment."""
    out = []
    for f in window_frames(run, t0, t1, hi_open):
        for tid, lo, hi in fragments:
            if lo <= f.index <= hi and tid in f.poss:
                o = f.poss[tid]
                out.append(State(tid, f.t, o.status, o.holder, o.detected))
    return out


def is_side(state: State, pid) -> bool:
    """A participant side: HELD by pid, or UNHELD when no participant is named (pickup/put-down)."""
    if pid is None:
        return state.status == "UNHELD"
    return state.status == "HELD" and state.holder == pid


def side_tids(states: list[State], pid) -> set[str]:
    return {s.tid for s in states if is_side(s, pid)}


def want_key(pid) -> tuple:
    return ("HELD", pid) if pid is not None else ("UNHELD", None)


def unknown_share(states: list[State]) -> float:
    if not states:
        return 0.0
    return sum(s.status == "UNKNOWN" for s in states) / len(states)


def _cause(key: str, evidence: dict | None = None) -> dict:
    spec, label, certainty = CAUSES[key]
    return {"cause": key, "spec": spec, "label": label, "certainty": certainty,
            "evidence": evidence or {}}


def _report(causes: list[dict]) -> dict:
    if not causes:
        causes = [_cause("insufficient_evidence")]
    seen, unique = set(), []
    for c in causes:
        if c["cause"] not in seen:
            seen.add(c["cause"])
            unique.append(c)
    return {"primary": unique[0], "secondary": unique[1:]}


def _run_key(run_dict: dict) -> tuple:
    return (run_dict["status"], run_dict["holder_id"])


def _candidate_overlaps(c: dict, lo: float, hi: float) -> bool:
    if c.get("start_time_sec") is None:
        return False
    return c["end_time_sec"] >= lo and c["start_time_sec"] <= hi


def _missing_before_cause(states: list[State], pid) -> dict:
    if states and unknown_share(states) >= UNKNOWN_SHARE:
        return _cause("possession_unknown_dominant", {"unknown_share": round(unknown_share(states), 3)})
    if any(s.status == "HELD" and s.holder != pid for s in states):
        return _cause("possession_wrong_holder")
    return _cause("possession_not_recognised", {"states": len(states)})


def _missing_after_cause(run: Run, gt: dict, frags: list, src, tgt, tgt_states: list[State]) -> dict:
    start, end = float(gt["start_sec"]), float(gt["end_sec"])
    W = float(run.settings["max_transition_sec"])
    if src is not None:
        pre = object_states(run, frags, start - W, start, hi_open=True)
        mid_states = object_states(run, frags, start, end)
        if side_tids(pre, src) and not side_tids(mid_states, src):
            return _cause("possession_ends_early")
    arrivals = [s.t for s in object_states(run, frags, NEG_INF, POS_INF) if is_side(s, tgt)]
    if not arrivals:
        return _cause("possession_not_recognised", {"target_state_ever_observed": False})
    if min(arrivals) > end + W:
        return _cause("possession_arrives_late", {"first_target_state_sec": round(min(arrivals), 3)})
    if any(s.status == "HELD" and s.holder != tgt for s in tgt_states):
        return _cause("possession_wrong_target")
    if unknown_share(tgt_states) >= UNKNOWN_SHARE:
        return _cause("possession_unknown_dominant", {"unknown_share": round(unknown_share(tgt_states), 3)})
    return _cause("possession_not_recognised", {"target_states": len(tgt_states)})


def classify_fn(run: Run, gt: dict, persons: dict, objects: dict, pred_to_gt: dict, tol: float) -> dict:
    """Attribute one missed ground-truth event. Returns {'primary': cause, 'secondary': [causes]}."""
    W = float(run.settings["max_transition_sec"])
    start, end = float(gt["start_sec"]), float(gt["end_sec"])
    obj = gt["object_id"]
    src_gt, tgt_gt = gt.get("from_person_id"), gt.get("to_person_id")
    frags = objects.get(obj)
    src = persons.get(src_gt) if src_gt else None
    tgt = persons.get(tgt_gt) if tgt_gt else None

    unmapped = []
    if frags is None:
        unmapped.append("object")
    if src_gt and src is None:
        unmapped.append("source")
    if tgt_gt and tgt is None:
        unmapped.append("target")
    if unmapped:
        return _report([_cause("identity_unmapped", {"unmapped": unmapped})])

    full = (start - W, end + W)
    frag_tids = {tid for tid, _, _ in frags}
    causes: list[dict] = []
    if not frags:
        causes.append(_cause("object_no_tracked_fragment"))
    full_states = object_states(run, frags, *full)
    if frags and not any(s.detected for s in full_states):
        if full_states:
            causes.append(_cause("object_not_detected",
                                 {"basis": "detection_flag_false", "object_states_in_window": len(full_states)}))
        else:
            # No possession record for the object's fragments in the window: the detector gave no
            # evidence either way, so this is weaker than an explicit object_detected=false flag.
            cause = _cause("object_not_detected", {"basis": "no_possession_record", "object_states_in_window": 0})
            cause["certainty"] = "probable"
            causes.append(cause)
    for role, pid_gt, tracker in (("source", src_gt, src), ("target", tgt_gt, tgt)):
        if tracker is not None and not any(tracker in f.persons for f in window_frames(run, *full)):
            causes.append(_cause("player_not_detected", {"role": role, "person": pid_gt}))
    if not frags:
        return _report(causes)

    src_states = object_states(run, frags, start - W, end)
    tgt_states = object_states(run, frags, start, end + W)
    span_ok = side_tids(src_states, src)
    after_ok = side_tids(tgt_states, tgt)
    if span_ok and after_ok and span_ok.isdisjoint(after_ok):
        causes.append(_cause("track_fragmentation_split",
                             {"before_tracks": sorted(span_ok), "after_tracks": sorted(after_ok)}))
        return _report(causes)
    if not span_ok:
        causes.append(_missing_before_cause(src_states, src))
        return _report(causes)
    if not after_ok:
        causes.append(_missing_after_cause(run, gt, frags, src, tgt, tgt_states))
        return _report(causes)

    tids = span_ok & after_ok
    want_b, want_a = want_key(src), want_key(tgt)
    matching = [c for c in run.candidates
                if c["object_id"] in tids and _run_key(c["before"]) == want_b
                and _run_key(c["after"]) == want_a and _candidate_overlaps(c, *full)]
    if matching:
        for c in matching:
            if c["outcome"] == "accepted":
                j = run.event_index[(c["object_id"], c["start_time_sec"], c["end_time_sec"])]
                if run.events[j]["event_type"] != gt["event_type"]:
                    causes.append(_cause("event_type_mismatch", {"predicted_type": run.events[j]["event_type"]}))
                    continue
                if j in pred_to_gt:
                    causes.append(_cause("greedy_match_conflict", {"matched_to_other_gt": pred_to_gt[j]}))
                    continue
                delta = abs(mid(run.events[j]["start_time_sec"], run.events[j]["end_time_sec"]) - mid(start, end))
                if delta > tol:
                    causes.append(_cause("timing_outside_tolerance", {"midpoint_delta_sec": round(delta, 3)}))
                else:
                    causes.append(_cause("insufficient_evidence",
                                         {"note": "unmatched prediction within tolerance; unexpected"}))
        if any(c["outcome"] in ("gap_out_of_range", "cooldown") for c in matching):
            outcomes = sorted({c["outcome"] for c in matching if c["outcome"] in ("gap_out_of_range", "cooldown")})
            causes.append(_cause("gate_rejection", {"outcomes": outcomes}))
        if any(c["outcome"] in ("third_holder_in_gap", "unheld_in_gap") for c in matching):
            causes.append(_cause("interrupted_gap"))
        return _report(causes)

    shorts = [u for u in run.unstable
              if u["object_id"] in frag_tids and (u["status"], u["holder_id"]) in (want_b, want_a)
              and u["end_sec"] >= full[0] and u["start_sec"] <= full[1]]
    if shorts:
        causes.append(_cause("short_possession_run", {"short_runs": len(shorts)}))
        return _report(causes)

    same_part = lambda e: e["from_person_id"] == src and e["to_person_id"] == tgt  # noqa: E731
    near = [e for j, e in enumerate(run.events)
            if e["object_id"] in frag_tids and j not in pred_to_gt
            and e["start_time_sec"] <= full[1] and e["end_time_sec"] >= full[0]]
    if any(e["event_type"] == gt["event_type"] and not same_part(e) for e in near):
        causes.append(_cause("participant_misattributed"))
    if any(e["event_type"] != gt["event_type"] and same_part(e) for e in near):
        causes.append(_cause("event_type_mismatch"))
    if causes:
        return _report(causes)

    if tids:
        causes.append(_cause("candidate_not_generated"))
    return _report(causes)


def _gt_tracker(gt: dict, key: str, persons: dict) -> tuple:
    """(tracker ID or None, mapped flag). A named but unmapped participant is never equal to an unnamed one."""
    name = gt.get(key)
    if not name:
        return None, True
    tracker = persons.get(name)
    return tracker, tracker is not None


def classify_fp(run: Run, j: int, gts: list[dict], persons: dict, objects: dict,
                gt_to_pred: dict, tol: float) -> dict:
    """Attribute one unmatched prediction against ground-truth events on the same tracked object."""
    W = float(run.settings["max_transition_sec"])
    pred = run.events[j]
    gt_objects = [o for o, frs in objects.items() if frs and pred["object_id"] in {t for t, _, _ in frs}]
    pred_mid = mid(pred["start_time_sec"], pred["end_time_sec"])

    def overlaps(g):
        return pred["start_time_sec"] <= float(g["end_sec"]) + W and pred["end_time_sec"] >= float(g["start_sec"]) - W

    def same_part(g):
        src, src_ok = _gt_tracker(g, "from_person_id", persons)
        tgt, tgt_ok = _gt_tracker(g, "to_person_id", persons)
        return src_ok and tgt_ok and src == pred["from_person_id"] and tgt == pred["to_person_id"]

    related = [(i, g) for i, g in enumerate(gts) if g["object_id"] in gt_objects and overlaps(g)]
    same_type_part = [(i, g) for i, g in related if g["event_type"] == pred["event_type"] and same_part(g)]
    if same_type_part:
        i, g = min(same_type_part, key=lambda ig: abs(mid(ig[1]["start_sec"], ig[1]["end_sec"]) - pred_mid))
        delta = abs(mid(g["start_sec"], g["end_sec"]) - pred_mid)
        if i in gt_to_pred:
            return _report([_cause("duplicate_prediction", {"gt_index": i, "gt_matched_to_pred": gt_to_pred[i]})])
        return _report([_cause("event_timing_mismatch", {"gt_index": i, "midpoint_delta_sec": round(delta, 3)})])
    if any(g["event_type"] == pred["event_type"] for _, g in related):
        return _report([_cause("participant_misattributed")])
    if any(same_part(g) for _, g in related):
        return _report([_cause("event_type_mismatch")])
    return _report([_cause("spurious_transition")])
