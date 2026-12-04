"""Read-only replay of the temporal transfer engine that records every candidate transition.

The replay reuses observation and segmentation code from detect_transfer.py. It re-implements
only the candidate-pair gate loop so that each candidate can be attributed to the gate that
accepted or rejected it. It must reproduce the saved *_events.json exactly; verify_replay()
checks events and diagnostics, and the analysis refuses to run when the check fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detect_transfer import get_observations, load_frames, make_segments  # noqa: E402

SETTING_KEYS = ("min_held_frames", "min_unheld_frames", "bridge_unknown_frames",
                "max_transition_sec", "cooldown_sec")
OUTCOMES = ("accepted", "same_holder_resumed", "gap_out_of_range", "third_holder_in_gap",
            "unheld_in_gap", "cooldown")
# Outcomes counted as "ignored_long_or_ambiguous_transitions" by the detector.
IGNORED_OUTCOMES = {"gap_out_of_range", "third_holder_in_gap", "unheld_in_gap"}


def is_stable(segment: dict, settings: dict) -> bool:
    status = segment["key"][0]
    return ((status == "HELD" and segment["observed"] >= settings["min_held_frames"])
            or (status == "UNHELD" and segment["observed"] >= settings["min_unheld_frames"]))


def _run(timeline: list[dict], segment: dict) -> dict:
    return {"status": segment["key"][0], "holder_id": segment["key"][1],
            "start_sec": round(timeline[segment["start"]]["time"], 3),
            "end_sec": round(timeline[segment["end"]]["time"], 3),
            "observed_frames": segment["observed"]}


def trace_object(object_id: str, timeline: list[dict], settings: dict, video_id: str) -> dict:
    segments = make_segments(timeline, settings["bridge_unknown_frames"])
    stable_idx = [i for i, s in enumerate(segments) if is_stable(s, settings)]
    stable_set = set(stable_idx)
    events: list[dict] = []
    candidates: list[dict] = []
    last_event_by_kind: dict[tuple, float] = {}
    ignored = 0

    for a_pos, b_pos in zip(stable_idx, stable_idx[1:]):
        before, after = segments[a_pos], segments[b_pos]
        cand = {"object_id": object_id, "before": _run(timeline, before),
                "after": _run(timeline, after),
                "intervening": [_run(timeline, s) for s in segments[a_pos + 1:b_pos]],
                "gap_sec": None, "event_type": None, "source": None, "target": None,
                "outcome": None, "start_time_sec": None, "end_time_sec": None}
        if before["key"] == after["key"]:
            cand["outcome"] = "same_holder_resumed"
            candidates.append(cand)
            continue

        status_a, holder_a = before["key"]
        status_b, holder_b = after["key"]
        start_rec = timeline[before["end"]]
        end_rec = timeline[after["start"]]
        dt = end_rec["time"] - start_rec["time"]
        interval = timeline[before["end"] + 1:after["start"]]
        cand["gap_sec"] = round(dt, 3)
        cand["start_time_sec"] = round(start_rec["time"], 3)
        cand["end_time_sec"] = round(end_rec["time"], 3)

        if dt < 0 or dt > settings["max_transition_sec"]:
            cand["outcome"] = "gap_out_of_range"
            ignored += 1
            candidates.append(cand)
            continue
        if any(r["status"] == "HELD" and r["holder"] not in {holder_a, holder_b} for r in interval):
            cand["outcome"] = "third_holder_in_gap"
            ignored += 1
            candidates.append(cand)
            continue

        if status_a == "HELD" and status_b == "HELD" and holder_a != holder_b:
            if any(r["status"] == "UNHELD" for r in interval):
                cand["outcome"] = "unheld_in_gap"
                ignored += 1
                candidates.append(cand)
                continue
            event_type, source, target = "HANDOVER", holder_a, holder_b
        elif status_a == "UNHELD" and status_b == "HELD":
            event_type, source, target = "PICKUP", None, holder_b
        elif status_a == "HELD" and status_b == "UNHELD":
            event_type, source, target = "PUT_DOWN", holder_a, None
        else:
            cand["outcome"] = "not_a_transition"
            candidates.append(cand)
            continue
        cand.update(event_type=event_type, source=source, target=target)

        dedup_key = (event_type, source, target)
        if end_rec["time"] - last_event_by_kind.get(dedup_key, -1e9) < settings["cooldown_sec"]:
            cand["outcome"] = "cooldown"
            candidates.append(cand)
            continue

        neighborhood = timeline[max(0, before["end"] - 2):min(len(timeline), after["start"] + 3)]
        both_near = any(r["reason"] == "ambiguous_two_people" for r in neighborhood)
        explicit_cue = any(r["direct_cue"] for r in neighborhood)
        score = min(0.95, 0.55 + (0.10 if before["observed"] >= 10 else 0)
                    + (0.10 if after["observed"] >= 10 else 0)
                    + (0.05 if both_near else 0) + (0.10 if explicit_cue else 0))
        events.append({
            "event_id": "",
            "video_id": video_id,
            "object_id": object_id,
            "event_type": event_type,
            "from_person_id": source,
            "to_person_id": target,
            "start_time_sec": round(start_rec["time"], 3),
            "end_time_sec": round(end_rec["time"], 3),
            "confidence": round(score, 3),
            "validation_status": "SUPPORTED" if explicit_cue else "PROVISIONAL",
            "review_required": True,
            "evidence": {
                "stable_before_frames": before["observed"],
                "stable_after_frames": after["observed"],
                "transition_gap_sec": round(dt, 3),
                "two_people_near_object": both_near,
                "direct_transfer_evidence": explicit_cue,
                "method": "temporal_rules",
            },
        })
        cand["outcome"] = "accepted"
        candidates.append(cand)
        last_event_by_kind[dedup_key] = end_rec["time"]

    held_counts = {}
    for r in timeline:
        if r["status"] == "HELD":
            held_counts[r["holder"]] = held_counts.get(r["holder"], 0) + 1
    unstable = [dict(_run(timeline, s), object_id=object_id,
                     reason="short_" + s["key"][0].lower())
                for i, s in enumerate(segments)
                if i not in stable_set]
    diagnostic = {
        "held_frame_counts": dict(sorted(held_counts.items())),
        "unknown_frames": sum(r["status"] == "UNKNOWN" for r in timeline),
        "stable_held_runs": [
            {"holder_id": segments[i]["key"][1],
             "from_sec": round(timeline[segments[i]["start"]]["time"], 3),
             "to_sec": round(timeline[segments[i]["end"]]["time"], 3),
             "held_observations": segments[i]["observed"]}
            for i in stable_idx if segments[i]["key"][0] == "HELD"
        ],
        "ignored_long_or_ambiguous_transitions": ignored,
    }
    return {"events": events, "candidates": candidates, "unstable_segments": unstable,
            "diagnostic": diagnostic}


def trace_events(video_id: str, objects: dict[str, list[dict]], settings: dict) -> dict:
    """Same ordering and event IDs as detect_transfer.build_events."""
    events, candidates, unstable, diagnostics = [], [], [], {}
    for object_id, timeline in objects.items():
        result = trace_object(object_id, timeline, settings, video_id)
        events.extend(result["events"])
        candidates.extend(result["candidates"])
        unstable.extend(result["unstable_segments"])
        diagnostics[object_id] = result["diagnostic"]
    events.sort(key=lambda e: (e["end_time_sec"], e["object_id"], e["event_type"]))
    for i, event in enumerate(events, 1):
        event["event_id"] = f"event_{i:03d}"
    return {"video_id": video_id, "settings": dict(settings), "events": events,
            "diagnostics": diagnostics, "candidates": candidates, "unstable_segments": unstable}


def replay_possession(possession_path: Path, settings: dict) -> dict:
    video_id, frames = load_frames(possession_path)
    return trace_events(video_id, get_observations(frames), settings)


def verify_replay(possession_path: Path, events_json_path: Path) -> list[str]:
    """Return a list of mismatches between the replay and the saved detector output (empty = exact)."""
    saved = json.loads(events_json_path.read_text(encoding="utf-8"))
    settings = {k: saved["settings"][k] for k in SETTING_KEYS}
    replay = replay_possession(possession_path, settings)
    problems = []
    if replay["events"] != saved["events"]:
        problems.append(f"events differ: replay={len(replay['events'])} saved={len(saved['events'])}")
    for object_id, saved_diag in saved["diagnostics"].items():
        mine = replay["diagnostics"].get(object_id)
        if mine != saved_diag:
            problems.append(f"diagnostics differ for {object_id}")
    return problems
