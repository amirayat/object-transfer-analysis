"""Diagnostics for one live session, built from replayed possession data only.

Ground truth is never used here. The replay reports why candidate handovers were accepted or
rejected by the frozen temporal gates. It does not report false positives or false negatives,
because an uploaded clip has no annotations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRANSFER_DIR = ROOT / "src" / "transfer"
if str(TRANSFER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFER_DIR))

from event_trace import SETTING_KEYS, replay_possession, verify_replay  # noqa: E402


def load_settings(events_json_path):
    saved = json.loads(Path(events_json_path).read_text(encoding="utf-8"))
    return {key: saved["settings"][key] for key in SETTING_KEYS}


def rejection_reason(cand, settings):
    """State the rule that rejected a candidate, with the numbers it was compared against."""
    outcome = cand["outcome"]
    if outcome == "same_holder_resumed":
        return "Same person holds the object before and after the gap, so it is not a transfer."
    if outcome == "gap_out_of_range":
        return (f"Gap of {cand['gap_sec']:.3f} s is outside the allowed range "
                f"(0 to max_transition_sec = {settings['max_transition_sec']} s).")
    if outcome == "third_holder_in_gap":
        return "A different person was observed holding the object during the gap."
    if outcome == "unheld_in_gap":
        return "An UNHELD interval lies inside the gap, so the rule treats it as put-down plus pickup."
    if outcome == "cooldown":
        return (f"The same event type between the same people occurred within "
                f"cooldown_sec = {settings['cooldown_sec']} s.")
    if outcome == "not_a_transition":
        return "Adjacent stable states do not form a HELD/UNHELD transition."
    return outcome


def replay_candidates(possession_path, events_json_path):
    """Replay the saved possession data and return (candidates, unstable_segments, settings)."""
    settings = load_settings(events_json_path)
    replay = replay_possession(Path(possession_path), settings)
    return replay["candidates"], replay["unstable_segments"], settings


def rejected_candidates(possession_path, events_json_path):
    """Return one row per candidate transition that the gates did not accept, with the exact reason."""
    candidates, _, settings = replay_candidates(possession_path, events_json_path)
    rows = []
    for cand in candidates:
        if cand["outcome"] == "accepted":
            continue
        rows.append({
            "object_id": cand["object_id"],
            "outcome": cand["outcome"],
            "from_holder": cand["before"]["holder_id"],
            "to_holder": cand["after"]["holder_id"],
            "before_end_sec": cand["before"]["end_sec"],
            "after_start_sec": cand["after"]["start_sec"],
            "gap_sec": cand["gap_sec"],
            "reason": rejection_reason(cand, settings),
        })
    return rows


def short_segments(possession_path, events_json_path):
    """Return HELD segments that were too short to count as stable possession."""
    _, unstable, _ = replay_candidates(possession_path, events_json_path)
    return [
        {"object_id": seg["object_id"], "holder_id": seg["holder_id"], "start_sec": seg["start_sec"],
         "end_sec": seg["end_sec"], "observed_frames": seg["observed_frames"]}
        for seg in unstable if seg["status"] == "HELD"
    ]


def replay_consistency(possession_path, events_json_path):
    """Return replay mismatches against the saved detector output. An empty list means an exact replay."""
    return verify_replay(Path(possession_path), Path(events_json_path))


def outcome_counts(rows):
    counts = {}
    for row in rows:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    return dict(sorted(counts.items()))
