from detect_transfer import build_events

PARAMS = dict(min_held_frames=5, min_unheld_frames=5, bridge_unknown_frames=2,
              max_transition_sec=1.2, cooldown_sec=0.6)


def timeline(*runs):
    """runs: (status, holder, n_frames). Frames are 0.1 s apart."""
    records, idx = [], 0
    for status, holder, n in runs:
        for _ in range(n):
            records.append({"frame_index": idx, "time": round(idx * 0.1, 3),
                            "status": status, "holder": holder, "reason": None,
                            "direct_cue": False})
            idx += 1
    return records


def events_for(*runs, **overrides):
    params = {**PARAMS, **overrides}
    events, _ = build_events("TEST", {"object_001": timeline(*runs)}, **params)
    return [(e["event_type"], e["from_person_id"], e["to_person_id"]) for e in events]


def test_held_by_a_then_b_is_handover():
    assert events_for(("HELD", "person_A", 10), ("HELD", "person_B", 10)) == [
        ("HANDOVER", "person_A", "person_B")]


def test_unheld_then_held_is_pickup():
    assert events_for(("UNHELD", None, 10), ("HELD", "person_B", 10)) == [
        ("PICKUP", None, "person_B")]


def test_held_then_unheld_is_put_down():
    assert events_for(("HELD", "person_A", 10), ("UNHELD", None, 10)) == [
        ("PUT_DOWN", "person_A", None)]


def test_third_person_in_transition_rejects_handover():
    assert events_for(("HELD", "person_A", 10), ("HELD", "person_C", 2),
                      ("HELD", "person_B", 10)) == []


def test_unheld_in_transition_rejects_handover():
    assert events_for(("HELD", "person_A", 10), ("UNHELD", None, 3),
                      ("HELD", "person_B", 10)) == []


def test_transition_longer_than_limit_is_rejected():
    assert events_for(("HELD", "person_A", 10), ("UNKNOWN", None, 30),
                      ("HELD", "person_B", 10)) == []


def test_repeated_handover_inside_cooldown_is_suppressed():
    runs = (("HELD", "person_A", 10), ("HELD", "person_B", 10), ("HELD", "person_A", 10),
            ("HELD", "person_B", 10))
    assert events_for(*runs, cooldown_sec=2.5) == [
        ("HANDOVER", "person_A", "person_B"), ("HANDOVER", "person_B", "person_A")]
    assert len(events_for(*runs, cooldown_sec=0.6)) == 3
