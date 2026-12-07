"""Per-object transfer timelines for one live session.

Everything here is read from saved outputs: the history JSON (possession intervals and events),
the per-frame possession file (why an object is UNKNOWN) and the events JSON. No event is generated
or inferred. The functions are pure apart from reading those files, so the tests can call them directly.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REASON_LABELS = {
    "object_not_detected": "tracking gap: object not detected",
    "ambiguous_two_people": "ambiguous: two people near the object",
}


def reason_label(reason):
    return REASON_LABELS.get(reason, (reason or "unspecified").replace("_", " "))


def unknown_reasons(possession_path):
    """Return {object_id: {frame_index: reason}} for every frame where an object is UNKNOWN."""
    reasons = {}
    with Path(possession_path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for poss in row["possessions"]:
                if poss["status"] == "UNKNOWN":
                    reasons.setdefault(poss["object_id"], {})[row["frame_index"]] = poss["reason"]
    return reasons


def dominant_reason(frame_reasons, first_frame, last_frame):
    """Return the most common UNKNOWN reason inside an interval."""
    counts = Counter(frame_reasons[f] for f in range(first_frame, last_frame + 1) if f in frame_reasons)
    return counts.most_common(1)[0][0] if counts else None


def build_object_timelines(history_doc, events_doc, possession_path):
    """Return {object_id: {class_name, segments, events}} in history order.

    Segments are the history possession intervals. Each UNKNOWN segment carries the reason that
    dominates its frames. Events are the saved HANDOVER events for that object, unchanged.
    """
    reasons = unknown_reasons(possession_path)
    timelines = {}
    for obj in history_doc["objects"]:
        object_id = obj["object_id"]
        segments = []
        for iv in obj["possession_intervals"]:
            reason = None
            if iv["status"] == "UNKNOWN":
                reason = dominant_reason(reasons.get(object_id, {}), iv["first_frame"], iv["last_frame"])
            segments.append({"status": iv["status"], "holder_id": iv["holder_id"],
                             "start_sec": iv["start_sec"], "end_sec": iv["end_sec"],
                             "frames": iv["last_frame"] - iv["first_frame"] + 1, "reason": reason})
        timelines[object_id] = {
            "class_name": obj.get("class_name"),
            "segments": segments,
            "events": [e for e in events_doc["events"] if e["object_id"] == object_id],
        }
    return timelines


def chronology(timeline):
    """Return HELD, UNKNOWN and HANDOVER rows for one object, sorted by start time."""
    rows = []
    for seg in timeline["segments"]:
        if seg["status"] == "HELD":
            rows.append({"start_sec": seg["start_sec"], "end_sec": seg["end_sec"], "type": "HELD",
                         "who": seg["holder_id"], "id": "", "detail": f"{seg['frames']} frames"})
        else:
            rows.append({"start_sec": seg["start_sec"], "end_sec": seg["end_sec"], "type": "UNKNOWN",
                         "who": "-", "id": "", "detail": reason_label(seg["reason"])})
    for ev in timeline["events"]:
        rows.append({"start_sec": ev["start_time_sec"], "end_sec": ev["end_time_sec"],
                     "type": ev["event_type"],
                     "who": f"{ev['from_person_id']} → {ev['to_person_id']}",
                     "id": ev["event_id"],
                     "detail": f"score {ev['confidence']:.2f}, {ev['validation_status']}"})
    order = {"HELD": 0, "UNKNOWN": 1, "HANDOVER": 2}
    return sorted(rows, key=lambda r: (r["start_sec"], order.get(r["type"], 3)))


def draw_timeline(object_id, timeline, show_unknown=True):
    """Return a Matplotlib figure: one lane per person holding the object, plus an UNKNOWN lane."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    segments = timeline["segments"]
    unknown = [s for s in segments if s["status"] != "HELD"]
    holders = {s["holder_id"] for s in segments if s["status"] == "HELD"}
    for ev in timeline["events"]:
        holders |= {ev["from_person_id"], ev["to_person_id"]}
    holders = sorted(h for h in holders if h)
    lanes = holders + (["UNKNOWN"] if show_unknown and unknown else [])
    lane_y = {name: len(lanes) - 1 - i for i, name in enumerate(lanes)}
    colors = plt.get_cmap("tab10")
    holder_color = {h: colors(i % 10) for i, h in enumerate(holders)}

    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.7 * max(len(lanes), 1)))
    for seg in segments:
        if seg["status"] == "HELD":
            width = max(seg["end_sec"] - seg["start_sec"], 0.03)
            ax.barh(lane_y[seg["holder_id"]], width, left=seg["start_sec"], height=0.6,
                    color=holder_color[seg["holder_id"]], edgecolor="white")
        elif show_unknown:
            hatch = "//" if seg["reason"] == "object_not_detected" else None
            face = "#fdd0a2" if seg["reason"] == "ambiguous_two_people" else "#e0e0e0"
            width = max(seg["end_sec"] - seg["start_sec"], 0.03)
            ax.barh(lane_y["UNKNOWN"], width, left=seg["start_sec"], height=0.6, color=face,
                    edgecolor="#636363", hatch=hatch, linewidth=0.6)

    for ev in timeline["events"]:
        y_from = lane_y.get(ev["from_person_id"], lane_y.get(ev["to_person_id"]))
        y_to = lane_y.get(ev["to_person_id"], y_from)
        style = "-" if ev["validation_status"] == "SUPPORTED" else "--"
        ax.annotate("", xy=(ev["end_time_sec"], y_to), xytext=(ev["start_time_sec"], y_from),
                    arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "#d62728", "linestyle": style})
        mid = (ev["start_time_sec"] + ev["end_time_sec"]) / 2
        ax.text(mid, (y_from + y_to) / 2 + 0.38, f"{ev['event_id']} · {ev['confidence']:.2f}",
                ha="center", fontsize=8, color="#7f0000")

    ax.set_yticks(list(lane_y.values()))
    ax.set_yticklabels(list(lane_y.keys()))
    ax.set_ylim(-0.6, max(len(lanes), 1) - 0.4)
    max_t = max([s["end_sec"] for s in segments] or [1.0])
    ax.set_xlim(0, max_t + 0.1)
    ax.set_xlabel("time (s)")
    ax.set_title(f"{object_id} ({timeline['class_name']}): chronological possession")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    handles = [Line2D([0], [0], color="#d62728", lw=2, label="HANDOVER, SUPPORTED"),
               Line2D([0], [0], color="#d62728", lw=2, linestyle="--", label="HANDOVER, PROVISIONAL")]
    if show_unknown and unknown:
        handles += [Patch(facecolor="#e0e0e0", edgecolor="#636363", hatch="//", label="UNKNOWN: not detected"),
                    Patch(facecolor="#fdd0a2", edgecolor="#636363", label="UNKNOWN: ambiguous")]
    ax.legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return fig
