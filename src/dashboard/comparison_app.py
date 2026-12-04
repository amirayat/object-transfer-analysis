"""Streamlit comparison of rules, TCN and hybrid possession on identical recordings.

Run with:  .venv/bin/streamlit run src/dashboard/comparison_app.py

Five modes are shown: rules (A), TCN v1 and v2 (B1, B2), and hybrid v1 and v2 (C1, C2).
All panels are driven by one frame slider, so playback is synchronised by construction.
Learned modes are shown as unavailable unless a valid run exists; they are never simulated.
Per-recording frames come from one representative v2 seed, and the metric tables report
the aggregate over seeds 0-4.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comparison_data as data  # noqa: E402
from frame_overlay import draw_overlay, read_frame  # noqa: E402


@st.cache_data(show_spinner=False)
def load_run(mode, video_id):
    """Load one mode's possession rows, or None when the mode is unavailable."""
    status = data.mode_status(mode, video_id)
    if not status["available"]:
        return None
    return data.load_possession(mode, video_id)


@st.cache_data(show_spinner=False)
def load_entities(video_id):
    return data.load_entities(video_id)


def render_frame(video_id, frame_index, mode, possession_row, entity_row, show_wrists):
    frame = read_frame(video_id, frame_index)
    if frame is None:
        st.error(f"Could not read frame {frame_index} of {video_id}.")
        return
    canvas = draw_overlay(frame, entity_row, possession_row, show_wrists)
    st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), width="stretch", caption=data.MODE_RUNS[mode][0])


def holder_table(possession_row):
    rows = [
        {"object": p["object_id"], "holder": p["holder_id"] or "-", "status": p["status"],
         "reason": p["reason"]}
        for p in possession_row["possessions"]
    ] if possession_row else []
    return pd.DataFrame(rows, columns=["object", "holder", "status", "reason"])


def event_table(mode, video_id):
    events = data.load_events(mode, video_id)
    rows = [{
        "event_id": e["event_id"], "type": e["event_type"], "object": e["object_id"],
        "giver": e["from_person_id"], "receiver": e["to_person_id"],
        "start_sec": e["start_time_sec"], "end_sec": e["end_time_sec"],
        "confidence": e["confidence"], "review_required": e["review_required"],
    } for e in events]
    return pd.DataFrame(rows)


def history_table(mode, video_id):
    history = data.load_history(mode, video_id)
    rows = []
    for obj in history["objects"]:
        for iv in obj["possession_intervals"]:
            rows.append({"object": obj["object_id"], "status": iv["status"],
                         "holder": iv["holder_id"] or "-", "start_sec": iv["start_sec"],
                         "end_sec": iv["end_sec"]})
    return pd.DataFrame(rows, columns=["object", "status", "holder", "start_sec", "end_sec"])


def gt_table(video_id):
    rows = [{"object": iv["object_id"], "holder": iv["holder_id"] or "-", "status": iv["status"],
             "start_sec": iv["start_sec"], "end_sec": iv["end_sec"]}
            for iv in data.gt_intervals(video_id)]
    return pd.DataFrame(rows, columns=["object", "holder", "status", "start_sec", "end_sec"])


SHORT_LABELS = {
    "rules": "A: rules",
    "tcn_v1": "B1: TCN v1",
    "tcn_v2": "B2: TCN v2",
    "hybrid_v1": "C1: hybrid v1",
    "hybrid_v2": "C2: hybrid v2",
}


def fmt(value, digits=3):
    """Format a plain value, or a {mean, std} dict as 'mean ± std' (sample std over seeds)."""
    if isinstance(value, dict):
        return f"{value['mean']:.{digits}f} ± {value['std']:.{digits}f}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def metrics_tab():
    metrics = data.possession_metrics()
    summary = metrics["summary"]
    st.subheader("Possession state, rules (mode A), frozen earlier scoring")
    st.caption(f"Identity map human-confirmed: {summary['identity_map_human_confirmed']}. "
               "Mapping is proposed until the review is signed off. This table uses an earlier cell set "
               "(1227 cells) and is not directly comparable with the out-of-fold table below (2962 cells).")
    st.write({k: summary[k] for k in ("scored_cells", "tp", "fp", "fn", "tn",
                                       "precision", "recall", "f1")})
    st.dataframe(pd.DataFrame(metrics["per_video"]), width="stretch")

    st.subheader("Transfer events, rules (mode A), development set")
    rows = data.event_metrics_rows()
    per_video = pd.DataFrame(rows)
    st.dataframe(per_video, width="stretch")
    st.write({k: round(v, 3) if isinstance(v, float) else v
              for k, v in data.event_totals(rows).items()})

    oof = data.oof_comparison()
    st.subheader("Out-of-fold comparison: rules, TCN v1/v2, hybrid v1/v2 (development recordings)")
    if oof is None:
        st.info(data.NO_LEARNED_RUN)
        return
    st.caption("B and C modes are out-of-fold: each recording is scored only by the leave-one-recording-out model "
               "that never saw it. v1 values come from one run. v2 values are mean ± sample standard deviation over "
               "seeds 0-4 (n=5); rules is deterministic. IMG_1599 is excluded. The all-development models are not "
               "used for any metric shown here.")
    possession = [{"mode": SHORT_LABELS[row["mode"]],
                   "precision_HELD": fmt(row["possession"]["precision_HELD"]),
                   "recall_HELD": fmt(row["possession"]["recall_HELD"]),
                   "F1_HELD": fmt(row["possession"]["F1_HELD"]),
                   "F1_NOT_HELD": fmt(row["possession"]["F1_NOT_HELD"]),
                   "UNKNOWN_predictions": fmt(row["possession"]["UNKNOWN_predictions"])}
                  for row in oof]
    st.markdown("**Possession, verified cells (pooled)**")
    st.dataframe(pd.DataFrame(possession), width="stretch", hide_index=True)
    events = [{"mode": SHORT_LABELS[row["mode"]],
               **{name: fmt(row["events"][name]) for name in
                  ("TP", "FP", "FN", "precision", "recall", "f1", "mean_abs_midpoint_error_sec",
                   "identity_correct")}}
              for row in oof]
    st.markdown("**Transfer events, protected ground truth (midpoint ±1.0 s)**")
    st.dataframe(pd.DataFrame(events), width="stretch", hide_index=True)
    st.caption("Rules is scored on the same 10 OOF recordings, so its FN count differs from the 11-recording "
               "frozen table above.")


def differences_tab(video_id, frame_index, runs):
    available = [m for m in data.MODE_ORDER if runs.get(m) is not None]
    st.subheader("Holder differences between modes")
    if len(available) < 2:
        st.info("Only one mode is available for this recording, so there is nothing to compare.")
        return
    for i, left in enumerate(available):
        for right in available[i + 1:]:
            disagreeing = data.count_disagreeing_frames(runs[left], runs[right])
            st.write(f"{left} vs {right}: {disagreeing} frames with a different holder or status")
            diffs = data.frame_differences(
                data.holders_by_object(runs[left].get(frame_index)),
                data.holders_by_object(runs[right].get(frame_index)),
            )
            st.write(f"At this frame, {left} vs {right}:")
            if not diffs:
                st.write("No difference.")
                continue
            flat = [{"object": d["object_id"],
                     f"{left} holder": d["left"]["holder"] or "-",
                     f"{left} status": d["left"]["status"],
                     f"{right} holder": d["right"]["holder"] or "-",
                     f"{right} status": d["right"]["status"]} for d in diffs]
            st.dataframe(pd.DataFrame(flat), width="stretch", hide_index=True)


def main():
    st.set_page_config(page_title="Possession mode comparison", layout="wide")
    st.title("Possession mode comparison (development recordings)")
    st.caption("Modes share the same tracking and transfer detector. A = rules; B1/B2 = TCN v1/v2; "
               "C1/C2 = hybrid v1/v2. Learned modes are out-of-fold predictions: each recording is scored by the "
               "fold model that never saw it. They are unavailable for recordings without an out-of-fold run.")

    with st.sidebar:
        video_id = st.selectbox("Recording", data.development_video_ids())
        show_wrists = st.checkbox("Show wrist positions", value=True)
        st.caption("Identity mappings are proposed and not yet human-confirmed.")

    entities = load_entities(video_id)
    frame_indices = sorted(entities)
    frame_index = st.slider("Frame", min_value=frame_indices[0], max_value=frame_indices[-1],
                            value=frame_indices[0], step=1)
    entity_row = entities.get(frame_index)
    st.write(f"t = {entity_row['timestamp_sec']:.3f} s (frame {frame_index})")

    runs = {m: load_run(m, video_id) for m in data.MODE_ORDER}
    columns = st.columns(len(data.MODE_ORDER))
    for column, mode in zip(columns, data.MODE_ORDER):
        with column:
            label = data.MODE_RUNS[mode][0]
            status = data.mode_status(mode, video_id)
            if not status["available"]:
                st.warning(f"{label}: unavailable. {status['reason']}")
                continue
            possession_row = runs[mode].get(frame_index)
            render_frame(video_id, frame_index, mode, possession_row, entity_row, show_wrists)
            st.dataframe(holder_table(possession_row), width="stretch", hide_index=True)

    tabs = st.tabs(["Differences", "Events", "Object histories", "Ground truth", "Metrics"])
    with tabs[0]:
        differences_tab(video_id, frame_index, runs)
    with tabs[1]:
        for mode in data.MODE_ORDER:
            st.subheader(data.MODE_RUNS[mode][0])
            if not data.mode_status(mode, video_id)["available"]:
                st.write("Unavailable.")
                continue
            st.dataframe(event_table(mode, video_id), width="stretch", hide_index=True)
    with tabs[2]:
        for mode in data.MODE_ORDER:
            st.subheader(data.MODE_RUNS[mode][0])
            if not data.mode_status(mode, video_id)["available"]:
                st.write("Unavailable.")
                continue
            st.dataframe(history_table(mode, video_id), width="stretch", hide_index=True)
    with tabs[3]:
        st.caption("Annotated possession intervals (manual ground truth, not a prediction).")
        st.dataframe(gt_table(video_id), width="stretch", hide_index=True)
    with tabs[4]:
        metrics_tab()


if __name__ == "__main__":
    main()
