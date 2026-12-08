"""Live analysis dashboard: upload a short clip, run the frozen Config A pipeline, review the outputs.

Run with:  .venv/bin/streamlit run src/dashboard/live_analysis_app.py --server.port 8504

The Live analysis tab uploads a clip and starts the pipeline only when Run analysis is clicked. The
pipeline runs in a detached worker process, so a browser refresh does not stop it. The Development
comparison tab reuses the views in comparison_app.py.
Uploaded clips have no ground truth, so no precision, recall or F1 is shown for them.
"""

from __future__ import annotations

import html
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
for _path in (HERE, HERE / "live"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import comparison_app as comp  # noqa: E402
import comparison_data as data  # noqa: E402
import diagnostics  # noqa: E402
import pipeline  # noqa: E402
import session_store as store  # noqa: E402
import timeline as tl  # noqa: E402

ACTIVE_STATES = ("queued", "running")
PIPELINE_SCRIPT = HERE / "live" / "pipeline.py"
EVENT_COLUMNS = ["event_id", "event_type", "object_id", "from_person_id", "to_person_id",
                 "start_time_sec", "end_time_sec", "confidence", "validation_status", "review_required"]


@st.cache_resource
def process_registry():
    """Popen handles for workers started by this server. Polling them reaps finished children."""
    return {}


def worker_alive(status, folder):
    proc = process_registry().get(folder.name)
    if proc is not None:
        return proc.poll() is None
    return store.process_alive(status.get("runner_pid"))


def start_pipeline(folder):
    status = store.read_status(folder)
    if status["state"] in ACTIVE_STATES and worker_alive(status, folder):
        raise RuntimeError("This session is already running.")
    status.update({"state": "queued", "runner_pid": None, "error": None})
    store.write_status(folder, status)
    log = folder / "logs" / "runner.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen([sys.executable, str(PIPELINE_SCRIPT), "--session-dir", str(folder)],
                                cwd=str(store.ROOT), stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True)
    process_registry()[folder.name] = proc


def session_label(session_id):
    status = store.read_status(store.session_folder(session_id)) or {}
    return f"{status.get('source_name', session_id)} · {status.get('state', '?')} · {session_id}"


def live_upload():
    uploaded = st.file_uploader("Video clip (MP4 or MOV, up to 60 seconds)", type=["mp4", "mov"],
                                key="uploader")
    if uploaded is None or st.session_state.get("last_upload") == uploaded.file_id:
        return
    st.session_state["last_upload"] = uploaded.file_id
    try:
        st.session_state["session_id"] = store.create_session(uploaded.name, uploaded.getvalue())
        st.success(f"Uploaded {uploaded.name}. Click Run analysis to start the pipeline.")
    except store.UploadError as exc:
        st.error(str(exc))


def stage_table(status):
    rows = [{"stage": stage, "state": info["state"], "seconds": info["seconds"], "error": info["error"]}
            for stage, info in status["stages"].items()]
    return pd.DataFrame(rows, columns=["stage", "state", "seconds", "error"])


STAGE_LABELS = {
    "convert": ("Video conversion", "Video preprocessing"),
    "track": ("Object detection & tracking", "YOLO11 + BoT-SORT"),
    "identity": ("Identity resolution", "Tracker identity mapping"),
    "possession": ("Pose & possession estimation", "Wrists and holder decisions"),
    "events": ("Transfer detection", "Event rules"),
    "history": ("Object history", "History reconstruction"),
    "preview": ("Annotated preview", "Result video generation"),
    "report": ("Report generation", "Output files and summaries"),
}
STAGE_MARKS = {"done": ("&#10003;", "#2e7d32", "Done"), "running": ("&#9679;", "#b26a00", "Running"),
               "failed": ("&#10005;", "#c62828", "Failed"), "pending": ("&#9675;", "#888888", "Waiting"),
               "skipped": ("&#8211;", "#888888", "Skipped")}
BADGES = {"complete": ("&#10003; Completed", "#2e7d32"), "failed": ("Failed", "#c62828"),
          "stalled": ("Stalled", "#c62828"), "running": ("Running", "#b26a00"),
          "queued": ("Queued", "#b26a00"), "uploaded": ("Not started", "#888888")}


def stage_title(stage):
    return STAGE_LABELS.get(stage, (stage, ""))[0]


def progress_html(status, stalled):
    """One HTML card with measured stage timings. Every value comes from status.json."""
    summary = store.progress_summary(status)
    state = "stalled" if stalled else status["state"]
    badge_text, badge_color = BADGES.get(state, (html.escape(state), "#888888"))
    if state == "complete":
        line, bar = "Analysis completed successfully", "#2e7d32"
    elif state == "failed":
        line, bar = f"Stopped: {html.escape(str(status['error']))}", "#c62828"
    elif state == "stalled":
        line, bar = "The worker process is no longer running", "#c62828"
    elif state in ACTIVE_STATES:
        line = f"Running: {html.escape(stage_title(status.get('current_stage') or 'starting'))}"
        bar = "#b26a00"
    else:
        line, bar = "Waiting for Run analysis", "#888888"

    def tile(label, value):
        return (f'<div style="flex:1;min-width:110px"><div style="font-size:0.85rem;opacity:0.7">{label}</div>'
                f'<div style="font-size:1.6rem;font-weight:600">{value}</div></div>')

    rows = []
    for stage in store.STAGES:
        info = status["stages"][stage]
        mark, color, word = STAGE_MARKS.get(info["state"], STAGE_MARKS["pending"])
        title, subtitle = STAGE_LABELS[stage]
        seconds = f"{info['seconds']:.2f}s" if info["seconds"] is not None else ""
        rows.append(
            '<div style="display:flex;align-items:center;gap:14px;padding:12px 4px;'
            'border-bottom:1px solid rgba(128,128,128,0.25)">'
            f'<span style="color:{color};font-size:1.1rem;width:18px;text-align:center">{mark}</span>'
            f'<div style="flex:1"><div style="font-size:1.05rem">{html.escape(title)}</div>'
            f'<div style="font-size:0.85rem;opacity:0.7">{html.escape(subtitle)}</div></div>'
            f'<div style="text-align:right"><div style="font-size:1.05rem">{seconds}</div>'
            f'<div style="font-size:0.8rem;color:{color}">{word}</div></div></div>')

    insight = ""
    if summary["longest"]:
        insight = (f'<div style="margin-top:18px;font-size:1.2rem;font-weight:600">Performance insight</div>'
                   f'<div style="margin-top:6px">{html.escape(stage_title(summary["longest"]))} took the longest: '
                   f'<b>{summary["longest_seconds"]:.2f} seconds</b>, approximately '
                   f'{summary["longest_share"]:.0f}% of total recorded stage time.</div>')
        if summary["second"]:
            insight += (f'<div style="margin-top:4px;font-size:0.85rem;opacity:0.7">'
                        f'{html.escape(stage_title(summary["second"]))} followed at '
                        f'{summary["second_seconds"]:.2f} seconds. Timings are measured on this machine.</div>')

    return "".join([
        '<div style="border:1px solid rgba(128,128,128,0.35);border-radius:12px;padding:18px 20px">',
        '<div style="display:flex;justify-content:space-between;align-items:flex-start">',
        '<div><div style="font-size:1.35rem;font-weight:600">Processing Pipeline</div>',
        '<div style="font-size:0.9rem;opacity:0.7">Actual model execution results</div></div>',
        f'<div style="color:{badge_color};font-size:1.05rem;font-weight:600">{badge_text}</div></div>',
        '<div style="display:flex;gap:16px;margin-top:14px">',
        tile("Stages", f"{summary['done']}/{summary['total']}"),
        tile("Stage time", f"{summary['stage_seconds']:.2f}s"),
        tile("Errors", summary["errors"]),
        '</div>',
        '<div style="margin-top:16px;background:rgba(128,128,128,0.3);border-radius:6px;height:10px">',
        f'<div style="width:{summary["percent"]}%;background:{bar};height:10px;border-radius:6px"></div></div>',
        '<div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:6px">',
        f'<span>{line}</span><span>{summary["percent"]}%</span></div>',
        '<div style="margin-top:18px;font-size:1.2rem;font-weight:600">Execution timeline</div>',
        '<div style="margin-top:6px">', "".join(rows), '</div>',
        insight,
        '</div>',
    ])


@st.fragment(run_every=2)
def status_panel(session_id):
    folder = store.session_folder(session_id)
    status = store.read_status(folder)
    if status is None:
        st.info("This session has no status yet.")
        return
    state = status["state"]
    stalled = state in ACTIVE_STATES and not worker_alive(status, folder)
    if stalled:
        st.error("The worker process is no longer running, so this session has stalled. "
                 "Upload the clip again to re-run it.")
    st.markdown(progress_html(status, stalled), unsafe_allow_html=True)
    with st.expander("Stage details"):
        st.dataframe(stage_table(status), width="stretch", hide_index=True)

    if state in ("complete", "failed") and st.session_state.get("seen_state") != (session_id, state):
        st.session_state["seen_state"] = (session_id, state)
        st.rerun()
    if state == "failed":
        failed = next(s for s, info in status["stages"].items() if info["state"] == "failed")
        log = folder / "logs" / f"{failed}.log"
        if log.exists():
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            st.code("\n".join(lines) or "(log is empty)")


def overview_tab(folder, status, events_doc):
    cols = st.columns(4)
    cols[0].metric("Total time (s)", status["total_seconds"])
    cols[1].metric("Clip length (s)", status["duration_sec"])
    cols[2].metric("HANDOVER events", len(events_doc["events"]))
    cols[3].metric("Objects tracked", len(folder_history(folder)["objects"]))
    st.caption("Config A, frozen: YOLO11s at 960 px, BoT-SORT, ReID off, rules-based possession. "
               "No ground truth exists for this clip, so no accuracy is reported.")
    flags = pd.DataFrame([{"setting": k, "value": str(v)} for k, v in pipeline.CONFIG_A.items()])
    st.dataframe(flags, width="stretch", hide_index=True)


def folder_history(folder):
    return json.loads((folder / "history" / f"{folder.name}_history.json").read_text(encoding="utf-8"))


def events_tab(events_doc):
    events = events_doc["events"]
    if not events:
        st.info("No transfer events were detected in this clip.")
    else:
        frame = pd.DataFrame(events)
        frame = frame[[c for c in EVENT_COLUMNS if c in frame.columns]]
        frame = frame.rename(columns={"confidence": "event_evidence_score"})
        st.dataframe(frame, width="stretch", hide_index=True)
    st.caption("The event evidence score is a heuristic ranking value from frozen rule gates. "
               "It is not a calibrated probability. Config A runs without UNHELD inference "
               "(--infer-unheld is off), so PICKUP and PUT_DOWN cannot be produced. Only HANDOVER is emitted. "
               "Identities are provisional.")


def timeline_tab(folder, events_doc):
    import matplotlib.pyplot as plt

    history = folder_history(folder)
    possession = folder / "interaction" / f"{folder.name}_possession.jsonl"
    timelines = tl.build_object_timelines(history, events_doc, possession)
    if not timelines:
        st.info("No objects were tracked in this clip.")
        return
    object_id = st.selectbox("Object", list(timelines),
                             format_func=lambda o: f"{o} ({timelines[o]['class_name']})")
    show_unknown = st.checkbox("Show UNKNOWN intervals", value=True)
    timeline = timelines[object_id]

    fig = tl.draw_timeline(object_id, timeline, show_unknown=show_unknown)
    st.pyplot(fig)
    plt.close(fig)

    if timeline["events"]:
        for ev in timeline["events"]:
            st.markdown(f"**{ev['from_person_id']} (HELD) → {ev['event_id']} HANDOVER → "
                        f"{ev['to_person_id']} (HELD)**  ·  {ev['start_time_sec']:.3f}–"
                        f"{ev['end_time_sec']:.3f} s  ·  score {ev['confidence']:.2f}  ·  "
                        f"{ev['validation_status']}")
    else:
        st.info("No HANDOVER event was detected for this object.")

    rows = tl.chronology(timeline)
    if not show_unknown:
        rows = [r for r in rows if r["type"] != "UNKNOWN"]
    st.dataframe(pd.DataFrame(rows, columns=["start_sec", "end_sec", "type", "who", "id", "detail"]),
                 width="stretch", hide_index=True)

    if timeline["events"]:
        event_ids = [ev["event_id"] for ev in timeline["events"]]
        chosen = st.selectbox("Event details", event_ids)
        event = next(ev for ev in timeline["events"] if ev["event_id"] == chosen)
        st.json(event, expanded=False)
    st.caption("Built only from saved outputs. The score is a heuristic evidence value, not a probability. "
               "UNKNOWN means the object was not confidently assigned to a person in that interval.")


def diagnostics_tab(folder, events_doc):
    possession = folder / "interaction" / f"{folder.name}_possession.jsonl"
    events_json = folder / "transfer" / f"{folder.name}_events.json"
    timelines = tl.build_object_timelines(folder_history(folder), events_doc, possession)

    st.subheader("1. Measured observations")
    mismatches = diagnostics.replay_consistency(possession, events_json)
    if mismatches:
        st.warning(f"Replay differs from the saved detector output in {len(mismatches)} place(s).")
    else:
        st.success("Replaying the saved possession data reproduces the saved events exactly.")

    summary, unknown_rows = [], []
    for object_id, timeline in timelines.items():
        unknown = [s for s in timeline["segments"] if s["status"] == "UNKNOWN"]
        summary.append({"object": object_id, "class": timeline["class_name"],
                        "HELD intervals": sum(s["status"] == "HELD" for s in timeline["segments"]),
                        "UNKNOWN intervals": len(unknown),
                        "UNKNOWN seconds": round(sum(s["end_sec"] - s["start_sec"] for s in unknown), 3)})
        for seg in unknown:
            unknown_rows.append({"object": object_id, "start_sec": seg["start_sec"], "end_sec": seg["end_sec"],
                                 "frames": seg["frames"], "reason": tl.reason_label(seg["reason"])})
    st.markdown("**Objects and UNKNOWN intervals**")
    st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
    st.dataframe(pd.DataFrame(unknown_rows, columns=["object", "start_sec", "end_sec", "frames", "reason"]),
                 width="stretch", hide_index=True)

    frame_reasons = Counter(tl.reason_label(reason)
                            for per_object in tl.unknown_reasons(possession).values()
                            for reason in per_object.values())
    st.markdown("**UNKNOWN frames by observed reason**")
    st.write(dict(frame_reasons) or "No UNKNOWN frames.")

    short = diagnostics.short_segments(possession, events_json)
    st.markdown(f"**Short HELD segments below the stability threshold ({len(short)})**")
    st.dataframe(pd.DataFrame(short), width="stretch", hide_index=True)

    evidence_rows = [{"event_id": ev["event_id"], "object_id": ev["object_id"],
                      "event_evidence_score": ev["confidence"], "validation_status": ev["validation_status"],
                      **{k: v for k, v in ev["evidence"].items() if k != "method"}}
                     for ev in events_doc["events"]]
    st.markdown("**Event evidence values (accepted events)**")
    st.dataframe(pd.DataFrame(evidence_rows), width="stretch", hide_index=True)

    st.subheader("2. Rejected event candidates")
    rejected = diagnostics.rejected_candidates(possession, events_json)
    st.write({"rejected candidate transitions": len(rejected), **diagnostics.outcome_counts(rejected)})
    st.dataframe(pd.DataFrame(rejected), width="stretch", hide_index=True)
    settings = diagnostics.load_settings(events_json)
    st.markdown("**Gate settings used (frozen Config A)**")
    st.dataframe(pd.DataFrame([{"setting": k, "value": str(v)} for k, v in settings.items()]),
                 width="stretch", hide_index=True)

    st.subheader("3. Inferred explanations (not confirmed)")
    st.markdown(
        "- A rejected candidate may still be a real handover if a tracker ID switch or a missed detection "
        "split one physical transfer into two objects or segments.\n"
        "- UNKNOWN may mean the object was occluded or missed by the detector, not that nobody held it.\n"
        "- The event evidence score is a heuristic value from fixed rule bonuses. It is not calibrated, "
        "so a higher score does not mean a higher chance of being a real handover.\n"
        "- Short HELD segments below the stability threshold were ignored by the gates. They may be real "
        "but brief contacts."
    )


def video_tab(folder):
    video = folder / "web" / f"{folder.name}_annotated.mp4"
    if video.exists():
        st.video(str(video))
        st.caption("Possession overlay from the frozen pipeline. Labels are provisional.")
    else:
        st.info("The annotated video is not available for this session.")


def reports_tab(folder):
    for name in ("events.csv", "run_summary.json", "report.md"):
        path = folder / "reports" / name
        if path.exists():
            st.download_button(f"Download {name}", data=path.read_bytes(), file_name=name, key=f"dl_{name}")


def results_view(folder, status):
    events_doc = json.loads((folder / "transfer" / f"{folder.name}_events.json").read_text(encoding="utf-8"))
    names = ["Overview", "Annotated video", "Object timelines", "Events", "Diagnostics", "Reports"]
    tabs = st.tabs(names)
    with tabs[0]:
        overview_tab(folder, status, events_doc)
    with tabs[1]:
        video_tab(folder)
    with tabs[2]:
        timeline_tab(folder, events_doc)
    with tabs[3]:
        events_tab(events_doc)
    with tabs[4]:
        diagnostics_tab(folder, events_doc)
    with tabs[5]:
        reports_tab(folder)


def live_view():
    live_upload()
    sessions = store.list_sessions()
    if not sessions:
        st.info("Upload a clip to start. Clips must be 60 seconds or shorter.")
        return
    current = st.session_state.get("session_id")
    index = sessions.index(current) if current in sessions else 0
    session_id = st.selectbox("Session", sessions, index=index, format_func=session_label)
    st.session_state["session_id"] = session_id
    folder = store.session_folder(session_id)
    status = store.read_status(folder)
    if status is not None and status["state"] == "uploaded":
        st.info("This clip is uploaded but has not been analysed yet.")
        if st.button("Run analysis", type="primary"):
            try:
                start_pipeline(folder)
            except RuntimeError as exc:
                st.error(str(exc))
            st.rerun()
    status_panel(session_id)
    if status is not None and status["state"] == "complete":
        results_view(folder, store.read_status(folder))


def development_view():
    st.caption("Development recordings only. Learned modes are out-of-fold. The full five-mode frame "
               "comparison is also available in comparison_app.py.")
    comp.metrics_tab()
    st.subheader("Frame view, all modes")
    video_id = st.selectbox("Recording", data.development_video_ids())
    show_wrists = st.checkbox("Show wrist positions", value=True)
    entities = comp.load_entities(video_id)
    frame_indices = sorted(entities)
    frame_index = st.slider("Frame", min_value=frame_indices[0], max_value=frame_indices[-1],
                            value=frame_indices[0], step=1)
    entity_row = entities.get(frame_index)
    st.write(f"t = {entity_row['timestamp_sec']:.3f} s (frame {frame_index})")
    runs = {m: comp.load_run(m, video_id) for m in data.MODE_ORDER}
    columns = st.columns(len(data.MODE_ORDER))
    for column, mode in zip(columns, data.MODE_ORDER):
        with column:
            status = data.mode_status(mode, video_id)
            if not status["available"]:
                st.warning(f"{data.MODE_RUNS[mode][0]}: unavailable. {status['reason']}")
                continue
            possession_row = runs[mode].get(frame_index)
            comp.render_frame(video_id, frame_index, mode, possession_row, entity_row, show_wrists)
            st.dataframe(comp.holder_table(possession_row), width="stretch", hide_index=True)
    tabs = st.tabs(["Differences", "Events", "Object histories", "Ground truth"])
    with tabs[0]:
        comp.differences_tab(video_id, frame_index, runs)
    with tabs[1]:
        for mode in data.MODE_ORDER:
            st.subheader(data.MODE_RUNS[mode][0])
            if data.mode_status(mode, video_id)["available"]:
                st.dataframe(comp.event_table(mode, video_id), width="stretch", hide_index=True)
            else:
                st.write("Unavailable.")
    with tabs[2]:
        for mode in data.MODE_ORDER:
            st.subheader(data.MODE_RUNS[mode][0])
            if data.mode_status(mode, video_id)["available"]:
                st.dataframe(comp.history_table(mode, video_id), width="stretch", hide_index=True)
            else:
                st.write("Unavailable.")
    with tabs[3]:
        st.caption("Annotated possession intervals (manual ground truth, not a prediction).")
        st.dataframe(comp.gt_table(video_id), width="stretch", hide_index=True)


def main():
    st.set_page_config(page_title="Object transfer analysis", layout="wide")
    st.title("Object transfer analysis")
    live_tab, development_tab = st.tabs(["Live analysis", "Development comparison"])
    with live_tab:
        live_view()
    with development_tab:
        development_view()


main()
