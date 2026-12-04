"""Manual verification of development identities and possession intervals.

Run with:  .venv/bin/streamlit run src/dashboard/verification_app.py

Every reviewer action is saved immediately to data/verified_annotations/<video_id>.json.
The original ground truth, the proposed identity map and the frozen rules outputs are
read only. A proposed identity is not verified until a reviewer confirms or corrects it.
Pending, masked or missing labels are never converted to NOT_HELD.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DASHBOARD_DIR))
sys.path.insert(0, str(DASHBOARD_DIR.parent / "interaction"))

import comparison_data as data  # noqa: E402
import person_metadata as pmeta  # noqa: E402
import verification_store as store  # noqa: E402
from frame_overlay import OBJECT_BGR, draw_overlay, read_frame  # noqa: E402
from identity_labels import default_map_path, load_identity_map  # noqa: E402

VERIFIED_DIR = Path(os.environ["VERIFICATION_OUTPUT_DIR"]) if os.environ.get("VERIFICATION_OUTPUT_DIR") \
    else store.default_verified_dir(data.ROOT)
READINESS_PATH = data.ROOT / "results" / "identity_verification" / "verified_training_readiness.json"
PERSON_ACTIONS = {
    "Confirm proposed ID": "confirmed",
    "Correct to the ID selected here": "corrected",
    "Mark uncertain (not verified)": "uncertain",
}
OBJECT_ACTIONS = {
    "Confirm proposed fragments": "confirmed",
    "Correct to the fragments in the table": "corrected",
    "Mark uncertain (not verified, keeps table)": "uncertain",
}
ACTION_LABEL = {
    "proposed": "PROPOSED, not verified",
    "confirmed": "CONFIRMED",
    "corrected": "CORRECTED",
    "uncertain": "UNCERTAIN, not verified",
    "reviewed_not_tracked": "Reviewed — object not tracked",
}
INTERVAL_TYPES = {
    "HELD: person holds the object": ("pair", "HELD"),
    "NOT_HELD: person does not hold the object": ("pair", "NOT_HELD"),
    "UNKNOWN: person-object relation unclear": ("pair", "UNKNOWN"),
    "UNHELD: object on no person (object-level)": ("object", "UNHELD"),
    "UNKNOWN: object-level state unclear": ("object", "UNKNOWN"),
}
FRAGMENT_COLUMNS = ["tracker_object_id", "first_frame", "last_frame"]


@st.cache_data(show_spinner=False)
def load_map_videos():
    return load_identity_map(default_map_path(data.ROOT))["videos"]


@st.cache_data(show_spinner=False)
def load_annotation(video_id):
    return json.loads((data.ANNOTATIONS / f"{video_id}.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_recording(video_id):
    rows = data.load_entities(video_id)
    return store.recording_entities(rows), rows


@st.cache_data(show_spinner=False)
def load_wrist_rows(video_id):
    return data.load_possession("rules", video_id)


def build_context(video_id):
    map_entry = load_map_videos()[video_id]
    annotation = load_annotation(video_id)
    entities, rows = load_recording(video_id)
    record = store.load_record(VERIFIED_DIR, video_id)
    decision = store.load_eligibility(VERIFIED_DIR).get(video_id)
    event_annotation = store.event_annotation_for(VERIFIED_DIR, video_id, decision, annotation)
    return {
        "map": map_entry,
        "annotation": annotation,
        "entities": entities,
        "rows": rows,
        "record": record,
        "metadata": pmeta.load_metadata(VERIFIED_DIR),
        "effective": store.effective_identity(map_entry, record, annotation, entities["max_frame"]),
        "summary": store.recording_summary(map_entry, annotation, record, entities, decision, event_annotation),
    }


def display_path(path):
    try:
        return str(Path(path).relative_to(data.ROOT))
    except ValueError:
        return str(path)


def flash(kind, text):
    st.session_state["flash"] = (kind, text)


def commit(video_id, reviewer, change, message):
    """Apply one reviewer change. It is saved only when a name is given and validation passes."""
    if not reviewer.strip():
        flash("error", "Enter a reviewer name in the sidebar before saving.")
    else:
        entities, _ = load_recording(video_id)
        try:
            store.apply_change(VERIFIED_DIR, video_id, entities, change)
        except (ValueError, KeyError) as exc:
            flash("error", f"Not saved: {exc}")
        else:
            flash("success", message)
    st.rerun()


def label_objects(canvas, tracks):
    for track in tracks:
        if track["class_name"] == "person" or not track.get("object_id"):
            continue
        box = track["bbox"]
        x1, y1 = int(box["x1"]), int(box["y1"])
        text = f"{track['object_id']} ({track['class_name']})"
        cv2.putText(canvas, text, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
        cv2.putText(canvas, text, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, OBJECT_BGR, 2)


def fragment_frame(fragments):
    return pd.DataFrame(fragments, columns=FRAGMENT_COLUMNS)


def fragment_text(fragments):
    if not fragments:
        return "none (no tracked fragment)"
    return ", ".join(f"{f['tracker_object_id']} [{f['first_frame']}-{f['last_frame']}]" for f in fragments)


def render_frame_panel(video_id, ctx):
    rows, entities = ctx["rows"], ctx["entities"]
    max_frame = entities["max_frame"]
    col_image, col_info = st.columns([3, 2])
    with col_info:
        frame = st.slider("Frame", 0, max_frame, 0, key=f"frame_{video_id}")
        st.metric("Time", f"{entities['timestamps'][frame]:.2f} s")
        show_wrists = st.checkbox("Show wrist positions", value=True, key=f"wrists_{video_id}")
        row = rows.get(frame)
        tracks = row["tracks"] if row else []
        st.caption("Tracked objects and persons at this frame (tracker IDs)")
        st.dataframe(
            pd.DataFrame([{"class": t["class_name"], "tracker_id": t["object_id"],
                           "track": t["track_id"], "confidence": round(t["confidence"], 2)}
                          for t in tracks]),
            hide_index=True, width="stretch")
    with col_image:
        frame_bgr = read_frame(video_id, frame)
        if frame_bgr is None:
            st.error(f"Could not read frame {frame} of {video_id}.")
            return
        wrist_row = load_wrist_rows(video_id).get(frame)
        possession_overlay = {"persons": wrist_row["persons"], "possessions": []} if wrist_row else None
        canvas = draw_overlay(frame_bgr, row, possession_overlay, show_wrists)
        label_objects(canvas, tracks)
        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), width="stretch",
                 caption="Tracker boxes and IDs. Possession predictions are hidden to avoid anchoring.")


def render_identity_tab(video_id, ctx, reviewer):
    annotation, effective, entities = ctx["annotation"], ctx["effective"], ctx["entities"]
    metadata = ctx["metadata"]
    conflicts = pmeta.initial_holder_conflicts(annotation, metadata, video_id)
    persons = [None] + sorted(entities["tracked_persons"])
    objects = sorted(entities["tracked_objects"])
    st.subheader("Persons")
    for person in annotation["people"]:
        gt = person["person_id"]
        eff = effective["persons"][gt]
        text, text_source = pmeta.effective_description(metadata, video_id, gt, person["description"])
        with st.container(border=True):
            st.markdown(f"**{gt}**: {text}")
            if text_source == pmeta.CORRECTION_SOURCE:
                st.caption(f"Display description corrected by reviewer (labels do not use it). "
                           f"Original GT text: {person['description']}")
            else:
                st.caption("Display text from the original GT (labels do not use it).")
            if gt in conflicts:
                st.warning(f"Possible description conflict for manual review: {conflicts[gt]}")
            st.write(f"Status: **{ACTION_LABEL[eff['action']]}** · tracker ID `{eff['tracker_person_id'] or 'none'}` "
                     f"· proposed `{eff['proposed_tracker_person_id'] or 'none'}`")
            col_action, col_id, col_save = st.columns([3, 2, 1])
            action_label = col_action.radio("Decision", list(PERSON_ACTIONS), key=f"pact_{video_id}_{gt}",
                                            horizontal=True, label_visibility="collapsed")
            current = eff["tracker_person_id"]
            chosen = col_id.selectbox("Tracker person ID", persons, key=f"pid_{video_id}_{gt}",
                                      index=persons.index(current) if current in persons else 0,
                                      format_func=lambda x: "none" if x is None else x,
                                      label_visibility="collapsed")
            if col_save.button("Save", key=f"psave_{video_id}_{gt}"):
                action = PERSON_ACTIONS[action_label]
                proposed = eff["proposed_tracker_person_id"]
                commit(video_id, reviewer,
                       lambda rec: store.set_identity_decision(rec, "persons", gt, action, proposed,
                                                               chosen, reviewer),
                       f"Saved {gt}: {ACTION_LABEL[action]}.")
            if eff["action"] != "proposed" and st.button("Reset to proposed", key=f"preset_{video_id}_{gt}"):
                commit(video_id, reviewer,
                       lambda rec: store.clear_identity_decision(rec, "persons", gt),
                       f"Reset {gt} to the proposed, unverified mapping.")

    st.subheader("Objects and track fragments")
    st.caption("Fragments are tracker object IDs with inclusive frame ranges. Add or remove rows as needed.")
    for obj in annotation["objects"]:
        gt = obj["object_id"]
        eff = effective["objects"][gt]
        with st.container(border=True):
            st.markdown(f"**{gt}** ({obj['class_name']}): {obj['description']}")
            status = ctx["summary"]["object_tracking"][gt]["status"]
            st.write(f"Status: **{ACTION_LABEL[status]}** · proposed: {fragment_text(eff['proposed_fragments'])}")
            if status == store.STATUS_NOT_TRACKED:
                st.caption("Identity review is complete, but no verified fragment is observed by the tracker. "
                           "Frames of this object are masked for training, never NOT_HELD.")
            digest = hashlib.md5(json.dumps(eff["fragments"], sort_keys=True).encode()).hexdigest()[:8]
            table = st.data_editor(
                fragment_frame(eff["fragments"]),
                key=f"frag_{video_id}_{gt}_{digest}",
                num_rows="dynamic", hide_index=True, width="stretch",
                column_config={
                    "tracker_object_id": st.column_config.SelectboxColumn("tracker object", options=objects,
                                                                          required=True),
                    "first_frame": st.column_config.NumberColumn("first frame", min_value=0,
                                                                 max_value=entities["max_frame"], step=1),
                    "last_frame": st.column_config.NumberColumn("last frame", min_value=0,
                                                                max_value=entities["max_frame"], step=1),
                })
            col_action, col_save = st.columns([4, 1])
            action_label = col_action.radio("Decision", list(OBJECT_ACTIONS), key=f"oact_{video_id}_{gt}",
                                            horizontal=True, label_visibility="collapsed")
            if col_save.button("Save", key=f"osave_{video_id}_{gt}"):
                clean = table.dropna(subset=FRAGMENT_COLUMNS)
                fragments = sorted(
                    ({"tracker_object_id": str(r.tracker_object_id), "first_frame": int(r.first_frame),
                      "last_frame": int(r.last_frame)} for r in clean.itertuples()),
                    key=lambda f: f["first_frame"])
                action = OBJECT_ACTIONS[action_label]
                proposed = eff["proposed_fragments"]
                commit(video_id, reviewer,
                       lambda rec: store.set_identity_decision(rec, "objects", gt, action, proposed,
                                                               fragments, reviewer),
                       f"Saved {gt}: {ACTION_LABEL[action]}.")
            if eff["action"] != "proposed" and st.button("Reset to proposed", key=f"oreset_{video_id}_{gt}"):
                commit(video_id, reviewer,
                       lambda rec: store.clear_identity_decision(rec, "objects", gt),
                       f"Reset {gt} to the proposed, unverified fragments.")


def render_interval_tab(video_id, ctx, reviewer):
    annotation, record, entities = ctx["annotation"], ctx["record"], ctx["entities"]
    duration = round(max(entities["timestamps"].values()), 2)
    st.subheader("Original ground-truth intervals")
    st.caption("Accept copies an original interval into the verified layer unchanged. Reject excludes it. "
               "Pending is the default. Masked intervals cannot be converted and are never NOT_HELD. "
               "The original annotation file is not modified.")
    for idx, (interval, _, state) in enumerate(store.gt_decisions(annotation, record)):
        holder = interval["holder_id"] or "none"
        extra = f" ({interval['interaction']})" if interval.get("interaction") else ""
        col_text, col_acc, col_rej, col_reset = st.columns([6, 1, 1, 1])
        col_text.markdown(f"`{interval['object_id']}` holder **{holder}** · **{interval['status']}** "
                          f"{interval['start_sec']}-{interval['end_sec']} s{extra} · state **{state}**")
        if col_acc.button("Accept", key=f"gta_{video_id}_{idx}", disabled=state in ("masked", "accepted")):
            commit(video_id, reviewer,
                   lambda rec, iv=interval: store.set_gt_state(rec, iv, "accepted", reviewer),
                   f"Accepted original interval {idx + 1}.")
        if col_rej.button("Reject", key=f"gtr_{video_id}_{idx}", disabled=state in ("masked", "rejected")):
            commit(video_id, reviewer,
                   lambda rec, iv=interval: store.set_gt_state(rec, iv, "rejected", reviewer),
                   f"Rejected original interval {idx + 1}.")
        if col_reset.button("Reset", key=f"gtx_{video_id}_{idx}", disabled=state in ("masked", "pending")):
            commit(video_id, reviewer,
                   lambda rec, iv=interval: store.set_gt_state(rec, iv, "pending", reviewer),
                   f"Reset original interval {idx + 1} to pending.")

    st.subheader("Add a verified interval")
    start_key, end_key = f"ivstart_{video_id}", f"ivend_{video_id}"
    st.session_state.setdefault(start_key, 0.0)
    st.session_state.setdefault(end_key, duration)
    type_label = st.selectbox("Interval type", list(INTERVAL_TYPES), key=f"ivtype_{video_id}")
    scope, status = INTERVAL_TYPES[type_label]
    col_obj, col_person = st.columns(2)
    object_gt = col_obj.selectbox("Object (GT ID)", [o["object_id"] for o in annotation["objects"]],
                                  key=f"ivobj_{video_id}")
    person_gt = col_person.selectbox("Person (GT ID)", [p["person_id"] for p in annotation["people"]],
                                     key=f"ivper_{video_id}", disabled=scope == "object")
    current_ts = entities["timestamps"][st.session_state.get(f"frame_{video_id}", 0)]
    col_s, col_e, col_ts = st.columns([2, 2, 3])
    col_s.number_input("Start (s)", min_value=0.0, max_value=duration, step=0.1, format="%.2f", key=start_key)
    col_e.number_input("End (s)", min_value=0.0, max_value=duration, step=0.1, format="%.2f", key=end_key)
    with col_ts:
        st.write("")
        st.button(f"Start = current frame ({current_ts:.2f} s)", key=f"ivsetstart_{video_id}",
                  on_click=lambda: st.session_state.__setitem__(start_key, current_ts))
        st.button(f"End = current frame ({current_ts:.2f} s)", key=f"ivsetend_{video_id}",
                  on_click=lambda: st.session_state.__setitem__(end_key, current_ts))
    note = st.text_input("Note (optional)", key=f"ivnote_{video_id}")
    if st.button("Add interval", key=f"ivadd_{video_id}"):
        person = person_gt if scope == "pair" else None
        start, end = st.session_state[start_key], st.session_state[end_key]
        commit(video_id, reviewer,
               lambda rec: store.add_interval(rec, scope, object_gt, person, status, start, end, note, reviewer),
               f"Added {status} interval for {object_gt} {start:.2f}-{end:.2f} s.")

    st.subheader("Verified intervals for this recording")
    intervals = record["intervals"]
    if not intervals:
        st.info("No verified intervals yet.")
        return
    st.dataframe(pd.DataFrame([{
        "id": iv["interval_id"], "scope": iv["scope"], "object": iv["object_id"],
        "person": iv["person_id"] or "-", "status": iv["status"], "start_sec": iv["start_sec"],
        "end_sec": iv["end_sec"], "source": iv["source"], "reviewer": iv["reviewer"], "note": iv["note"],
    } for iv in intervals]), hide_index=True, width="stretch")
    choice = st.selectbox("Interval to delete", [iv["interval_id"] for iv in intervals],
                          key=f"ivdelsel_{video_id}")
    if st.button("Delete selected interval", key=f"ivdel_{video_id}"):
        commit(video_id, reviewer, lambda rec: store.delete_interval(rec, choice),
               f"Deleted interval {choice}.")


def render_progress_tab(video_id, ctx, video_ids):
    summary = ctx["summary"]
    st.subheader(f"Selected recording: {video_id}")
    if summary["identity_verified"]:
        st.success("All identities for this recording are confirmed or corrected.")
    else:
        st.warning("Identities are not fully verified: " + "; ".join(summary["unverified_identities"]))
    if summary["training_ready"]:
        st.success("Meets the readiness criteria in the audit.")
    else:
        st.info("Not training-ready: " + "; ".join(summary["readiness_reasons"]))
    for flag in summary["review_flags"]:
        st.write(f"- {flag}")

    st.subheader("All development recordings")
    progress = []
    for vid in video_ids:
        other = ctx if vid == video_id else build_context(vid)
        s = other["summary"]
        progress.append({
            "recording": vid,
            "identities verified": s["identity_verified"],
            "unverified identities": len(s["unverified_identities"]),
            "GT accepted": s["gt_intervals"]["accepted"],
            "GT rejected": s["gt_intervals"]["rejected"],
            "GT pending": s["gt_intervals"]["pending"],
            "GT masked": s["gt_intervals"]["masked"],
            "verified intervals": s["verified_intervals"],
            "training ready": s["training_ready"],
            "objects not tracked": sum(1 for o in s["object_tracking"].values()
                                       if o["status"] == store.STATUS_NOT_TRACKED),
            "usable positive frames": s["usable_training_frames"]["positive"],
            "usable negative frames": s["usable_training_frames"]["negative"],
            "readiness reasons": "; ".join(s["readiness_reasons"]) or "-",
        })
    st.dataframe(pd.DataFrame(progress), hide_index=True, width="stretch")
    if st.button("Regenerate training-readiness audit"):
        contexts = {vid: build_context(vid) for vid in video_ids}
        decisions = store.load_eligibility(VERIFIED_DIR)
        report = store.build_readiness_report(
            {vid: c["map"] for vid, c in contexts.items()},
            {vid: c["annotation"] for vid, c in contexts.items()},
            {vid: c["record"] for vid, c in contexts.items()},
            {vid: c["entities"] for vid, c in contexts.items()},
            decisions,
            {vid: store.event_annotation_for(VERIFIED_DIR, vid, decisions.get(vid), c["annotation"])
             for vid, c in contexts.items()})
        store.write_readiness_report(READINESS_PATH, report)
        flash("success", f"Wrote {display_path(READINESS_PATH)}. "
                         f"Training-ready recordings: {len(report['training_ready_recordings'])}.")
        st.rerun()


def main():
    st.set_page_config(page_title="Development identity verification", layout="wide")
    st.title("Development identity and possession verification")
    st.caption("Proposed identities are NOT CONFIRMED until you confirm or correct them. "
               f"Saved annotations: {display_path(VERIFIED_DIR)}/. "
               "Original ground truth and the frozen rules outputs are never modified.")
    if "flash" in st.session_state:
        kind, text = st.session_state.pop("flash")
        getattr(st, kind)(text)

    video_ids = sorted(load_map_videos())
    with st.sidebar:
        reviewer = st.text_input("Reviewer name (required to save)", key="reviewer")
        video_id = st.selectbox("Development recording", video_ids, key="video")
        st.caption("Each action is saved immediately. Reopen this page to resume.")

    ctx = build_context(video_id)
    render_frame_panel(video_id, ctx)
    tab_identity, tab_intervals, tab_progress = st.tabs(
        ["1. Identities", "2. Possession intervals", "3. Progress and audit"])
    with tab_identity:
        render_identity_tab(video_id, ctx, reviewer)
    with tab_intervals:
        render_interval_tab(video_id, ctx, reviewer)
    with tab_progress:
        render_progress_tab(video_id, ctx, video_ids)


main()
