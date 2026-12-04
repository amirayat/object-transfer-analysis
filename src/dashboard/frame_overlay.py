"""Frame reading and tracking overlays shared by the dashboards.

Pure drawing on the original video frames. Nothing here changes tracking or
possession outputs.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

import comparison_data as data

PERSON_BGR = (200, 120, 0)
OBJECT_BGR = (0, 200, 0)
WRIST_BGR = {"left": (0, 0, 255), "right": (255, 0, 255)}


@st.cache_data(show_spinner=False)
def read_frame_jpeg(video_id, frame_index):
    cap = cv2.VideoCapture(str(data.video_path(video_id)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    ok, encoded = cv2.imencode(".jpg", frame)
    return encoded.tobytes() if ok else None


def read_frame(video_id, frame_index):
    """Return the decoded BGR frame, or None when it cannot be read."""
    jpeg = read_frame_jpeg(video_id, frame_index)
    if jpeg is None:
        return None
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def draw_overlay(frame, entity_row, possession_row, show_wrists):
    canvas = frame.copy()
    object_boxes = {}
    if entity_row:
        for track in entity_row["tracks"]:
            box = track["bbox"]
            x1, y1, x2, y2 = (int(box[k]) for k in ("x1", "y1", "x2", "y2"))
            colour = PERSON_BGR if track["class_name"] == "person" else OBJECT_BGR
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 3)
            if track["class_name"] == "person":
                cv2.putText(canvas, track["object_id"], (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 3)
            else:
                object_boxes[track["object_id"]] = (x1, y1)
    if possession_row:
        for poss in possession_row["possessions"]:
            anchor = object_boxes.get(poss["object_id"])
            if anchor is None:
                continue
            holder = poss["holder_id"] or "-"
            text = f"{poss['object_id']}: {holder} {poss['status']}"
            cv2.putText(canvas, text, (anchor[0], max(anchor[1] - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
            cv2.putText(canvas, text, (anchor[0], max(anchor[1] - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, OBJECT_BGR, 2)
        if show_wrists:
            for person in possession_row["persons"]:
                for wrist in person["wrists"]:
                    centre = (int(wrist["x"]), int(wrist["y"]))
                    cv2.circle(canvas, centre, 12, WRIST_BGR[wrist["side"]], -1)
    return canvas
