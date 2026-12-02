"""Pose + wrist-to-object proximity baseline for persistent identities.

Consumes per-video identity-resolved JSONL, not raw tracker IDs.
Supports multiple objects automatically; provisional tracker-fragment IDs are not verified.
This is NOT proof of physical holding. Manual inspection is required.

Example from the project root:
python src/interaction/estimate_possession.py \
  --video data/raw_videos/IMG_1586.MOV \
  --tracks results/IMG_1586/tracking/IMG_1586_entities.jsonl \
  --pose-imgsz 640
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def xyxy(bbox):
    return [float(bbox[k]) for k in ("x1", "y1", "x2", "y2")]


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    area_i = max(0., x2 - x1) * max(0., y2 - y1)
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    union = area_a + area_b - area_i
    return area_i / union if union > 0 else 0.0


def gap_to_box(x, y, box):
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - x, 0., x - x2), max(y1 - y, 0., y - y2))


def weighted_gap(wrist, obj_box, confidence_weight=0.0):
    """Wrist-to-box gap, inflated for low-confidence keypoints (0 weight = raw gap)."""
    conf = 1.0 if wrist["confidence"] is None else wrist["confidence"]
    return gap_to_box(wrist["x"], wrist["y"], obj_box) * (1.0 + confidence_weight * (1.0 - conf))


def assign_pose_to_people(people, result, min_iou=0.15):
    """Match independent pose results to person identities using one-to-one IoU."""
    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
        return {}
    pose_boxes = result.boxes.xyxy.cpu().numpy()
    wrist_xy = result.keypoints.xy.cpu().numpy()
    wrist_conf = (result.keypoints.conf.cpu().numpy()
                  if result.keypoints.conf is not None else None)

    matches = []
    for pose_index, pose_box in enumerate(pose_boxes):
        for person in people:
            match_score = box_iou(pose_box, xyxy(person["bbox"]))
            if match_score >= min_iou:
                matches.append((match_score, pose_index, person["object_id"]))
    matches.sort(reverse=True)

    used_poses, used_people, out = set(), set(), {}
    for _, pose_index, person_id in matches:
        if pose_index in used_poses or person_id in used_people:
            continue
        used_poses.add(pose_index)
        used_people.add(person_id)
        wrists = []
        for keypoint_index, name in [(9, "left"), (10, "right")]:
            x, y = map(float, wrist_xy[pose_index, keypoint_index])
            conf = (float(wrist_conf[pose_index, keypoint_index])
                    if wrist_conf is not None else None)
            if x > 0 and y > 0:
                wrists.append({"side": name, "x": round(x, 2),
                               "y": round(y, 2), "confidence": conf})
        out[person_id] = wrists
    return out


def person_gaps(obj_box, people, person_wrists, hand_gap_ratio=0.10,
                min_wrist_conf=0.35, confidence_weight=0.0):
    """Per-person nearest usable wrist, keyed by stable person ID."""
    gaps = {}
    for p in people:
        stable_id = p["object_id"]
        height = float(p["bbox"]["y2"] - p["bbox"]["y1"])
        max_gap = max(12.0, min(100.0, height * hand_gap_ratio))
        wrists = [w for w in person_wrists.get(stable_id, [])
                  if w["confidence"] is None or w["confidence"] >= min_wrist_conf]
        if not wrists:
            continue
        best = min(wrists, key=lambda w: weighted_gap(w, obj_box, confidence_weight))
        raw_gap = gap_to_box(best["x"], best["y"], obj_box)
        weighted = weighted_gap(best, obj_box, confidence_weight)
        gaps[stable_id] = {"wrist_gap_px": round(raw_gap, 2),
                           "relative_gap": round(weighted / max_gap, 3),
                           "wrist_xy": (best["x"], best["y"])}
    return gaps


def ranked_candidates(gaps):
    candidates = [{"person_id": pid, "wrist_gap_px": g["wrist_gap_px"],
                   "relative_gap": g["relative_gap"]} for pid, g in gaps.items()]
    candidates.sort(key=lambda c: c["relative_gap"])
    return candidates


def estimate(obj_box, people, person_wrists, hand_gap_ratio=0.10,
             min_wrist_conf=0.35, ambiguity_margin=0.25, confidence_weight=0.0):
    """Return a provisional spatial holder, or UNKNOWN if ambiguous/too far."""
    candidates = ranked_candidates(person_gaps(
        obj_box, people, person_wrists, hand_gap_ratio, min_wrist_conf, confidence_weight))

    if not candidates:
        return None, "UNKNOWN", "no_visible_wrist", candidates
    first = candidates[0]
    if first["relative_gap"] > 1.0:
        return None, "UNKNOWN", "wrists_not_near_object", candidates
    if (len(candidates) > 1 and candidates[1]["relative_gap"] <= 1.0
            and candidates[1]["relative_gap"] - first["relative_gap"] < ambiguity_margin):
        return None, "UNKNOWN", "ambiguous_two_people", candidates
    return first["person_id"], "HELD", "wrist_proximity_only", candidates


def motion_label(history, motion_px=12.0, consistency_ratio=0.5):
    """Compare object and wrist displacement over a window of (frame, center, wrist) samples."""
    if len(history) < 2:
        return None
    (_, c0, w0), (_, c1, w1) = history[0], history[-1]
    obj_dx, obj_dy = c1[0] - c0[0], c1[1] - c0[1]
    obj_disp = math.hypot(obj_dx, obj_dy)
    if obj_disp < motion_px:
        return "static"
    residual = math.hypot(obj_dx - (w1[0] - w0[0]), obj_dy - (w1[1] - w0[1]))
    return "carried" if residual <= consistency_ratio * obj_disp else "inconsistent"


def box_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class EvidencePossession:
    """Stateful possession for Config F1 (only used with --evidence-possession).

    Acquisition needs either object motion that follows the wrist or sustained
    proximity. Changing holder needs motion for the new candidate. The holder is
    kept through ambiguous frames and short pose dropouts. None of this infers
    contact from proximity alone.
    """

    def __init__(self, hand_gap_ratio=0.10, min_wrist_conf=0.35, ambiguity_margin=0.25,
                 confidence_weight=1.0, motion_window=6, motion_px=12.0,
                 consistency_ratio=0.5, acquire_frames=5, change_frames=3, grace_frames=5):
        self.hand_gap_ratio = hand_gap_ratio
        self.min_wrist_conf = min_wrist_conf
        self.ambiguity_margin = ambiguity_margin
        self.confidence_weight = confidence_weight
        self.motion_window = motion_window
        self.motion_px = motion_px
        self.consistency_ratio = consistency_ratio
        self.acquire_frames = acquire_frames
        self.change_frames = change_frames
        self.grace_frames = grace_frames
        self.holder = {}
        self.unobserved = {}
        self.tracks = {}

    def observe_missing(self, object_id):
        """The object was not detected; drop its per-person near-run state."""
        for key in [k for k in self.tracks if k[0] == object_id]:
            del self.tracks[key]

    def _advance_tracks(self, object_id, frame_index, center, gaps, near_ids):
        for key in [k for k in self.tracks if k[0] == object_id and k[1] not in near_ids]:
            del self.tracks[key]
        for pid in near_ids:
            key = (object_id, pid)
            state = self.tracks.get(key)
            if state is None or state["last"] != frame_index - 1:
                state = {"last": frame_index, "streak": 0, "carry": 0, "motion": None, "hist": []}
                self.tracks[key] = state
            state["last"] = frame_index
            state["streak"] += 1
            state["hist"].append((frame_index, center, gaps[pid]["wrist_xy"]))
            del state["hist"][:-(self.motion_window + 1)]
            state["motion"] = motion_label(state["hist"], self.motion_px, self.consistency_ratio)
            state["carry"] = state["carry"] + 1 if state["motion"] == "carried" else 0

    def _occluded_carry(self, holder, object_id, center, people, gaps, near_ids):
        """Keep a holder whose wrists dropped out, only while the object sits in their body box."""
        if near_ids or holder in gaps or self.unobserved.get(object_id, 0) >= self.grace_frames:
            return False
        person = next((p for p in people if p["object_id"] == holder), None)
        if person is None:
            return False
        b = person["bbox"]
        return b["x1"] <= center[0] <= b["x2"] and b["y1"] <= center[1] <= b["y2"]

    def update(self, frame_index, object_id, box, people, person_wrists):
        """Return (holder_id, status, reason, candidates, evidence) for one visible object."""
        gaps = person_gaps(box, people, person_wrists, self.hand_gap_ratio,
                           self.min_wrist_conf, self.confidence_weight)
        candidates = ranked_candidates(gaps)
        near = [c for c in candidates if c["relative_gap"] <= 1.0]
        near_ids = {c["person_id"] for c in near}
        center = box_center(box)
        self._advance_tracks(object_id, frame_index, center, gaps, near_ids)

        previous = self.holder.get(object_id)
        top = near[0] if near else None
        top_state = self.tracks.get((object_id, top["person_id"])) if top else None
        if previous in gaps:
            self.unobserved[object_id] = 0

        holder, status, reason = None, "UNKNOWN", None
        if len(near) > 1 and near[1]["relative_gap"] - near[0]["relative_gap"] < self.ambiguity_margin:
            holder, reason = previous, "ambiguous_two_people"
        elif previous is not None and previous in near_ids:
            if top["person_id"] == previous:
                holder, status, reason = previous, "HELD", "holder_continuity"
            elif top_state["carry"] >= self.change_frames:
                holder, status, reason = top["person_id"], "HELD", "holder_change_confirmed"
            else:
                holder, status, reason = previous, "HELD", "holder_continuity_contested"
        elif previous is not None and self._occluded_carry(previous, object_id, center, people,
                                                          gaps, near_ids):
            self.unobserved[object_id] = self.unobserved.get(object_id, 0) + 1
            holder, status, reason = previous, "HELD", "temporary_occlusion_carry"
        else:
            if previous is None:
                if top is None:
                    reason = "no_visible_wrist" if not candidates else "wrists_not_near_object"
                elif top_state["carry"] >= 1:
                    holder, status, reason = top["person_id"], "HELD", "motion_consistent_acquire"
                elif top_state["streak"] >= self.acquire_frames:
                    holder, status, reason = top["person_id"], "HELD", "sustained_proximity_acquire"
                else:
                    reason = "acquisition_pending"
            else:
                if top is None:
                    reason = "wrists_not_near_object"
                elif top_state["carry"] >= self.change_frames:
                    holder, status, reason = top["person_id"], "HELD", "holder_change_confirmed"
                else:
                    reason = "holder_change_pending"

        if holder is None:
            self.holder.pop(object_id, None)
        else:
            self.holder[object_id] = holder
        evidence = {"motion": top_state["motion"] if top_state else None,
                    "near_frames": top_state["streak"] if top_state else 0,
                    "carry_frames": top_state["carry"] if top_state else 0,
                    "unobserved_frames": self.unobserved.get(object_id, 0)}
        return holder if status == "HELD" else None, status, reason, candidates, evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True,
                   help="Original, unannotated source video")
    p.add_argument("--tracks", type=Path, required=True,
                   help="Persistent-identity entities JSONL (not raw YOLO tracks)")
    p.add_argument("--object-id", action="append", default=[],
                   help="Stable object ID, e.g. object_001 (can repeat)")
    p.add_argument("--pose-model", default="yolo11n-pose.pt")
    p.add_argument("--pose-imgsz", type=int, default=960)
    p.add_argument("--min-iou", type=float, default=0.15)
    p.add_argument("--min-wrist-conf", type=float, default=0.35)
    p.add_argument("--hand-gap-ratio", type=float, default=0.10)
    p.add_argument("--output-dir", type=Path, default=Path("results/interaction"))
    p.add_argument("--infer-unheld", action="store_true",
                   help="Experimental: treat a stationary object outside person boxes, away from visible wrists, as UNHELD")
    p.add_argument("--unheld-min-frames", type=int, default=8)
    p.add_argument("--unheld-motion-px", type=float, default=12.0)
    p.add_argument("--evidence-possession", action="store_true",
                   help="Experimental Config F1: motion-consistency acquisition, holder continuity "
                        "and short occlusion carry (stateful). Default off = Config A behaviour.")
    p.add_argument("--wrist-conf-weight", type=float, default=1.0,
                   help="Evidence mode only: inflate wrist gaps by (1 + w*(1-confidence))")
    args = p.parse_args()

    import cv2

    if not args.video.exists() or not args.tracks.exists():
        p.error("Input video or JSONL file not found; run from the project root")

    # Collect stable IDs first so every frame has an explicit UNKNOWN record
    # when a tracked object is temporarily not detected.
    object_ids = set(args.object_id)
    if not object_ids:
        with args.tracks.open("r", encoding="utf-8") as src:
            for line in src:
                if line.strip():
                    for obj in json.loads(line)["tracks"]:
                        if obj["class_name"] != "person" and obj.get("object_id"):
                            object_ids.add(obj["object_id"])
    if not object_ids:
        print("WARNING: no tracked object identities. Writing empty possession records rather than inventing transfers.")

    # Fail fast: an --object-id argument by itself must NOT count as evidence
    # that the corresponding object exists in the input. Check mapped tracks
    # before loading the pose model or processing the video.
    detected_objects = set()
    detected_people = set()
    matched_frames = 0
    with args.tracks.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            frame_data = json.loads(line)
            frame_has_requested_object = False
            for t in frame_data.get("tracks", []):
                stable_id = t.get("object_id")
                if stable_id is None:
                    continue
                if t.get("class_name") == "person":
                    detected_people.add(stable_id)
                elif stable_id in object_ids:
                    detected_objects.add(stable_id)
                    frame_has_requested_object = True
            matched_frames += int(frame_has_requested_object)

    absent_objects = object_ids - detected_objects
    if absent_objects:
        p.error(
            "No mapped detections for requested object ID(s): "
            + ", ".join(sorted(absent_objects))
            + ". The JSONL may have object_id: null everywhere. "
            "Check this video's identity-resolved JSONL."
        )
    if not detected_people:
        print("WARNING: no tracked person identities; possession will remain UNKNOWN")
    print(
        "Validated candidate identities (may be provisional): "
        f"objects={sorted(detected_objects)}, "
        f"persons={sorted(detected_people)}, "
        f"frames_with_requested_object={matched_frames}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / f"{args.video.stem}_possession.jsonl"
    out_video = args.output_dir / f"{args.video.stem}_possession_preview.mp4"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width, height = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Bad video metadata")
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        # The preview is for inspection only; JSONL results do not depend on it.
        print(f"WARNING: could not open preview writer for {out_video}; skipping preview")
        writer = None

    model = None
    if detected_people and detected_objects:
        from ultralytics import YOLO
        model = YOLO(args.pose_model)
    recent_centers = {}
    evidence_tracker = (EvidencePossession(args.hand_gap_ratio, args.min_wrist_conf,
                                           confidence_weight=args.wrist_conf_weight)
                        if args.evidence_possession else None)
    count = 0
    try:
        with args.tracks.open("r", encoding="utf-8") as src, \
             out_jsonl.open("w", encoding="utf-8") as dst:
            for raw in src:
                if not raw.strip():
                    continue
                tracked = json.loads(raw)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Video ended before the tracking JSONL")
                if tracked["frame_index"] != count:
                    raise ValueError(f"Expected frame {count}, got {tracked['frame_index']}")
                ts = tracked.get("timestamp_sec")
                if ts is not None and abs(ts - count / fps) > 0.5 / fps:
                    raise ValueError(
                        f"Tracking timestamp {ts:.3f}s does not match video frame time "
                        f"{count / fps:.3f}s; tracks and video must be the same (proxy) stream")
                people = [t for t in tracked["tracks"]
                          if t["class_name"] == "person" and t.get("object_id")]
                objects = {t["object_id"]: t for t in tracked["tracks"]
                           if t["class_name"] != "person" and t.get("object_id")
                           and t["object_id"] in object_ids}

                if model is not None and people:
                    pose_result = model.predict(frame, conf=0.30,
                                                imgsz=args.pose_imgsz, verbose=False)[0]
                    wrists = assign_pose_to_people(people, pose_result, args.min_iou)
                else:
                    wrists = {}
                for person in people:
                    name = person["object_id"]
                    for w in wrists.get(name, []):
                        if w["confidence"] is not None and w["confidence"] < args.min_wrist_conf:
                            continue
                        cv2.circle(frame, (round(w["x"]), round(w["y"])),
                                   6, (0, 255, 255), -1)
                        cv2.putText(frame, name, (round(w["x"]), max(20, round(w["y"])-10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

                records = []
                for oid in sorted(object_ids):
                    if oid not in objects:
                        if evidence_tracker is not None:
                            evidence_tracker.observe_missing(oid)
                        records.append({"object_id": oid, "holder_id": None,
                                        "class_name": None,
                                        "status": "UNKNOWN", "confidence": None,
                                        "object_detected": False,
                                        "reason": "object_not_detected",
                                        "candidates": []})
                        continue
                    obj = objects[oid]
                    box = xyxy(obj["bbox"])
                    evidence = None
                    if evidence_tracker is not None:
                        holder, status, reason, candidates, evidence = evidence_tracker.update(
                            count, oid, box, people, wrists)
                    else:
                        holder, status, reason, candidates = estimate(
                            box, people, wrists, args.hand_gap_ratio, args.min_wrist_conf)
                    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    history = recent_centers.setdefault(oid, [])
                    history.append((count, center))
                    if len(history) > args.unheld_min_frames:
                        del history[:-args.unheld_min_frames]
                    # Optional experimental UNHELD: needs a stationary object,
                    # visible wrists far from object, and no overlap with people.
                    if (args.infer_unheld and status == "UNKNOWN"
                            and reason == "wrists_not_near_object"
                            and len(history) >= args.unheld_min_frames
                            and history[-1][0] - history[0][0] == args.unheld_min_frames - 1
                            and max(math.dist(center, point) for _, point in history)
                            <= args.unheld_motion_px
                            and all(box_iou(box, xyxy(p["bbox"])) < 0.01 for p in people)):
                        status, reason = "UNHELD", "stationary_outside_people_provisional"
                    records.append({"object_id": oid, "holder_id": holder,
                                    "class_name": obj["class_name"],
                                    "status": status, "confidence": None,
                                    "object_detected": True,
                                    "reason": reason, "candidates": candidates})
                    if evidence is not None:
                        records[-1]["evidence"] = evidence
                    a,b,c,d = map(round, box)
                    cv2.rectangle(frame, (a,b), (c,d), (80,220,80), 2)
                    cv2.putText(frame, f"{oid}: {holder or 'UNKNOWN'} (provisional)",
                                (max(a,0),max(20,b-10)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.46, (80,220,80), 2)

                dst.write(json.dumps({
                    "video_id": tracked["video_id"],
                    "frame_index": count,
                    "timestamp_sec": tracked["timestamp_sec"],
                    "persons": [{"person_id": p["object_id"],
                                 "wrists": wrists.get(p["object_id"], [])} for p in people],
                    "possessions": records,
                    "provisional": True
                }) + "\n")
                if writer is not None:
                    writer.write(frame)
                count += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    print(f"Processed {count} frames")
    print(f"Saved proximity estimates: {out_jsonl}")
    if writer is not None:
        print(f"Saved annotated preview: {out_video}")
    print("CAUTION: HELD and optional UNHELD are only geometric hypotheses; review all events.")


if __name__ == "__main__":
    main()
