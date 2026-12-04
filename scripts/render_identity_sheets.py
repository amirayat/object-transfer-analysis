"""Render annotated contact sheets for manual identity verification.

Each sheet shows evenly spaced frames from a processed video with the
provisional tracker boxes (persons blue, objects yellow), the tracker fragment
IDs, and the wrist positions used by the possession estimator. The sheets are
review aids only: they do not write any labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "experiments" / "A_default"
OUT_DIR = ROOT / "results" / "identity_verification" / "sheets"

PERSON_COLOR = (255, 120, 0)  # BGR blue
OBJECT_COLOR = (0, 215, 255)  # BGR yellow
WRIST_COLOR = (0, 0, 255)  # BGR red


def read_jsonl(path: Path) -> dict[int, dict]:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["frame_index"]] = row
    return rows


def draw_frame(frame, tracks_row, entities_row, possession_row, scale: float):
    canvas = frame.copy()
    object_by_track = {}
    if entities_row:
        for track in entities_row["tracks"]:
            object_by_track[track["track_id"]] = track["object_id"]
    for track in tracks_row["tracks"] if tracks_row else []:
        box = track["bbox"]
        is_person = track["class_name"] == "person"
        color = PERSON_COLOR if is_person else OBJECT_COLOR
        x1, y1, x2, y2 = (int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"]))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 6)
        label = f"{object_by_track.get(track['track_id'], '?')} {track['track_id']}"
        cv2.putText(canvas, label, (x1, max(40, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)
    if possession_row:
        for person in possession_row["persons"]:
            for wrist in person["wrists"]:
                cv2.circle(canvas, (int(wrist["x"]), int(wrist["y"])), 18, WRIST_COLOR, -1)
    return cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def render(video_id: str, columns: int, count: int, scale: float) -> Path:
    capture = cv2.VideoCapture(str(ROOT / "data" / "processed_videos" / f"{video_id}.mp4"))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    tracking = RESULTS / video_id / "tracking"
    tracks = read_jsonl(tracking / f"{video_id}_tracks.jsonl")
    entities = read_jsonl(tracking / f"{video_id}_entities.jsonl")
    possession = read_jsonl(RESULTS / video_id / "interaction" / f"{video_id}_possession.jsonl")

    indices = np.linspace(0, total - 1, count).round().astype(int)
    tiles = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {index} of {video_id}")
        tile = draw_frame(frame, tracks.get(int(index)), entities.get(int(index)), possession.get(int(index)), scale)
        header = f"{video_id} f{int(index)} t={index / fps:.2f}s"
        cv2.putText(tile, header, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 4)
        tiles.append(tile)
    capture.release()

    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    sheet = np.vstack(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / f"{video_id}_sheet.jpg"
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_ids", nargs="+")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--scale", type=float, default=0.25)
    args = parser.parse_args()
    for video_id in args.video_ids:
        print(render(video_id, args.columns, args.count, args.scale))


if __name__ == "__main__":
    main()
