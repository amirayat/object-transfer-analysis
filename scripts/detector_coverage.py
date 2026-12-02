"""Per-frame object-detection coverage for development clips (detector comparison).

Runs a YOLO detector once at a low confidence floor on the 30 fps proxy videos and
stores, per frame, the highest confidence among the object classes used by the
pipeline (bottle 39, cup 41, book 73). Coverage at any threshold t is then the
fraction of frames whose best object score is >= t. This does not run the tracker.

Example:
    python scripts/detector_coverage.py --model yolo11s.pt --split development \
        --output-dir results/detector_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

OBJECT_CLASSES = (39, 41, 73)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('data/splits/manifest.csv'))
    p.add_argument('--videos-dir', type=Path, default=Path('data/processed_videos'))
    p.add_argument('--split', choices=['development', 'test'], default='development')
    p.add_argument('--model', default='yolo11s.pt')
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--conf-floor', type=float, default=0.01)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()

    import cv2
    from ultralytics import YOLO

    with args.manifest.open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == args.split]
    model = YOLO(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(args.model).stem
    summary = []
    for row in rows:
        vid = row['video_id']
        video = args.videos_dir / f'{vid}.mp4'
        cap = cv2.VideoCapture(str(video))
        best = []
        start = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(frame, conf=args.conf_floor, imgsz=args.imgsz,
                                classes=list(OBJECT_CLASSES), verbose=False)[0]
            scores = res.boxes.conf.tolist() if res.boxes is not None else []
            best.append(round(max(scores), 4) if scores else 0.0)
        cap.release()
        elapsed = time.time() - start
        out = args.output_dir / f'{vid}_{tag}_best_object_conf.json'
        out.write_text(json.dumps({'video_id': vid, 'model': args.model, 'imgsz': args.imgsz,
                                   'conf_floor': args.conf_floor, 'frames': len(best),
                                   'best_object_conf': best, 'seconds': round(elapsed, 1)}),
                       encoding='utf-8')
        cov = {t: sum(s >= t for s in best) / max(len(best), 1) for t in (0.05, 0.10, 0.15, 0.25)}
        print(f"{vid} {tag}: frames={len(best)} sec={elapsed:.0f} "
              + ' '.join(f'>={t}:{c:.2f}' for t, c in cov.items()), flush=True)
        summary.append({'video_id': vid, 'model': tag, 'frames': len(best),
                        **{f'cov_{t}': round(c, 3) for t, c in cov.items()},
                        'seconds': round(elapsed, 1)})
    with (args.output_dir / f'coverage_{tag}.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


if __name__ == '__main__':
    main()
