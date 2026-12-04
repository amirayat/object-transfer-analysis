"""Regenerate the development training-readiness audit from the verified annotation layer.

Same computation as the "Regenerate training-readiness audit" button in the verification app.
It does not train or evaluate any model.

Run with:  .venv/bin/python scripts/build_training_readiness.py [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dashboard"))
sys.path.insert(0, str(ROOT / "src" / "interaction"))

import comparison_data as data  # noqa: E402
import verification_store as store  # noqa: E402
from identity_labels import default_map_path, load_identity_map  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "identity_verification" / "verified_training_readiness.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    videos = load_identity_map(default_map_path(ROOT))["videos"]
    verified_dir = store.default_verified_dir(ROOT)
    annotations, records, entities = {}, {}, {}
    for video_id in sorted(videos):
        annotations[video_id] = json.loads((data.ANNOTATIONS / f"{video_id}.json").read_text(encoding="utf-8"))
        records[video_id] = store.load_record(verified_dir, video_id)
        entities[video_id] = store.recording_entities(data.load_entities(video_id))

    decisions = store.load_eligibility(verified_dir)
    event_annotations = {vid: store.event_annotation_for(verified_dir, vid, decisions.get(vid), annotations[vid])
                         for vid in videos}
    report = store.build_readiness_report(videos, annotations, records, entities, decisions, event_annotations)
    store.write_readiness_report(args.out, report)
    print(f"Wrote {args.out.relative_to(ROOT)}")
    print(f"{'recording':<10} {'identity':<9} {'events':<7} {'pos':>5} {'neg':>5} {'masked':>7} {'ready':<6} reasons")
    for video_id, summary in report["recordings"].items():
        frames = summary["usable_training_frames"]
        print(f"{video_id:<10} {'YES' if summary['identity_verified'] else 'NO':<9} "
              f"{'YES' if summary['event_consistency']['consistent'] else 'NO':<7} "
              f"{frames['positive']:>5} {frames['negative']:>5} {frames['masked']:>7} "
              f"{'YES' if summary['training_ready'] else 'NO':<6} "
              f"{'; '.join(summary['readiness_reasons']) or '-'}")
    print(f"Training-ready recordings: {', '.join(report['training_ready_recordings']) or 'none'}")


if __name__ == "__main__":
    main()
