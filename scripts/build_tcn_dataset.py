"""Build the development-only person-object training dataset for the TCN pilot.

Reads verified annotations, the identity map, eligibility decisions and the frozen rules-run tracking
and possession outputs. Writes one compressed array file per recording plus a provenance manifest.
It does not modify annotations, verified records, identity maps or frozen Config A outputs.

Run with:  .venv/bin/python scripts/build_tcn_dataset.py [--out-dir PATH]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dashboard"))
sys.path.insert(0, str(ROOT / "src" / "interaction"))

import comparison_data as data  # noqa: E402
import verification_store as store  # noqa: E402
from identity_labels import default_map_path, load_identity_map  # noqa: E402
from possession_labels import HELD, MASKED, NOT_HELD  # noqa: E402
from temporal_features import DEFAULT_MIN_WRIST_CONF, build_pair_sequences, read_frame_tracks, read_wrists  # noqa: E402
from tcn_dataset import build_recording_dataset  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "tcn_experiment" / "pilot_v1" / "dataset"
READINESS_REPORT = ROOT / "results" / "identity_verification" / "verified_training_readiness.json"
SPLITS_PATH = ROOT / "data" / "splits" / "manifest.csv"
DEV_SPLIT = "development"
SCHEMA = "tcn-pilot-dataset-v1"
# Explicit reviewer-directed exclusion: the object has no tracked fragments in this recording.
EXCLUDED = {"IMG_1599": "reviewer exclusion: object has no tracked fragments (MISSING_OBJECT_TRACK)"}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_splits(path=SPLITS_PATH):
    with open(path, newline="", encoding="utf-8") as source:
        return {row["video_id"]: row["split"] for row in csv.DictReader(source)}


def select_training_recordings(report, splits):
    """Development-split recordings the readiness audit marks training-ready, minus explicit exclusions.

    Held-out recordings can never enter this list. Raises if one does.
    """
    ready = sorted(report["training_ready_recordings"])
    held_out = [vid for vid in ready if splits.get(vid) != DEV_SPLIT]
    if held_out:
        raise ValueError(f"non-development recordings marked training-ready: {held_out}")
    return [vid for vid in ready if vid not in EXCLUDED]


def tracker_maps(effective):
    """GT -> tracker ID maps used by the label derivation. None means not verified."""
    persons = {gt: e["tracker_person_id"] if e["action"] in store.VERIFIED_ACTIONS else None
               for gt, e in effective["persons"].items()}
    objects = {gt: [(f["tracker_object_id"], f["first_frame"], f["last_frame"]) for f in e["fragments"]]
               if e["action"] in store.VERIFIED_ACTIONS else None
               for gt, e in effective["objects"].items()}
    return persons, objects


def check_supervised_observed(dataset, observed):
    """Every supervised frame must have both tracker IDs actually observed in that frame."""
    for pair in dataset["pairs"]:
        for t in np.flatnonzero(pair["y"] != MASKED):
            present = observed.get(int(t), set())
            if pair["object_tracker_id"] not in present or pair["person_tracker_id"] not in present:
                raise ValueError(f"{dataset['video_id']}: supervised frame {t} uses an untracked ID")


def object_distribution(labels):
    """HELD and NOT_HELD frame counts per GT object, before tracker-pair collision handling."""
    counts = {}
    for lab in labels:
        if lab.label == MASKED:
            continue
        entry = counts.setdefault(lab.object_id, {"positive": 0, "negative": 0})
        entry["positive" if lab.label == HELD else "negative"] += 1
    return counts


def build_recording(vid, ctx):
    annotation, record, map_entry = ctx["annotations"][vid], ctx["records"][vid], ctx["map"][vid]
    entities_path = data._entities_path(data.RULES_RUN, vid)
    possession_path = data.RULES_RUN / vid / "interaction" / f"{vid}_possession.jsonl"
    entities = store.recording_entities(data.load_entities(vid))
    effective = store.effective_identity(map_entry, record, annotation, entities["max_frame"])
    persons, objects = tracker_maps(effective)
    labels = store.verified_frame_labels(record, annotation, map_entry, entities)

    frames = read_frame_tracks(entities_path)
    n_frames = len(frames)
    if n_frames != entities["max_frame"] + 1:
        raise ValueError(f"{vid}: frame count {n_frames} does not match max frame {entities['max_frame']}")
    sequences = build_pair_sequences(frames, read_wrists(possession_path), DEFAULT_MIN_WRIST_CONF)
    dataset = build_recording_dataset(vid, labels, objects, persons, sequences, n_frames)
    check_supervised_observed(dataset, entities["observed"])
    return dataset, labels, {"entities": entities_path, "possession": possession_path}


def save_recording(out_dir, dataset):
    pairs = dataset["pairs"]
    if not pairs:
        raise ValueError(f"{dataset['video_id']}: no supervised pairs")
    path = out_dir / f"{dataset['video_id']}.npz"
    np.savez_compressed(
        path,
        X=np.stack([p["x"] for p in pairs]),
        Y=np.stack([p["y"] for p in pairs]),
        W=np.stack([p["w"] for p in pairs]),
        object_tracker_ids=np.array([p["object_tracker_id"] for p in pairs]),
        person_tracker_ids=np.array([p["person_tracker_id"] for p in pairs]),
    )
    return path


def provenance(vid, decision, rules_paths):
    files = {
        "gt_protected": data.ANNOTATIONS / f"{vid}.json",
        "verified_record": store.default_verified_dir(ROOT) / f"{vid}.json",
        "identity_map": default_map_path(ROOT),
        "eligibility_decisions": store.default_verified_dir(ROOT) / store.ELIGIBILITY_FILE,
        "entities": rules_paths["entities"],
        "rules_possession": rules_paths["possession"],
    }
    if decision and decision.get("event_annotation_version"):
        files["event_annotation_version"] = store.default_verified_dir(ROOT) / decision["event_annotation_version"]
    return {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for name, path in files.items() if path.exists()}


def build_bundle(out_dir):
    videos = load_identity_map(default_map_path(ROOT))["videos"]
    splits = load_splits()
    verified_dir = store.default_verified_dir(ROOT)
    annotations, records, entities_by_video = {}, {}, {}
    for vid in sorted(videos):
        annotations[vid] = json.loads((data.ANNOTATIONS / f"{vid}.json").read_text(encoding="utf-8"))
        records[vid] = store.load_record(verified_dir, vid)
        entities_by_video[vid] = store.recording_entities(data.load_entities(vid))
    decisions = store.load_eligibility(verified_dir)
    event_annotations = {vid: store.event_annotation_for(verified_dir, vid, decisions.get(vid), annotations[vid])
                         for vid in videos}
    report = store.build_readiness_report(videos, annotations, records, entities_by_video, decisions,
                                          event_annotations)
    training = select_training_recordings(report, splits)
    ctx = {"annotations": annotations, "records": records, "map": videos}

    out_dir.mkdir(parents=True, exist_ok=True)
    recordings, skipped = {}, {vid: reason for vid, reason in EXCLUDED.items()}
    for vid in training:
        dataset, labels, paths = build_recording(vid, ctx)
        npz_path = save_recording(out_dir, dataset)
        readiness = report["recordings"][vid]["usable_training_frames"]
        counts = dataset["counts"]
        recordings[vid] = {
            "npz": str(npz_path.relative_to(ROOT)),
            "n_frames": dataset["n_frames"],
            "n_pairs": len(dataset["pairs"]),
            "positive": counts["positive"],
            "negative": counts["negative"],
            "masked": counts["masked"],
            "class_weight": dataset["class_weight"],
            "masked_by_source": dataset["masked_by_source"],
            "by_object": object_distribution(labels),
            "readiness_positive": readiness["positive"],
            "readiness_negative": readiness["negative"],
            "matches_readiness": (counts["positive"], counts["negative"]) == (readiness["positive"], readiness["negative"]),
            "pairs_with_positive": sum(int(np.any(p["y"] == HELD)) for p in dataset["pairs"]),
            "pairs_negative_only": sum(int(np.any(p["y"] == NOT_HELD) and not np.any(p["y"] == HELD))
                                       for p in dataset["pairs"]),
            "provenance": provenance(vid, decisions.get(vid), paths),
        }
    totals = {k: sum(r[k] for r in recordings.values()) for k in ("positive", "negative", "masked")}
    manifest = {
        "schema": SCHEMA,
        "recordings_used": training,
        "recordings_skipped": skipped,
        "held_out_excluded": sorted(vid for vid, split in splits.items() if split != DEV_SPLIT),
        "feature_version": "pair-features-v1",
        "min_wrist_confidence": DEFAULT_MIN_WRIST_CONF,
        "label_semantics": "HELD=1 positive, NOT_HELD=0 negative, UNKNOWN/untracked/unverified/shared/collision=masked",
        "totals": totals,
        "recordings": recordings,
        "readiness_report_sha256": sha256_file(READINESS_REPORT) if READINESS_REPORT.exists() else None,
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def print_summary(manifest):
    print(f"{'recording':<10} {'pairs':>5} {'pos':>5} {'neg':>6} {'masked':>7} {'readiness':<10} weights")
    for vid, r in manifest["recordings"].items():
        ok = "match" if r["matches_readiness"] else "DIFFERS"
        print(f"{vid:<10} {r['n_pairs']:>5} {r['positive']:>5} {r['negative']:>6} {r['masked']:>7} {ok:<10} "
              f"{r['class_weight']}")
    t = manifest["totals"]
    print(f"TOTAL      positive={t['positive']} negative={t['negative']} masked={t['masked']}")
    for vid, reason in manifest["recordings_skipped"].items():
        print(f"skipped {vid}: {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = build_bundle(args.out_dir)
    print_summary(manifest)
    print(f"Wrote {(args.out_dir / 'dataset_manifest.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
