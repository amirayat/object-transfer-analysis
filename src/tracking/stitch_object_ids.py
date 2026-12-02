"""Conservative automatic object-track stitching for tracked entity JSONL.

Read an existing *_entities.jsonl file produced by resolve_identity.py, link
non-overlapping same-class object tracklets using short time gaps and spatial
continuity, and write another entities file. Does NOT use ground-truth labels,
manually chosen IDs, or create detections for missing frames.

Example:
    python src/tracking/stitch_object_ids.py \
      --input results/IMG_1591_yolo11m/tracking/IMG_1591_entities.jsonl \
      --output results/IMG_1591_yolo11m/tracking/IMG_1591_entities_autostitched.jsonl \
      --max-gap-frames 10 --max-distance-factor 1.5

Every proposed merge is provisional. Check the printed pairs and inspect the
video. Conservative gating can intentionally miss real switches.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


OBJECT_CLASSES = {"book", "cup", "bottle"}


def box_stats(b):
    x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
    return ((x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, 0), max(y2 - y1, 0))


def make_tracklets(frames):
    groups = defaultdict(list)
    for frame in frames:
        idx = int(frame["frame_index"])
        for track in frame.get("tracks", []):
            if track.get("class_name") not in OBJECT_CLASSES:
                continue
            if not track.get("object_id") or not track.get("track_id"):
                continue
            if "bbox" not in track:
                continue
            groups[track["track_id"]].append((idx, track))
    out = {}
    for raw_id, entries in groups.items():
        entries.sort(key=lambda pair: pair[0])
        classes = {entry["class_name"] for _, entry in entries}
        logical_ids = {entry["object_id"] for _, entry in entries}
        if len(classes) != 1 or len(logical_ids) != 1:
            raise ValueError(f"Inconsistent class or entity ID for raw track {raw_id}")
        if len({i for i, _ in entries}) != len(entries):
            raise ValueError(f"Duplicate raw track {raw_id} in a frame")
        out[raw_id] = {
            "raw": raw_id,
            "logical": next(iter(logical_ids)),
            "class": next(iter(classes)),
            "first": entries[0][0],
            "last": entries[-1][0],
            "first_box": box_stats(entries[0][1]["bbox"]),
            "last_box": box_stats(entries[-1][1]["bbox"]),
            "frames": {i for i, _ in entries},
        }
    return out


def candidate(a, b, max_gap, max_distance_factor):
    if a["class"] != b["class"] or a["logical"] == b["logical"]:
        return None
    if a["last"] >= b["first"]:
        return None
    gap = b["first"] - a["last"] - 1
    if gap < 0 or gap > max_gap:
        return None
    ax, ay, aw, ah = a["last_box"]
    bx, by, bw, bh = b["first_box"]
    diagonal = max(math.hypot(aw, ah), math.hypot(bw, bh), 16.0)
    distance = math.hypot(bx - ax, by - ay)
    if distance > max_distance_factor * diagonal:
        return None
    size_a = max(aw * ah, 1.0)
    size_b = max(bw * bh, 1.0)
    size_ratio = max(size_a, size_b) / min(size_a, size_b)
    if size_ratio > 4.0:
        return None
    cost = distance / diagonal + 0.15 * gap / max(max_gap, 1) + 0.1 * math.log(size_ratio)
    return {"src": a["raw"], "dst": b["raw"], "gap": gap,
            "distance": round(distance, 1), "cost": round(cost, 3)}


def mutual_unique_links(tracklets, max_gap, max_distance_factor, min_margin):
    pairs = []
    tracks = list(tracklets.values())
    for a in tracks:
        for b in tracks:
            if a is b:
                continue
            link = candidate(a, b, max_gap, max_distance_factor)
            if link:
                pairs.append(link)
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for pair in pairs:
        outgoing[pair["src"]].append(pair)
        incoming[pair["dst"]].append(pair)
    for p in outgoing.values():
        p.sort(key=lambda x: x["cost"])
    for p in incoming.values():
        p.sort(key=lambda x: x["cost"])

    chosen = []
    for pair in sorted(pairs, key=lambda x: (x["cost"], x["src"], x["dst"])):
        outs = outgoing[pair["src"]]
        ins = incoming[pair["dst"]]
        if outs[0] is not pair or ins[0] is not pair:
            continue
        if len(outs) > 1 and outs[1]["cost"] - outs[0]["cost"] < min_margin:
            continue
        if len(ins) > 1 and ins[1]["cost"] - ins[0]["cost"] < min_margin:
            continue
        chosen.append(pair)
    return chosen, len(pairs)


def stitch(frames, max_gap, max_distance_factor, min_margin):
    tracklets = make_tracklets(frames)
    choices, pair_count = mutual_unique_links(
        tracklets, max_gap, max_distance_factor, min_margin
    )
    parent = {key: key for key in tracklets}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    accepted = []
    for link in choices:
        a, b = root(link["src"]), root(link["dst"])
        if a == b:
            continue
        left = [x for x in tracklets if root(x) == a]
        right = [x for x in tracklets if root(x) == b]
        # Never combine identities that coexist in any frame.
        occupied = set().union(*(tracklets[x]["frames"] for x in left))
        other = set().union(*(tracklets[x]["frames"] for x in right))
        if occupied.intersection(other):
            continue
        parent[b] = a
        accepted.append(link)

    components = defaultdict(list)
    for raw in tracklets:
        components[root(raw)].append(raw)
    mapping = {}
    for members in components.values():
        if len(members) <= 1:
            continue
        # Keep the first tracklet's entity ID as canonical for the merged group.
        earliest = min(members, key=lambda x: (tracklets[x]["first"], x))
        stable = tracklets[earliest]["logical"]
        for raw in members:
            mapping[raw] = stable

    changed_records = 0
    for frame in frames:
        seen = set()
        for track in frame.get("tracks", []):
            raw = track.get("track_id")
            if raw in mapping:
                old_id = track["object_id"]
                track["object_id"] = mapping[raw]
                if old_id != track["object_id"]:
                    track["identity_status"] = "provisional_auto_stitched"
                    track["identity_strategy"] = "temporal_spatial_track_stitch"
                    changed_records += 1
            oid = track.get("object_id")
            if oid and oid in seen:
                raise ValueError(f"Duplicate logical ID {oid} at frame {frame['frame_index']}")
            if oid:
                seen.add(oid)
    return frames, accepted, pair_count, changed_records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-gap-frames", type=int, default=10)
    p.add_argument("--max-distance-factor", type=float, default=1.5)
    p.add_argument("--min-margin", type=float, default=0.25)
    p.add_argument("--merge-log", type=Path, default=None,
                   help="Optional JSON file listing every accepted merge and the parameters used")
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Input and output must be different (preserve original results)")
    if args.max_gap_frames < 0 or args.max_distance_factor <= 0 or args.min_margin < 0:
        p.error("Invalid threshold values")
    frames = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if not frames:
        raise ValueError("Empty input")
    new_frames, links, candidates, changed = stitch(
        frames, args.max_gap_frames, args.max_distance_factor, args.min_margin
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for frame in new_frames:
            f.write(json.dumps(frame) + "\n")
    print(f"Frames: {len(frames)}; candidate links: {candidates}; merges: {len(links)}")
    for x in links:
        print(f"  {x['src']} -> {x['dst']} | gap={x['gap']} frames, "
              f"center_distance={x['distance']}px, cost={x['cost']}")
    print(f"Updated object references: {changed}")
    if args.merge_log:
        args.merge_log.parent.mkdir(parents=True, exist_ok=True)
        args.merge_log.write_text(json.dumps({
            "input": str(args.input),
            "parameters": {"max_gap_frames": args.max_gap_frames,
                           "max_distance_factor": args.max_distance_factor,
                           "min_margin": args.min_margin},
            "candidate_links": candidates,
            "accepted_merges": links,
            "updated_object_references": changed,
        }, indent=2), encoding="utf-8")
        print(f"Merge log: {args.merge_log}")
    print(f"Output: {args.output}")
    print("CAUTION: auto-stitches are provisional, not verified identities")


if __name__ == "__main__":
    main()
