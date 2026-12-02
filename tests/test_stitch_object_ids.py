from stitch_object_ids import stitch


def obj_frame(idx, track_id, object_id, class_name, box):
    x1, y1, x2, y2 = box
    return {
        "frame_index": idx,
        "timestamp_sec": idx / 30,
        "tracks": [{
            "track_id": track_id,
            "class_name": class_name,
            "object_id": object_id,
            "identity_status": "provisional",
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }],
    }


def fragment(track_id, object_id, class_name, start, end, box):
    return [obj_frame(i, track_id, object_id, class_name, box) for i in range(start, end + 1)]


def logical_ids(frames):
    return {t["track_id"]: t["object_id"] for f in frames for t in f["tracks"]}


BOX = (100, 100, 200, 200)
NEAR = (105, 102, 205, 202)


def test_fragment_split_by_short_gap_is_relinked():
    frames = fragment("book_1", "object_001", "book", 0, 9, BOX) + \
        fragment("book_2", "object_002", "book", 15, 24, NEAR)
    _, accepted, _, changed = stitch(frames, max_gap=10, max_distance_factor=1.5, min_margin=0.25)
    assert [(m["src"], m["dst"]) for m in accepted] == [("book_1", "book_2")]
    assert logical_ids(frames)["book_2"] == "object_001"
    assert changed == 10


def test_gap_beyond_limit_is_not_merged():
    frames = fragment("book_1", "object_001", "book", 0, 9, BOX) + \
        fragment("book_2", "object_002", "book", 50, 60, NEAR)
    _, accepted, candidates, _ = stitch(frames, max_gap=10, max_distance_factor=1.5, min_margin=0.25)
    assert accepted == [] and candidates == 0


def test_co_visible_tracks_are_never_merged():
    frames = fragment("book_1", "object_001", "book", 0, 20, BOX) + \
        fragment("book_2", "object_002", "book", 20, 30, NEAR)
    _, accepted, _, _ = stitch(frames, max_gap=10, max_distance_factor=1.5, min_margin=0.25)
    assert accepted == []


def test_different_classes_are_not_merged():
    frames = fragment("book_1", "object_001", "book", 0, 9, BOX) + \
        fragment("bottle_2", "object_002", "bottle", 15, 24, NEAR)
    _, accepted, _, _ = stitch(frames, max_gap=10, max_distance_factor=1.5, min_margin=0.25)
    assert accepted == []


def test_distant_reappearance_is_not_merged():
    frames = fragment("book_1", "object_001", "book", 0, 9, BOX) + \
        fragment("book_2", "object_002", "book", 15, 24, (700, 100, 800, 200))
    _, accepted, _, _ = stitch(frames, max_gap=10, max_distance_factor=1.5, min_margin=0.25)
    assert accepted == []
