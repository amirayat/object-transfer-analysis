import copy
import json
from pathlib import Path

from person_metadata import (
    CORRECTION_SOURCE, ORIGINAL_SOURCE, effective_description, initial_holder_conflicts, load_metadata)
from possession_labels import derive_frame_labels

ROOT = Path(__file__).resolve().parents[1]
TIMESTAMPS = {f: f / 30 for f in range(151)}


def _annotation(person_a_text, person_b_text, holder_first="person_B"):
    return {
        "people": [{"person_id": "person_A", "description": person_a_text},
                   {"person_id": "person_B", "description": person_b_text}],
        "objects": [{"object_id": "object_A", "class_name": "book", "description": "book"}],
        "possession_intervals": [
            {"object_id": "object_A", "holder_id": holder_first, "status": "HELD", "start_sec": 0.0, "end_sec": 2.6},
            {"object_id": "object_A", "holder_id": None, "status": "UNKNOWN", "start_sec": 2.6, "end_sec": 3.5},
            {"object_id": "object_A", "holder_id": "person_A", "status": "HELD", "start_sec": 3.5, "end_sec": 5.0},
        ],
    }


def test_correction_replaces_display_text_and_original_is_kept_otherwise():
    metadata = {"IMG_X": {"person_A": {"description": "Corrected receiver"}}}
    assert effective_description(metadata, "IMG_X", "person_A", "Initial book holder") == (
        "Corrected receiver", CORRECTION_SOURCE)
    assert effective_description(metadata, "IMG_X", "person_B", "Other text") == (
        "Other text", ORIGINAL_SOURCE)


def test_missing_metadata_file_yields_empty_mapping(tmp_path):
    assert load_metadata(tmp_path) == {}


def test_initial_holder_claim_contradicting_timeline_is_flagged():
    annotation = _annotation("Initial book holder", "Book receiver", holder_first="person_B")
    conflicts = initial_holder_conflicts(annotation)
    assert set(conflicts) == {"person_A"}


def test_initial_holder_claim_matching_timeline_is_not_flagged():
    annotation = _annotation("Book receiver", "Initial book holder", holder_first="person_B")
    assert initial_holder_conflicts(annotation) == {}


def test_real_img_1587_conflict_is_flagged_without_correction_and_cleared_with_it():
    gt = json.loads((ROOT / "data/annotations/IMG_1587.json").read_text(encoding="utf-8"))
    metadata = load_metadata(ROOT / "data/verified_annotations")
    assert "IMG_1587" in metadata
    assert set(initial_holder_conflicts(gt)) == {"person_A"}
    assert initial_holder_conflicts(gt, metadata, "IMG_1587") == {}


def test_frame_labels_do_not_depend_on_person_descriptions():
    annotation = _annotation("Initial book holder", "Book receiver")
    relabelled = copy.deepcopy(annotation)
    relabelled["people"][0]["description"] = "completely different text"
    relabelled["people"][1]["description"] = "Initial book holder"
    assert derive_frame_labels(annotation, TIMESTAMPS) == derive_frame_labels(relabelled, TIMESTAMPS)
