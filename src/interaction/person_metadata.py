"""Display-only person descriptions: reviewer corrections over the protected GT text.

Original GT person descriptions in data/annotations/ are never edited. A reviewer
correction is stored in data/verified_annotations/person_metadata.json and is used
only for display. No label derivation reads descriptions.
"""
import json
import re
from pathlib import Path

METADATA_FILENAME = "person_metadata.json"
ORIGINAL_SOURCE = "original_gt"
CORRECTION_SOURCE = "reviewer_correction"
INITIAL_HOLDER_CLAIM = re.compile(r"initial\s+(book\s+)?holder", re.IGNORECASE)


def load_metadata(directory):
    """Return {video_id: {person_id: correction}}; empty when no file exists."""
    path = Path(directory) / METADATA_FILENAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("videos", {})


def effective_description(metadata, video_id, person_id, original_text):
    """Return (text, source) for display. The original GT text is used when no correction exists."""
    correction = metadata.get(video_id, {}).get(person_id)
    if correction:
        return correction["description"], CORRECTION_SOURCE
    return original_text, ORIGINAL_SOURCE


def first_holders(annotation):
    """Set of persons who hold an object first in the GT HELD timeline, one per object."""
    held = sorted((iv for iv in annotation["possession_intervals"]
                   if iv["status"] == "HELD" and iv.get("holder_id")),
                  key=lambda iv: iv["start_sec"])
    first = {}
    for iv in held:
        first.setdefault(iv["object_id"], iv["holder_id"])
    return set(first.values())


def initial_holder_conflicts(annotation, metadata=None, video_id=None):
    """Persons whose effective description claims to be the initial holder but the GT timeline disagrees.

    Only initial-holder claims are checked. Other descriptive text is not evaluated.
    Returns {person_id: message}.
    """
    holders = first_holders(annotation)
    conflicts = {}
    for person in annotation["people"]:
        pid = person["person_id"]
        text, _ = effective_description(metadata or {}, video_id, pid, person["description"])
        if INITIAL_HOLDER_CLAIM.search(text) and pid not in holders:
            conflicts[pid] = (f"description says initial holder, but the GT timeline's first HELD "
                              f"holder is {sorted(holders) or 'none'}")
    return conflicts
