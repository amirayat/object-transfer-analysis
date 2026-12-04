import hashlib
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import ROOT

APP = ROOT / "src" / "dashboard" / "verification_app.py"
PROTECTED = [
    ROOT / "data" / "annotations" / "IMG_1586.json",
    ROOT / "config" / "identity_verification" / "dev_identity_map.json",
]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _new_app(monkeypatch, out_dir: Path) -> AppTest:
    monkeypatch.setenv("VERIFICATION_OUTPUT_DIR", str(out_dir))
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_save_and_reload_identity_and_gt_accept_with_temp_output(tmp_path, monkeypatch):
    out_dir = tmp_path / "verified"
    before = {p: _digest(p) for p in PROTECTED}

    at = _new_app(monkeypatch, out_dir)
    at.text_input(key="reviewer").input("tester").run()
    at.button(key="psave_IMG_1586_person_A").click().run()
    assert not at.exception
    at.button(key="gta_IMG_1586_0").click().run()
    assert not at.exception

    saved = json.loads((out_dir / "IMG_1586.json").read_text(encoding="utf-8"))
    decision = saved["identity"]["persons"]["person_A"]
    assert decision["action"] == "confirmed"
    assert decision["tracker_person_id"] == "person_002"
    assert decision["reviewer"] == "tester"
    accepted = [iv for iv in saved["intervals"] if iv["source"] == "accepted_original_gt"]
    assert accepted, saved["intervals"]
    assert accepted[0]["reviewer"] == "tester"

    reloaded = _new_app(monkeypatch, out_dir)
    markdown = " ".join(m.value for m in reloaded.markdown)
    assert "Status: **CONFIRMED**" in markdown
    assert "state **accepted**" in markdown

    assert {p: _digest(p) for p in PROTECTED} == before


def test_confirmed_object_without_tracked_fragment_is_not_shown_as_confirmed(tmp_path, monkeypatch):
    out_dir = tmp_path / "verified"
    out_dir.mkdir()
    decided = {"reviewer": "tester", "decided_at": "2026-12-04T00:00:00+00:00"}
    record = {
        "schema": "dev-verified-annotations-v1", "video_id": "IMG_1599",
        "identity": {
            "persons": {"person_A": dict(decided, action="confirmed", tracker_person_id="person_001",
                                         proposed_tracker_person_id="person_001")},
            "objects": {"object_A": dict(decided, action="confirmed", fragments=[], proposed_fragments=[])},
        },
        "intervals": [], "rejected_original_keys": [], "review_complete": None, "updated_at": None,
    }
    (out_dir / "IMG_1599.json").write_text(json.dumps(record), encoding="utf-8")

    at = _new_app(monkeypatch, out_dir)
    at.selectbox(key="video").select("IMG_1599").run()
    assert not at.exception
    markdown = " ".join(m.value for m in at.markdown)
    assert "Reviewed — object not tracked" in markdown
    assert "Status: **CONFIRMED** · proposed: none" not in markdown


def test_save_without_reviewer_name_writes_nothing(tmp_path, monkeypatch):
    out_dir = tmp_path / "verified"
    at = _new_app(monkeypatch, out_dir)
    at.button(key="psave_IMG_1586_person_A").click().run()
    assert not (out_dir / "IMG_1586.json").exists()
    assert any("reviewer name" in e.value for e in at.error)
