"""Build a static HTML page for manual review of the proposed dev identity map.

For each development recording the page shows the rendered contact sheet
(see render_identity_sheets.py) next to the proposed GT -> tracker mapping,
object fragment frame ranges, and the review status. Reviewers record their
decision in the JSON map themselves; this script only reads it.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "interaction"))

from identity_labels import default_map_path, load_identity_map  # noqa: E402

REVIEW_DIR = ROOT / "results" / "identity_verification"
OUTPUT = REVIEW_DIR / "review.html"


def _frames_text(frames):
    lo, hi = frames
    return f"{lo} to {'end' if hi is None else hi}"


def _video_section(video_id, entry, sheet_rel):
    person_rows = "".join(
        f"<tr><td>{html.escape(gt)}</td><td>{html.escape(tr)}</td></tr>"
        for gt, tr in sorted(entry["person_map"].items())
    )
    object_rows = "".join(
        f"<tr><td>{html.escape(gt)}</td><td>{html.escape(f['tracker_object_id'])}</td>"
        f"<td>{html.escape(str(f['source_track']))}</td><td>{_frames_text(f['frames'])}</td></tr>"
        for gt, fragments in sorted(entry["object_map"].items())
        for f in fragments
    )
    eligible = "yes" if entry.get("training_eligible") else "no"
    return f"""
<section>
  <h2>{html.escape(video_id)}</h2>
  <p>{html.escape(entry.get('notes', ''))}</p>
  <p>Training eligible: <strong>{eligible}</strong></p>
  <img src="{html.escape(sheet_rel)}" alt="contact sheet for {html.escape(video_id)}">
  <table><caption>Person mapping</caption>
    <tr><th>GT person</th><th>Tracker person</th></tr>{person_rows}</table>
  <table><caption>Object fragments (inclusive frames, 30 fps)</caption>
    <tr><th>GT object</th><th>Tracker object</th><th>Source track</th><th>Frames</th></tr>{object_rows}</table>
</section>"""


def build() -> Path:
    identity = load_identity_map(default_map_path(ROOT))
    sections = []
    for video_id, entry in identity["videos"].items():
        sheet = REVIEW_DIR / "sheets" / f"{video_id}_sheet.jpg"
        sheet_rel = sheet.relative_to(REVIEW_DIR).as_posix() if sheet.exists() else ""
        sections.append(_video_section(video_id, entry, sheet_rel))
    status = ("CONFIRMED by a human reviewer" if identity["human_confirmed"]
              else "NOT CONFIRMED: assistant-proposed mapping, awaiting human review")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Development identity review</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; max-width: 1200px; }}
img {{ width: 100%; border: 1px solid #ccc; }}
table {{ border-collapse: collapse; margin: 8px 0 20px; }}
td, th {{ border: 1px solid #bbb; padding: 4px 10px; text-align: left; }}
section {{ border-top: 2px solid #333; padding-top: 12px; margin-top: 24px; }}
.status {{ font-weight: bold; color: #a00; }}
</style></head>
<body>
<h1>Development identity review</h1>
<p class="status">Status: {html.escape(status)}</p>
<p>Source: <code>{html.escape(default_map_path(ROOT).relative_to(ROOT).as_posix())}</code>.
Sheets show evenly spaced frames with tracker boxes (persons blue, objects yellow) and
wrist points (red). Only the 11 development recordings are included.</p>
{''.join(sections)}
</body></html>
"""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(page, encoding="utf-8")
    return OUTPUT


if __name__ == "__main__":
    print(build())
