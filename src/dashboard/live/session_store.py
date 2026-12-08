"""Session folders, upload checks and stage status for the live analysis app.

Each upload gets its own folder under results/live_sessions/. Nothing is written to the frozen
result folders. Session IDs are generated here with a live_ prefix, so an uploaded clip can never
share a video ID with a dataset recording and pick up a verified identity map by accident.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIVE_ROOT = ROOT / "results" / "live_sessions"
ALLOWED_SUFFIXES = (".mp4", ".mov")
MAX_UPLOAD_MB = 200
MAX_DURATION_SEC = 60.0
SESSION_ID_PATTERN = re.compile(r"live_[0-9a-f]{12}")
SUBDIRS = ("input", "proxy", "tracking", "interaction", "transfer", "history", "web", "reports", "logs")
STAGES = ("convert", "track", "identity", "possession", "events", "history", "preview", "report")


class UploadError(ValueError):
    """An upload failed the type, size or duration checks."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_session_id():
    return f"live_{uuid.uuid4().hex[:12]}"


def session_folder(session_id):
    """Return the folder for a session ID, rejecting anything that is not a generated ID."""
    if not SESSION_ID_PATTERN.fullmatch(session_id or ""):
        raise ValueError(f"Invalid session id: {session_id!r}")
    return LIVE_ROOT / session_id


def validate_upload(name, size_bytes):
    """Return the lower-case suffix of an accepted upload, or raise UploadError."""
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UploadError(f"Unsupported file type '{suffix or name}'. Use .mp4 or .mov.")
    if size_bytes <= 0:
        raise UploadError("The uploaded file is empty.")
    if size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    return suffix


def probe_duration_sec(path):
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is not installed (brew install ffmpeg).")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise UploadError("Could not read this video file.")
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise UploadError("Could not read the video duration.") from exc


def initial_status(session_id, source_name, duration_sec):
    return {
        "session_id": session_id,
        "state": "uploaded",
        "source_name": source_name,
        "duration_sec": round(duration_sec, 3),
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "current_stage": None,
        "runner_pid": None,
        "total_seconds": None,
        "error": None,
        "stages": {stage: {"state": "pending", "seconds": None, "error": None} for stage in STAGES},
    }


def progress_summary(status):
    """Summarise measured stage timings from status.json. Nothing is estimated."""
    stages = status["stages"]
    done = [s for s, info in stages.items() if info["state"] == "done"]
    failed = [s for s, info in stages.items() if info["state"] == "failed"]
    stage_seconds = sum(stages[s]["seconds"] or 0.0 for s in done)
    ranked = sorted(done, key=lambda s: stages[s]["seconds"] or 0.0, reverse=True)
    longest = ranked[0] if ranked else None
    second = ranked[1] if len(ranked) > 1 else None
    return {
        "total": len(stages),
        "done": len(done),
        "errors": len(failed),
        "stage_seconds": round(stage_seconds, 2),
        "percent": round(100.0 * len(done) / len(stages)) if stages else 0,
        "longest": longest,
        "longest_seconds": stages[longest]["seconds"] if longest else None,
        "longest_share": (100.0 * stages[longest]["seconds"] / stage_seconds
                          if longest and stage_seconds > 0 else None),
        "second": second,
        "second_seconds": stages[second]["seconds"] if second else None,
    }


def create_session(name, data):
    """Validate an upload, store it in a new session folder and return the session ID."""
    suffix = validate_upload(name, len(data))
    session_id = new_session_id()
    folder = session_folder(session_id)
    for sub in SUBDIRS:
        (folder / sub).mkdir(parents=True, exist_ok=True)
    source = folder / "input" / f"{session_id}{suffix}"
    source.write_bytes(data)
    try:
        duration = probe_duration_sec(source)
        if duration > MAX_DURATION_SEC:
            raise UploadError(f"The clip is {duration:.1f} s; the limit is {MAX_DURATION_SEC:.0f} s.")
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    write_status(folder, initial_status(session_id, name, duration))
    return session_id


def source_video(folder):
    """Return the stored upload for a session folder."""
    matches = sorted((folder / "input").glob(f"{folder.name}.*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one stored upload in {folder / 'input'}")
    return matches[0]


def read_status(folder):
    path = Path(folder) / "status.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(folder, status):
    """Write status.json atomically so the UI never reads a half-written file."""
    folder = Path(folder)
    status["updated_at"] = utc_now()
    tmp = folder / "status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    os.replace(tmp, folder / "status.json")


def list_sessions():
    """Return session IDs, newest first, that have a status file."""
    if not LIVE_ROOT.is_dir():
        return []
    found = [p for p in LIVE_ROOT.iterdir() if SESSION_ID_PATTERN.fullmatch(p.name) and (p / "status.json").exists()]
    return [p.name for p in sorted(found, key=lambda p: (p / "status.json").stat().st_mtime, reverse=True)]


def process_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # the process exists but belongs to another user
    except ValueError:
        return False
    return True
