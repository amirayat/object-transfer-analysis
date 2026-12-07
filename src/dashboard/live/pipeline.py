"""Runs the frozen Config A pipeline on one uploaded clip as a detached worker.

The argument lists mirror scripts/run_batch.py with its default (Config A) flags. Optional
experimental flags are never added. The runner executes each stage as a fixed argv list with
no shell, writes status.json after every stage, and stops at the first failing stage.

Run as a script by the app: python src/dashboard/live/pipeline.py --session-dir <folder>
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import session_store as store  # noqa: E402

ROOT = store.ROOT
CONFIG_A = {
    "model": "yolo11s.pt",
    "tracker": "botsort.yaml",
    "imgsz": 960,
    "conf": 0.15,
    "classes": ["0", "39", "41", "73"],
    "pose_model": "yolo11n-pose.pt",
    "pose_imgsz": 640,
}
REPORT_SCRIPT = "src/dashboard/live/report_export.py"


def stage_commands(session_folder, video_id, python, ffmpeg):
    """Return (stage, argv, expected_output) tuples in execution order for one session.

    Pure function: it builds argv lists and paths only. It does not touch the filesystem.
    """
    folder = Path(session_folder)
    source = sorted((folder / "input").glob(f"{video_id}.*"))
    source = source[0] if source else folder / "input" / f"{video_id}.mov"
    proxy = folder / "proxy" / f"{video_id}.mp4"
    tracking = folder / "tracking"
    interaction = folder / "interaction"
    transfer = folder / "transfer"
    history = folder / "history"
    web = folder / "web"
    raw_tracks = tracking / f"{video_id}_tracks.jsonl"
    entities = tracking / f"{video_id}_entities.jsonl"
    resolved = tracking / f"{video_id}_resolved.jsonl"
    possession = interaction / f"{video_id}_possession.jsonl"
    preview = interaction / f"{video_id}_possession_preview.mp4"
    events_json = transfer / f"{video_id}_events.json"
    history_json = history / f"{video_id}_history.json"
    web_video = web / f"{video_id}_annotated.mp4"
    report_dir = folder / "reports"

    return [
        ("convert", [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(source),
                     "-map", "0:v:0", "-an", "-vf", "fps=30", "-c:v", "libx264", "-crf", "20",
                     "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(proxy)],
         proxy),
        ("track", [python, "src/tracking/run_tracking.py", "--video", str(proxy),
                   "--output", str(tracking), "--model", CONFIG_A["model"],
                   "--tracker", CONFIG_A["tracker"], "--imgsz", str(CONFIG_A["imgsz"]),
                   "--conf", str(CONFIG_A["conf"]), "--classes", *CONFIG_A["classes"],
                   "--max-frames", "0"], raw_tracks),
        ("identity", [python, "src/tracking/resolve_identity.py", "--tracks", str(raw_tracks),
                      "--output", str(resolved), "--entities-output", str(entities)], entities),
        ("possession", [python, "src/interaction/estimate_possession.py", "--video", str(proxy),
                        "--tracks", str(entities), "--output-dir", str(interaction),
                        "--pose-model", CONFIG_A["pose_model"],
                        "--pose-imgsz", str(CONFIG_A["pose_imgsz"])], possession),
        ("events", [python, "src/transfer/detect_transfer.py", "--input", str(possession),
                    "--output-dir", str(transfer)], events_json),
        ("history", [python, "src/history/build_history.py", "--possession", str(possession),
                     "--events", str(events_json), "--output", str(history_json)], history_json),
        ("preview", [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(preview),
                     "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", str(web_video)], web_video),
        ("report", [python, REPORT_SCRIPT, "--session-dir", str(folder)],
         report_dir / "run_summary.json"),
    ]


def run_command(argv, log_path):
    """Run one stage with no shell and send its output to a log file. Returns the exit code."""
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.run(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_pipeline(folder, runner=run_command, python=None, ffmpeg=None):
    """Run every stage in order. Stops at the first failure and marks later stages skipped.

    `runner(argv, log_path) -> returncode` is injectable so tests can run without video models.
    Returns the final state string.
    """
    folder = Path(folder)
    video_id = folder.name
    python = python or sys.executable
    ffmpeg = ffmpeg or shutil.which("ffmpeg") or "ffmpeg"
    status = store.read_status(folder)
    status["state"] = "running"
    status["runner_pid"] = os.getpid()
    status["started_at"] = _now()
    status["error"] = None
    commands = stage_commands(folder, video_id, python, ffmpeg)
    for stage, _, _ in commands:
        status["stages"][stage] = {"state": "pending", "seconds": None, "error": None}
    store.write_status(folder, status)

    run_started = time.monotonic()
    failed = None
    for stage, argv, expected in commands:
        if failed is not None:
            status["stages"][stage]["state"] = "skipped"
            store.write_status(folder, status)
            continue
        status["current_stage"] = stage
        status["stages"][stage]["state"] = "running"
        store.write_status(folder, status)
        log_path = folder / "logs" / f"{stage}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        code = runner(argv, log_path)
        elapsed = round(time.monotonic() - t0, 2)
        if code != 0:
            error = f"exit code {code}; see logs/{stage}.log"
        elif not Path(expected).exists():
            error = f"expected output missing: {Path(expected).relative_to(folder)}"
        else:
            error = None
        status["stages"][stage] = {"state": "failed" if error else "done", "seconds": elapsed, "error": error}
        store.write_status(folder, status)
        if error:
            failed = stage

    status["current_stage"] = None
    status["total_seconds"] = round(time.monotonic() - run_started, 2)
    status["finished_at"] = _now()
    status["runner_pid"] = None
    if failed:
        status["state"] = "failed"
        status["error"] = f"stage '{failed}' failed"
    else:
        status["state"] = "complete"
    store.write_status(folder, status)
    return status["state"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    folder = args.session_dir.resolve()
    if store.LIVE_ROOT.resolve() not in folder.parents or not store.SESSION_ID_PATTERN.fullmatch(folder.name):
        parser.error("session dir must be a live session under results/live_sessions/")
    state = run_pipeline(folder)
    return 0 if state == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
