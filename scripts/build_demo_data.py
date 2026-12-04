"""Build demo/data.js, the data file for the static demo page.

Reads existing outputs only: the split manifest, the ground-truth annotations,
the frozen Config A development run, the single held-out run, the two
evaluation CSVs and the pilot_v1 / pilot_v2 out-of-fold evaluation summaries.
Writes demo/data.js. Nothing under data/ or results/ is changed.

Run from the repository root:
    .venv/bin/python scripts/build_demo_data.py
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'dashboard'))

import comparison_data  # noqa: E402

MANIFEST = ROOT / 'data/splits/manifest.csv'
ANNOTATIONS = ROOT / 'data/annotations'
DEV_RUN = ROOT / 'results/experiments/A_default'
TEST_RUN = ROOT / 'results/test_frozen_v1'
OUTPUT = ROOT / 'demo/data.js'
DEMO_DIR = OUTPUT.parent
MEDIA_DIR = DEMO_DIR / 'media'
MATCH_TOLERANCE_SEC = 1.0  # Default of src/evaluation/evaluate_events.py.
LEARNED_MODE_REASON = (
    'Learned possession outputs are out-of-fold and exist only for the development '
    'recordings. They are shown in the Streamlit comparison dashboard '
    '(src/dashboard/comparison_app.py). This static page shows the aggregated '
    'out-of-fold table instead of per-clip learned timelines.'
)


def possession_mode_status() -> dict:
    """Describe which possession modes this static page can show.

    Per-clip outputs are embedded only for the rules mode. The learned modes are
    marked unavailable here; their out-of-fold metrics are in learned_evaluation.
    In-sample final models are never shown.
    """
    status = {'rules': {'available': True, 'reason': 'Original geometric estimator (Config A).'}}
    for mode in comparison_data.MODE_ORDER:
        if mode != 'rules':
            status[mode] = {'available': False, 'reason': LEARNED_MODE_REASON}
    return status


def learned_evaluation() -> dict:
    """Return the out-of-fold possession and event comparison for the learned modes."""
    rows = comparison_data.oof_comparison()
    if rows is None:
        raise SystemExit('pilot_v1 or pilot_v2 evaluation summary is missing; run the evaluation scripts first')
    return {
        'protocol': (
            'Out-of-fold predictions only: leave-one-recording-out over the 10 development '
            'recordings with usable verified supervision (IMG_1599 has no tracked object '
            'fragments and is excluded). Held-out clips were not used for training, validation '
            'or thresholds. Final models fitted on all development recordings are in-sample '
            'and are not reported.'
        ),
        'statistics': 'v1 values are one run. v2 values are mean ± sample standard deviation over seeds 0-4.',
        'rows': rows,
    }


def web_path(path: Path) -> str:
    """Return a path relative to demo/ for use in the browser."""
    return Path(os.path.relpath(path, DEMO_DIR)).as_posix()


def browser_copy(src: Path, dst: Path) -> None:
    """Transcode src to H.264 at dst, skipping if dst is already up to date.

    The tracker writes MPEG-4 Part 2 (mpeg4), which most browsers cannot play.
    The copy is derived only for the demo; the original file is not changed.
    """
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(src),
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28', '-preset', 'medium',
         '-movflags', '+faststart', '-an', str(dst)],
        check=True,
    )


def read_eval_rows(path: Path) -> dict[str, dict]:
    with path.open(encoding='utf-8') as f:
        return {row['video_id']: row for row in csv.DictReader(f)}


def optional_float(value: str) -> float | None:
    return float(value) if value not in ('', None) else None


def load_clip(video_id: str, split: str, run_dir: Path, manifest_row: dict, eval_row: dict) -> dict:
    base = run_dir / video_id
    ann = json.loads((ANNOTATIONS / f'{video_id}.json').read_text(encoding='utf-8'))
    if ann.get('annotation_status') != 'ANNOTATED':
        raise SystemExit(f'{video_id}: annotation is not complete')
    events = json.loads((base / 'transfer' / f'{video_id}_events.json').read_text(encoding='utf-8'))
    history = json.loads((base / 'history' / f'{video_id}_history.json').read_text(encoding='utf-8'))
    sources = {
        'tracked': base / 'tracking' / f'{video_id}_tracked.mp4',
        'possession_preview': base / 'interaction' / f'{video_id}_possession_preview.mp4',
    }
    videos = {}
    for kind, src in sources.items():
        if not src.exists():
            raise SystemExit(f'{video_id}: missing {src}')
        dst = MEDIA_DIR / f'{video_id}_{kind}.mp4'
        browser_copy(src, dst)
        videos[kind] = web_path(dst)
    return {
        'video_id': video_id,
        'split': split,
        'scenario': manifest_row['scenario'],
        'gt': {
            'notes': ann.get('notes', ''),
            'people': ann.get('people', []),
            'objects': ann.get('objects', []),
            'events': ann['events'],
            'possession_intervals': ann.get('possession_intervals', []),
        },
        'pred': {
            'events': events['events'],
            'objects': [
                {
                    'object_id': obj['object_id'],
                    'class_name': obj['class_name'],
                    'observation_counts': obj['observation_counts'],
                    'possession_intervals': obj['possession_intervals'],
                }
                for obj in history['objects']
            ],
        },
        'metrics': {
            'TP': int(eval_row['TP']),
            'FP': int(eval_row['FP']),
            'FN': int(eval_row['FN']),
            'mean_abs_midpoint_error_sec': optional_float(eval_row['mean_abs_midpoint_error_sec']),
        },
        'videos': videos,
        'settings': events['settings'],
    }


def summarise(rows: list[dict]) -> dict:
    tp = sum(r['TP'] for r in rows)
    fp = sum(r['FP'] for r in rows)
    fn = sum(r['FN'] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Pooled midpoint error: each clip's mean is over its own matched events.
    weighted = [(r['mean_abs_midpoint_error_sec'], r['TP']) for r in rows
                if r['mean_abs_midpoint_error_sec'] is not None and r['TP'] > 0]
    total_matched = sum(t for _, t in weighted)
    mean_err = sum(e * t for e, t in weighted) / total_matched if total_matched else None
    return {
        'clips': len(rows),
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'precision': round(precision, 3),
        'recall': round(recall, 3),
        'f1': round(f1, 3),
        'mean_abs_midpoint_error_sec': round(mean_err, 3) if mean_err is not None else None,
    }


def main() -> None:
    with MANIFEST.open(encoding='utf-8') as f:
        manifest = {row['video_id']: row for row in csv.DictReader(f)}

    dev_eval = read_eval_rows(DEV_RUN / 'development_event_evaluation.csv')
    test_eval = read_eval_rows(TEST_RUN / 'test_event_evaluation.csv')
    if len(dev_eval) != 11 or len(test_eval) != 6:
        raise SystemExit(f'expected 11 development and 6 held-out clips, got {len(dev_eval)} and {len(test_eval)}')

    clips = []
    for video_id, row in sorted(manifest.items()):
        if row['split'] == 'development':
            clips.append(load_clip(video_id, 'development', DEV_RUN, row, dev_eval[video_id]))
        elif row['split'] == 'test':
            clips.append(load_clip(video_id, 'held_out', TEST_RUN, row, test_eval[video_id]))

    payload = {
        'config': 'Config A (frozen)',
        'match_tolerance_sec': MATCH_TOLERANCE_SEC,
        'possession_modes': possession_mode_status(),
        'learned_evaluation': learned_evaluation(),
        'settings': clips[0]['settings'],
        'summary': {
            'development': summarise([clip['metrics'] for clip in clips if clip['split'] == 'development']),
            'held_out': summarise([clip['metrics'] for clip in clips if clip['split'] == 'held_out']),
        },
        'clips': clips,
    }
    for clip in clips:
        del clip['settings']

    OUTPUT.write_text(
        '// Generated by scripts/build_demo_data.py. Do not edit by hand.\n'
        'window.DEMO_DATA = ' + json.dumps(payload, indent=2, ensure_ascii=False) + ';\n',
        encoding='utf-8',
    )
    for name, summary in payload['summary'].items():
        print(name, summary)
    print(f'wrote {OUTPUT.relative_to(ROOT)} with {len(clips)} clips')


if __name__ == '__main__':
    main()
