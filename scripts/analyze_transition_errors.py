"""Phase 3: frame-level breakdown of pilot_v2 possession-transition errors.

Reuses analyse_run() from analyze_tcn_pilot_v2.py. Writes only to results/failure_analysis/phase3_v1/.
Each matched boundary error is expressed in frames (1 frame = 1/fps seconds) so that a median of
0.0 s can be checked directly against exact frame agreement.
"""

import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_tcn_pilot_v2 as an  # noqa: E402
import evaluate_tcn_pilot as ev  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "failure_analysis" / "phase3_v1"
MODES = ("tcn", "hybrid")


def summarise(seed, mode, results):
    errors = [(e, r["fps"]) for r in results for e in r["errors"]]
    frames = [round(e * fps) for e, fps in errors]
    n_gt = sum(r["onset"]["n"] + r["offset"]["n"] for r in results)
    n_matched = sum(r["onset"]["matched"] + r["offset"]["matched"] for r in results)
    exact = sum(1 for f in frames if f == 0)
    return {
        "seed": seed, "mode": mode, "gt_boundaries": n_gt, "matched": n_matched,
        "unmatched": n_gt - n_matched, "exact_frame_matches": exact,
        "exact_frame_fraction": round(exact / n_matched, 4) if n_matched else None,
        "median_abs_error_sec": round(statistics.median([abs(e) for e, _ in errors]), 4) if errors else None,
        "mean_signed_error_frames": round(statistics.mean(frames), 3) if frames else None,
        "max_abs_error_frames": max((abs(f) for f in frames), default=None),
    }, Counter(frames)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    vids = sorted(p.stem for p in ev.DATASET_DIR.glob("IMG_*.npz"))
    identity = ev.load_identity_context(vids)

    summary_rows, hist_rows = [], []
    for seed in an.SEEDS:
        for mode in MODES:
            results = [an.analyse_run(seed, mode, vid, identity[vid], []) for vid in vids]
            row, hist = summarise(seed, mode, results)
            summary_rows.append(row)
            hist_rows += [{"seed": seed, "mode": mode, "error_frames": f, "count": c}
                          for f, c in sorted(hist.items())]

    with (args.out / "transition_error_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.out / "transition_error_frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "mode", "error_frames", "count"])
        writer.writeheader()
        writer.writerows(hist_rows)
    for row in summary_rows:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
