# Object Transfer Analysis

An automated pipeline that tracks objects and people in video and reports when an object is handed over between people. It is a KTU Computational Intelligence and Decision Making group project.

**Status:** The pipeline runs end to end. Development results: precision 1.000, recall 0.375, F1 0.545 (6 of 16 events found, 0 false positives). Held-out test results are in [Results](#results). Identity correctness is not verified (see [Limitations](#limitations)).

## What it does

For each video:

1. **Detection and tracking:** YOLO11 detection (`yolo11s.pt`) with BoT-SORT tracking, restricted to person and object classes.
2. **Identity resolution:** groups tracker IDs into entities.
3. **Possession estimation:** YOLO11 pose (`yolo11n-pose.pt`) gives wrist keypoints. For each tracked object, the pipeline decides whether a person is `HELD` (a wrist is close to the object), `UNHELD`, or `UNKNOWN`.
4. **Event detection:** temporal rules on possession sequences produce `HANDOVER` events (HELD by A, then HELD by B, within 1.2 s).
5. **History:** builds a per-video history from possession and events.
6. **Evaluation:** matches predicted events to annotated events by type and midpoint (tolerance 1.0 s).

The pretrained weights are used as released. No model is trained or fine-tuned in this project.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install ffmpeg            # only needed to create proxy videos
```

Package versions used: ultralytics 8.4.212, opencv-python 5.0.0.93, torch 2.15.0, numpy 2.5.4.

## Running

Create 30 fps proxy videos. The proxies are the reproducible input (see [Reproducibility](#reproducibility)):

```bash
.venv/bin/python scripts/convert_videos.py
```

Run the frozen configuration on the development set:

```bash
.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results
.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results --output results/development_event_evaluation.csv --overwrite
```

Run the held-out test set once (run after the configuration is frozen):

```bash
.venv/bin/python scripts/run_batch.py --split test --converted-dir data/processed_videos --results-dir results/test_frozen_v1
.venv/bin/python src/evaluation/evaluate_events.py --split test --results-dir results/test_frozen_v1 --output results/test_frozen_v1/test_event_evaluation.csv --overwrite
```

Run the unit tests:

```bash
.venv/bin/python -m pytest -q tests
```

Optional stages that are off in the frozen configuration:

- `--stitch-max-gap-frames N` merges fragmented tracker IDs of the same class. It is off by default (0).
- `--infer-unheld` produces `UNHELD` states from stable non-holding evidence. It is off by default.

## Reproducibility

`run_batch.py` reads the video passed to it. Tracking and possession must read the same frame stream. The stored baseline was produced from the 30 fps proxies in `data/processed_videos/`. Running on the raw 120 fps MOVs gives a different frame timeline and no events. Always pass `--converted-dir data/processed_videos`. A timestamp guard in `estimate_possession.py` rejects tracking files whose timestamps do not match the video. Details are in [docs/PHASE_A_BASELINE_PROVENANCE.md](docs/PHASE_A_BASELINE_PROVENANCE.md).

## Results

### Development set (11 videos, frozen configuration)

| Metric | Value |
|---|---|
| TP / FP / FN | 6 / 0 / 10 |
| Precision | 1.000 |
| Recall | 0.375 |
| F1 | 0.545 |
| Mean midpoint error (6 matched) | 0.404 s |

The historical baseline is reproduced exactly by the proxy-aligned pipeline. Stitching and UNHELD inference did not change these scores. See [docs/PHASE_A_BASELINE_PROVENANCE.md](docs/PHASE_A_BASELINE_PROVENANCE.md) section 5.

Later development-only experiments (D1, E1, E2, F1; sections 9 and 10 of the provenance document) did not improve F1. The evidence-based possession experiment F1 gave TP 5, FP 0, FN 11 (F1 0.476) against 0.545 for the frozen configuration. Config A is therefore kept as the reference, and the held-out results above are unchanged.

**Demo page.** A static page shows the precomputed results for all 17 clips (clip table with filters, tracked and possession videos, a timeline, and GT and predicted events). Generate it with `.venv/bin/python scripts/build_demo_data.py`, then serve it with `python3 -m http.server 8765` from `demo/` and open http://localhost:8765/index.html. The page is precomputed. It does not run the pipeline.

For defence preparation, see [docs/DEFENCE_TECHNICAL_GUIDE.md](docs/DEFENCE_TECHNICAL_GUIDE.md) (architecture, modules, hyperparameters, assumptions, limitations) and [docs/DEFENCE_EXPERIMENTS_AND_QA.md](docs/DEFENCE_EXPERIMENTS_AND_QA.md) (dataset split, experiments, results, conclusions, likely questions).

### Held-out test set (6 videos, run once)

Run once with the frozen configuration. No parameter was changed after seeing these results.

| Metric | Value |
|---|---|
| TP / FP / FN | 1 / 0 / 6 |
| Precision | 1.000 |
| Recall | 0.143 |
| F1 | 0.250 |
| Mean midpoint error (1 matched) | 0.650 s |

Per clip: IMG_1589 (simple handover) matched one HANDOVER. IMG_1603 (no transfer) correctly produced no events. IMG_1593 (2 GT), IMG_1597 (2 GT), IMG_1601 (1 PICKUP GT) and IMG_1606 (1 GT) produced no events.

The test set is not clean. IMG_1606 was reviewed by a team member and its ground truth was revised after that review (see the provenance document). Identity correctness was not verified on any test clip, so no identity accuracy is reported.

## Limitations

- **Recall is low.** Only `HANDOVER` events are produced. No `PICKUP` or `PUT_DOWN` events are found, in any configuration tested. Possession is mostly `UNKNOWN` because the object is often not detected.
- **Identity is not verified.** No per-video identity maps exist. Event matching checks type and time only, not who handed the object to whom.
- **Ground-truth revisions.** `IMG_1587`, `IMG_1591` and `IMG_1606` were revised by human review. `IMG_1606` was revised after a team member viewed a held-out test clip, so the test set is not fully held out. See the provenance document.
- **Confidence scores are heuristic,** not calibrated probabilities.
- **Preview videos** are not written for some clips (mpeg4 encoder failures). The JSON outputs do not depend on them.

## Repository layout

```
scripts/          batch runner and video conversion
src/tracking/     detection/tracking wrapper, identity resolution, ID stitching
src/interaction/  wrist-based possession estimation
src/transfer/     temporal event rules
src/history/      per-video history builder
src/evaluation/   event-level evaluation
src/dataset/, src/init_annotations.py   dataset preparation helpers
data/             splits, ground-truth annotations; raw and proxy videos
config/           identity map configuration
results/          per-video outputs, experiments, frozen snapshots
tests/            unit tests (pytest)
docs/             technical report, presentation/demo plan, provenance and reproducibility notes
demo/             static precomputed demo page (`index.html`); generated by `scripts/build_demo_data.py`
```
