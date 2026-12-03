# Defence Technical Guide: Object-Transfer Detection Pipeline

This guide explains how the system works: architecture, each module, every hyperparameter with its default, the assumptions, and the limitations. Results, experiments and likely questions are in [DEFENCE_EXPERIMENTS_AND_QA.md](./DEFENCE_EXPERIMENTS_AND_QA.md).

---

## 1. What the system does

Input: a short phone video (MOV, about 120 fps raw; a 30 fps MP4 proxy is used for processing) of 2–3 people passing a small object (book, cup or bottle).

Output for each video:
1. Per-frame tracked people and objects with provisional IDs.
2. Per-frame possession estimate per object: `HELD(person)`, `UNHELD`, or `UNKNOWN`.
3. Temporal events: `HANDOVER`, `PICKUP`, `PUT_DOWN`, each with a timestamp, a confidence and a `validation_status`.
4. A per-object history (`history.json`) summarising possession runs and events.

The system is **not trained**. All models are used as released (pretrained YOLO detector, tracker and pose models). Event rules and thresholds are hand-written. No model weights were fine-tuned.

---

## 2. Architecture

```
raw MOV (120 fps)  ──►  30 fps MP4 proxy (data/processed_videos)
                             │
  [1] Detection + tracking   src/tracking/run_tracking.py        YOLO11s + BoT-SORT
                             │  *_tracks.jsonl  (tracker IDs)
  [2] Identity resolution    src/tracking/resolve_identity.py    provisional object_NNN / person_NNN IDs
                             │  *_entities.jsonl
  [3] Stitching (optional)   src/tracking/stitch_object_ids.py   merges same-class object tracklets (off in Config A)
                             │  *_entities.jsonl (stitched)
  [4] Pose + possession      src/interaction/estimate_possession.py   YOLO11n-pose + wrist/box geometry
                             │  *_possession.jsonl
  [5] Event detection        src/transfer/detect_transfer.py     rules over stable possession runs
                             │  *_events.json
  [6] History                src/history/build_history.py        per-object aggregation (observation only)
                             │  *_history.json

  Orchestration:  scripts/run_batch.py  (runs stages 1–6 per video, skips finished stages)
  Evaluation:     src/evaluation/evaluate_events.py  (compares events with ground truth, one split at a time)
  Dataset:        src/dataset/prepare_dataset.py, data/splits/manifest.csv, data/annotations/*.json
```

Key design rule: **each stage reads files written by the previous stage.** Any stage can be rerun alone, and the batch driver skips a stage whose output already exists unless `--force` is given.

### 2.1 Repository layout (relevant parts)

| Path | Purpose |
|---|---|
| `scripts/run_batch.py` | Batch driver for one split (`development`, `test`, `all`). |
| `scripts/detector_coverage.py` | Per-frame detector coverage check (yolo11s vs yolo11m). Diagnostic only. |
| `src/tracking/run_tracking.py` | YOLO + BoT-SORT tracking, writes annotated video and JSONL. |
| `src/tracking/resolve_identity.py` | Converts tracker IDs to provisional `object_NNN` / `person_NNN`. Optional verified map. |
| `src/tracking/stitch_object_ids.py` | Conservative automatic merge of same-class object tracklets. |
| `src/interaction/estimate_possession.py` | Pose association, wrist/box geometry, possession states, evidence-based mode (`EvidencePossession`). |
| `src/transfer/detect_transfer.py` | Event rules: HANDOVER / PICKUP / PUT_DOWN. |
| `src/history/build_history.py` | Per-object history from possession and events. |
| `src/evaluation/evaluate_events.py` | Event precision, recall, F1, midpoint timing error. Requires `--split`. |
| `src/dataset/prepare_dataset.py` | Builds `data/splits/manifest.csv`, chooses the split. |
| `config/` | Custom BoT-SORT variants used only in experiments E1 and E2. |
| `tests/test_estimate_possession.py` | 25 unit tests for possession, including the evidence mode. |
| `results/experiments/` | One folder per experiment (A_default is the frozen reference). |
| `results/test_frozen_v1/` | The single held-out run. Do not rerun. |
| `docs/` | Provenance log, technical report, presentation plan, this guide. |

---

## 3. Module details

### 3.1 Detection and tracking (`run_tracking.py`)

- Detector: **`yolo11s.pt`** (Ultralytics, COCO pretrained), input size **960**, confidence **0.15**.
- Classes kept (COCO IDs): **0 person, 39 bottle, 41 cup, 73 book**.
- Tracker: **BoT-SORT**, stock Ultralytics config `botsort.yaml`. No ReID model (`with_reid: False`).
- Output: one JSON line per frame with `track_id`, class, bounding box (`x1,y1,x2,y2`), score, and an annotated MP4 for visual inspection.

Stock BoT-SORT values (Ultralytics 8.4.212), used by Config A:

| Parameter | Value | Meaning |
|---|---|---|
| `track_high_thresh` | 0.25 | Detections at or above this start or continue tracks in the first match stage. |
| `track_low_thresh` | 0.10 | Second-stage association for low-score boxes. |
| `new_track_thresh` | 0.25 | Score needed to start a new track. |
| `track_buffer` | 30 frames | How long a lost track is kept alive. |
| `match_thresh` | 0.8 | Association threshold. |
| `gmc_method` | sparseOptFlow | Camera-motion compensation (helps with a moving phone). |
| `with_reid` | False | Appearance re-identification disabled. |

`config/custom_botsort.yaml` is an extra variant (`track_buffer` 50, `with_reid` true). No reported experiment uses it.

Note: the `--conf 0.15` detector threshold is below the tracker's `track_high_thresh` 0.25. Detections between 0.15 and 0.25 are used only in the second association stage and cannot start tracks. This is why experiment E1 (lowering only `new_track_thresh`) had no effect.

### 3.2 Identity resolution (`resolve_identity.py`)

- Groups tracker IDs into **provisional** entities: `person_NNN` and `object_NNN`.
- Persons and objects are kept apart. Book/cup/bottle tracks can be linked to one another because the tracker often confuses them.
- Tracks shorter than **`--min-track-frames` = 3** are not given an entity.
- An optional verified identity map can be supplied with `--identity-map`. It is **not** used by default. Only entries marked `identity_status: "verified"` are applied, and only within their frame ranges. The repo contains one map, `config/identity_map.json`, for a demo video (`demo2`). It is not used by any reported experiment. `run_batch.py` looks for `config/identity_maps/<video>.json`, which does not exist, so no batch run applies a map.
- Limitation: a tracker ID switch splits one physical object into two entities. Identity correctness has **not** been verified against visual evidence for the dev or test set. No strict identity accuracy is claimed.

### 3.3 Stitching (`stitch_object_ids.py`), optional

Purpose: join two object tracklets that are the same physical object but were split by a short detection gap.

Rules (all must hold):
- Same object class.
- Non-overlapping in time, with a gap of at most **`--max-gap-frames`** (default 10; the B and C experiments used 24).
- Spatial continuity: centre distance at most **`--max-distance-factor` × box size** (default 1.5).
- Margin check: the chosen candidate must beat the next-best candidate by at least **`--min-margin`** (default 0.25).
- No ground-truth labels, no manual IDs, and no synthetic detections for missing frames.

Status: **off in Config A.** B (gap 24) changed no dev TP/FP/FN and slightly worsened timing (mean midpoint 0.453 s vs 0.404 s). Merge correctness (whether it ever joins two different objects) has **not** been verified visually.

### 3.4 Pose and possession (`estimate_possession.py`)

**Pose.** YOLO11n-pose (`yolo11n-pose.pt`) at input size **640**, run independently of the tracker. Each pose result is matched to a tracked person by one-to-one IoU with `--min-iou` **0.15**. Wrist keypoints are COCO indices **9 (left)** and **10 (right)**. A wrist is used only if `x > 0` and `y > 0`.

**Geometry.** For each object, the gap from a wrist to the object box is computed (0 if the wrist is inside the box), in pixels. The "near" threshold is per person: `max_gap = clamp(person_box_height × hand_gap_ratio, 12 px, 100 px)`, with `hand_gap_ratio` **0.10**. A wrist is near when its gap is at most `max_gap`.

**Config A possession rules (`estimate()`):**
- A wrist counts only if its keypoint confidence is at least **`--min-wrist-conf` 0.35**.
- The object is `HELD(person)` when a qualifying wrist is near the box.
- The object is `UNKNOWN` when there is no pose, the wrist is low-confidence, or the object is not detected.
- `UNHELD` is produced only when **`--infer-unheld`** is set (experimental). In the default configuration it is never emitted, so `PICKUP` and `PUT_DOWN` detection depends on this flag and on the event rules below.

**Evidence mode (`--evidence-possession`, Config F1, experimental).** Implemented in the `EvidencePossession` class. It is **not** part of the frozen configuration. It adds:
- Object–hand motion consistency: each (object, person) pair is labelled `static`, `carried` or `inconsistent` from object-centre and wrist displacement over a **6-frame** window, with `motion_px` **12**.
- Previous-holder continuity: a holder change needs **3** consecutive frames of evidence (`change_frames`).
- Sustained acquisition: a new holder needs **5** frames of proximity (`acquire_frames`).
- Temporary occlusion carry: a visible previous holder keeps the object for up to **5** frames (`grace_frames`) when the object is briefly not detected.
- Ambiguity: when two people are within **0.25** (`ambiguity_margin`) of the same score, the object is `UNKNOWN`, not assigned.
- Wrist-confidence weighting: the gap is multiplied by `1 + w × (1 − conf)`, with `--wrist-conf-weight` **1.0**.
- Proximity alone never produces `HELD`. It must be sustained and consistent.

Possession states: `HELD(person_id)`, `UNHELD`, `UNKNOWN(reason)`. `UNKNOWN` is kept distinct from `UNHELD`: UNKNOWN means no evidence, UNHELD means evidence that nobody holds it.

**Limitation.** All possession is a **geometric proxy** (wrist near box). It is not physical contact. Camera pan can make a stationary object look "carried" (see the 2D image-motion limitation in section 6).

### 3.5 Event detection (`detect_transfer.py`)

Input: stable runs of possession per object (a run is a contiguous block of the same state).

Defaults:

| Parameter | Default | Meaning |
|---|---|---|
| `--min-held-frames` | 5 | Minimum stable HELD run. |
| `--min-unheld-frames` | 5 | Minimum stable UNHELD run. |
| `--bridge-unknown-frames` | 2 | Short UNKNOWN gaps inside a run are bridged. |
| `--max-transition-sec` | 1.2 | Max time between the end of one run and the start of the next. |
| `--cooldown-sec` | 0.6 | Suppresses repeated events with the same type, source and target. |

Rules:
- **HANDOVER:** stable HELD(A) followed by stable HELD(B) within 1.2 s, with no third holder in between. An UNKNOWN gap is allowed.
- **PICKUP / PUT_DOWN:** a stable HELD run and a stable UNHELD run adjacent within 1.2 s. An UNHELD run between two holders turns the pair into PUT_DOWN then PICKUP, not HANDOVER.
- `validation_status` is `SUPPORTED` only when an explicit direct cue is present in the event window. No current module supplies that cue, so in practice every event is `PROVISIONAL`.
- Each event carries start and end times, the object ID and the people involved. Its `confidence` is a **heuristic score** (0.55 base, plus bonuses for stable runs, an ambiguity nearby or an explicit cue, capped at 0.95). It is **not** a calibrated probability.

Assumption: a HANDOVER is two holders with a short transition. Anything that does not fit these rules is not reported.

### 3.6 History (`build_history.py`)

Reads the possession and event files and writes per-object statistics: counts of each state, the holder timeline, and the detected events. This is an **observation summary**, not ground truth. `UNKNOWN` stays `UNKNOWN`. It is not used for scoring.

### 3.7 Evaluation (`evaluate_events.py`)

- Matching: a predicted event matches a ground-truth event when the **type is equal** and the **midpoints are within 1.0 s** (`tolerance`). Each GT event matches at most one prediction.
- Reports TP, FP, FN, precision, recall, F1, and mean absolute midpoint error over matched events.
- `--split` is **required** (`development` or `test`). This makes it impossible to run the test split by accident.
- Does **not** measure identity correctness, boundary (start/end) accuracy, or PUT_DOWN (no PUT_DOWN ground truth exists in the matching set).

### 3.8 Batch driver (`run_batch.py`)

Runs stages 1–6 per video in a split. Important flags:

| Flag | Default | Purpose |
|---|---|---|
| `--split` | `development` | Dataset split to run. `test` refuses to run while the manifest's scenario column is unlabeled. `--allow-provisional-test` overrides that check and must not be used for reported results. |
| `--converted-dir` | None | Use `data/processed_videos` (30 fps). **Must be set** for the reproducible timeline. |
| `--model` | `yolo11s.pt` | Detector. |
| `--tracker` | `botsort.yaml` | Tracker config. |
| `--imgsz` | 960 | Detector input size. |
| `--conf` | 0.15 | Detector confidence. |
| `--pose-model` / `--pose-imgsz` | `yolo11n-pose.pt` / 640 | Pose model. |
| `--infer-unheld` | off | Experimental provisional UNHELD cue. |
| `--evidence-possession` | off | Config F1 possession. |
| `--stitch-max-gap-frames` | 0 (off) | Enables stitching when > 0. |
| `--force` | off | Rerun and overwrite. |
| `--dry-run` | off | Print commands only. |

A timestamp guard raises an error if the proxy and raw timelines disagree.

---

## 4. Frozen configuration (Config A)

This is the reference used for the held-out run.

```
detector      yolo11s.pt, imgsz 960, conf 0.15, classes 0/39/41/73
tracker       botsort.yaml (stock, section 3.1)
identity      min_track_frames 3, no verified map
stitching     off
pose          yolo11n-pose.pt, imgsz 640, min_iou 0.15, min_wrist_conf 0.35, hand_gap_ratio 0.10
possession    --infer-unheld off, --evidence-possession off
events        min_held 5, min_unheld 5, bridge_unknown 2, max_transition 1.2 s, cooldown 0.6 s
evaluation    type match, midpoint tolerance 1.0 s
video         converted 30 fps proxies in data/processed_videos
```

Reproduce (development):
```
.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results/experiments/A_default
.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results/experiments/A_default --output results/experiments/A_default/development_event_evaluation.csv --overwrite
```

Tests: `.venv/bin/python -m pytest -q tests` (25 passing).

Environment: Python 3.12, ultralytics 8.4.212, opencv 5.0.0, torch 2.15.0 (MPS on macOS).

---

## 5. Assumptions

1. **Pretrained models are adequate.** COCO-trained YOLO detects people and small objects reasonably. Fine-tuning was not done because there are no box-level labels (only event-level annotations), and it was optional.
2. **Wrist near a box means a hand is near the object.** This is a proxy. It does not mean contact or a grip.
3. **The camera is roughly stable, or the motion compensation is good enough.** BoT-SORT with sparseOptFlow is used for this.
4. **Two or three people, one object at a time per transfer.** Multi-object videos are handled by processing each object separately.
5. **A HANDOVER is a short transition between two holders.** Longer gaps become PUT_DOWN + PICKUP or nothing.
6. **Ground-truth events are the reference.** They were annotated by the team from the video. Their accuracy is not independently verified (see section 6.6).
7. **The 30 fps proxy timeline is the one annotated.** Using the 120 fps raw timeline shifts frame indices and breaks reproduction.
8. **The dev/test split is a provisional stratified split.** It was made by a scripted function (`provisional_test_indices` in `prepare_dataset.py`) so that each scenario has one test video where possible. It is marked `SCENARIO_STRATIFIED` and is provisional, not random.

---

## 6. Limitations (state these at the defence)

1. **Possession is a geometric proxy.** Wrist-near-box is not proof of holding. The `HELD` label may be wrong when a hand is near but not gripping.
2. **Event counts are low.** Config A detects 6 of 16 development events (recall 0.375), and 1 of 7 held-out events (recall 0.143).
3. **Identity correctness is unverified.** Provisional `object_NNN` and `person_NNN` IDs can split or merge real entities. No strict identity accuracy is reported.
4. **Stitching correctness is unverified.** It is conservative and off by default. Whether it ever merges two different objects was not checked visually.
5. **Camera motion.** A panning camera can make a stationary object appear `carried` in 2D image motion. The evidence mode partly mitigates this but does not fix it.
6. **Ground-truth issues.** Three annotation files (`IMG_1587`, `IMG_1591`, `IMG_1606`) have uncommitted edits in the working tree. `IMG_1606` (a held-out test video) was revised after a team member viewed the clip. This is disclosed in the defence documents. The test set is therefore not fully clean.
7. **Test set use.** The held-out set has been run once with Config A. This is a second exposure if the test set is ever run again. Do not rerun without disclosure.
8. **Determinism.** BoT-SORT determinism across runs has not been tested. Repeated runs have not been compared.
9. **Zero-track object.** IMG_1599's book has no tracked frames, so its events cannot be detected.
10. **Pose association.** Pose boxes are matched to tracked people by IoU ≥ 0.15. When two people overlap heavily, a wrist can be assigned to the wrong person.
11. **PUT_DOWN** has no ground-truth events in the matching set, so its precision is not measured.
12. **Timing.** Midpoint error is measured only for matched events. It is not measured for missed or extra events.

---

## 7. Changes made in this project round (summary)

- Phase A: explicit `--split` in the evaluator, baseline preservation, and a provenance log (`docs/PHASE_A_BASELINE_PROVENANCE.md`).
- Phase 1: reproduced the historical baseline using the 30 fps proxy timeline.
- Detector and tracker experiments (D1, E1, E2). No change adopted.
- Evidence-based possession (F1) with 7 new unit tests. Not adopted, because it lost one true positive.
- Documentation: technical report and README updated with the dev-only experiment results.

For exact numbers see [DEFENCE_EXPERIMENTS_AND_QA.md](./DEFENCE_EXPERIMENTS_AND_QA.md).
