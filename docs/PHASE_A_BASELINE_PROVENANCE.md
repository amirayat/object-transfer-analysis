# Phase A: Baseline Provenance and Discrepancies

This note records what the development baseline is, how it differs between git HEAD and the working copy, and what could and could not be reproduced. It does not change any ground truth or result file.

## 1. Frozen baseline

| Item | Location |
|---|---|
| Working-tree baseline (11 dev videos) | `results/snapshots/baseline_v1_working_tree/` |
| HEAD baseline (5-row CSV) | `results/snapshots/baseline_v1_head/` |
| Dev event result (working tree) | TP=6, FP=0, FN=10; precision 1.000, recall 0.375, F1 0.545 |

Reproduced with `src/evaluation/evaluate_events.py --split development --results-dir results` in this session.

Baseline events (type and midpoint match only, no identity check):

- IMG_1586 HANDOVER, IMG_1591, IMG_1592, IMG_1594, IMG_1596, IMG_1605 (one each).

## 2. HEAD CSV vs working copy

- `results/development_event_evaluation.csv` at HEAD has five rows. The working copy has all eleven.
- IMG_1602: HEAD row shows FN=1, working copy shows FN=0. GT for IMG_1602 has 0 events, so FN=0 is correct and the HEAD row is stale.
- IMG_1586: HEAD events were produced with `max_transition_sec=0.8` and had 0 events. The working copy uses `max_transition_sec=1.2` and has one HANDOVER. The 1.2 setting is what the working-copy baseline uses.

## 3. Ground-truth revisions (uncommitted in working tree)

- IMG_1587, IMG_1591, IMG_1606 annotations were revised by human review. Originals are at HEAD (`results/snapshots/baseline_v1_head/annotations/`).
- IMG_1606 was revised after a team member viewed the clip. IMG_1606 is a held-out test video, so this revision was made after viewing test data. It is disclosed here and must be stated in the report.
- No annotation was changed to match a prediction.

## 4. Possession is not reproducible from the current code

Experiment A runs the current code with defaults on the baseline tracking files (copied, not regenerated). It produces 0 events on all 11 dev videos.

Evidence (IMG_1586, 151 frames):

- Baseline: `object_001` HELD by person_001 for 19 frames. Current code: 5 frames.
- Bounding boxes and the object box are identical in both runs. The wrist coordinates differ.
- Frame 0 wrists agree to about 4 px. Frame 52 person_002 right wrist: baseline (1256, 733) vs current (1297, 854). This gap is enough to flip HELD to `wrists_not_near_object`.
- `estimate_possession.py` differs from HEAD only in the non-fatal preview writer. The possession logic is unchanged.
- Tested pose settings for frame 52 with `yolo11n-pose.pt` at imgsz 320, 480, 640, 800, 960, and 1280. None reproduces the baseline wrist coordinates.
- MPS and CPU give identical pose keypoints on frames 0, 52, and 100 (imgsz 640), so the compute device is not the cause.
- The `yolo11n-pose.pt` file (mtime 2026-11-15, sha256 `869e83fc...9319dc0`) predates the baseline commit (2026-11-26). The file was not replaced after the baseline was produced, but this does not prove the baseline used the same weights.

What is reproducible:

- The committed HEAD possession file `results/IMG_1586/interaction/IMG_1586_possession.jsonl` is byte-identical to the working-tree file.
- Running `src/transfer/detect_transfer.py` on that stored file gives one HANDOVER at 2.267 s (HELD `person_002` 68 frames, then `person_001` 19 frames), matching the working-tree baseline transfer output.
- So the baseline transfer result follows from the stored possession artifacts. The discrepancy is in re-running the possession step on this machine, not in the transfer rules.
- The committed HEAD transfer JSON for IMG_1586 uses `max_transition_sec` 0.8 and has 0 events. The working-tree baseline uses 1.2 and has the HANDOVER.

Root cause (found): timeline mismatch between the tracking stream and the video passed to possession.

- The stored tracking has 151 rows at 30 fps. The raw MOV is 605 frames at 119.95 fps. The 151-row tracking stream is therefore a 30 fps proxy in `data/processed_videos/IMG_1586.mp4` (151 frames, 30 fps).
- `scripts/run_batch.py` uses the raw MOV unless `--converted-dir` is given. Experiments A/B/C were run without `--converted-dir`. Possession therefore paired tracking row k with raw frame k, not with proxy frame k (raw frame 4k).
- Evidence: pose on raw frame 208 reproduces the stored frame-52 wrists (for example `person_001` right (367, 948) vs stored (365, 948)). Raw frame 52 does not.
- Re-running `estimate_possession.py` on the proxy with the baseline tracks reproduces the stored `IMG_1586_possession.jsonl` byte for byte.
- Fix: `estimate_possession.py` now raises if a tracking row's timestamp differs from the video frame time by more than half a frame. A regression test covers this (`tests/test_estimate_possession.py`). The raw-video run now fails loudly.
- Consequence: experiments A/B/C in the first pass were invalid. They are archived under `results/experiments/_archived_raw_timeline_*`. The valid runs must use `--converted-dir data/processed_videos`.
- Baseline reproduction status: the stored baseline is reproducible when the proxy videos are used. The earlier 0-event result came from the raw-video mismatch, not from the pose model or the device.


## 5. Experiments (all on the 11 dev videos, proxy-aligned, tracking copied from baseline)

Valid runs use `--converted-dir data/processed_videos`. The earlier 0-event runs used raw videos and are archived in `results/experiments/_archived_raw_timeline_*`.

| Config | Settings | Events (all HANDOVER) | TP | FP | FN | Precision | Recall | F1 | Mean midpoint error |
|---|---|---|---|---|---|---|---|---|---|
| A_default | current defaults | 6 | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 s |
| B_stitch24 | `--stitch-max-gap-frames 24` | 6 | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.453 s |
| C_stitch24_unheld | stitch 24 + `--infer-unheld` | 6 | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.453 s |

- Stitching at gap 10 merged nothing on every dev clip.
- Stitching at gap 24 accepted one merge each on IMG_1591, IMG_1592, IMG_1596, IMG_1604, and IMG_1605 (5 merges in total). It merged nothing on the other dev clips, including the negative clip IMG_1602.
- The handover's claim of three merges on IMG_1594 at gap 24 was not reproduced (zero merges on that clip).
- The first pass of this count read the wrong JSON key and reported zero merges everywhere. The corrected count reads `accepted_merges`.
- Stitching and UNHELD inference do not change the event score. Stitching slightly worsens timing (0.404 s to 0.453 s).
- With `--infer-unheld`, C produces 559 UNHELD possession frames, but no PICKUP or PUT_DOWN events. The event rules need a stable UNHELD segment next to a stable HELD segment within `max_transition_sec`. Possession is mostly UNKNOWN (for example `object_not_detected` on 1,658 frames in C), so these pairs rarely form.

### Dev-only transfer-rule sweep (possession from C, no pose re-run)

Each setting reruns `detect_transfer.py` on the C possession files. Results are in `results/experiments/sweep_transfer/`.

| Setting | Changed parameter | Events | TP | FP | FN | F1 |
|---|---|---|---|---|---|---|
| S0_default | none (1.2 s, bridge 2, min unheld 5) | 6 HANDOVER | 6 | 0 | 10 | 0.545 |
| S1_trans2 | `--max-transition-sec 2.0` | 6 HANDOVER | 6 | 0 | 10 | 0.545 |
| S2_trans3 | `--max-transition-sec 3.0` | 6 HANDOVER | 6 | 0 | 10 | 0.545 |
| S3_bridge10 | `--bridge-unknown-frames 10` | 6 HANDOVER | 6 | 0 | 10 | 0.545 |
| S4_trans2_minU3 | `--max-transition-sec 2.0 --min-unheld-frames 3` | 6 HANDOVER | 6 | 0 | 10 | 0.545 |
| S5_trans2_bridge10 | `--max-transition-sec 2.0 --bridge-unknown-frames 10` | 6 HANDOVER | 6 | 0 | 10 | 0.545 |

No transfer setting produces a PICKUP or PUT_DOWN, even the most permissive one. The transfer thresholds are not the limiting factor. Possession coverage is. Possession gate tuning (`--hand-gap-ratio`, `--min-iou`) was not run within the time available.

### Frozen configuration (chosen from dev results only)

- Chosen: Config A, the current code defaults. Stitching and `--infer-unheld` are off. Reasons: neither changes dev TP, FP or FN, and stitching slightly worsens timing.
- Frozen code fingerprint (before the held-out run): `git diff -- scripts/run_batch.py src/interaction/estimate_possession.py src/evaluation/evaluate_events.py` SHA-256 `d9a27621bf15c5b1d4a6b613dfcc35aa541edab6b27786a2d6c090efbfa94da1`. `src/tracking/stitch_object_ids.py` SHA-256 `f6d0a19c532a95b0171b323699a336391a36305a71049031c945501517361801`. `src/transfer/detect_transfer.py` SHA-256 `86c141dde0b0eb4b584d211f6857efd5d10e24a0e4b0992f5c3a46ceb4fb3bf2`.
- Test command: `scripts/run_batch.py --split test --converted-dir data/processed_videos --results-dir results/test_frozen_v1`. This is run once. No parameter is changed after seeing its results.
- Preview video writing (mpeg4/mp4v) failed on IMG_1594, IMG_1596, IMG_1599, IMG_1600, and IMG_1602. The failure previously aborted the run. It now only skips the preview. JSON outputs do not depend on the preview.

## 6. Ground-truth audit findings (not changed)

- Dev GT: 16 events total (1586=1, 1587=1, 1591=2, 1592=2, 1594=2, 1596=2, 1599=1 PICKUP, 1600=1 PICKUP, 1602=0, 1604=2, 1605=2).
- Test GT: 1589=1, 1593=2, 1597=2, 1601=1, 1603=0, 1606=1.
- Scenario labels differ from `data/splits/manifest.csv` for 1593, 1597, 1604, and 1605.
- IMG_1604 and IMG_1605 have identical event timings despite different notes and identities. Needs human review.
- IMG_1599 is labelled `put_down_pick_up` but has only one PICKUP annotation.
- IMG_1600 notes say HELD starts at 0.7 s, but the intervals say 2.3 s.
- IMG_1587 notes say 2.65–3.45 s, but the intervals say 2.6–3.533 s.

## 7. Limitations of the metric

`evaluate_events.py` matches event type and midpoint within 1.0 s. It does not check identity or exact boundaries. Matched events are not evidence of correct identities.

## 8. Held-out test run (frozen configuration, run once)

- Command: `scripts/run_batch.py --split test --converted-dir data/processed_videos --results-dir results/test_frozen_v1`, then `evaluate_events.py --split test --results-dir results/test_frozen_v1 --output results/test_frozen_v1/test_event_evaluation.csv --overwrite`.
- Log: `results/test_frozen_v1.log`. 6/6 clips completed, 0 failed.
- Result: TP=1, FP=0, FN=6. Precision 1.000, recall 0.143, F1 0.250. Mean midpoint error over the 1 match: 0.650 s.
- Per clip: IMG_1589 matched one HANDOVER (predicted 1.7–1.8 s). IMG_1603 (no transfer) correctly produced no events. IMG_1593 (2 GT), IMG_1597 (2 GT), IMG_1601 (1 PICKUP GT) and IMG_1606 (1 GT) produced no events.
- Disclosure: IMG_1606's ground truth was revised after a team member viewed this held-out clip. The test set is therefore not fully independent.
- Identity correctness was not verified. No identity claim is made.
- No parameters were changed after this run.


## 9. Development-only accuracy experiments (round 2, no test-set use)

All runs use the 11 development videos, proxy-aligned (`--converted-dir data/processed_videos`), the frozen possession and transfer code, and one changed detector or tracker setting relative to Config A. The held-out test set was not used. Reference numbers are from Config A (`results/experiments/A_default/`).

| Run | Change vs Config A | TP | FP | FN | P | R | F1 | Mean midpoint error |
|---|---|---|---|---|---|---|---|---|
| A_default | none (reference) | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 s |
| D1_yolo11m | detector yolo11m.pt | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.472 s |
| E1_newtrack015 | BoT-SORT `new_track_thresh` 0.15 only | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 s |
| E2_track_thresh015 | BoT-SORT `track_high_thresh` and `new_track_thresh` 0.15 | 5 | 0 | 11 | 1.000 | 0.312 | 0.476 | 0.402 s |

Notes:
- Detector coverage (`scripts/detector_coverage.py`, raw per-frame best object score, not tracked): fraction of frames with score ≥ 0.15 is yolo11s vs yolo11m: IMG_1586 0.78/0.99, IMG_1587 0.65/0.64, IMG_1591 0.73/0.92, IMG_1592 0.46/0.87, IMG_1599 0.20/0.51, IMG_1604 0.30/0.72, IMG_1605 0.42/0.48. Full table: `results/detector_comparison/`.
- Tracked object frames (yolo11s, Config A) are fewer than the detector coverage. IMG_1599 has 6 frames at score ≥ 0.25 yet 0 tracked object frames. The stored tracks have no object track at all.
- D1 (yolo11m) moves events between clips rather than adding them. It gains IMG_1596 (2 TP), IMG_1604 (1 TP) and loses IMG_1591 and IMG_1592 (1 TP each). Net TP is unchanged. The per-clip differences are one event each, so they are not a measurable improvement.
- E1 is a no-op. Ultralytics only starts tracks from detections ≥ `track_high_thresh` (`ultralytics/trackers/byte_tracker.py:337,500`), so lowering `new_track_thresh` alone changes nothing. Tracked output is identical to Config A.
- E2 admits low-score detections as tracks. It fragments tracks (IMG_1596 main book track 58 → 26 frames, plus extra low-confidence tracks) and covers only 5 more IMG_1599 frames. Net effect is one TP lost.
- Conclusion for round 2: no detector or tracker change improved development F1. Config A stays frozen. The remaining bottleneck is the low confidence of the book detection (IMG_1599 at score 0.20 for yolo11s), which lower thresholds do not solve cleanly.
- The E1 and E2 tracker configs are in `config/botsort_new_track_015.yaml` and `config/botsort_track_thresh_015.yaml`. The yolo11m run and both tracker runs are in `results/experiments/D1_yolo11m/`, `E1_newtrack015/` and `E2_track_thresh015/`.
- Phase 2c (evidence-based possession) was run afterwards as experiment F1; see section 10. Config A remains frozen.

## 10. Development-only experiment F1: evidence-based possession (no test-set use)

Change vs Config A: possession only, via `--evidence-possession` in `src/interaction/estimate_possession.py` (default `--wrist-conf-weight` 1.0). It adds per-(object, person) object-hand motion consistency (static / carried / inconsistent, from object-centre and wrist displacement over a 6-frame window), previous-holder continuity with a 3-frame change confirmation, a 5-frame sustained-proximity acquisition, a 5-frame temporary-occlusion carry for a visible holder, ambiguity-to-UNKNOWN when two people are within 0.25 of each other, and wrist-confidence inflation of the gap. Tracking, identity, detector and tracker are unchanged. Tracking outputs were copied from `results/experiments/A_default/<video>/tracking/`, so only pose, possession, events and history were re-run.

Command: `.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results/experiments/F1_evidence_possession --evidence-possession` (after copying the tracking folders). Evaluation: `.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results/experiments/F1_evidence_possession --output results/experiments/F1_evidence_possession/development_event_evaluation.csv --overwrite`.

| Run | TP | FP | FN | P | R | F1 | Mean midpoint error (over matches) |
|---|---|---|---|---|---|---|---|
| A_default (frozen reference) | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 s (6 matches) |
| F1_evidence_possession | 5 | 0 | 11 | 1.000 | 0.312 | 0.476 | 0.320 s (5 matches) |

Per-scenario TP (A → F1): simple_handover 1 → 1; chain_a_b_c 2 → 1; two_objects 2 → 2; put_down_pick_up 0 → 0; no_transfer FP 0 → 0; brief_occlusion 1 → 1. The one lost match is the IMG_1592 HANDOVER. The midpoint error is not comparable across the two runs because the match sets differ.

Analysis:
- No new false positives appeared on any clip, including IMG_1602 (no transfer) and the multi-object clips.
- On IMG_1592, the object_003 HELD frames for person_001 fell from 12 to 2, and object_002's person_002 HELD run disappeared. The HANDOVER rule needs stable runs of at least 5 frames on each side, so the lost run removed the event. This is consistent with the 3-frame change-confirmation rule delaying the holder switch. Not verified further.
- Reason tally over all 11 clips (F1 run): `object_not_detected` 2286, `wrists_not_near_object` 1045, `holder_continuity` 489, `ambiguous_two_people` 100, `acquisition_pending` 66, `holder_continuity_contested` 48, `sustained_proximity_acquire` 16, `holder_change_pending` 5, `motion_consistent_acquire` 3, `holder_change_confirmed` 1. `temporary_occlusion_carry` never fired on the development clips, so the occlusion rule had no measured effect.
- The motion-consistency path rarely triggers on this footage, so most decisions come from proximity alone. The change therefore does not deliver the evidence-based behaviour it was designed for.

Decision: F1 is worse than Config A (F1 0.476 vs 0.545) and is not a promising candidate. Config A stays frozen as the reference. F1 is retained as a documented negative result. The held-out test set was not run or used for F1, and the ground truth was not changed. The F1 outputs are in `results/experiments/F1_evidence_possession/`.
