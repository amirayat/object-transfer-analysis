# Automated Tracking of Objects and Detection of Object Transfers Between People in Video

**Repository:** https://github.com/amirayat/object-transfer-analysis
**Course:** P170M109 Computational Intelligence and Decision Making (KTU)
**Status:** Final report. This version supersedes [TECHNICAL_REPORT.md](./TECHNICAL_REPORT.md), which contains earlier numbers. Companion documents: [DEFENCE_TECHNICAL_GUIDE.md](./DEFENCE_TECHNICAL_GUIDE.md) (architecture and hyperparameters) and [DEFENCE_EXPERIMENTS_AND_QA.md](./DEFENCE_EXPERIMENTS_AND_QA.md) (experiment tables and examiner questions).

**Summary of results (in one paragraph).** The system runs end to end on all 17 clips. On the 11 development clips the frozen configuration (Config A) gives 6 true positives, 0 false positives and 10 false negatives: precision 1.000, recall 0.375, F1 0.545, mean midpoint error 0.404 s. On the 6 held-out clips, run once, it gives 1 true positive, 0 false positives and 6 false negatives: precision 1.000, recall 0.143, F1 0.250. The system is conservative. It rarely produces wrong events, but it misses most transfers. PICKUP and PUT_DOWN are not detected in any configuration. Object and person identity are not verified, so strict identity accuracy is not claimed.

---

## 1. Problem definition and objectives

**Problem.** Given a video of several people and a small object (for example a book), produce a per-video history of:

1. the people and the object, tracked over time;
2. the possession state of the object at each frame: `HELD` (a specific person holds it), `UNHELD` (it rests without a holder) or `UNKNOWN` (the evidence is insufficient);
3. temporal events: `HANDOVER` (the object passes from one person to another), `PICKUP` (an unheld object is taken up) and `PUT_DOWN` (a held object is placed on a surface);
4. the timing of each event, with a confidence and a validation status, in JSON and CSV.

**Objectives.**

- Build an integrated, reproducible pipeline from detection to event history.
- Keep all ground truth fixed, and report results honestly.
- Freeze one configuration using development data only, then run the six held-out clips once.
- Explain the results, including the failures and the reasons F1 did not improve.

**Scope.** The detector keeps people and three small-object classes (bottle, cup, book). The system does not recognise who a person is. Identity means the track ID that the tracker assigns within one video.

---

## 2. Related work and market context

This section places the project among related work. It is a literature comparison, not a commercial market analysis. We did not survey commercial products, so no market size, pricing or vendor comparison is made.

| Area | Representative work | Relation to this project |
|---|---|---|
| Human-object interaction (HOI) detection in images | Chao et al., *Learning to Detect Human-Object Interactions* (HICO-DET), arXiv:1702.05448 | Detects "person holds object" from single images. Our system uses video and explicit wrist geometry instead of a learned HOI classifier. |
| Handover datasets and studies | Human-Object-Human (HOH) handover dataset, arXiv:2310.00723 | Multi-view RGB-D recordings with giver and receiver hand segmentations. Our clips are single-camera 2D video with no depth and no hand labels. HOH shows what a fuller handover label set looks like. |
| Multi-object tracking | BoT-SORT, Aharon et al., arXiv:2206.14651; ByteTrack, Zhang et al., ECCV 2022, arXiv:2110.06864; DeepSORT, Wojke et al., ICIP 2017, arXiv:1703.07402 | We use BoT-SORT, the tracker bundled with Ultralytics. It adds camera-motion compensation, which matters for handheld footage. |
| Human pose | OpenPose, Cao et al., arXiv:1611.08050; YOLO pose models (Ultralytics) | We use the YOLO11 pose model for COCO wrist keypoints, which keeps the pipeline in one framework. |
| Real-time object detection | YOLO family (Ultralytics YOLO11) | Detector for people and objects. |

**Positioning.** Most learned HOI systems are trained on large labelled image or video sets. Our project has 17 short clips and about 16 development events, so a learned event model was not feasible. The project therefore uses pretrained detectors, trackers and pose models, and writes the event logic as explicit rules whose thresholds can be inspected. This is a deliberate trade-off: it is interpretable and needs no training data, but it is limited by how well the pretrained components see the object.

**Commercial context (not assessed).** Possession and handover analytics are used in sports tracking, retail and warehouse monitoring, and surveillance. We did not evaluate any commercial system, so no claim is made about how this project compares with them.

---

## 3. Dataset and annotation methodology

### 3.1 Clips and split

- **17 clips**, IMG_1586 to IMG_1606, recorded for the project. The raw files are MOV at about 120 fps. The pipeline uses 30 fps proxies in `data/processed_videos/`.
- **11 development clips** (IMG_1586, 1587, 1591, 1592, 1594, 1596, 1599, 1600, 1602, 1604, 1605). These were used to choose the configuration.
- **6 held-out clips** (IMG_1589, 1593, 1597, 1601, 1603, 1606). These were run once, after the configuration was frozen.
- The split is defined in [manifest.csv](../data/splits/manifest.csv) and created by `choose_splits` in `src/dataset/prepare_dataset.py`. It is stratified by scenario when scenario labels are supplied (`prepare_dataset.py`), and it is marked provisional. The split was not designed from an independent reference, so it is not guaranteed to be balanced.

### 3.2 Scenarios

| Scenario | Development clips | Development GT events | Held-out clips | Held-out GT events |
|---|---|---|---|---|
| simple_handover | IMG_1586, IMG_1587 | 2 | IMG_1589 | 1 |
| chain_a_b_c | IMG_1591, IMG_1592 | 4 | IMG_1593 | 2 |
| two_objects | IMG_1594, IMG_1596 | 4 | IMG_1597 | 2 |
| put_down_pick_up | IMG_1599, IMG_1600 | 2 | IMG_1601 | 1 (PICKUP) |
| no_transfer | IMG_1602 | 0 | IMG_1603 | 0 |
| brief_occlusion | IMG_1604, IMG_1605 | 4 | IMG_1606 | 1 |
| **Total** | **11 clips** | **16** | **6 clips** | **7** |

The scenario labels in [manifest.csv](../data/splits/manifest.csv) disagree with the `scenario` field in the annotation files for IMG_1593, IMG_1597, IMG_1604 and IMG_1605. This is recorded in [PHASE_A_BASELINE_PROVENANCE.md](./PHASE_A_BASELINE_PROVENANCE.md) section 6 and has not been resolved. The table above uses the manifest labels, which are the labels in the evaluation CSVs.

### 3.3 Annotation format

Each clip has a JSON file in `data/annotations/` with:

- `people` and `objects`, each with an ID and a description;
- `possession_intervals`: for each object, a sequence of intervals with `status` (`HELD`, `UNHELD` or `UNKNOWN`), `holder_id` and `start_sec`/`end_sec`;
- `events`: each with `event_type`, `object_id`, `from_person_id`, `to_person_id`, `start_sec` and `end_sec`;
- `notes`: free text explaining the annotation.

**Annotation conventions.**

- **Handover chains are pairwise.** A transfer A → B → C is annotated as two HANDOVER events, A to B and then B to C, each with its own time window. The schema has one giver and one receiver per event. Two events are therefore needed for a chain, and a system that reports a single A → C event would not match either one. This is a team convention, not a lecturer requirement; it should be stated as such at the defence.
- **Event boundaries** are set by hand from the clip and its notes. For example, the IMG_1586 notes say the handover begins at 2.5 s, although both people touch the object at about 1.0 s. Touch is therefore not the start criterion.
- **PICKUP and PUT_DOWN.** The put-down/pick-up clips IMG_1599, IMG_1600 and IMG_1601 are annotated only as PICKUP events. No PUT_DOWN event is annotated in the development or held-out set, even though the scenario is named put_down_pick_up.

### 3.4 Ground-truth revisions and their status

| Clip | Revision | Reason | Status |
|---|---|---|---|
| IMG_1587 | Annotation edited | Reason not recorded. The provenance log notes that its notes (2.65–3.45 s) and intervals (2.6–3.533 s) disagree. | Uncommitted working-copy edit. Original in `results/snapshots/baseline_v1_head/annotations/`. |
| IMG_1591 | Annotation edited | Reason not recorded in the provenance log | Uncommitted working-copy edit. Original in the same snapshot. |
| IMG_1606 | Annotation edited **after a team member viewed the clip** | Review of the brief-occlusion clip | Uncommitted. **This clip is in the held-out set.** |

**Disclosure.** The IMG_1606 revision was made after the clip was viewed, and that clip belongs to the held-out set. The held-out set is therefore not fully independent of human review, and this must be stated in the defence. No ground truth was changed to match a system output, and the revisions were not made to improve metrics. The original files are kept for comparison.

**Known inconsistencies in the annotations.** Some notes appear to contradict the intervals. For example, IMG_1600's note says the holder takes possession "by 0.7 seconds", while its HELD interval starts at 2.3 s. These notes are not used in scoring, but examiners may read them. They should be corrected in the notes only, after the team agrees, and the scores should not change.

**Annotation reliability.** The team has not measured inter-annotator agreement, and the number of annotators per clip is not recorded in the repository. Timing boundaries are set by hand and their accuracy has not been measured. The 1.0 s matching tolerance is the evaluator default (`--tolerance-sec`). It was not derived from measured annotation error.

---

## 4. Architecture and design choices

### 4.1 Pipeline

```
Video (30 fps proxy)
  -> YOLO11s detector (people, objects)         [src/tracking/run_tracking.py]
  -> BoT-SORT tracker                           [Ultralytics botsort.yaml]
  -> identity resolver                          [src/tracking/resolve_identity.py]
  -> optional ID stitcher (off in Config A)     [src/tracking/stitch_object_ids.py]
  -> YOLO11n-pose, wrist keypoints              [src/interaction/estimate_possession.py]
  -> possession states HELD / UNHELD / UNKNOWN  [src/interaction/estimate_possession.py]
  -> event rules HANDOVER / PICKUP / PUT_DOWN   [src/transfer/detect_transfer.py]
  -> history JSON/CSV, preview video            [src/history/build_history.py]
  -> evaluation (type + midpoint tolerance)     [src/evaluation/evaluate_events.py]
```

`scripts/run_batch.py` runs the stages in order. Each stage is skipped if its output already exists, unless `--force` is given.

### 4.2 Why each component was chosen

| Component | Choice | Reason | Alternatives considered |
|---|---|---|---|
| Detector | YOLO11s, image size 960, confidence 0.15, classes person, bottle, cup, book | Pretrained, fast enough to process the clips on a laptop, and works without training data. | YOLO11m was tested (D1). It raised object coverage but did not change F1. The reason for choosing YOLO11s originally is not recorded in the repository, so the team should confirm it before the defence. |
| Tracker | BoT-SORT with stock Ultralytics settings | Bundled with Ultralytics, with camera-motion compensation (GMC) enabled. The BoT-SORT paper reports strong MOT17 and MOT20 results (arXiv:2206.14651). | ByteTrack and DeepSORT were not tested in this project. Appearance re-identification was not used in the frozen configuration. |
| Pose | YOLO11n-pose, image size 640 | Gives COCO wrist keypoints (indices 9 and 10) in the same framework as the detector. | OpenPose would also work but needs a separate installation. Not tested. |
| Possession | Rule-based wrist-to-object proximity | No training data for a learned model. Each rule can be inspected and its threshold justified. | A learned HOI model (HICO-DET-style) was not attempted, because the dataset is too small to train one. |
| Events | Hand-written rules on stable possession runs | Interpretable, no training data needed, and the sweep shows thresholds are not the bottleneck. | A learned temporal model was not attempted, for the same data-size reason. |
| Evaluation | Event type and midpoint within 1.0 s, one-to-one matching | Simple, transparent and comparable across configurations. | Strict identity-aware evaluation was not implemented (see section 11). |

### 4.3 What is not in the frozen configuration

- **Stitching** (`--stitch-max-gap-frames`) is implemented but off in Config A. It was tested in Configs B and C.
- **UNHELD inference** (`--infer-unheld`) is implemented but off. It was tested in Config C.
- **Evidence-based possession** (`--evidence-possession`) is implemented but off. It was tested in F1.
- **Appearance re-identification** and `config/custom_botsort.yaml` (`with_reid` true, `track_buffer` 50) are not used by any reported experiment.

### 4.4 Stage 5: temporal event rules

The fifth stage turns one possession timeline per object (`*_possession.jsonl`, 30 fps proxy frames) into timed events (`*_events.json`). It is implemented in `src/transfer/detect_transfer.py` (`make_segments`, `build_events`). The rules are hand-written and fixed. No learned temporal model is used.

Processing steps, in order:

1. **Segmentation.** Consecutive frames with the same status and holder form one segment. A HELD segment is merged with the next HELD segment of the same holder when at most 2 UNKNOWN frames lie between them (`bridge_unknown_frames`). This stops short detector or pose dropouts from splitting one possession into two.
2. **Stable runs.** Only HELD segments of at least 5 observed frames (`min_held_frames`) and UNHELD segments of at least 5 observed frames (`min_unheld_frames`) are kept. Shorter segments are treated as noise.
3. **Pairing.** Consecutive stable runs of the same object are examined. A pair is rejected if the gap between them exceeds 1.2 s (`max_transition_sec`), or if a third person is held during the gap.
4. **Classification.**
   - HELD(A) to HELD(B) with A not equal to B gives `HANDOVER`. It is rejected if an UNHELD interval lies in the gap, because that suggests a put-down followed by a pickup.
   - UNHELD to HELD gives `PICKUP`.
   - HELD to UNHELD gives `PUT_DOWN`.
   - Any other pair produces no event.
5. **Cooldown.** An event with the same type, source and target as a previous event, within 0.6 s, is suppressed (`cooldown_sec`).
6. **Output.** Each event records its start and end times, the object ID, the source and target person IDs, a confidence, a `validation_status` and an `evidence` block.

Confidence and validation status:

- **Confidence** is a heuristic score, not a probability. It starts at 0.55. It adds 0.10 for each side whose stable run has at least 10 frames, 0.05 if the possession timeline reports `ambiguous_two_people` near the transition, and 0.10 if an explicit cue is present. It is capped at 0.95. It uses run length but not the transition gap or the position error.
- The evidence field `two_people_near_object` is set from the `ambiguous_two_people` reason. It is not a measured distance between people and the object.
- **Validation status** is `SUPPORTED` only when an explicit direct-transfer cue is present. No module in the pipeline supplies that cue, so every event is `PROVISIONAL`.

Sensitivity: a development-only sweep of six settings (`max_transition_sec` 1.2, 2.0, 3.0; `bridge_unknown_frames` 2, 10; `min_unheld_frames` 5, 3), run on Config C's possession output, gave TP 6 and FN 10 in every setting, with no PICKUP or PUT_DOWN events. These timing thresholds are therefore not the main limitation (section 9).

---

## 5. Implementation details

Full parameter tables are in [DEFENCE_TECHNICAL_GUIDE.md](./DEFENCE_TECHNICAL_GUIDE.md). The key points are below.

**Possession (`src/interaction/estimate_possession.py`).**

- For each object, the nearest person's wrists are checked. A wrist counts only if its keypoint confidence is at least 0.35.
- The wrist-to-object-box gap is measured in pixels. The threshold for "near" is `max(12, min(100, person_box_height × 0.10))` pixels. The person's box height sets the scale, so the threshold scales with how large the person appears.
- An object is `HELD` by the nearest person when a wrist is near it. It is `UNKNOWN` when the object is not detected, no wrist is visible, or two people are equally close.
- `UNHELD` is emitted only with `--infer-unheld`, and then only from a provisional rule for stationary objects outside people.
- An overlap test (`min_iou` 0.15) links each person box to a pose detection.
- Coordinates are in the 30 fps proxy frame. Tracking and possession must read the same frame stream. A timestamp guard raises an error if they do not match.

**Event rules (`src/transfer/detect_transfer.py`).**

- A stable run is at least 5 frames of the same holder (`min_held`) or of `UNHELD` (`min_unheld`).
- `HANDOVER`: a stable run for person A, then a stable run for person B, with the gap at most 1.2 s (`max_transition_sec`). An `UNKNOWN` gap of up to 2 frames is bridged (`bridge_unknown_frames`). The candidate is rejected if a third person is held in the gap. A HELD-to-HELD candidate is also rejected if `UNHELD` appears in the gap, because that suggests a put-down and pickup rather than a handover.
- `PICKUP` and `PUT_DOWN`: a stable `UNHELD` run followed by a stable `HELD` run, or the reverse.
- A cooldown of 0.6 s stops repeated events for the same transfer.
- `validation_status` is `SUPPORTED` only when the possession data supplies an explicit direct-transfer cue. No module in the current pipeline supplies that cue, so every event is `PROVISIONAL`. No event in any run is `SUPPORTED`.
- Confidence is a heuristic score: base 0.55, with bonuses for supporting evidence, capped at 0.95. It is **not calibrated** and should not be read as a probability.

**Identity and stitching.**

- Track IDs come from BoT-SORT. The identity resolver remaps them with an optional map (`--identity-map`), which is off by default. No per-video identity maps exist, so no batch applies one.
- The stitcher merges same-class tracks that are close in time (gap at most 10 or 24 frames), close in space (centre distance at most 1.5 diagonals), similar in size, and form a unique mutual best match with margin at least 0.25. Tracks that co-occur in a frame are never merged.

**Evaluation (`src/evaluation/evaluate_events.py`).**

- A prediction matches a ground-truth event if the type is the same and the midpoints differ by at most 1.0 s.
- Matching is one-to-one.
- The evaluator requires `--split` so that development and held-out results cannot be mixed by accident.
- Precision, recall and F1 are computed from TP, FP and FN. The mean absolute midpoint error is computed over matched pairs.

**Tests.** `.venv/bin/python -m pytest -q tests` gives **25 passed**. The tests cover possession (including motion consistency, temporary occlusion, ambiguous possession and holder changes), event rules and the stitcher. There is no unit test for the evaluator.

---

## 6. Experimental protocol

### 6.1 Development and held-out use

- **Development set (11 clips, 16 events).** Used for all configuration choices, rule sweeps and experiments. It also serves as the validation set. No separate validation split was created, because the event rules are hand-written and there is nothing to train. The development set is therefore used for both choosing and reporting development results, so its F1 is optimistic.
- **Held-out set (6 clips, 7 events).** Run once with Config A after Config A was chosen. No parameter was changed afterwards. Every later experiment was development-only and did not change the held-out result.
- **Frozen configuration.** Config A is the code default (SHA-256 fingerprints in [PHASE_A_BASELINE_PROVENANCE.md](./PHASE_A_BASELINE_PROVENANCE.md)).

### 6.2 Why there is no separate training set or validation set

No model in the pipeline is trained or fine-tuned. The YOLO and pose weights are used as released. The event rules are hand-written. A training set and a validation set would be needed only if a learned component were added. The lecturer confirmed that fine-tuning is optional. No fine-tuning was done, and no fine-tuning experiment was run, so there is no measured result for it.

The 11 development clips therefore play the role of the validation set, and the 6 clips are the test set.

### 6.3 Split leakage

- The held-out clips were not used for tuning, but IMG_1606 (held-out) had its ground truth revised after a team member viewed it. This is a form of leakage that is disclosed in section 3.4.
- The split is provisional. The script stratifies by scenario when labels are supplied. Scenario labels disagree between the manifest and the GT audit for four clips (section 3.2).
- The held-out run was made before the later development experiments. None of those experiments used held-out results.

---

## 7. Experiments: purpose, change and outcome

All numbers are from the CSVs in `results/`. Development set: 16 events. Matching uses type and midpoint within 1.0 s.

| Run | Purpose | Change from Config A | TP / FP / FN | Precision | Recall | F1 | Mean midpoint error | Outcome |
|---|---|---|---|---|---|---|---|---|
| **A** (frozen) | Reference | None | 6 / 0 / 10 | 1.000 | 0.375 | **0.545** | 0.404 s | Reference |
| B | Test whether stitching fixes identity fragmentation | Stitching, gap 24 frames | 6 / 0 / 10 | 1.000 | 0.375 | 0.545 | 0.453 s | Gained the IMG_1596 match, lost the IMG_1592 match. Net TP unchanged. Timing worse. |
| C | Test whether inferring UNHELD adds PICKUP or PUT_DOWN | Stitching and `--infer-unheld` | 6 / 0 / 10 | 1.000 | 0.375 | 0.545 | 0.453 s | Identical to B. UNHELD inference did not add PICKUP or PUT_DOWN. |
| Sweep | Test whether transfer thresholds are the bottleneck | Six settings of `max_transition_sec`, `bridge_unknown_frames`, `min_unheld_frames` | 6 / 0 / 10 in all six | 1.000 | 0.375 | 0.545 | – | Thresholds are not the bottleneck. |
| D1 | Test whether a stronger detector improves coverage | YOLO11m instead of YOLO11s | 6 / 0 / 10 | 1.000 | 0.375 | 0.545 | – | Events moved between clips and netted zero. Detector coverage rose. |
| E1 | Test whether a lower new-track threshold helps | `new_track_thresh` 0.15 | 6 / 0 / 10 | 1.000 | 0.375 | 0.545 | – | **No-op.** Ultralytics starts tracks only from detections at or above `track_high_thresh`. |
| E2 | Test whether lower tracker thresholds help | `track_high_thresh` and `new_track_thresh` 0.15 | 5 / 0 / 11 | 1.000 | 0.312 | 0.476 | 0.402 s | Lost the IMG_1596 match. Not adopted. |
| F1 | Test whether evidence-based possession (motion consistency, continuity, wrist confidence) helps | `--evidence-possession`, `--wrist-conf-weight` | 5 / 0 / 11 | 1.000 | 0.312 | 0.476 | 0.320 s | Lost IMG_1592 HANDOVER. Not adopted. |

**Reading the outcomes.**

- No experiment increased development F1. The best result is Config A.
- No experiment increased false positives. Precision stayed at 1.000 across all of them.
- Changes that moved events between clips netted zero, which suggests the events found depend on the clip and not on a systematic improvement.

**Stitching (B).** Stitching accepted 5 merges at a 24-frame gap, on IMG_1591, IMG_1592, IMG_1596, IMG_1604 and IMG_1605. The net count did not change, but the matches moved: IMG_1596 gained a second TP and IMG_1592 lost its TP. Mean midpoint error rose from 0.404 s to 0.453 s. Whether the merges were correct was **not verified visually**, so the stitcher's merge safety is not established.

**E1 was a no-op.** The detector threshold 0.15 is below BoT-SORT's `track_high_thresh` of 0.25, and tracks start only from detections at or above that threshold. Lowering `new_track_thresh` alone therefore had no effect. This is a configuration subtlety, and it is why E2 changed both thresholds.

**F1 lost one event.** The IMG_1592 HANDOVER was lost because the receiving person's HELD frames fell from 12 to 2, below the 5-frame minimum. The evidence rules are conservative, so they removed a true event without adding false ones. The 12-to-2 figure comes from the provenance log and was not checked further.

---

## 8. Final results

### 8.1 Development set (Config A, 11 clips)

| Metric | Value |
|---|---|
| TP / FP / FN | 6 / 0 / 10 |
| Precision | 1.000 |
| Recall | 0.375 (6 of 16 events) |
| F1 | 0.545 |
| Mean midpoint error (6 matches) | 0.404 s |

| Clip | Scenario | GT | TP | FP | FN | Mean midpoint error |
|---|---|---|---|---|---|---|
| IMG_1586 | simple_handover | 1 | 1 | 0 | 0 | 0.233 s |
| IMG_1587 | simple_handover | 1 | 0 | 0 | 1 | – |
| IMG_1591 | chain_a_b_c | 2 | 1 | 0 | 1 | 0.133 s |
| IMG_1592 | chain_a_b_c | 2 | 1 | 0 | 1 | 0.392 s |
| IMG_1594 | two_objects | 2 | 1 | 0 | 1 | 0.817 s |
| IMG_1596 | two_objects | 2 | 1 | 0 | 1 | 0.416 s |
| IMG_1599 | put_down_pick_up | 1 | 0 | 0 | 1 | – |
| IMG_1600 | put_down_pick_up | 1 | 0 | 0 | 1 | – |
| IMG_1602 | no_transfer | 0 | 0 | 0 | 0 | – |
| IMG_1604 | brief_occlusion | 2 | 0 | 0 | 2 | – |
| IMG_1605 | brief_occlusion | 2 | 1 | 0 | 1 | 0.433 s |
| **Total** | | **16** | **6** | **0** | **10** | **0.404 s** |

**By scenario (development, Config A).**

| Scenario | GT | TP | Recall |
|---|---|---|---|
| simple_handover | 2 | 1 | 0.50 |
| chain_a_b_c | 4 | 2 | 0.50 |
| two_objects | 4 | 2 | 0.50 |
| put_down_pick_up | 2 | 0 | 0.00 |
| no_transfer | 0 | 0 FP | – (no FP) |
| brief_occlusion | 4 | 1 | 0.25 |

Put-down/pick-up is the weakest scenario, and no PICKUP or PUT_DOWN is detected in any configuration.

### 8.2 Held-out set (Config A, 6 clips, run once)

| Metric | Value |
|---|---|
| TP / FP / FN | 1 / 0 / 6 |
| Precision | 1.000 |
| Recall | 0.143 (1 of 7 events) |
| F1 | 0.250 |
| Mean midpoint error (1 match) | 0.650 s |

| Clip | Scenario | GT | Predicted | Result |
|---|---|---|---|---|
| IMG_1589 | simple_handover | 1 | HANDOVER at 1.7–1.8 s | TP |
| IMG_1593 | chain_a_b_c | 2 | none | 2 FN |
| IMG_1597 | two_objects | 2 | none | 2 FN |
| IMG_1601 | put_down_pick_up | 1 (PICKUP) | none | 1 FN |
| IMG_1603 | no_transfer | 0 | none | correct (no event) |
| IMG_1606 | brief_occlusion | 1 | none | 1 FN |

The held-out result is lower than development, as expected for an honest estimate on unseen clips. Both numbers rest on very few events, so the uncertainty is large.

### 8.3 Comparison: development versus held-out

| | Development (11 clips) | Held-out (6 clips) |
|---|---|---|
| Role | Chosen on this set | Run once |
| GT events | 16 | 7 |
| TP / FP / FN | 6 / 0 / 10 | 1 / 0 / 6 |
| Precision | 1.000 | 1.000 |
| Recall | 0.375 | 0.143 |
| F1 | 0.545 | 0.250 |
| Mean midpoint error | 0.404 s | 0.650 s |

Precision is the same on both sets, so the drop is entirely in recall. The development F1 is optimistic because the configuration was chosen on it.

---

## 9. Why F1 did not improve

These are the team's explanations, roughly ordered by strength of evidence. Items 1, 2 and 4 are backed by counts from the outputs. The others are plausible explanations that were not verified frame by frame.

1. **Possession coverage is the bottleneck.** Transfers are detected only when the object is HELD by someone for a stable run, and that requires the object to be detected and a wrist to be close. In Config C, 2,261 of 3,431 object-frames are UNKNOWN, and 1,658 of those are `object_not_detected`, meaning the object was not detected at all. Config A has 3,448 UNKNOWN of 4,059 object-frames. Missed events are plausibly in these gaps, but this has not been checked event by event.
2. **Detector coverage is limited.** Fraction of frames with best object score ≥ 0.15, yolo11s against yolo11m (seven clips measured, four shown): IMG_1586 0.78 (yolo11s) against 0.99 (yolo11m); IMG_1592 0.46 against 0.87; IMG_1604 0.30 against 0.72; IMG_1599 0.20 against 0.51. The stronger model covers more frames, but the events it produces net zero. Coverage is necessary but not sufficient.
3. **Transfer thresholds are not the bottleneck.** The six-setting sweep gave the same result each time, so loosening the timing rules does not recover the missed events.
4. **PICKUP and PUT_DOWN are structurally absent.** Both need a stable UNHELD run next to a stable HELD run. Config A produces no UNHELD frames at all, so PICKUP and PUT_DOWN cannot form in it. Config C produces 559 UNHELD object-frames, but still no PICKUP or PUT_DOWN, which points to the HELD-run or transition rules. This is not verified.
5. **Tracking fragmentation.** Lowering the tracker thresholds (E2) lost the IMG_1596 match. Fragmentation was not measured directly. Stitching (B) changed which matches were found but not the net count, and its merges were not verified.
6. **Chains need two correct events.** A chain clip has two GT events, so finding only one gives 0.5 recall for that clip. In development, the chain clips matched 2 of 4 events (Config A). On the held-out set they matched 0 of 2.
7. **Brief occlusion is hard.** In development, the brief-occlusion clips matched 1 of 4 events under Config A (0 of 2 on IMG_1604). On the held-out set, IMG_1606 matched 0 of 1. The likely cause is that the object is not detected during the occlusion, but this has not been checked frame by frame.
8. **Conservative confirmation rules.** The 5-frame minimum and the evidence rules protect against false positives, which is why precision is 1.000. They also remove true events that are short, as F1 showed for IMG_1592.
9. **Small sample.** One event changes recall by 1/16 (about 0.06) on development and 1/7 (about 0.14) on held-out. Differences between configurations of one or two events are within the noise.

The main conclusion is that recall is limited by the perception front end: whether the object and the hands are seen clearly enough to establish possession. The event rules are not the problem, because loosening them did not help.

---

## 10. Why there is no true negative or accuracy

- **Event-level true negatives are not defined.** A true negative would be a candidate event that the system correctly did not report. The ground truth lists only the transfers that occurred, so there is no fixed set of candidate non-events to count.
- **Accuracy needs true negatives** (accuracy = (TP + TN) / all cases), so it is not reported.
- **Precision, recall and F1** do not use true negatives, so they are the standard choice for rare-event detection.
- **Video-level specificity is possible for the no-transfer clips.** IMG_1602 (development) and IMG_1603 (held-out) have zero ground-truth events, and the system predicted nothing on either. This gives one true negative per set, so video-level specificity is 1.0 on each. With one clip per set, this is only a weak check and should not be presented as a measure of specificity.
- **Identity accuracy is not reported either.** Identity mappings have not been verified, so strict identity accuracy is not claimed.

---

## 11. Subsystem evaluation status

The lecturer asked for subsystem-level evaluation. The status of each subsystem is below. Entries marked "not measured" are gaps.

| Subsystem | What was measured | Result | Status |
|---|---|---|---|
| Detection | Fraction of frames with a detection at or above 0.15 confidence, yolo11s vs yolo11m | See section 9, item 2 | Measured on seven development clips (provenance log) |
| Tracking | Track fragmentation, indirectly through E2 and B | Fragmentation confirmed; no per-track metric | Not measured quantitatively |
| Identity (object and person) | Manual review of the 11 development recordings, recorded in `data/verified_annotations/` by one reviewer | Used for the development TCN pilot and for identity-correct counts on matched events | **Single reviewer, not independently double-checked. Not verified on the held-out clips.** |
| Possession | Only indirectly, through events | Not compared with GT `possession_intervals` | **Not measured.** The ground truth contains `possession_intervals`, so a frame-level possession evaluation is possible, but it has not been done. |
| Events | Precision, recall, F1, midpoint error | Section 8 | Measured |
| Timing | Midpoint error over matches | 0.404 s (dev), 0.650 s (held-out) | Measured on few matches |
| Processing time | None systematically | – | **Not measured** |

**Learned possession (TCN and hybrid, optional experiment).** A causal dilated TCN and a hybrid mode were implemented, trained in two development-only pilots (`pilot_v1`, and `pilot_v2` with five seeds), and evaluated out-of-fold on 10 development recordings. The TCN did **not** improve event F1 over the original rules. Event F1 was 0.571 for rules, 0.421 for TCN v1, 0.500 for hybrid v1, 0.404 ± 0.039 for TCN v2 and 0.484 ± 0.035 for hybrid v2. The rules value is on the same 10-recording, 15-event scope as the learned modes, so it differs from the 0.545 Config A development figure. The learned modes were not evaluated on the six held-out clips. Details and the per-recording tables: [TCN_EXPERIMENT.md](TCN_EXPERIMENT.md). The rules mode remains the default and produces the results above.

**Evaluation scopes.** Four different scopes appear in this report. Do not compare numbers across rows without checking the scope.

| Result | Recordings | GT events | Modes | Event F1 | Source |
|---|---|---|---|---|---|
| Config A, development | 11 (incl. IMG_1599) | 16 | Rules (Config A) | 0.545 (TP 6, FP 0, FN 10) | `results/development_event_evaluation.csv`, `results/failure_analysis/phase3_v1/summary.json` |
| Learned-mode comparison, out-of-fold | 10 (IMG_1599 excluded) | 15 | Rules, TCN v1/v2, Hybrid v1/v2 | 0.571 for Rules (TP 6, FP 0, FN 9), 0.421, 0.404 ± 0.039, 0.500, 0.484 ± 0.035 | `results/tcn_experiment/pilot_v1/evaluation/event_per_video.csv`, `results/tcn_experiment/pilot_v1/evaluation/evaluation_summary.json` |
| Held-out test, run once | 6 | 7 | Rules (Config A) only | 0.250 (TP 1, FP 0, FN 6) | `results/test_frozen_v1/test_event_evaluation.csv` |

The Rules result on the 10-recording scope (0.571) and the 11-recording scope (0.545) differ by one missed event, IMG_1599, which has no tracked object and is excluded from the learned-mode scope. The learned modes were never run on the held-out clips, so no held-out comparison of Rules, TCN and Hybrid exists. Held-out results must not be combined with the development tables.

**Rules vs TCN vs Hybrid (out-of-fold, development only).** Event scope: 10 recordings, 15 ground-truth events, IMG_1599 excluded. Possession scope: pooled verified cells, out-of-fold. v1 is a single run and v2 is the mean ± standard deviation over seeds 0–4. Rules is deterministic.

| Mode | Event F1 | Possession HELD F1 |
|---|---|---|
| A: Rules | 0.571 | 0.947 |
| B1: TCN v1 (single run) | 0.421 | 0.915 |
| B2: TCN v2 | 0.404 ± 0.039 | 0.922 ± 0.009 |
| C1: Hybrid v1 (single run) | 0.500 | 0.957 |
| C2: Hybrid v2 | 0.484 ± 0.035 | 0.954 ± 0.003 |

The learned possession gains are small and come from one fold partition, with no significance test. They do not carry over to event F1, where rules is highest.

**Strict event evaluation is not implemented.** The lecturer asked for event matching that also checks the object and the giver and receiver, through verified per-video identity maps. The current evaluator matches only type and time. The results above are therefore weaker than strict evaluation would be, and must be described that way.

---

## 12. Discussion

### 12.1 Strengths

- **Precision is perfect on both sets.** Every transfer the system reported matched a ground-truth event. No false positives appeared in any development configuration or on the held-out set.
- **Reproducible.** The pipeline reproduces the historical baseline from the proxy frame stream. The timestamp guard prevents the silent failure that caused zero events earlier.
- **Interpretable.** Each event can be traced to stable HELD runs, wrist distances and thresholds. The evidence fields and the validation status make the reasons visible.
- **Honest protocol.** The held-out set was run once. Negative results are kept, including those that were worse. The ground-truth revisions are disclosed.
- **Tested.** 117 automated tests pass (`.venv/bin/python -m pytest tests`).

### 12.2 Limitations

- **Low recall.** The system finds 37.5% of development transfers and 14.3% of held-out transfers.
- **No PICKUP or PUT_DOWN.** Neither is detected in any configuration, so these event types are not demonstrated.
- **Identity is not verified.** Object and person identity cannot be claimed, and the stitcher's merges are not verified.
- **Small data.** 17 clips and 23 events in total. Results are indicative and have wide uncertainty.
- **Annotator process not documented; one-off revisions.** Annotation reliability is not measured. One held-out clip (IMG_1606) was revised after a team member viewed it. This is disclosed in section 3.4.
- **Provisional split and inconsistent scenario labels.** The split and the manifest labels need cleaning up.
- **Development F1 is optimistic.** It was used for choosing the configuration.
- **Confidence is heuristic**, not calibrated.
- **Preview videos are missing for some clips.** The mp4 writer failed on IMG_1594, IMG_1596, IMG_1599, IMG_1600 and IMG_1602 (provenance log). The JSON and CSV outputs do not depend on them.
- **Camera motion.** Camera motion can make a stationary object appear to move. BoT-SORT's camera-motion compensation is used, but its effect on possession was not measured.
- **Raw-timeline sensitivity.** Running on raw 120 fps videos gives different timing and no events unless the matching proxy is passed.
- **Learned possession is small-data and weakly supervised.** The TCN pilots use 10 development recordings, with 15 events in the event scope. One recording (IMG_1600) gives the TCN no correct possession, and one (IMG_1602) is negative-only. Possession labels are human-annotated and uncertain at the boundaries. The learned modes were not evaluated on the held-out set, so nothing is known about their generalisation. Seed variation is reported, but five seeds on this data do not establish statistical significance.

### 12.3 What the results mean

The system is a precise but conservative detector of handovers. It is suitable for showing the pipeline and the reasoning behind each event, but not for claiming reliable coverage of all transfers. The held-out result shows that the development performance does not fully generalise, and the small sample means the gap could be partly chance.

---

## 13. Conclusions

1. An end-to-end pipeline for tracking, possession, event detection and history was built, tested and run on all 17 clips.
2. The frozen configuration (Config A) gives development F1 0.545 with precision 1.000 and recall 0.375. On six held-out clips, run once, it gives F1 0.250 with precision 1.000 and recall 0.143.
3. The development experiments (B, C, a six-setting transfer-threshold sweep, D1, E1, E2 and F1) did not improve development F1. The main limitation is possession coverage, which comes from the detector and the pose estimates, not from the event rules.
4. PICKUP and PUT_DOWN are not detected in any configuration.
5. Identity correctness and stitch safety are not verified, so the report makes no claim about them.
6. The results are reported as measured, including the negative results and the ground-truth revisions.
7. The TCN did not improve event F1 over the original rules. On the same 10-recording development scope, rules scored 0.571, TCN v1 0.421, hybrid v1 0.500, TCN v2 0.404 ± 0.039 and hybrid v2 0.484 ± 0.035. The learned modes were not run on the held-out clips, so no claim is made about their held-out performance.

---

## 14. Future work

Listed in priority order for the next iteration.

1. **Frame-level possession evaluation** is done for the development pilots (see [TCN_EXPERIMENT.md](TCN_EXPERIMENT.md)). Extend it to the held-out clips with verified labels, and check whether the possession stage or the event rules cause most missed transfers.
2. **Improve possession coverage.** Use per-frame hand-to-object geometry, not wrist proximity alone, and test a hand detector.
3. **Model PICKUP and PUT_DOWN explicitly**, allowing UNKNOWN frames between UNHELD and HELD runs, and add put-down clips for validation.
4. **Verify identity.** Create per-video identity maps by visual review and add strict giver and receiver evaluation.
5. **Verify the stitcher** on clips with known ID switches before enabling it.
6. **Measure annotation reliability** with a second annotator on a subset of clips.
7. **Clean up the split and labels.** Resolve the manifest discrepancies and the inconsistent annotation notes.
8. **Calibrate confidence** on development data if confidence is to be reported as a probability.
9. **Measure processing time** per stage and per clip.
10. **Compare with a learned baseline**, such as a HOI detector, if enough labelled data becomes available.

---

## 15. Reproducibility

**Environment.** Python 3.12 in `.venv`, Ultralytics 8.4.212, OpenCV 5.0.0, PyTorch 2.15.0 with MPS. Models: `yolo11s.pt` (detector), `yolo11n-pose.pt` (pose). Weights are used as released.

**Commands.**

```
# Frozen configuration on development clips
.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results/experiments/A_default
.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results/experiments/A_default --output results/experiments/A_default/development_event_evaluation.csv --overwrite

# Unit tests
.venv/bin/python -m pytest -q tests
```

The held-out command was run once and must not be repeated for tuning. The log and outputs are in `results/test_frozen_v1/` and `results/test_frozen_v1.log`.

**Demo page.** `.venv/bin/python scripts/build_demo_data.py` reads the existing results, annotations and evaluation CSVs (it runs no models). It writes `demo/data.js` and H.264 copies of the videos in `demo/media/`. Serve `demo/` with `python3 -m http.server` to view it. Opening the page through `file://` was not tested.

**Rules for reproduction.**

- Always pass `--converted-dir data/processed_videos`, so tracking and possession read the same 30 fps frame stream.
- Always pass `--split` to the evaluator.
- Do not change ground-truth annotations to match a result.

**Working tree status.** Several annotation revisions and result folders are uncommitted (section 3.4). The commit that corresponds to each reported result must be recorded before submission.

---

## 16. Team contributions

*To be completed by each member. Do not fill this in on anyone's behalf.*

| Member | What they built | What they tested | What they annotated | What they wrote |
|---|---|---|---|---|
| (name) | | | | |
| (name) | | | | |
| (name) | | | | |
| (name) | | | | |

Each member must submit an individual self/peer reflection on Moodle.

---

## 17. References

1. Chao, Y.-W., Wang, Z., He, Y., Wang, J., Deng, J. *Learning to Detect Human-Object Interactions.* WACV 2018. arXiv:1702.05448. *(Not checked; authors and venue from memory.)*
2. Human-Object-Human (HOH) handover dataset. arXiv:2310.00723. *(Title, arXiv ID and dataset content checked.)*
3. Aharon, N., Orfaig, R., Bobrovsky, B.-Z. *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.* arXiv:2206.14651. *(Title and arXiv ID checked.)*
4. Zhang, Y., et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022. arXiv:2110.06864. *(Authors and arXiv ID checked; venue from memory.)*
5. Wojke, N., Bewley, A., Paulus, D. *Simple Online and Realtime Tracking with a Deep Association Metric.* ICIP 2017. arXiv:1703.07402. *(Title and arXiv ID checked; authors and venue from memory.)*
6. Cao, Z., et al. *OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields.* arXiv:1611.08050. *(Title and arXiv ID checked; authors from memory.)*
7. Ultralytics. YOLO11 and the Ultralytics tracking documentation (version 8.4.212 as installed). *(Not checked.)*

Items 1 and 4 to 6 still need their venues and author lists checked against the publications, and item 7 must be checked, before submission.

---

## 18. Pre-submission checklist

- [ ] Commit the ground-truth revisions and result folders, or document them as uncommitted (section 3.4).
- [ ] Confirm the reason for choosing YOLO11s, which is not recorded (section 4.2).
- [ ] Check references 4 to 7 (section 17).
- [ ] Complete section 16 for each member. Do not fill it in on anyone's behalf.
- [ ] Confirm consent for any screenshots or videos of people shown in the report or presentation.
- [ ] Include the GitHub link (https://github.com/amirayat/object-transfer-analysis) in the report, as the lecturer requires.
- [ ] Upload the report and presentation to the Moodle Engineering Project activity. One member may upload the group report. Each member submits an individual reflection.
- [ ] Check that the demo fits within 15 minutes including Q&A.
