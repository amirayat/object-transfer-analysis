# Automated Tracking of Objects and Detection of Object Transfers Between People in Video

Repository: https://github.com/amirayat/object-transfer-analysis

## 1. Problem and objectives

Given a video of several people and a small object, the system should:

1. detect and track people and the object,
2. estimate whether a person is holding the object (HELD), not holding it (UNHELD), or unknown,
3. detect temporal events: `HANDOVER` (object passes from one person to another), `PICKUP` and `PUT_DOWN`,
4. write a per-video event history in JSON/CSV.

Objectives for the final phase were to freeze one configuration using development videos only, run it once on six held-out videos, and report results honestly, including failures.

## 2. Architecture

```
Video -> YOLO11 detector -> BoT-SORT tracker -> (optional) ID stitcher
      -> YOLO11 pose + wrist proximity -> possession states (HELD/UNHELD/UNKNOWN)
      -> temporal event rules (detect_transfer) -> history JSON/CSV, preview video
      -> evaluate_events (type + midpoint tolerance)
```

Implementation locations:

| Stage | File |
|---|---|
| Batch orchestration, frozen run entry point | `scripts/run_batch.py` |
| Object ID stitching (optional, off in frozen config) | `src/tracking/stitch_object_ids.py` |
| Wrist pose, HELD/UNHELD/UNKNOWN | `src/interaction/estimate_possession.py` |
| Event rules (HANDOVER, PICKUP, PUT_DOWN) | `src/transfer/detect_transfer.py` |
| Event evaluation | `src/evaluation/evaluate_events.py` |
| Unit tests (18) | `tests/` |

Models: YOLO11 detection and tracking via Ultralytics 8.4.212, BoT-SORT tracker, and `yolo11n-pose.pt` for wrist keypoints. No model was trained or fine-tuned.

## 3. Implementation details

- **Possession.** For each tracked object, the system pairs it with the nearest person's wrists when the object's box is close to a wrist (`wrist_proximity_only`). It reports UNKNOWN when the object is not detected, no wrist is visible, or two people are equally close. UNHELD is emitted only with `--infer-unheld` (`stationary_outside_people_provisional`); this option is off in the frozen configuration.
- **Event rules.** A HANDOVER is a stable HELD segment for person A followed by a stable HELD segment for person B within `max_transition_sec` (1.2 s). It is rejected if a third person is HELD or UNHELD appears in the gap. PICKUP is a stable UNHELD followed by a stable HELD. PUT_DOWN is the reverse. Minimum stable segments are 5 frames. Confidence values are heuristic, not calibrated.
- **Stitching.** Same-class tracks are merged when they are temporally close (gap at most 10 or 24 frames), spatially close (centre distance at most 1.5 diagonals), similarly sized, and form a unique mutual best match with margin at least 0.25. Tracks that co-occur in a frame are never merged.
- **Timestamp guard.** Possession checks that tracking timestamps match video frame time. This check was added after finding the reproducibility problem in section 5.

## 4. Data and evaluation protocol

- 17 videos (IMG_1586 to IMG_1606), in six scenario types: simple handover, chain A→B→C, two objects, put-down/pick-up, brief occlusion, and no transfer.
- Split: 11 development, 6 held-out test (`data/splits/manifest.csv`).
- Ground truth: manually annotated JSON in `data/annotations/`. Event fields are `event_type`, `object_id`, `from_person_id`, `to_person_id`, `start_sec`, `end_sec`.
- Metric: event precision, recall and F1, using event type and midpoint within 1.0 s. Also reported: mean absolute midpoint error over matches.
- **Not measured:** object identity, giver and receiver identity, and exact boundaries. No per-video identity maps exist, so strict identity accuracy is not claimed.

## 5. Reproducibility finding

The baseline was produced from 30 fps proxy videos in `data/processed_videos/`. The raw MOV files are 605 frames at about 120 fps. `run_batch.py` uses the raw file unless `--converted-dir` is passed. Tracking from the proxy was combined with possession from the raw video, and the events were empty. Using the proxy for both stages reproduces the stored baseline byte for byte. The raw-timeline runs are archived in `results/experiments/_archived_raw_timeline_*`. Details are in [PHASE_A_BASELINE_PROVENANCE.md](PHASE_A_BASELINE_PROVENANCE.md).

## 6. Experiments

### 6.1 Development set (11 videos)

Configuration A is the code default. Configuration B adds stitching with a 24-frame gap. Configuration C adds stitching and `--infer-unheld`.

| Config | TP | FP | FN | Precision | Recall | F1 | Mean midpoint error |
|---|---|---|---|---|---|---|---|
| A (default) | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 s |
| B (stitch 24) | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.453 s |
| C (stitch 24 + UNHELD) | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.453 s |

Stitching accepted 5 merges at a 24-frame gap (IMG_1591, IMG_1592, IMG_1596, IMG_1604, IMG_1605). It did not add matches and slightly worsened timing. Zero merges were accepted on the other development clips, including IMG_1594. The handover notes said three merges there; this was not reproduced.

Transfer-rule sweep (six settings: `max_transition_sec` 1.2, 2.0, 3.0; `bridge_unknown_frames` 2, 10; `min_unheld_frames` 5, 3), run on the C possession output: every setting gives TP=6, FP=0, FN=10. Every setting produces only HANDOVER events. Results are in `results/experiments/sweep_transfer/`.

Per clip (Config A):

| Clip | Scenario | TP | FP | FN | Mean midpoint error |
|---|---|---|---|---|---|
| IMG_1586 | simple_handover | 1 | 0 | 0 | 0.233 s |
| IMG_1587 | simple_handover | 0 | 0 | 1 | – |
| IMG_1591 | chain_a_b_c | 1 | 0 | 1 | 0.133 s |
| IMG_1592 | chain_a_b_c | 1 | 0 | 1 | 0.392 s |
| IMG_1594 | two_objects | 1 | 0 | 1 | 0.817 s |
| IMG_1596 | two_objects | 1 | 0 | 1 | 0.416 s |
| IMG_1599 | put_down_pick_up | 0 | 0 | 1 | – |
| IMG_1600 | put_down_pick_up | 0 | 0 | 1 | – |
| IMG_1602 | no_transfer | 0 | 0 | 0 | – |
| IMG_1604 | brief_occlusion | 0 | 0 | 2 | – |
| IMG_1605 | brief_occlusion | 1 | 0 | 1 | 0.433 s |

Development-only experiments after Config A was frozen (details in the provenance document, sections 9 and 10):

| Run | Change | TP / FP / FN | F1 |
|---|---|---|---|
| D1_yolo11m | detector yolo11m | 6 / 0 / 10 | 0.545 |
| E1_newtrack015 | tracker `new_track_thresh` 0.15 (no-op) | 6 / 0 / 10 | 0.545 |
| E2_track_thresh015 | tracker thresholds 0.15 | 5 / 0 / 11 | 0.476 |
| F1_evidence_possession | motion-consistent, continuity-based possession | 5 / 0 / 11 | 0.476 |

None of these improved development F1, so Config A remains the frozen reference. F1 added no false positives but lost the IMG_1592 HANDOVER, because the holder-switch confirmation shortened the stable HELD run for the receiving person. The motion-consistency rules rarely fired on this footage. These are development results only and do not change the held-out result below.

### 6.2 Held-out test set (6 videos, run once)

The frozen configuration (Config A, code SHA-256 fingerprints in the provenance document) was run once. No parameter was changed afterwards.

| Metric | Value |
|---|---|
| TP / FP / FN | 1 / 0 / 6 |
| Precision | 1.000 |
| Recall | 0.143 |
| F1 | 0.250 |
| Mean midpoint error (1 match) | 0.650 s |

| Clip | Scenario | Ground truth | Predicted | Result |
|---|---|---|---|---|
| IMG_1589 | simple_handover | 1 | HANDOVER at 1.7–1.8 s | TP |
| IMG_1593 | chain_a_b_c | 2 | none | 2 FN |
| IMG_1597 | two_objects | 2 | none | 2 FN |
| IMG_1601 | put_down_pick_up | 1 PICKUP | none | 1 FN |
| IMG_1603 | no_transfer | 0 | none | correct |
| IMG_1606 | brief_occlusion | 1 | none | 1 FN |

All six clips completed without errors (`results/test_frozen_v1.log`).

**Disclosure on test-set integrity.** The ground truth for IMG_1606 was revised after a team member viewed this held-out clip. The test set is therefore not fully independent of human review. The other ground-truth revisions (IMG_1587 and IMG_1591) were made on development clips.

## 7. Failure analysis

- **Missed transfers.** The main failure is low recall (0.375 on development, 0.143 on test). Most missed events occur where possession is UNKNOWN: the object is not detected in the frame, or no wrist is close to it. Possession is UNKNOWN on about 1,658 frames in Config C.
- **No PICKUP or PUT_DOWN detected in any configuration.** A PICKUP needs a stable UNHELD segment immediately before a stable HELD segment. With UNKNOWN frames between them, these pairs rarely form. The rule sweep did not change this.
- **Brief occlusion (IMG_1604, IMG_1606).** Occlusion breaks tracks and possession. Stitching did not recover these cases.
- **Chain and two-object clips.** Only one of the two events was found on each development clip, and no test chain or two-object events were found.
- **Timing.** Matched events have midpoint errors from 0.13 s to 0.82 s (development) and 0.65 s (test). The sample is small.

## 8. Limitations

- Only HANDOVER was detected in any configuration. PICKUP and PUT_DOWN are not demonstrated. Ground truth has no PUT_DOWN events, so PUT_DOWN cannot be evaluated.
- Identity correctness is not verified. Matching uses type and time only.
- The test set is small (6 clips, 7 events), and one event was matched. Test recall and F1 have very wide uncertainty.
- Ground-truth revisions were made by human review, including one revision made after a test clip was viewed (IMG_1606).
- The frozen configuration was chosen from development results. The development results themselves are weak (F1 0.545).
- Confidence values are heuristic. Preview videos are missing for several clips because of mp4 encoder failures. The JSON outputs do not depend on them.
- The development experiments were run on 30 fps proxy videos. Raw 120 fps videos give different timing and no events without a matching tracking run.

## 9. Future work

- Improve possession coverage: detect the object more often, and use per-frame hand-to-object geometry instead of wrist proximity alone.
- Model PICKUP and PUT_DOWN explicitly from UNKNOWN-tolerant transitions, and validate on more put-down clips.
- Verify identity with per-video identity maps, and add strict identity-aware evaluation. Identity decisions are recorded for the 11 development clips by one reviewer; they are not independently verified and have not been applied to the held-out clips.
- Evaluate stitching on clips with verified ID switches before enabling it.
- Learned possession: the TCN and hybrid pilots (see [TCN_EXPERIMENT.md](TCN_EXPERIMENT.md)) did not improve event F1 over rules on the development scope. Next steps would be more verified positive examples for the weak recordings, such as IMG_1600, and a held-out evaluation of the learned modes, which has not been run.

## 10. Conclusion

The pipeline runs end to end on all 17 clips and reproduces the historical development baseline. It produces precise but low-recall HANDOVER events. On the held-out test set it found one of seven ground-truth events, with no false positives. The system does not yet detect PICKUP or PUT_DOWN reliably, and identity correctness is unverified. A learned possession estimator (TCN) and a hybrid mode were trained on development recordings only; neither improved event F1 over the rules baseline (0.571 vs 0.421 and 0.500 on the same 10-recording scope). These results are reported as they were measured.

## Appendix: reproduction

```
.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results/experiments/A_default
.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results/experiments/A_default --output results/experiments/A_default/development_event_evaluation.csv --overwrite
```

Test run (already executed once; do not re-run for tuning): see section 6.2 and `docs/PHASE_A_BASELINE_PROVENANCE.md` section 8.
