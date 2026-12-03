# Defence Experiments, Results and Q&A

This document covers the dataset, every experiment run, the results, the conclusions, and the questions the examiners are likely to ask, with honest answers. Architecture and parameters are in [DEFENCE_TECHNICAL_GUIDE.md](./DEFENCE_TECHNICAL_GUIDE.md). The full experiment log is in [PHASE_A_BASELINE_PROVENANCE.md](./PHASE_A_BASELINE_PROVENANCE.md).

---

## 1. Dataset and split

17 clips from one project recording set, annotated by the team with object-transfer events (ground truth, GT).

| Scenario | Development (11) | Held-out test (6) |
|---|---|---|
| simple_handover | IMG_1586, IMG_1587 | IMG_1589 |
| chain_a_b_c | IMG_1591, IMG_1592 | IMG_1593 |
| two_objects | IMG_1594, IMG_1596 | IMG_1597 |
| put_down_pick_up | IMG_1599, IMG_1600 | IMG_1601 |
| no_transfer | IMG_1602 | IMG_1603 |
| brief_occlusion | IMG_1604, IMG_1605 | IMG_1606 |

- **Split method:** `SCENARIO_STRATIFIED`, produced by `provisional_test_indices` in `src/dataset/prepare_dataset.py`. Each scenario contributes about one test video. The split is marked **provisional** in `data/splits/manifest.csv`. It is not a random split and was not chosen to maximise performance.
- **Label discrepancy (disclose):** the scenario labels in the GT audit differ from `data/splits/manifest.csv` for IMG_1593, IMG_1597, IMG_1604 and IMG_1605 (provenance section 6). The table above follows the manifest. The per-scenario results should be read with this in mind.
- **GT event counts:** development 16 events (HANDOVER, PICKUP, PUT_DOWN). Held-out test 7 events. The GT counts are the TP + FN totals of the Config A evaluation, which is the same for every configuration.
- **Per scenario (development GT events):** simple_handover 2, chain_a_b_c 4, two_objects 4, put_down_pick_up 2, no_transfer 0, brief_occlusion 4.

### 1.1 Why there is a split and what each part is for

| Split | Videos | Role |
|---|---|---|
| Development | 11 | Used to inspect failures, compare configurations, and choose thresholds. Every experiment in section 3 used only these videos. |
| Held-out test | 6 | Used once for the final frozen configuration. Not used to choose anything. |

No model is trained, so there is no training split. The 11 development videos therefore serve as the validation set: they are used to choose and compare settings. Fine-tuning would need box-level labels, which the annotations do not contain, and was optional. The honest statement is: **the 11 development videos were used for tuning and comparison; the 6 test videos were used once for the final score.**

---

## 2. Metrics and how they were computed

- **Event matching** (`src/evaluation/evaluate_events.py`): a predicted event matches a GT event when the type is equal and the midpoints differ by at most **1.0 s**. Matching is one-to-one.
- **TP**: matched events. **FP**: predicted events with no match. **FN**: GT events with no match.
- **Precision** = TP / (TP + FP). **Recall** = TP / (TP + FN). **F1** = 2PR / (P + R).
- **Timing error**: mean absolute midpoint difference over matched events, in seconds.
- **Not measured:** identity correctness, start/end boundary accuracy, and PUT_DOWN (no PUT_DOWN GT in the matching set).

---

## 3. Experiments

All development experiments use the same 11 videos and the same ground truth. Tracking outputs were reused where the experiment does not change tracking.

| ID | What changed vs Config A | Dev TP | FP | FN | Precision | Recall | F1 | Mean timing error |
|---|---|---|---|---|---|---|---|---|
| **A (frozen)** | Reference configuration | **6** | 0 | 10 | 1.000 | 0.375 | **0.545** | 0.404 s |
| B | Stitching gap 24 frames | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.453 s |
| C | B + `--infer-unheld` | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.453 s |
| D1 | Detector yolo11m instead of yolo11s | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.472 s |
| E1 | BoT-SORT `new_track_thresh` 0.15 only | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 s |
| E2 | BoT-SORT `track_high_thresh` and `new_track_thresh` 0.15 | 5 | 0 | 11 | 1.000 | 0.312 | 0.476 | 0.402 s |
| F1 | Evidence-based possession (`--evidence-possession`) | 5 | 0 | 11 | 1.000 | 0.312 | 0.476 | 0.320 s |

Sources: `results/experiments/<ID>_*/development_event_evaluation.csv`, and `docs/PHASE_A_BASELINE_PROVENANCE.md` sections 5, 9 and 10.

### 3.1 Experiment descriptions and results

**Experiment B (stitching, gap 24).** Enables `stitch_object_ids.py` with `--stitch-max-gap-frames 24`.
- Result: same TP/FP/FN as A. Timing slightly worse (0.453 s vs 0.404 s).
- Conclusion: no measurable gain. Stitching is **off** in the frozen configuration.

**Experiment C (stitching + UNHELD inference).** Adds `--infer-unheld` to B.
- Result: 559 UNHELD possession frames were produced, but no PICKUP or PUT_DOWN events.
- Reason: the event rules need a stable UNHELD run next to a stable HELD run within 1.2 s. Most of the video is `UNKNOWN`. In Config C, `object_not_detected` covers 1,658 frames, and in Config A it covers 2,286 frames. These pairs rarely form.
- Conclusion: the UNHELD signal exists but is too sparse for the current event rules. Frozen configuration keeps `--infer-unheld` off.

**Transfer-rule sweep (dev-only, possession from C, no pose rerun).** Varied `--max-transition-sec` (1.2, 2.0, 3.0), `--bridge-unknown-frames` (2, 10) and `--min-unheld-frames` (5, 3). Every setting gave 6 HANDOVER events, TP 6, FP 0, FN 10, F1 0.545. No setting produced a PICKUP or PUT_DOWN, even the most permissive. Conclusion: the transfer thresholds are not the limiting factor; possession coverage is. Source: `results/experiments/sweep_transfer/`, provenance section 5.

**Experiment D1 (yolo11m detector).** Replaces yolo11s with yolo11m.
- Coverage check (`scripts/detector_coverage.py`, fraction of frames where the best object score ≥ 0.15, yolo11s vs yolo11m): IMG_1586 0.78 vs 0.99, IMG_1591 0.73 vs 0.92, IMG_1592 0.46 vs 0.87, IMG_1604 0.30 vs 0.72, IMG_1599 0.20 vs 0.51. Full table in `results/detector_comparison/`.
- Result: TP still 6. D1 gained IMG_1596 (2 TP) and IMG_1604 (1 TP) and lost IMG_1591 and IMG_1592 (1 TP each). The net is zero.
- Conclusion: better detection coverage did **not** translate into more correct events. The differences are one event per clip, so they are not a measurable improvement. Config A keeps yolo11s (faster, same score).

**Experiment E1 (`new_track_thresh` 0.15 only).**
- Result: identical to Config A.
- Reason: Ultralytics only starts new tracks from detections at or above `track_high_thresh` (0.25). Lowering `new_track_thresh` alone changes nothing (`ultralytics/trackers/byte_tracker.py`, lines 337 and 500).
- Conclusion: a no-op. It shows that the threshold that matters is `track_high_thresh`.

**Experiment E2 (`track_high_thresh` and `new_track_thresh` 0.15).**
- Result: TP 5 (lost one), FN 11, F1 0.476.
- Reason: lower thresholds fragment tracks, so events are missed.
- Conclusion: worse. Not adopted.

**Experiment F1 (evidence-based possession).** Adds per-pair motion consistency, previous-holder continuity, 5-frame acquisition and carry, ambiguity handling, and wrist-confidence weighting. Tracking is copied from Config A, so only pose, possession, events and history were rerun.
- Result: TP 5 (lost IMG_1592 HANDOVER), FP 0, FN 11, F1 0.476. Timing improved (0.320 s vs 0.404 s over 5 matches).
- Reason for the lost match: object_003's HELD frames for the receiving person fell from 12 to 2, below the 5-frame stable-run minimum.
- `temporary_occlusion_carry` never fired on the development clips, so its benefit was not measured.
- Conclusion: a **negative result**. The timing gain is on fewer matches, so it is not a fair improvement. Config A is retained. The F1 code is kept as an experimental option, off by default.

### 3.2 Config A per-video results (development)

| Video | Scenario | GT | TP | FP | FN | Mean midpoint error |
|---|---|---|---|---|---|---|
| IMG_1586 | simple_handover | 1 | 1 | 0 | 0 | 0.233 s |
| IMG_1587 | simple_handover | 1 | 0 | 0 | 1 | - |
| IMG_1591 | chain_a_b_c | 2 | 1 | 0 | 1 | 0.133 s |
| IMG_1592 | chain_a_b_c | 2 | 1 | 0 | 1 | 0.392 s |
| IMG_1594 | two_objects | 2 | 1 | 0 | 1 | 0.817 s |
| IMG_1596 | two_objects | 2 | 1 | 0 | 1 | 0.416 s |
| IMG_1599 | put_down_pick_up | 1 | 0 | 0 | 1 | - |
| IMG_1600 | put_down_pick_up | 1 | 0 | 0 | 1 | - |
| IMG_1602 | no_transfer | 0 | 0 | 0 | 0 | - |
| IMG_1604 | brief_occlusion | 2 | 0 | 0 | 2 | - |
| IMG_1605 | brief_occlusion | 2 | 1 | 0 | 1 | 0.433 s |
| **Total** | | **16** | **6** | **0** | **10** | **0.404 s** |

### 3.3 Per-scenario comparison, Config A vs F1 (development)

| Scenario | GT | A: TP / FN | F1: TP / FN |
|---|---|---|---|
| simple_handover | 2 | 1 / 1 | 1 / 1 |
| chain_a_b_c | 4 | 2 / 2 | 1 / 3 |
| two_objects | 4 | 2 / 2 | 2 / 2 |
| put_down_pick_up | 2 | 0 / 2 | 0 / 2 |
| no_transfer | 0 | FP 0 | FP 0 |
| brief_occlusion | 4 | 1 / 3 | 1 / 3 |
| **Total** | **16** | **6 / 10** | **5 / 11** |

Observations:
- **PICKUP and PUT_DOWN were never detected** by any configuration. The put_down_pick_up clips (IMG_1599, IMG_1600) have PICKUP-typed GT events, so these are the missed PICKUPs. No PUT_DOWN GT exists in the matching set.
- **No false positives** in any scenario, including the no-transfer clip (IMG_1602) for both configurations.
- **Brief occlusion** and **chain** scenarios are where the most events were lost.

### 3.4 Held-out test result (Config A, run once)

| Video | Scenario | GT | TP | FP | FN | Midpoint error |
|---|---|---|---|---|---|---|
| IMG_1589 | simple_handover | 1 | 1 | 0 | 0 | 0.650 s |
| IMG_1593 | chain_a_b_c | 2 | 0 | 0 | 2 | - |
| IMG_1597 | two_objects | 2 | 0 | 0 | 2 | - |
| IMG_1601 | put_down_pick_up | 1 | 0 | 0 | 1 | - |
| IMG_1603 | no_transfer | 0 | 0 | 0 | 0 | - |
| IMG_1606 | brief_occlusion | 1 | 0 | 0 | 1 | - |
| **Total** | | **7** | **1** | **0** | **6** | **0.650 s** |

Held-out metrics: precision 1.000, recall 0.143, **F1 0.250**.

Sources: `results/test_frozen_v1/test_event_evaluation.csv`, `results/test_frozen_v1.log`.

**Protocol disclosure (say this at the defence):**
- The held-out videos were run **once**, with Config A, after Config A was chosen on the development set only.
- **All experiments in section 3 were run after that test run.** They were development-only. None of them changed the frozen configuration, and no held-out run was repeated for them.
- The IMG_1606 ground truth was revised after a team member viewed that test clip. The revision is uncommitted in the working tree. The test set is therefore not fully clean for IMG_1606.

---

## 4. Conclusions

1. **The pipeline works end-to-end and is reproducible** on the 30 fps proxy timeline. The historical baseline (6 TP) is reproduced byte for byte. Using the raw 120 fps timeline gives zero events, because frame indices shift.
2. **Event recall is the main weakness.** Config A finds 6 of 16 development events and 1 of 7 held-out events. Precision is 1.000 on both sets, so the system is conservative: when it reports an event it is usually right, but it reports few.
3. **The best-supported accuracy claim is precision.** Recall, and therefore F1, is low.
4. **Detector upgrade (D1) and tracker threshold changes (E1, E2) did not improve F1.** Better detection coverage did not translate into correct events.
5. **Stitching (B) and UNHELD inference (C) gave no gain.** UNHELD signals are too sparse for the current event rules.
6. **Evidence-based possession (F1) reduced F1** by losing one true positive, while keeping precision at 1.000 and not adding false positives. Its timing improvement is on fewer matches and is not a fair gain.
7. **Frozen Config A remains the reference.** It is the simplest configuration and the only one whose held-out run is recorded.
8. **Identity correctness is not verified**, and no strict identity accuracy is claimed.

---

## 5. Limitations of the evidence

- Small sample: 16 development events and 7 held-out events. One event changes F1 by about 0.06 on the development set.
- Matching uses type and time only. A correct type at the wrong object or person is not penalised.
- No PUT_DOWN ground truth in the matching set, so PUT_DOWN performance is unmeasured. The put_down_pick_up GT events are PICKUP-typed.
- Scenario labels in the GT audit differ from the manifest for IMG_1593, IMG_1597, IMG_1604 and IMG_1605.
- IMG_1604 and IMG_1605 have identical event timings despite different notes and identities. This needs human review and may indicate an annotation error.
- Some GT notes disagree with their interval values (IMG_1600 HELD start, IMG_1587 timing). These were not changed.
- Identity and stitch merge correctness were not checked visually.
- Ground-truth annotations are team-made and have uncommitted revisions (`IMG_1587`, `IMG_1591`, `IMG_1606`). Original versions are in `results/snapshots/baseline_v1_head/annotations/`.
- The held-out set was used once for Config A, and IMG_1606's GT was revised after a team member saw the clip.

---

## 6. Likely examiner questions and honest answers

**Q1. Is the model trained? Where are the training, validation and test sets?**
No. YOLO11 (detector and pose) and BoT-SORT are used as pretrained. Event rules are hand-written. There is no training set. The 11 development videos were used to compare and choose settings (the validation role). The 6 held-out videos were used once for the final score. Fine-tuning was optional and not done, because there are no box-level labels.

**Q2. Why only 6 test videos? Isn't that too small?**
Yes, it is small. The dataset is 17 clips with a provisional stratified split. The held-out result (7 events) has very wide uncertainty. We report it as a single, small held-out check, not as a reliable accuracy estimate.

**Q3. Why is recall so low?**
Possession is decided by wrist-near-box geometry with confidence and duration gates. Many transfers have no stable HELD run on one side, so no event is formed. Tracking fragments and short occlusions remove HELD runs. Lowering the gates (E2, F1 variants) did not help, because it fragmented tracks or removed valid matches.

**Q4. Why is precision 1.0? Is that suspicious?**
It means the system rarely produces events and does not produce false positives on these clips. It is consistent with a conservative rule set, not proof of correctness. The no-transfer clips produced no events, which is the expected behaviour.

**Q5. Did you tune on the test set?**
No. Config A was chosen from development results only. The test run was done once. All later experiments were development-only and did not change the configuration. The test set was used before those later experiments, so we disclose that the held-out videos had one exposure to the pipeline before the development-only experiments.

**Q6. You changed the ground truth. Isn't that cheating?**
Three annotation files (IMG_1587, IMG_1591, IMG_1606) have uncommitted revisions made by human review. The originals are kept in `results/snapshots/baseline_v1_head/annotations/`. No annotation was changed to match a prediction. IMG_1606 is a held-out video and its GT was revised after a team member viewed the clip. We disclose this as a limitation of the test set.

**Q7. Why was F1 negative? Why not keep it?**
The evidence-based possession (F1) lost one true positive (IMG_1592 HANDOVER), because the receiving person's HELD run fell below the 5-frame minimum. It did not add false positives. Its timing was better, but on fewer matches, so the net result is worse. We kept Config A because it is the better-supported choice on development data.

**Q8. What does "HELD" mean? Does it mean the person is touching the object?**
No. HELD means a qualifying wrist keypoint is close to the object box, with sufficient confidence and sustained over frames. It is a geometric proxy, not a contact or grip measurement. The report says so explicitly.

**Q9. Why is UNKNOWN separate from UNHELD?**
UNKNOWN means the system has no evidence. UNHELD means it has evidence that nobody holds the object. Merging them would turn missing data into a false claim that an object was put down.

**Q10. Why yolo11s and not yolo11m?**
Config A uses yolo11s. yolo11m gave better coverage on several clips but the same F1 (D1), and it is slower. Under the principle of "one change at a time", we kept the simpler model.

**Q11. Why BoT-SORT and why these thresholds?**
BoT-SORT is the stock Ultralytics tracker with camera-motion compensation. The thresholds are the defaults. E1 showed that `new_track_thresh` alone does nothing, because tracks start from `track_high_thresh`. E2 showed that lowering both thresholds fragments tracks.

**Q12. Is identity correct? Are people and objects tracked with the right IDs?**
Not verified. IDs are provisional and can split one real object into two (ID switches). We do not claim identity accuracy. Stitching was tested for event effect only, not visually checked for merge errors.

**Q13. Why is stitching off?**
It gave no change in TP/FP/FN and slightly worsened timing. Its merge correctness has not been verified, so turning it on would risk merging different objects.

**Q14. What does the 0.404 s timing error mean?**
For the six matched development events, the predicted event midpoint is on average 0.404 s from the GT midpoint. The matching tolerance is 1.0 s, so this is within the allowed window. It is measured only on matched events.

**Q15. What is the confidence value on each event?**
It is a heuristic score (0.55 base, plus bonuses for stable runs and explicit cues, capped at 0.95). It is **not** a calibrated probability and should not be read as a probability.

**Q16. What is `validation_status`?**
`SUPPORTED` requires an explicit direct cue in the event window. No module in the current pipeline supplies that cue, so in practice every event is `PROVISIONAL`. It signals that a human should review the event.

**Q17. How long does processing take?**
Not systematically measured in this document. Timing per stage is printed by `run_tracking.py` and the batch driver. Do not quote a figure at the defence unless it has been measured.

**Q18. Why do the raw videos give zero events?**
The raw MOV files are about 120 fps, while the annotations and historical results use the 30 fps proxy timeline. In our reproduction the raw timeline gave zero events, and the timeline mismatch is the documented cause (provenance section 4). The batch must be run with `--converted-dir data/processed_videos`. A timestamp guard raises an error on mismatch.

**Q19. What would you do next with more time?**
In priority order: (1) visually verify identity and stitch merges on a few clips; (2) add PUT_DOWN ground truth so that PUT_DOWN can be measured; (3) investigate why PICKUP and PUT_DOWN are not detected, starting with sparse UNHELD runs; (4) check determinism of BoT-SORT across repeated runs; (5) fix the IMG_1599 book having no tracked frames.

**Q20. What are the main failure cases?**
- Missed transfers where the receiving person's HELD run is short (IMG_1592 under F1).
- Brief occlusions where the holder is not visible (IMG_1604, IMG_1606).
- Put-down then pick-up sequences where UNHELD is rarely observed (IMG_1599, IMG_1600, IMG_1601).
- Camera pan can make a stationary object look carried.
- Wrists can be assigned to the wrong person when two people overlap.

---

## 7. Reproduction commands

Development, frozen Config A:
```
.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results/experiments/A_default
.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results/experiments/A_default --output results/experiments/A_default/development_event_evaluation.csv --overwrite
```

Development, experiment F1 (reuses Config A tracking):
```
.venv/bin/python scripts/run_batch.py --split development --converted-dir data/processed_videos --results-dir results/experiments/F1_evidence_possession --evidence-possession
.venv/bin/python src/evaluation/evaluate_events.py --split development --results-dir results/experiments/F1_evidence_possession --output results/experiments/F1_evidence_possession/development_event_evaluation.csv --overwrite
```

Unit tests:
```
.venv/bin/python -m pytest -q tests
```

**Do not rerun the held-out command** (`--split test ... --results-dir results/test_frozen_v1`) without explicit approval and disclosure.

---

## 8. Documents and files to show

| Item | Path |
|---|---|
| Architecture and parameters | `docs/DEFENCE_TECHNICAL_GUIDE.md` |
| Experiments and Q&A | `docs/DEFENCE_EXPERIMENTS_AND_QA.md` (this file) |
| Full experiment log | `docs/PHASE_A_BASELINE_PROVENANCE.md` |
| Technical report | `docs/TECHNICAL_REPORT.md` |
| Presentation and demo plan | `docs/PRESENTATION_AND_DEMO.md` |
| Dev results (A, F1, others) | `results/experiments/*/development_event_evaluation.csv` |
| Held-out result (once) | `results/test_frozen_v1/test_event_evaluation.csv` |
