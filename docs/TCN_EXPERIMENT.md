# Learned possession estimation (TCN) — experiment status

This document records the optional learned possession experiment. It was added
after the frozen Config A evaluation and does not change any Config A result.

## Status at a glance

| Stage | Content | Status |
|---|---|---|
| 1 | Shared person–object feature extractor, causal dilated TCN, `rules` / `tcn` / `hybrid` modes, unit tests | Implemented (`tests/test_temporal_possession.py`) |
| P1 | Manual identity map for the 11 development recordings, with visual review tool | Proposed map written. **Not human-confirmed.** See "Identity verification" below. |
| 2 | Supervision audit from development annotations and the identity map | Done. Output: `results/tcn_experiment/supervision_audit.json` |
| 3 | Training a TCN (development pilot `pilot_v1`) | Performed. Leave-one-recording-out over 10 development recordings, one checkpoint per fold, plus one final model fitted on all 10 (in-sample only). See "Pilot training". |
| 4 | Wire tcn / hybrid into `scripts/run_batch.py` | Wired. Requesting tcn or hybrid without a checkpoint exits with status 2 and never falls back to rules. |
| 5 | Comparison dashboard | Streamlit app `src/dashboard/comparison_app.py` shows five modes: Rules, TCN v1, TCN v2, Hybrid v1 and Hybrid v2. Every learned mode uses out-of-fold predictions only. |
| 6 | Out-of-fold evaluation of TCN and hybrid | Performed. TCN does not improve on rules. Hybrid is roughly tied with rules and mixed per recording. See "Out-of-fold evaluation". |
| v2 | Controlled protocol extension `pilot_v2`: frozen inner-validation rule that requires both classes, five seeds (0–4) | Performed. Possession F1 is slightly above v1, but event F1 is below rules and v1. See "Pilot v2". |
| — | Rules possession against verified cells, and event metrics | Done. See "Evaluation of the rules mode". |

**Default behaviour is unchanged.** `scripts/run_batch.py` defaults to
`--possession-mode rules`, which runs the original `estimate_possession.py`
and the Config A settings. The held-out results are not touched.

## Architecture (Stage 1)

- `src/interaction/temporal_features.py`: builds an 11-value feature vector per
  (person, object, frame) from the tracker output and the wrist keypoints.
  The version string is `pair-features-v1`. Missing observations are encoded
  as explicit flags, not filled with guessed values.
- `src/interaction/tcn_possession.py`: a causal dilated TCN with 4 residual
  blocks, 32 channels, kernel size 3 and dilations 1, 2, 4, 8. Its receptive
  field is 61 frames. Padding is on the left only, so the output at frame *t*
  depends on frames ≤ *t*. A unit test checks this by changing future frames.
  Checkpoints store the weights, model config, feature names, feature version
  and training settings. Loading fails on a feature-version or name mismatch.
- `src/interaction/learned_possession.py`: converts per-pair probabilities into
  the same `possession.jsonl` format the transfer detector already reads.
  - `tcn`: holder = the person with probability ≥ 0.5, unless the top two are
    within 0.25 of each other (then `ambiguous_two_people`).
  - `hybrid`: fuses the geometric score with the TCN probability using
    alpha = 0.5. This value was **not tuned**.
  - If the checkpoint is missing or incompatible, the run stops with an error.
    It never falls back to the rules.

The transfer state machine (`src/transfer/detect_transfer.py`) and its event
matching were not changed.

## Identity verification (Phase 1)

- `config/identity_verification/dev_identity_map.json` (schema
  `dev-identity-map-v1`) maps annotated people and physical objects to tracker
  IDs for all 11 development recordings. Each object maps to one or more track
  fragments with inclusive frame ranges.
- The map is **proposed, not human-confirmed** (`human_confirmed: false`). It
  was assembled from visual review of the contact sheets in
  `results/identity_verification/sheets/`. It was not derived from track order
  or proximity. The review page `results/identity_verification/review.html`
  lists each recording for sign-off.
- `IMG_1599` is marked not training-eligible in the map (no usable object track).
  `IMG_1605` is marked ineligible in the map because of earlier GT event
  conflicts. A separately versioned reviewer decision in
  `data/verified_annotations/eligibility_decisions.json` makes it eligible for its
  verified 0.0–1.3 s span only. The map itself is not edited.
- The verified map must stay in `config/identity_verification/`. Placing it in
  `config/identity_maps/` would change Config A, because
  `src/tracking/resolve_identity.py` reads that folder automatically.

## Supervision audit (Stage 2)

`scripts/audit_possession_supervision.py` labels each cell (frame, tracked
object, tracked person) inside a mapped fragment. The source of each label is
recorded.

| Label source | Cells | Recordings | Use |
|---|---|---|---|
| `verified_held`: holder during an annotated HELD interval | 594 | 9 | Positive |
| `verified_unheld`: explicit annotated UNHELD interval | 633 | 2 (IMG_1600: 48, IMG_1602: 585) | Negative |
| `inferred_exclusive_holder`: other person during a HELD interval | 1006 | — | **Excluded** (inferred, not annotated) |
| `masked_unknown_interval`: UNKNOWN interval | 457 | — | Masked |
| `masked_no_interval`: no interval covers the frame | 2444 | — | Masked |

- Only **IMG_1600** has both verified classes.
- `src/interaction/possession_labels.py` maps an explicit UNHELD interval to
  NOT_HELD for every annotated person (`verified_unheld`). Earlier, it was
  masked. This is an explicit GT statement, not an inference.
- Frames with no mapped fragment are masked, never negative.

## Evaluation of the rules mode

`scripts/evaluate_possession_rules.py` writes
`results/tcn_experiment/rules_possession_vs_verified.json`. It scores only the
verified cells. A cell is predicted HELD when the rules output has status HELD
and the holder is the mapped tracker person.

| Metric (rules, verified cells) | Value |
|---|---|
| Scored cells | 1227 |
| TP / FP / FN / TN | 496 / 0 / 98 / 633 |
| Precision / recall / F1 | 1.000 / 0.835 / 0.910 |

Caveats:
- **IMG_1602 contributes all 585 of its cells as TN.** Those cells are pure
  negatives, so precision is inflated and TN is high. TN is not a meaningful
  event-level metric.
- The result depends on the unconfirmed identity map.
- Cells within one interval are highly correlated, so the frame count overstates
  the evidence.
- A sensitivity check that also counts the 1006 inferred negatives gives
  FP 24, TN 982. It is reported separately and is not verified.

Transfer events (rules, unchanged Config A): TP 6, FP 0, FN 10, precision
1.000, recall 0.375, F1 0.545. This matches the frozen baseline.

## Corrected evaluation: untracked frames excluded (v2)

`scripts/evaluate_possession_rules.py --observed-only` scores only cells where
the mapped object and person tracks are present in that frame. Cells where a
mapped track is absent are excluded. They are neither TN nor NOT_HELD. The
frozen result above is kept unchanged.

| Metric (rules, verified cells) | Original (frozen) | Observed-only (v2) |
|---|---|---|
| Scored cells | 1227 | 1187 |
| TP / FP / FN / TN | 496 / 0 / 98 / 633 | 496 / 0 / 63 / 628 |
| Precision / recall / F1 | 1.000 / 0.835 / 0.910 | 1.000 / 0.887 / 0.940 |

The 40 removed cells are 35 FN and 5 TN. The rules cannot predict HELD for a
frame where the mapped person or object is not tracked, so the frozen run
counted those frames as misses. v2 treats them as unobserved.

Outputs: `results/tcn_experiment/v2_observed_only/` (`supervision_audit.json`
and `rules_possession_vs_verified.json`). The identity map is still
unconfirmed, so these figures are provisional.

## Manual review app (Phase 1 and 2)

```bash
.venv/bin/streamlit run src/dashboard/verification_app.py --server.port 8502
```

Reviewer decisions are saved to `data/verified_annotations/<video_id>.json`. Set
`VERIFICATION_OUTPUT_DIR` to write elsewhere (the tests use a temporary
directory). A reviewer name is required to save. Proposed identities are never
marked confirmed automatically. Overlap rules follow label semantics: object
UNHELD with pair HELD is rejected; object UNKNOWN with pair HELD and two HELD
holders for one object are flagged and masked; pair UNKNOWN is masked.

Person descriptions shown in the app can be corrected in
`data/verified_annotations/person_metadata.json`. Corrections are display-only.
The original GT text in `data/annotations/` is never edited, and label
derivation never reads descriptions. The app warns when a description claims to
be the "initial holder" but the GT timeline's first HELD holder differs. The
read-only scan over the 11 development videos found no such conflicts after
the IMG_1587 correction. The check compares against any object's first holder
and cannot run on IMG_1602, which has no HELD intervals in its GT.

### Review completion versus training eligibility

Identity review completion and training eligibility are reported separately.

- `identity_verified` means every GT person and object has a reviewer decision.
  It does not mean the object was tracked.
- A confirmed object with no observed fragment is shown as
  "Reviewed — object not tracked". Its frames are masked, never NOT_HELD,
  and no positions or IDs are invented.
- `usable_frames` counts, per object, the verified fragment frames where the
  fragment's tracker ID is observed. `usable_training_frames` counts the
  resulting positive (HELD), negative (NOT_HELD) and masked labels.
- A recording with no usable object frames is not training-ready, with reason
  `MISSING_OBJECT_TRACK`. Other reasons include missing positive or negative
  classes and `training_eligible: false` in the identity map.

The audit is regenerated with the app button "Regenerate training-readiness
audit". It writes `results/identity_verification/verified_training_readiness.json`.
This is a data-sufficiency report. It does not train or evaluate a model.

Snapshot of the audit (manual verification in progress, development recordings only):

Generated `2026-12-04T03:06:22+00:00`. Columns are usable positive (HELD) / usable
negative (NOT_HELD) / masked frames. "Training-ready" is the readiness result, not
a claim that the labels are correct.

| Recording | Positive / negative / masked | Training-ready | Reasons and open review flags |
|---|---|---|---|
| IMG_1586 | 12 / 11 / 279 | yes | none |
| IMG_1587 | 49 / 7 / 246 | yes | GT HELD object_A 0.0–2.6 s: 71 frames not covered by a tracked fragment; 1 GT interval pending |
| IMG_1591 | 77 / 80 / 380 | yes | none |
| IMG_1592 | 48 / 118 / 416 | yes | none |
| IMG_1594 | 108 / 252 / 1746 | yes | none |
| IMG_1596 | 87 / 192 / 1170 | yes | none |
| IMG_1599 | 0 / 0 / 79 | no | MISSING_OBJECT_TRACK; map marks recording ineligible |
| IMG_1600 | 16 / 43 / 54 | yes | none |
| IMG_1602 | 0 / 1782 / 9 | yes (negative only) | map identity assignment ambiguous; 3 GT intervals pending. Has no HELD frames, so it contributes negatives only. Needs reviewer confirmation. |
| IMG_1604 | 33 / 14 / 409 | yes | event check fails: HANDOVER person_B→person_A 4.1–5.1 s has no receiver HELD starting near its end. Informational; GT not edited. |
| IMG_1605 | 11 / 22 / 375 | yes, via reviewer decision | eligibility decision (0.0–1.3 s span only); 5 GT intervals pending; object_A has 3 fragments; HELD frames outside the fragments are masked |

The readiness check requires usable frames of at least one class per recording,
not both. IMG_1602 is therefore counted as training-ready with negatives only.
That policy choice has not yet been confirmed by the reviewer.

IMG_1587's earlier `int-004` conflict is no longer in the verified record. It is
now `UNKNOWN` (2.6–3.6 s), and person_A is `NOT_HELD` for 0–2.6 s. The open
issue is the untracked GT HELD span above. Nothing was edited automatically.

## Pilot training (Stage 3, `pilot_v1`)

Earlier, the Stage 2 audit found only one recording with both classes, so
training was not run. The reviewer-verified annotation layer
(`data/verified_annotations/`) now gives both classes in 9 of the 10 recordings
(IMG_1602 is negative-only). The protected GT and the identity map were not
edited. The pilot is development-only. The six held-out recordings were never
used for training, validation or thresholds.

### Training data

Built by `scripts/build_tcn_dataset.py` into
`results/tcn_experiment/pilot_v1/dataset/` (`dataset_manifest.json`). IMG_1599 is
excluded because its object has no tracked fragment.

| Recording | Positive (HELD) | Negative (NOT_HELD) | Notes |
|---|---|---|---|
| IMG_1586 | 12 | 11 | Masked: 0–2.5 s shared-holder conflict |
| IMG_1587 | 49 | 7 | Masked: 71 GT HELD frames with no tracked fragment |
| IMG_1591 | 77 | 80 | |
| IMG_1592 | 48 | 118 | |
| IMG_1594 | 108 | 252 | |
| IMG_1596 | 87 | 192 | |
| IMG_1600 | 16 | 43 | |
| IMG_1602 | 0 | 1782 | Negative only. Identity is ambiguous and not confirmed |
| IMG_1604 | 33 | 14 | |
| IMG_1605 | 11 | 22 | Reviewer eligibility decision, 0.0–1.3 s span only |
| **Total** | **441** | **2521** | 6027 cells masked |

- UNKNOWN, shared-holder, untracked and unsupported frames are masked. An
  unannotated frame is never NOT_HELD.
- Feature version `pair-features-v1`. Features are already scaled by person
  height, so training and inference use the same inputs.
- Loss: class-balanced masked BCE. Each recording's loss is a weighted mean over
  its supervised frames. Each recording contributes one optimiser update per
  epoch, so IMG_1602's 1782 negatives cannot outweigh the other recordings. Its
  own positive and negative mass is balanced within the recording.

### Protocol

- Model: causal dilated TCN, 23,233 parameters (32 channels, kernel 3,
  dilations 1, 2, 4, 8, dropout 0.1). Receptive field 61 frames.
- Optimiser: Adam, learning rate 1e-3, up to 300 epochs, patience 25,
  min_delta 1e-4. Seed 0 (single seed).
- Outer split: leave-one-recording-out over the 10 recordings. The held-out
  recording is never seen by that fold.
- Inner validation for early stopping and checkpoint selection: the next
  recording in cyclic order. No window from the same recording appears in both
  training and validation.
- Final model: fixed at 37 epochs (median best epoch) on all 10 recordings.
  It is in-sample and is not used for any reported metric.
- Training runtime: 23.7 s total on CPU for the 10 folds and the final model.

| Fold (held out) | Inner validation | Best epoch | Epochs run | Best val loss | Single-class validation |
|---|---|---|---|---|---|
| IMG_1586 | IMG_1587 | 10 | 35 | 0.533 | no |
| IMG_1587 | IMG_1591 | 10 | 35 | 0.175 | no |
| IMG_1591 | IMG_1592 | 98 | 123 | 0.014 | no |
| IMG_1592 | IMG_1594 | 109 | 134 | 0.003 | no |
| IMG_1594 | IMG_1596 | 57 | 82 | 0.059 | no |
| IMG_1596 | IMG_1600 | 23 | 48 | 0.230 | no |
| IMG_1600 | IMG_1602 | 45 | 70 | 0.0005 | **yes (negative only)** |
| IMG_1602 | IMG_1604 | 30 | 55 | 0.226 | no |
| IMG_1604 | IMG_1605 | 20 | 45 | 0.363 | no |
| IMG_1605 | IMG_1586 | 58 | 83 | 0.0003 | no |

Per-epoch training and validation loss: `logs/fold_<id>_history.csv`. Loss
plots: `plots/fold_<id>_loss.png` and `plots/final_all_dev_loss.png`. Checkpoints
(with SHA-256 hashes and configuration): `checkpoints/` and `configs/`.

## Out-of-fold evaluation (Stage 6)

`scripts/evaluate_tcn_pilot.py` writes
`results/tcn_experiment/pilot_v1/evaluation/`. Each recording is scored only by
the fold model that did not train on it. Modes:

- **A: rules.** Frozen Config A possession.
- **B: TCN.** Learned possession with threshold 0.5 and margin 0.25. These were
  not tuned on the out-of-fold results.
- **C: hybrid.** Geometric plus TCN score with alpha 0.5, also not tuned.

All three modes use identical upstream tracks and the same transfer detector and
history builder. The rules re-run reproduces the frozen Config A outputs byte
for byte on all 10 recordings.

Possession scoring covers 2962 verified cells, pooled over 10 recordings. A
cell is predicted HELD only when the object's record names that person as holder.
UNKNOWN therefore counts as not-HELD, so a missed positive is a FN. These numbers
are **not** comparable with the earlier frozen 1227-cell table.

| Mode | Precision HELD | Recall HELD | F1 HELD | F1 NOT_HELD | TP / FP / FN / TN | Macro F1 | Balanced acc. | UNKNOWN predictions |
|---|---|---|---|---|---|---|---|---|
| A: rules | 0.983 | 0.914 | 0.947 | 0.991 | 403 / 7 / 38 / 2514 | 0.969 | 0.956 | 1922 |
| B: TCN | 0.984 | 0.855 | 0.915 | 0.986 | 377 / 6 / 64 / 2515 | 0.951 | 0.926 | 1990 |
| C: hybrid | 0.988 | 0.927 | 0.957 | 0.993 | 409 / 5 / 32 / 2516 | 0.975 | 0.963 | 1925 |

Per-recording F1 HELD (`evaluation/possession_per_video.csv`):

| Recording | A: rules | B: TCN | C: hybrid | Notes |
|---|---|---|---|---|
| IMG_1586 | 1.00 | 1.00 | 1.00 | |
| IMG_1587 | 0.92 | 0.90 | 0.93 | |
| IMG_1591 | 0.92 | 0.91 | 0.93 | |
| IMG_1592 | 1.00 | 0.98 | 0.98 | |
| IMG_1594 | 0.94 | 0.995 | 0.991 | TCN best here |
| IMG_1596 | 0.96 | 0.91 | 0.96 | |
| IMG_1600 | 1.00 | **0.00** | 1.00 | TCN fails (see failure analysis) |
| IMG_1602 | n/a | n/a | n/a | Negative only, no HELD frames |
| IMG_1604 | 0.97 | 0.86 | 0.94 | |
| IMG_1605 | 0.76 | 0.73 | 0.73 | |

- TCN is worse than rules on 7 recordings (IMG_1587, 1591, 1592, 1596, 1600, 1604,
  1605), better on 1 (IMG_1594) and equal on 1 (IMG_1586). IMG_1602 has no
  HELD frames, so F1 is not defined.
- Hybrid is better on 3 (IMG_1587, IMG_1591, IMG_1594), worse on 3 (IMG_1592,
  IMG_1604, IMG_1605) and equal on 3 (IMG_1586, IMG_1596, IMG_1600). IMG_1602 is
  not defined.
- No significance test was run. These per-recording differences are small, and
  each recording has only 0–108 positive frames.

### Transfer events (protected GT, midpoint ±1.0 s, greedy one-to-one)

These are the same 10 recordings. Protected GT and the verified v2 annotations
give identical totals. Identity is checked only where the GT identities are
verified.

| Mode | TP | FP | FN | Precision | Recall | F1 | Mean abs midpoint error (s) | Identity correct |
|---|---|---|---|---|---|---|---|---|
| A: rules | 6 | 0 | 9 | 1.000 | 0.400 | 0.571 | 0.404 | 5 / 6 |
| B: TCN | 4 | 0 | 11 | 1.000 | 0.267 | 0.421 | 0.188 | 4 / 4 |
| C: hybrid | 5 | 0 | 10 | 1.000 | 0.333 | 0.500 | 0.178 | 5 / 5 |

- Rules shows 9 FN here, while the frozen 11-recording table shows 10. The
  difference is IMG_1599 (1 FN), which is outside this 10-recording scope.
- Rules identity error on IMG_1605: a B→C prediction matched to an A→C GT event.
- Mean midpoint error is lower for TCN and hybrid, but they match fewer events,
  so the error average is over a smaller set. This is not evidence of better
  timing.

Per-event details: `event_matches.csv`, `event_false_positives.csv`,
`event_false_negatives.csv`, `event_per_video.csv`.

### Runtime

- Training: 23.7 s total on CPU (11 model fits).
- Learned possession stage, mean per recording: TCN 0.018 s, hybrid 0.014 s.
- Downstream stages (transfer detector, history builder) take about 0.03 s
  each per recording and are identical across modes.
- The rules possession stage was not timed in this pass.

### Failure analysis

- **IMG_1600, TCN recall 0.** The model never predicts HELD for this recording.
  The fold's inner validation set is IMG_1602, which has only NOT_HELD frames.
  Early stopping therefore selected epoch 45 by minimising the loss on
  negatives alone. An earlier diagnostic on the fold model showed a maximum
  positive probability of about 0.41, below the 0.5 threshold. This is a
  protocol weakness in `pilot_v1`, not a bug in the TCN. It was not fixed
  after seeing these results. Any fix would need a new protocol, with an inner
  validation recording that contains both classes, reported as a separate
  version.
- **IMG_1605, all modes at about 0.73–0.76 F1.** Only 11 positive and 22
  negative frames, with an eligibility decision that covers 0.0–1.3 s only.
  Results here have high variance.
- **Shared-holder masking.** IMG_1586's 0–2.5 s conflict is masked, not
  learned. A model that cannot represent two simultaneous holders is
  consistent with this masking.
- **Untracked GT HELD.** IMG_1587's 71 untracked GT HELD frames are masked. They
  are not counted as misses or as negatives in training.
- **Event recall is low for all modes** (0.27–0.40). The cause has not been
  analysed. Per-event attribution (possession error versus transfer-detector
  error) is future work.

### Interpretation

- **The TCN does not improve on the rules.** Pooled F1 HELD is 0.915 against
  0.947, and it is worse on 7 of 10 recordings.
- **The hybrid roughly ties the rules.** Pooled F1 HELD is 0.957 against 0.947.
  The gain is small, mixed per recording, and has no significance test. It should
  not be presented as a demonstrated improvement.
- **Event-level results** follow the same pattern. Hybrid has one fewer TP than
  rules on this 10-recording scope (5 against 6), and TCN has two fewer (4). Event
  recall is low for all three modes.

## Pilot v2 (controlled protocol extension)

`pilot_v2` changes one thing: how the inner validation recording is chosen.
The causal TCN architecture, the features, the masking, the class-balanced
loss, the optimiser, early stopping and the outer leave-one-recording-out
evaluation are unchanged. Its outputs are stored beside `pilot_v1`
(`results/tcn_experiment/pilot_v2/`) and do not replace it.

### Motivation

In `pilot_v1`, the fold that held out IMG_1600 used IMG_1602 for inner
validation. IMG_1602 has only NOT_HELD supervised frames, so early stopping had
no HELD signal. This may explain the IMG_1600 failure. The v1 run does not
prove it.

### Inner validation rule (frozen before training)

The rule is written to `pilot_v2/protocol/protocol_v2.json`
(`frozen_before_training: true`) before any v2 model was trained. For each
held-out recording X:

1. Scan the other development recordings in sorted cyclic order after X.
2. Select the first recording with at least 10 supervised HELD frames and at
   least 10 supervised NOT_HELD frames (`min_class_frames: 10`).
3. X's own support counts are never read.
4. Train on the remaining recordings, excluding the selected inner validation
   recording.

Supervised frame counts used by the rule (HELD / NOT_HELD): IMG_1586 12 / 11,
IMG_1587 49 / 7, IMG_1591 77 / 80, IMG_1592 48 / 118, IMG_1594 108 / 252,
IMG_1596 87 / 192, IMG_1600 16 / 43, IMG_1602 0 / 1782, IMG_1604 33 / 14,
IMG_1605 11 / 22.

Only two of the ten folds change from v1 to v2. I checked this against both
training summaries:

| Held-out recording | v1 inner validation | v2 inner validation |
|---|---|---|
| IMG_1586 | IMG_1587 (7 NOT_HELD, below the minimum) | IMG_1591 |
| IMG_1600 | IMG_1602 (negative-only) | IMG_1604 |

The other eight folds are identical in both protocols. Each fold trains on 8
recordings. The change from v1 to v2 is therefore confounded with two
training-set changes, and these two folds cannot be separated from the
inner-validation rule.

### Seeds and training

Seeds 0–4 were each trained for 10 leave-one-recording-out folds, plus one
in-sample `final_all_dev.pt` model used only for demonstration. The model has
23,233 parameters. Training took about 21–29 s per seed on CPU. The best
epochs per fold, in the order 1586, 1587, 1591, 1592, 1594, 1596, 1600, 1602,
1604, 1605, were:

| Seed | Best epochs |
|---|---|
| 0 | 30, 10, 98, 109, 57, 23, 52, 30, 20, 58 |
| 1 | 60, 13, 56, 114, 73, 18, 45, 32, 36, 80 |
| 2 | 24, 17, 136, 90, 49, 17, 33, 44, 14, 69 |
| 3 | 30, 15, 128, 108, 39, 21, 29, 33, 44, 53 |
| 4 | 39, 13, 73, 85, 43, 13, 22, 23, 16, 62 |

Each run stopped 25 epochs after its best epoch (patience 25). Seed 0 is the
representative run shown in the dashboard. Rules is deterministic, so its
standard deviation is 0. Standard deviations are sample standard deviations
(ddof = 1) over the five seeds.

### Possession results (out-of-fold)

Scoring uses verified cells only (`Y ≠ MASKED`). A cell is predicted HELD only
when the object record names that person. UNKNOWN counts as not HELD. Mean ±
standard deviation over seeds:

| Mode | HELD precision | HELD recall | HELD F1 | NOT_HELD F1 | Macro F1 | Balanced accuracy |
|---|---|---|---|---|---|---|
| A: Rules | 0.983 | 0.914 | 0.947 | 0.991 | 0.969 | 0.956 |
| B1: TCN v1 (one run) | 0.984 | 0.855 | 0.915 | 0.986 | 0.951 | 0.926 |
| B2: TCN v2 | 0.986 ± 0.004 | 0.867 ± 0.014 | 0.922 ± 0.009 | 0.987 ± 0.001 | 0.955 ± 0.005 | 0.932 ± 0.007 |
| C1: Hybrid v1 (one run) | 0.988 | 0.927 | 0.957 | 0.993 | 0.975 | 0.963 |
| C2: Hybrid v2 | 0.988 ± 0.002 | 0.922 ± 0.004 | 0.954 ± 0.003 | 0.992 ± 0.000 | 0.973 ± 0.002 | 0.960 ± 0.002 |

Pooled counts: rules has TP 403, FP 7, FN 38, TN 2514, and 1922 cells predicted
UNKNOWN. TCN v1 has TP 377, FP 6, FN 64, TN 2515.

Per-recording HELD F1 (mean ± std over seeds):

| Recording | Rules | TCN v2 | Hybrid v2 |
|---|---|---|---|
| IMG_1586 | 1.000 | 0.982 ± 0.041 | 1.000 ± 0.000 |
| IMG_1587 | 0.923 | 0.907 ± 0.020 | 0.924 ± 0.007 |
| IMG_1591 | 0.915 | 0.900 ± 0.014 | 0.931 ± 0.000 |
| IMG_1592 | 1.000 | 0.994 ± 0.010 | 0.977 ± 0.005 |
| IMG_1594 | 0.944 | 0.996 ± 0.004 | 0.986 ± 0.003 |
| IMG_1596 | 0.958 | 0.900 ± 0.019 | 0.953 ± 0.017 |
| IMG_1600 | 1.000 | 0.571 ± 0.310 | 1.000 ± 0.000 |
| IMG_1602 | undefined (no HELD cells) | 0.0 with 1 FP in seeds 0 and 1, and no FP in seeds 2–4 (F1 undefined there) | undefined; no FP |
| IMG_1604 | 0.969 | 0.838 ± 0.092 | 0.945 ± 0.033 |
| IMG_1605 | 0.762 | 0.727 | 0.727 |

Two notes on this table. Rules has 5 FP on IMG_1594 and 2 FP on IMG_1605, and
hybrid has 1.4 ± 0.9 FP on IMG_1596 on average. The IMG_1602 TCN mean is taken
over seeds 0 and 1 only, because F1 is undefined where there are no positives
and no predicted positives. This is not evidence that TCN is better there.

### Event results

Events are matched by type, with a midpoint tolerance of ±1.0 s and greedy
one-to-one matching. There are 15 GT events in scope. The `protected_gt` and
`verified_v2` event sets give the same v2 numbers.

| Mode | TP | FN | Precision | Recall | F1 | Mean abs. midpoint error | Identity correct / incorrect |
|---|---|---|---|---|---|---|---|
| A: Rules | 6 | 9 | 1.000 | 0.400 | 0.571 | 0.404 s | 5 / 1 |
| B1: TCN v1 (one run) | 4 | 11 | 1.000 | 0.267 | 0.421 | 0.188 s | 4 / 0 |
| B2: TCN v2 | 3.8 ± 0.45 | 11.2 ± 0.45 | 1.000 | 0.253 ± 0.030 | 0.404 ± 0.039 | 0.195 ± 0.036 s | 3.8 / 0 |
| C1: Hybrid v1 (one run) | 5 | 10 | 1.000 | 0.333 | 0.500 | 0.178 s | 5 / 0 |
| C2: Hybrid v2 | 4.8 ± 0.45 | 10.2 ± 0.45 | 1.000 | 0.320 ± 0.030 | 0.484 ± 0.035 | 0.186 ± 0.037 s | 4.8 / 0 |

Every mode has 0 event FP, so precision is 1.000 for all modes. Recall is low for every mode. The
v2 TCN and hybrid event F1 values are below rules (0.571) and v1 (0.421 and
0.500 for TCN and hybrid). The differences in mean absolute midpoint error are
small, and with five seeds on one partition they are not evidence of better
timing.

### Transitions, gaps and missed events

Ground-truth boundaries are taken from HELD runs (29 onsets and 28 offsets).
HELD and NOT_HELD runs are separated by MASKED frames, so boundaries cannot be
read from adjacent verified frames. Predicted transitions come from the
per-frame state. Mean ± std over seeds:

| Metric | Rules | TCN v2 | Hybrid v2 |
|---|---|---|---|
| Onset match rate | 0.793 | 0.717 ± 0.038 | 0.793 ± 0.024 |
| Offset match rate | 0.821 | 0.721 ± 0.030 | 0.829 ± 0.016 |
| Mean signed transition error | −0.012 s | +0.070 ± 0.029 s | −0.011 ± 0.015 s |
| Median absolute transition error | 0.0 s | 0.0 s | 0.0 s |
| Spurious predicted transitions | 1.0 | 2.2 ± 1.6 | 0.8 ± 0.4 |
| Short-gap count | 9 (all ≤ 0.5 s) | 13.4 ± 1.8 | 8.4 ± 0.5 |
| Short-gap seconds (total) | 1.265 | 1.959 ± 0.209 | 1.153 ± 0.064 |
| Fraction of gaps linked to an FN | 0.111 | 0.122 ± 0.047 | 0.119 ± 0.008 |
| FN events | 9 | 11.2 ± 0.4 | 10.2 ± 0.4 |

The median absolute transition error is 0.0 s for every mode. I did not
investigate this further. It is most likely frame quantisation, and it should not
be read as evidence of accuracy. Most FNs are `no_predicted_holder` (about 7 for rules and
about 8 for TCN), and the rest are `one_party_only`. No FN had a wrong holder.
The gap-edge fraction is 1.0 for every mode. The TCN produces more spurious
transitions and more short gaps than rules, and these are where its FNs
concentrate.

### IMG_1600 diagnostics

IMG_1600 has 16 HELD frames, all for object_002 and person_001. Every positive
frame has a TCN probability, so this is not a missing-data failure. Per seed,
the TCN recall on the 16 positive frames is 0.25, 0.063, 0.50, 0.75 and 0.69
(mean 0.438 ± 0.292; seed 0 is 0.25). The positive-frame median and 90th
percentile probabilities are:

| Seed | Median prob. | 90th percentile | Max | Fraction ≥ 0.5 |
|---|---|---|---|---|
| 0 | 0.233 | 0.763 | 0.812 | 0.25 |
| 1 | 0.091 | 0.461 | 0.500 | 0.06 |
| 2 | 0.485 | 0.942 | 0.952 | 0.50 |
| 3 | 0.790 | 0.980 | 0.983 | 0.75 |
| 4 | 0.731 | 0.963 | 0.969 | 0.69 |

Negative frames on the same pair (object_001 with person_001, 43 frames) reach
at most 0.04–0.43. So the failure is weak and seed-dependent learned confidence,
not missing data or a confused identity. Hybrid gives the same positive-frame
probabilities as TCN on this recording, because the geometric evidence is
already strong there. Hybrid scores 1.0 on IMG_1600.

These diagnostics were read only after the outer evaluation was complete. No
parameter was changed in response to them.

### Out-of-fold versus in-sample

Every v2 number above is out-of-fold. Each recording is scored only by the fold
model that did not train on it. The `final_all_dev.pt` checkpoints are fitted
on all ten development recordings. They are in-sample and are not evaluation
results. They are kept as artifacts only. The dashboard and the static demo do
not display them, and they never enter the tables in this section.

### Comparative analysis

- **Possession:** TCN v2 has a higher HELD F1 than TCN v1 (0.922 ± 0.009 against
  0.915). Hybrid v2 is 0.954 ± 0.003, against rules at 0.947. These gaps are
  small, come from one fold partition, and have no significance test. They do
  not show that the learned model is better.
- **Events:** TCN and hybrid both have lower event F1 than rules. TCN v2 is
  0.404 ± 0.039 against rules at 0.571, and hybrid v2 is 0.484 ± 0.035. The
  protocol change does not improve event detection. The HELD F1 gain does not
  carry over to events.
- **IMG_1600:** the v2 protocol raises TCN recall on this recording from 0 in v1
  to a mean of 0.438, but the per-seed spread is wide (0.06 to 0.75). The
  result is still weak, and it is not a fix.
- **Transitions and gaps:** TCN has more spurious transitions and more short
  gaps than rules. Hybrid is close to rules on the transition-level match rates
  and has fewer short gaps.
- **Verdict:** under this protocol, the rule-based baseline remains the best
  event detector. The learned models are competitive on possession. The hybrid
  modes have the highest pooled possession HELD F1 (v1 0.957, v2 0.954, against
  rules 0.947), but this is small and it does not carry over to events.

## Limitations

- 10 development recordings, five seeds (0–4) for `pilot_v2` and one seed for
  `pilot_v1`, and one fixed leave-one-recording-out partition. Results are not
  robust to a different split, and the seed spread is small compared with the
  fold-to-fold variation.
- The v1 to v2 comparison changes two folds and their training sets. The effect
  of the inner-validation rule alone cannot be separated from the training-set
  change for IMG_1586 and IMG_1600.
- No significance test is reported. The per-recording differences are based on
  few positive frames (IMG_1600 has 16, IMG_1605 has 11), so they are not
  reliable evidence.
- IMG_1602 has no HELD frames and 1782 NOT_HELD frames. It is a negative-only
  recording, and it is retained only as negative data pending manual annotation
  and identity confirmation.
- Scored cells depend on the verified annotations and the identity mappings. The
  protected `config/identity_verification/dev_identity_map.json` still has
  `human_confirmed: false`. The verified layer records the reviewer's decisions,
  and the review tool never sets confirmation automatically.
- Cells within one interval are highly correlated, so the frame counts overstate
  the evidence.
- The final all-development checkpoint is in-sample. It must not be reported as
  an evaluation result.
- No threshold or margin was tuned on out-of-fold results. The hybrid alpha of
  0.5 was not tuned either.

## Comparison dashboard

`src/dashboard/comparison_app.py` is a Streamlit app that shows one development
recording in five possession modes, with a single frame slider that drives
every panel (synchronised playback by construction):

```bash
.venv/bin/streamlit run src/dashboard/comparison_app.py
```

- **A: Rules.** Frozen Config A outputs in `results/experiments/A_default/`.
- **B1: TCN v1 and B2: TCN v2.** Out-of-fold outputs. v1 comes from
  `results/tcn_experiment/pilot_v1/evaluation/runs/`. v2 uses seed 0 under
  `results/tcn_experiment/pilot_v2/evaluation/seed_0/`, and the seed-level
  aggregate is shown in the Metrics tab.
- **C1: Hybrid v1 and C2: Hybrid v2.** Out-of-fold outputs, from the same
  directories as the corresponding TCN mode.
- Every learned mode is labelled "out-of-fold" in the UI. The `final_all_dev.pt`
  checkpoints are never shown as results.
- A learned mode is refused when its tracking entities are not byte-identical to
  the rules run, so upstream inputs are guaranteed to match.
- Learned outputs exist for the 10 out-of-fold recordings. IMG_1599 has rules
  outputs only. The held-out recordings have no learned outputs.
- The Metrics tab shows the frozen rules tables (Config A, 1227-cell possession
  set, and 11-recording events) and the out-of-fold tables for all five modes.
  The v2 columns are mean ± standard deviation over seeds 0–4. The frozen and
  out-of-fold tables use different scopes and are not directly comparable.

- The demo does not use any `final_all_dev.pt` checkpoint, and it does not display in-sample predictions.


## Reproducing the pilot

All commands run from the repository root. Use `.venv/bin/python`.

```bash
.venv/bin/python scripts/build_tcn_dataset.py           # writes pilot_v1/dataset/
.venv/bin/python scripts/train_tcn_pilot.py             # seed 0; writes checkpoints, logs, plots
.venv/bin/python scripts/evaluate_tcn_pilot.py          # no arguments; writes pilot_v1/evaluation/
.venv/bin/python -m pytest tests -q; echo exit=$?
.venv/bin/streamlit run src/dashboard/comparison_app.py
```

`train_tcn_pilot.py` accepts `--seed`, `--max-epochs`, `--dataset-dir` and
`--out-dir`. The defaults reproduce the reported run. The final checkpoint is
fixed at 37 epochs and is trained only on the 10 development recordings.
Re-running these scripts overwrites the `pilot_v1` outputs. Use `--out-dir` to
write a separate run.

Pilot v2 (five seeds, then evaluation and aggregation). `pilot_v2` must not be
retrained on a different dataset, because `protocol_v2.json` records the dataset
manifest hash and the script refuses to overwrite a different protocol:

```bash
for s in 0 1 2 3 4; do
  .venv/bin/python scripts/train_tcn_pilot.py --protocol v2 --seed $s
  .venv/bin/python scripts/evaluate_tcn_pilot.py \
    --checkpoints results/tcn_experiment/pilot_v2/seeds/seed_$s/checkpoints \
    --training-summary results/tcn_experiment/pilot_v2/seeds/seed_$s/logs/training_summary.json \
    --out results/tcn_experiment/pilot_v2/evaluation/seed_$s \
    --label tcn_pilot_v2_seed_$s
done
.venv/bin/python scripts/aggregate_tcn_pilot_v2.py
.venv/bin/python scripts/analyze_tcn_pilot_v2.py
```

Each evaluation writes its own `evaluation_summary.json` and reruns the
rules pipeline to check that its outputs are byte-identical. The v2 training
runs take about 21–29 s per seed on CPU.


Check that a missing checkpoint is refused. This must exit with status 2:

```bash
.venv/bin/python scripts/run_batch.py --possession-mode tcn --tcn-checkpoint /nonexistent.pt --results-dir /tmp/tcn_check; echo exit=$?
```

Use a separate `--results-dir` so the Config A outputs in `results/` are not
overwritten.

Rules-mode baseline commands are unchanged:

```bash
.venv/bin/python scripts/render_identity_sheets.py IMG_1586 IMG_1587 IMG_1591 IMG_1592 IMG_1594 IMG_1596 IMG_1599 IMG_1600 IMG_1602 IMG_1604 IMG_1605
.venv/bin/python scripts/build_identity_review.py
.venv/bin/python scripts/audit_possession_supervision.py
.venv/bin/python scripts/evaluate_possession_rules.py
.venv/bin/python scripts/evaluate_possession_rules.py --observed-only
.venv/bin/python scripts/audit_possession_supervision.py --observed-only
```

## Future work

- Obtain human confirmation of `config/identity_verification/dev_identity_map.json`
  (through `results/identity_verification/review.html`). Until then, every
  verified-cell result is provisional.
- Verify the IMG_1602 identity and its negative-only status by manual review. A
  positive HELD example in that recording could make it eligible as an
  inner-validation recording under the v2 rule, which would change the fold
  plan. Any such change must be a new protocol version.
- Investigate the IMG_1600 failure further with more HELD examples of that pair,
  or with a documented reason for the seed variance. Any new protocol must be
  frozen before training and reported as a separate version.
- Run a significance test on the per-recording and per-seed differences before
  claiming that TCN or hybrid improves on rules.
- Collect verified non-holder negatives during HELD intervals and verified
  UNHELD intervals in more recordings.
- Only after those steps, evaluate on the held-out recordings with a frozen
  configuration. They have not been used so far.
