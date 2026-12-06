# Object Transfer Detection in Video: Presentation

KTU Group 10, Computational Intelligence and Decision Making. Timing and demo steps: [PRESENTATION_AND_DEMO.md](PRESENTATION_AND_DEMO.md). Full report: [FINAL_REPORT.md](FINAL_REPORT.md) and [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

Legend: **Implemented** is working code with measured results. **Proposed** is future work only.

---

## 1. Title and team

Automated object tracking and handover detection between people in video.
Team: [names of all four members].

---

## 2. Problem

- Given a video of several people and objects, find who holds each object and when it is handed from one person to another.
- Useful for activity logs and object-history reconstruction.
- Hard because detections drop out, tracks switch IDs, and hands occlude objects.

---

## 3. Pipeline (implemented)

YOLO11 detection → BoT-SORT tracking → optional identity stitcher (off in Config A) → YOLO11-Pose wrist positions → possession per object (HELD / UNHELD / UNKNOWN) → temporal event rules (HANDOVER, PICKUP, PUT_DOWN) → object-history reconstruction.

Pretrained YOLO11 and pose models are used. No model was fine-tuned in the main pipeline.

---

## 4. Dataset and split (implemented)

- 17 recordings in 6 scenarios: 11 development, 6 held-out test.
- Ground truth is manual: possession intervals and event times.
- Held-out clips were run once with the frozen configuration. One held-out annotation (IMG_1606) was revised after a team member viewed it. This is disclosed.

---

## 5. Methods (implemented)

**Rules (default).** Geometric possession from wrist-to-object distance, then temporal rules for transfers.

**TCN (optional).** A causal dilated temporal convolutional network predicts HELD probability for each person-object pair from wrist distance, motion and confidence features. It uses the same downstream event detector.

**Hybrid (optional).** Combines the geometric and TCN evidence for possession. It uses the same downstream event detector.

Only the possession stage changes between modes. Tracking, the transfer detector and history reconstruction are shared.

---

## 6. Reproducibility finding (implemented)

- Raw 120 fps videos and the 30 fps proxy videos give different timelines. The frozen results use the proxies.
- With the proxies, the baseline reproduces exactly (`results/development_event_evaluation.csv`).

---

## 7. Development results (all modes)

**Config A (frozen, development, 11 recordings, 16 events):** TP 6, FP 0, FN 10. Precision 1.000, recall 0.375, F1 0.545.

**Learned modes, out-of-fold, 10 recordings, 15 events:**

| Mode | Event F1 |
|---|---|
| Rules | 0.571 |
| TCN v1 | 0.421 |
| Hybrid v1 | 0.500 |
| TCN v2 (5 seeds) | 0.404 ± 0.039 |
| Hybrid v2 (5 seeds) | 0.484 ± 0.035 |

- **The TCN did not improve event F1 over the rules.**
- Rules and the learned modes use different scopes (10 or 11 recordings, 15 or 16 events), so do not compare the 0.545 and 0.571 figures directly.
- Scope key: 0.545 is Config A on 11 development recordings (16 events). 0.571 is Rules on the 10-recording learned-mode scope (15 events, IMG_1599 excluded). Source: `results/tcn_experiment/pilot_v1/evaluation/event_per_video.csv`.
- Possession HELD F1 on the out-of-fold cells (pooled, verified cells): rules 0.947, TCN v2 0.922 ± 0.009, hybrid v2 0.954 ± 0.003. Balanced accuracy is 0.956, 0.932 ± 0.007 and 0.960 ± 0.002 respectively. The hybrid does not clearly beat rules.
- Five seeds do not establish statistical significance.

---

## 8. Held-out test (Config A only, run once)

- Only the original Rules configuration (Config A) was run on the six held-out clips. TCN and Hybrid have no held-out results. Held-out numbers are not mixed with the development tables above.

- TP 1, FP 0, FN 6. Precision 1.000, recall 0.143, F1 0.250.
- Per-clip: IMG_1589 HANDOVER matched; IMG_1593, IMG_1597, IMG_1601, IMG_1606 missed; IMG_1603 (no transfer) correct.
- The learned modes were **not** run on the held-out clips, so no held-out result exists for them.

---

## 9. Demo (implemented)

Run: `.venv/bin/streamlit run src/dashboard/comparison_app.py`

- **Success (IMG_1586):** all five modes report one HANDOVER of object_001 from person_002 to person_001.
- **Failure (IMG_1600):** no mode reports an event. On this clip TCN v1 labels all 226 possession frames UNKNOWN (no HELD). Hybrid matches rules.
- Object histories, possession timelines and mode-difference tables are shown for each recording.

---

## 10. Limitations (implemented analysis)

- Low recall: 10 of 16 development events and 6 of 7 held-out events are missed (Config A).
- The detector implements PICKUP and PUT_DOWN, but in the saved outputs it never emitted either. All 3 ground-truth PICKUP events (IMG_1599, IMG_1600, IMG_1601) are missed.
- Identity: the development identity mappings were confirmed by one reviewer. They are not independently verified, and the held-out clips were not identity-checked. Event matching checks type and time only.
- Small data: 17 clips, 23 events. Results are indicative.
- Ground truth revised by human review, including IMG_1606 after a team member viewed it.

---

## 11. Conclusions and future work

**Implemented:** an end-to-end pipeline and an interactive comparison of rules, TCN and hybrid modes. The rules are precise but low-recall.

**Proposed (not implemented or not evaluated):**
- Better possession coverage with per-frame hand-to-object geometry.
- An explicit PICKUP and PUT_DOWN model.
- Independent identity verification and strict identity-aware evaluation.
- Held-out evaluation of the learned modes.
- More verified training examples for weak recordings such as IMG_1600.

---

## Questions to expect

See the Q&A section in [PRESENTATION_AND_DEMO.md](PRESENTATION_AND_DEMO.md).
