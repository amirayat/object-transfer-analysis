# Presentation and Demo Plan (≤ 15 minutes including Q&A)

## Format

- **Demo type:** the Streamlit comparison dashboard (`src/dashboard/comparison_app.py`) shows precomputed outputs for all five modes on the 11 development recordings: Rules, TCN v1, TCN v2, Hybrid v1 and Hybrid v2. No live processing is used in this view. The held-out Config A results are tables in [FINAL_REPORT.md](FINAL_REPORT.md) section 8.2. The live analysis dashboard (`src/dashboard/live_analysis_app.py`) is a separate tool and is not part of the demo flow.
- **Dashboard launch:** `.venv/bin/streamlit run src/dashboard/comparison_app.py` from the project root, then open the URL Streamlit prints (default http://localhost:8501).
- **Timing:** about 10 minutes of talk and demo, about 2 minutes of buffer, and about 3 minutes of Q&A.
- **Presenters:** all four members must be able to explain every module (see section "Preparation").

## Slides and timing

| # | Slide | Time | Content |
|---|---|---|---|
| 1 | Title and team | 0:20 | Project name, team members |
| 2 | Problem | 0:40 | Track objects and detect handovers between people in video |
| 3 | Pipeline | 1:00 | YOLO11 → BoT-SORT → (stitcher, off) → wrist pose → HELD/UNHELD/UNKNOWN → event rules → history; cite `docs/FINAL_REPORT.md` section 4.1 |
| 4 | Dataset and split | 0:45 | 17 clips, 6 scenarios, 11 dev / 6 test; GT is manual |
| 5 | Method details | 1:00 | Rules possession rule, HANDOVER/PICKUP/PUT_DOWN rules, timestamp guard; TCN and hybrid as optional possession estimators with the same downstream detector |
| 6 | Reproducibility finding | 0:30 | Raw 120 fps vs 30 fps proxy timeline; baseline reproduced exactly |
| 7 | Development results (all modes) | 1:00 | Config A: TP/FP/FN 6/0/10, P 1.000, R 0.375, F1 0.545. Learned modes on a 10-recording scope: rules 0.571, TCN v1 0.421, hybrid v1 0.500, TCN v2 0.404 ± 0.039, hybrid v2 0.484 ± 0.035. TCN did not improve event F1 |
| 8 | Held-out test (Config A only, run once) | 0:45 | TP/FP/FN 1/0/6, P 1.000, R 0.143, F1 0.250; IMG_1606 disclosure; learned modes not run on held-out |
| 9 | Demo (dashboard, see below) | 2:30 | Successful case (IMG_1586), then failure case (IMG_1600) |
| 10 | Limitations | 0:45 | Low recall, no PICKUP/PUT_DOWN, identity single-reviewer, GT revision, small data |
| 11 | Future work and conclusion | 0:30 | Possession coverage, PICKUP model, identity verification, held-out evaluation of learned modes |


## Demo script (precomputed, offline)

Launch from the project root (keep the terminal visible for the run-through):

```
.venv/bin/streamlit run src/dashboard/comparison_app.py
```

1. **Success case: IMG_1586 (development, simple handover).** Select `IMG_1586` in the sidebar. Show the five possession panels (A rules, B1/B2 TCN, C1/C2 hybrid) with the frame slider. In the **Events** tab, every mode reports one HANDOVER of `object_001` from `person_002` to `person_001`. Start times are 2.27 s (rules), 2.97 s (TCN v1), 2.77 s (TCN v2), 2.93 s (hybrid v1) and 2.70 s (hybrid v2). Rules matches the ground truth (development TP 1). Check the **Metrics** tab before saying whether a learned mode also matches. Then open **Object histories** to show the reconstructed history format.
2. **Failure case: IMG_1600 (development, put-down then pick-up).** Select `IMG_1600`. All five modes report no events, so the **Events** tab is empty. The ground truth has one `put_down_pick_up` event, which is a miss in the development evaluation. Show the **Differences** tab: TCN v1 never predicts HELD for this pair (possession F1 0.00 against 1.00 for rules), TCN v2 recovers partly (mean recall 0.44 ± 0.29 across five seeds), and hybrid matches rules. Explain this with the per-seed probabilities in [TCN_EXPERIMENT.md](TCN_EXPERIMENT.md) (section "IMG_1600 diagnostics").
3. **Held-out context (table, optional).** Use the held-out table in [FINAL_REPORT.md](FINAL_REPORT.md) section 8.2 for the Config A held-out clips: IMG_1589 (one HANDOVER matched) and IMG_1601 (one PICKUP missed). The learned modes were not run on these clips.
4. **No-transfer control: IMG_1603 (held-out).** The predicted event list is empty, which is the correct result (FINAL_REPORT section 8.2).

Use `results/test_frozen_v1/*/history/*_history.json` to show the reconstructed history format for the held-out clips.

Do not present any edited or manually corrected output as automatic. Development recordings are scored out-of-fold; say so whenever a TCN or hybrid result is shown.


## Q&A preparation

Expected questions and the answers in the report:

- **Why is recall low?** Possession is UNKNOWN when the object is not detected or no wrist is near it (final report section 9).
- **Why no PICKUP or PUT_DOWN?** A PICKUP needs a stable UNHELD followed by a stable HELD, and UNKNOWN frames break these pairs (final report section 9).
- **Is the identity correct?** Not verified. Matching is type and time only (final report sections 10 and 11).
- **Was the test set used for tuning?** No. Config A was frozen from development results and run once. One ground-truth revision (IMG_1606) was made after a team member viewed a test clip; this is disclosed.
- **Was the model fine-tuned?** No. Pretrained YOLO11 and pose models were used.
- **Why does stitching not help?** It accepted 5 merges in Config B, on IMG_1591, IMG_1592, IMG_1596, IMG_1604 and IMG_1605. The net TP count did not change: IMG_1596 gained a match and IMG_1592 lost one. Whether the merges were correct was not verified (final report section 7).
- **Did the TCN or hybrid mode improve results?** No. On the same 10-recording development scope, rules scored event F1 0.571; TCN v1 0.421, hybrid v1 0.500, TCN v2 0.404 ± 0.039, and hybrid v2 0.484 ± 0.035. The learned modes were not run on the held-out clips (see [TCN_EXPERIMENT.md](TCN_EXPERIMENT.md)).
- **Are the TCN results out-of-fold?** Yes. Each development recording is scored by the fold model that never saw it. The dashboard labels these as out-of-fold. Any in-sample demo output is labelled separately.

## Preparation

- Each member should be able to explain: the pipeline stages, the rules for each event type, the evaluation protocol, and the limitations.
- Individual self/peer reflections are not written in this repository. Each member writes and submits their own, describing what they personally built, tested, annotated or documented.

## Pre-demo checks

- Start the dashboard (see the demo script) before the session. Check that IMG_1586 shows five modes with one HANDOVER in the Events tab and that IMG_1600 shows no events in any mode.
- Check that the comparison dashboard shows F1 0.545 for development in the metrics. The held-out F1 of 0.250 is in FINAL_REPORT section 8.2.
- Do not run the pipeline live during the demo.
- Keep a backup: screenshots of the dashboard's IMG_1586 Events tab and the IMG_1600 Differences tab, in case the browser fails.

