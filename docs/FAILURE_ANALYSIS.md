# Phase 3: Failure Analysis of Event Detection

This document covers the replay-based failure attribution for the rules, TCN v1/v2 and hybrid v1/v2 event results. It is a development-set analysis. Protected ground truth, identity maps, Config A outputs and the pilot_v1/v2 protocol are unchanged.

## Scope and what was measured

- **Event detector**: the existing `build_events` in `src/transfer/detect_transfer.py` is unchanged. `src/transfer/event_trace.py` is a read-only replay of its gate loop. It records every candidate transition and its outcome.
- **Replay verification**: the replay reproduces all 13 saved event runs exactly (111 per-video files across rules, pilot_v1 and pilot_v2 seeds). Mismatches: 0. Output: `results/failure_analysis/phase3_v1/replay_verification.json`.
- **Matching**: `ev.match_events` from `scripts/evaluate_tcn_pilot.py`, with the 1.0 s midpoint tolerance. It is not relaxed.
- **Cross-check**: the per-event classification is compared against the saved `event_false_negatives.csv` and `event_false_positives.csv`. Result: 143/143 matched.

### Scope difference that must be stated with any comparison

| Run family | Videos | GT events in scope | Source |
|---|---|---|---|
| Rules (`A_default`) | 11 | 16 | `summary.json`, includes IMG_1599 |
| Pilot v1 / v2 learned | 10 | 15 | IMG_1599 excluded (no fragments) |

The rules event F1 of 0.545 in the Phase 3 summary is therefore not directly comparable with the pilot_v2 rules F1 of 0.571. Both are reported in their own scope.

## Event outcomes (from `summary.json`)

| Run | TP | FP | FN | Event F1 | Scope |
|---|---|---|---|---|---|
| Rules | 6 | 0 | 10 | 0.545 | 11 videos, 16 events |
| Pilot v1 TCN | 4 | 0 | 11 | 0.421 | 10 videos, 15 events |
| Pilot v1 Hybrid | 5 | 0 | 10 | 0.500 | 10 videos, 15 events |
| Pilot v2 TCN (5 seeds) | 3.8 ± 0.45 | 0 | 11.2 ± 0.45 | 0.404 ± 0.039 | 10 videos, 15 events |
| Pilot v2 Hybrid (5 seeds) | 4.8 ± 0.45 | 0 | 10.2 ± 0.45 | 0.484 ± 0.035 | 10 videos, 15 events |

Standard deviations are over the five seeds and describe seed variation only. They are not significance tests.

**False positives are zero in every run.** The saved FP CSVs contain only a header. The FP classifier is therefore not exercised by any measured output. Its branches are untested by real data, and it is not evidence of precision.

## False-negative causes

Causes are assigned in stage order. The first matching cause is primary. Certainty means:

- **confirmed**: read directly from the trace or from a detection flag.
- **probable**: inferred from stage evidence.
- **unresolved**: fall-through; no stage matched.

Counts below are protected-GT FN events, summed over the runs listed. Verified_v2 FNs (IMG_1605 re-scored) are reported separately in `taxonomy_counts.csv`.

| Cause (spec §7) | Rules | Pilot v1 TCN | Pilot v1 Hybrid | v2 TCN (5 seeds, total) | v2 Hybrid (5 seeds, total) |
|---|---|---|---|---|---|
| Track fragmentation split | 3 | 3 | 3 | 13 | 16 |
| Possession ends early | 1 | 2 | 2 | 8 | 8 |
| Possession unknown, dominant | 2 | 1 | 1 | 6 | 5 |
| Possession not recognised | 1 | 1 | 1 | 8 | 5 |
| Possession wrong holder | 0 | 2 | 0 | 10 | 4 |
| Short possession run | 1 | 1 | 2 | 5 | 8 |
| Object not detected (flag false) | 1 | 1 | 1 | 5 | 5 |
| Object no tracked fragment | 1 | 0 | 0 | 0 | 0 |
| Gate rejection | 0 | 0 | 0 | 1 | 0 |

The v2 totals are sums across 5 seeds. Per seed, TCN v2 has 11–12 protected FN and hybrid v2 has 10–11, consistent with the event-FN means above.

Interpretation (not measured):

- The dominant learned-mode failure is possession-stage loss: the object is UNKNOWN or the holder is wrong when the GT transition occurs. An exploratory per-video check (not a committed script) found, for example, that the IMG_1600 PICKUP object was UNKNOWN in every seed.
- Track fragmentation is the largest single rules-mode cause. The event engine pairs transitions only within one tracker `object_id`, so a fragment boundary removes the transition entirely.
- The rules FNs of type "possession unknown dominant" and "not recognised" also suggest the geometric estimator misses some handovers, independently of the TCN.

## Transition timing

Script: `scripts/analyze_transition_errors.py`. Output: `results/failure_analysis/phase3_v1/transition_error_summary.csv` and `transition_error_frames.csv`.

Per seed, 57 GT boundaries (onsets and offsets over all HELD runs in the 10 videos). Matching uses the nearest same-kind predicted transition within 1.0 s. Error is reported in frames, with a frame step of about 1/30 s.

| Mode | Matched boundaries (5 seeds) | Exact frame match | Exact fraction | Median abs. error |
|---|---|---|---|---|
| TCN v2 | 205 / 285 | 123 | 60% | 0.0 s |
| Hybrid v2 | 231 / 285 | 163 | 71% | 0.0 s |

Measured facts:

- All 10 per-seed rows have median absolute error 0.0 s. The maximum absolute error is 30 frames (1.0 s).
- The 1.0 s cap removes tail errors. It cannot produce a zero median by itself.
- Mean signed error (frames, predicted minus GT) is +2.3 to +2.7 for four TCN seeds and +0.6 for seed 3. Hybrid seeds range from −0.9 to +0.4. Positive values mean predicted transitions land late. The TCN seeds are consistently later than the hybrid seeds.

Explanation status: the zero median reflects a high share of exact frame agreement on the shared frame grid. The cause of that high agreement is **not established**. Two untested candidates are (a) the shared frame grid and (b) nearest-match selection favouring zero when several same-kind predicted transitions fall within 1 s. Neither was checked against an alternative matching rule.

## Limitations

1. **Cause mapping is interpretive.** The 18 causes in the spec are mapped to stage evidence by the author. The mapping has not been validated against independent labels.
2. **Spec §17 (annotation uncertainty) is unobserved.** No defined check exists, so no FN was assigned to it.
3. **"Ball detection" is mapped to the generic tracked object.** The pipeline tracks YOLO objects, not a ball class specifically.
4. **`UNKNOWN_SHARE = 0.5` and the window split are analysis choices.** They were not tuned against outer test results.
5. **FP is zero everywhere.** FP classification is implemented but not exercised by measured data.
6. **No oracle diagnostic was run** (spec §5). Not done in this pass.
7. **No dashboard extension** for Phase 3 (spec Part D). Not done in this pass.
8. **Part C (engine changes, TCN v3)** was not done. It is conditional on evidence and no such evidence was established.
9. **No significance claims.** Five seeds and ten videos are too few for significance tests.

## Not done in this pass

- Oracle diagnostic (§5).
- Dashboard extension (Part D).
- Unit tests for every `classify_fp` branch. Only the FN classifier has tests (`tests/test_failure_causes.py`, 3 cases) and the replay has tests (`tests/test_event_trace.py`, 3 cases).

## Reproduction

```bash
.venv/bin/python scripts/analyze_event_failures.py
.venv/bin/python scripts/analyze_transition_errors.py
.venv/bin/python -m pytest tests -q
```

Outputs are written to `results/failure_analysis/phase3_v1/`. The driver exits non-zero if any replay mismatches the saved events or any cross-check fails.

## Files

- `src/transfer/event_trace.py`: read-only replay of the gate loop.
- `src/transfer/failure_causes.py`: FN/FP cause classifier.
- `scripts/analyze_event_failures.py`: driver for classification and summary.
- `scripts/analyze_transition_errors.py`: transition timing breakdown.
- `tests/test_event_trace.py`, `tests/test_failure_causes.py`: unit tests.
