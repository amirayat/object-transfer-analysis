# Experimental post-processing rules

Two optional rules that run after possession estimation and before the transfer rules.
No model is trained or changed. Both are **off by default**, so default results are unchanged.

| Rule | Switch | What it does |
|---|---|---|
| Join object names | `--join-names-entities <video>_entities.jsonl` | Treats a new object ID as the same object if it starts within 24 frames (0.8 s) after another ends and within 1.5 box diagonals |
| Remember last holder | `--remember-holder-frames 60` | Keeps the last seen holder through up to 60 UNKNOWN frames (2 s) |

## Example

```
python src/transfer/detect_transfer.py \
  --input results/IMG_1596/interaction/IMG_1596_possession.jsonl \
  --output-dir <somewhere> \
  --join-names-entities results/IMG_1596/tracking/IMG_1596_entities.jsonl \
  --remember-holder-frames 60
```

## Results

| Videos | Setup | Found | False | Missed | Precision | Recall | F1 | Mean midpoint error (s) |
|---|---|---|---|---|---|---|---|---|
| Development (11) | none | 6 | 0 | 10 | 1.000 | 0.375 | 0.545 | 0.404 |
| Development (11) | remember holder | 7 | 0 | 9 | 1.000 | 0.438 | 0.609 | 0.408 |
| Development (11) | join names | 7 | 0 | 9 | 1.000 | 0.438 | 0.609 | 0.444 |
| Development (11) | both | 8 | 0 | 8 | 1.000 | 0.500 | 0.667 | 0.413 |
| Test (6), second use | none | 2 | 0 | 5 | 1.000 | 0.286 | 0.444 | 0.392 |
| Test (6), second use | both | 4 | 1 | 3 | 0.800 | 0.571 | 0.667 | 0.483 |

The test rows come from one run on another machine with the code from `main`
(before this branch). They are not the team's frozen test run, which reported 1 of 7.

## Limitations

- The rules and their values were chosen after studying development failures.
- The test videos had already been used once; the whole test gain came from IMG_1597,
  which also produced the false alarm.
- Joining uses only time and position, so two different objects can be merged.
  Individual joins have not been checked by eye.
- Remembering a holder can be wrong if the object was put down while unobserved.
- Only `detect_transfer.py` applies the rules. `run_batch.py` and `build_history.py` do not,
  so joined object IDs in events may not match IDs in the history output.
