"""Masked, recording-grouped training for the causal possession TCN pilot.

Loss: per recording, a class-balanced BCE over supervised pair-frames only (weights from tcn_dataset,
zero for MASKED frames). Each recording contributes one optimizer step per epoch and equal weight to the
epoch loss, so no single recording dominates. Features are used unnormalized, as in inference:
the extractor already scales positions by person height.
"""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from possession_labels import HELD, NOT_HELD
from tcn_possession import PossessionTCN
from temporal_features import N_FEATURES

DEFAULT_CONFIG = {
    "channels": 32,
    "kernel_size": 3,
    "dilations": [1, 2, 4, 8],
    "dropout": 0.1,
    "learning_rate": 1e-3,
    "max_epochs": 300,
    "patience": 25,
    "min_delta": 1e-4,
}


def load_recording(path, video_id):
    """Arrays for one recording: X (P, F, T) float32, Y (P, T) int8, W (P, T) float32."""
    with np.load(path) as npz:
        return {
            "video_id": video_id,
            "X": npz["X"].astype(np.float32),
            "Y": npz["Y"].astype(np.int8),
            "W": npz["W"].astype(np.float32),
            "object_tracker_ids": npz["object_tracker_ids"].tolist(),
            "person_tracker_ids": npz["person_tracker_ids"].tolist(),
        }


def fold_plan(video_ids):
    """Leave-one-recording-out folds. Each fold holds out one recording and uses the next one (cyclic) for
    early stopping. The remaining recordings train the model.
    """
    ids = sorted(video_ids)
    if len(ids) < 3:
        raise ValueError("leave-one-recording-out needs at least three recordings")
    plans = []
    for i, held in enumerate(ids):
        inner = ids[(i + 1) % len(ids)]
        train = [v for v in ids if v not in (held, inner)]
        if held in train or inner in train or held == inner:
            raise ValueError(f"leakage in fold {held}")
        plans.append({"held_out": held, "inner_validation": inner, "train": train})
    return plans


V2_MIN_CLASS_FRAMES = 10


def select_inner_validation(ids, held_index, supports, min_class_frames=V2_MIN_CLASS_FRAMES):
    """Protocol v2 inner-validation choice for the fold whose held-out recording is ids[held_index].

    Scan the other recordings in sorted cyclic order starting after the held-out one and return the first
    with at least min_class_frames supervised HELD and at least min_class_frames supervised NOT_HELD frames.
    The held-out recording's own supports are never read.
    """
    n = len(ids)
    for step in range(1, n):
        candidate = ids[(held_index + step) % n]
        support = supports[candidate]
        if support["positive"] >= min_class_frames and support["negative"] >= min_class_frames:
            return candidate
    raise ValueError(f"no inner-validation recording with both classes for fold {ids[held_index]}")


def fold_plan_v2(video_ids, supports, min_class_frames=V2_MIN_CLASS_FRAMES):
    """Leave-one-recording-out folds with a deterministic inner validation recording that has both classes.

    supports maps each recording id to {"positive": int, "negative": int} supervised frame counts.
    """
    ids = sorted(video_ids)
    if len(ids) < 3:
        raise ValueError("leave-one-recording-out needs at least three recordings")
    plans = []
    for i, held in enumerate(ids):
        inner = select_inner_validation(ids, i, supports, min_class_frames)
        train = [v for v in ids if v not in (held, inner)]
        if held in train or inner in train or held == inner:
            raise ValueError(f"leakage in fold {held}")
        plans.append({"held_out": held, "inner_validation": inner, "train": train,
                      "inner_validation_support": supports[inner]})
    return plans


def supervised_class_support(recs):
    """Positive and negative supervised frame counts over a list of recordings."""
    pos = sum(int(np.sum((r["Y"] == HELD) & (r["W"] > 0))) for r in recs)
    neg = sum(int(np.sum((r["Y"] == NOT_HELD) & (r["W"] > 0))) for r in recs)
    return {"positive": pos, "negative": neg}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def recording_loss(model, rec):
    """Class-balanced masked BCE for one recording. Returns the loss tensor."""
    logits = model(torch.from_numpy(rec["X"]))
    target = torch.from_numpy((rec["Y"] == HELD).astype(np.float32))
    weight = torch.from_numpy(rec["W"])
    total = weight.sum()
    if float(total) <= 0:
        raise ValueError(f"{rec['video_id']}: no supervised frames")
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * weight).sum() / total


def evaluate_loss(model, rec):
    model.eval()
    with torch.no_grad():
        return float(recording_loss(model, rec))


def build_model(config):
    return PossessionTCN(n_features=N_FEATURES, channels=config["channels"],
                         kernel_size=config["kernel_size"], dilations=tuple(config["dilations"]),
                         dropout=config["dropout"])


def train_model(train_recs, config, seed, val_rec=None, epochs=None):
    """Train with early stopping on val_rec, or for a fixed number of epochs when val_rec is None.

    Returns (model, info). The returned model holds the best-validation weights (or the final weights
    when there is no validation recording). info contains the per-epoch history and timing.
    """
    set_seed(seed)
    model = build_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    order_rng = random.Random(seed)
    history, best_state, best_epoch, best_val, stale = [], None, None, float("inf"), 0
    max_epochs = epochs if epochs is not None else config["max_epochs"]
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = list(range(len(train_recs)))
        order_rng.shuffle(order)
        step_losses = []
        for idx in order:
            optimizer.zero_grad()
            loss = recording_loss(model, train_recs[idx])
            loss.backward()
            optimizer.step()
            step_losses.append(float(loss.detach()))
        row = {"epoch": epoch, "train_loss": float(np.mean(step_losses))}
        if val_rec is not None:
            row["val_loss"] = evaluate_loss(model, val_rec)
            if row["val_loss"] < best_val - config["min_delta"]:
                best_val, best_epoch, stale = row["val_loss"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
        history.append(row)
        if val_rec is not None and stale >= config["patience"]:
            break
    if val_rec is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = max_epochs
    model.eval()
    info = {
        "history": history,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": None if val_rec is None else best_val,
        "early_stopped": val_rec is not None and len(history) < max_epochs,
        "runtime_sec": round(time.perf_counter() - started, 3),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "seed": seed,
    }
    return model, info
