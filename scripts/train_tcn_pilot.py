"""Train the development-only causal TCN pilot with recording-grouped leave-one-recording-out CV.

Outputs (under --out-dir, default results/tcn_experiment/pilot_v1 for protocol v1):
  checkpoints/fold_<held_out>.pt   best-validation checkpoint for each fold
  checkpoints/final_all_dev.pt     model fitted on all training-ready recordings (in-sample; not evaluation)
  logs/<name>_history.csv          per-epoch train and validation loss
  logs/training_summary.json       per-fold best epoch, runtime, parameter count, class support
  plots/<name>_loss.png            loss curves
  configs/training_config.json     frozen training configuration and seeds

Protocol v2 (--protocol v2) changes only the inner validation recording. It writes the frozen selection rule
to results/tcn_experiment/pilot_v2/protocol/protocol_v2.json before training and refuses to continue if an
existing protocol file differs. Its default --out-dir is results/tcn_experiment/pilot_v2/seeds/seed_<seed>.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "interaction"))

import tcn_train as T  # noqa: E402
from tcn_possession import save_checkpoint  # noqa: E402

DEFAULT_DATASET = ROOT / "results" / "tcn_experiment" / "pilot_v1" / "dataset"
DEFAULT_OUT = ROOT / "results" / "tcn_experiment" / "pilot_v1"
PILOT_V2_ROOT = ROOT / "results" / "tcn_experiment" / "pilot_v2"
V2_SEEDS = [0, 1, 2, 3, 4]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_history_csv(path, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        for row in history:
            writer.writerow({"epoch": row["epoch"], "train_loss": row["train_loss"],
                             "val_loss": row.get("val_loss", "")})


def plot_history(path, history, title):
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(epochs, [h["train_loss"] for h in history], label="train")
    if "val_loss" in history[0]:
        ax.plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("masked class-balanced BCE")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def load_training_recordings(dataset_dir):
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text())
    video_ids = sorted(manifest["recordings"])
    held_out = set(manifest["held_out_excluded"])
    if held_out & set(video_ids):
        raise ValueError(f"held-out recordings present in training dataset: {sorted(held_out & set(video_ids))}")
    recs = {v: T.load_recording(dataset_dir / f"{v}.npz", v) for v in video_ids}
    return manifest, recs


def build_plan(protocol, ids, recs):
    if protocol == "v1":
        return T.fold_plan(ids)
    supports = {v: T.supervised_class_support([recs[v]]) for v in ids}
    return T.fold_plan_v2(ids, supports, T.V2_MIN_CLASS_FRAMES)


def protocol_v2_document(dataset_dir, ids, recs, plan):
    return {
        "schema": "tcn-pilot-protocol-v2",
        "frozen_before_training": True,
        "parent": "pilot_v1 (results/tcn_experiment/pilot_v1)",
        "change_from_v1": ("inner validation recording selection only. The causal TCN architecture, "
                           "DEFAULT_CONFIG, masked class-balanced loss, features, optimiser, early-stopping rule, "
                           "final-model rule, thresholds and events are unchanged."),
        "outer_evaluation": ("leave-one-recording-out over the training-ready development recordings. "
                             "A held-out recording is never used for training, inner validation or thresholds."),
        "inner_validation_rule": ("for the held-out recording, scan the other recordings in sorted cyclic order "
                                  "starting after it; choose the first with at least min_class_frames supervised "
                                  "HELD frames and at least min_class_frames supervised NOT_HELD frames"),
        "min_class_frames": T.V2_MIN_CLASS_FRAMES,
        "support_source": "supervised frames (weight > 0) per recording from the pilot_v1 dataset",
        "seeds": V2_SEEDS,
        "dataset_manifest_sha256": sha256(dataset_dir / "dataset_manifest.json"),
        "recordings": ids,
        "supports": {v: T.supervised_class_support([recs[v]]) for v in ids},
        "folds": [{"held_out": f["held_out"], "inner_validation": f["inner_validation"],
                   "train": f["train"]} for f in plan],
    }


def write_protocol_v2(protocol_dir, document):
    protocol_dir.mkdir(parents=True, exist_ok=True)
    path = protocol_dir / "protocol_v2.json"
    text = json.dumps(document, indent=2) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path} differs from the protocol this run would use; refusing to continue")
    else:
        path.write_text(text)
    return path


def run(dataset_dir, out_dir, seed, max_epochs, protocol="v1", protocol_dir=None):
    manifest, recs = load_training_recordings(dataset_dir)
    ids = sorted(recs)
    config = dict(T.DEFAULT_CONFIG, max_epochs=max_epochs)
    plan = build_plan(protocol, ids, recs)
    if protocol == "v2":
        write_protocol_v2(protocol_dir or PILOT_V2_ROOT / "protocol",
                          protocol_v2_document(dataset_dir, ids, recs, plan))
    checkpoints = out_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    folds = []
    for fold in plan:
        held, inner = fold["held_out"], fold["inner_validation"]
        train_recs = [recs[v] for v in fold["train"]]
        model, info = T.train_model(train_recs, config, seed=seed, val_rec=recs[inner])
        name = f"fold_{held}"
        ckpt = checkpoints / f"{name}.pt"
        save_checkpoint(ckpt, model, training_meta={
            "fold": name, "held_out": held, "inner_validation": inner, "train": fold["train"],
            "protocol": protocol, "seed": seed, "config": config, "best_epoch": info["best_epoch"],
            "parameter_count": info["parameter_count"],
        })
        write_history_csv(out_dir / "logs" / f"{name}_history.csv", info["history"])
        plot_history(out_dir / "plots" / f"{name}_loss.png", info["history"],
                     f"Fold held-out={held} (val={inner})")
        folds.append({
            "fold": name, "held_out": held, "inner_validation": inner, "train": fold["train"],
            "checkpoint": display_path(ckpt), "checkpoint_sha256": sha256(ckpt),
            "epochs_run": info["epochs_run"], "best_epoch": info["best_epoch"],
            "best_val_loss": info["best_val_loss"], "early_stopped": info["early_stopped"],
            "runtime_sec": info["runtime_sec"], "parameter_count": info["parameter_count"],
            "train_support": T.supervised_class_support(train_recs),
            "validation_support": T.supervised_class_support([recs[inner]]),
            "validation_single_class": 0 in (T.supervised_class_support([recs[inner]])["positive"],
                                             T.supervised_class_support([recs[inner]])["negative"]),
        })
        print(f"{name}: best_epoch={info['best_epoch']} epochs={info['epochs_run']} "
              f"best_val={info['best_val_loss']:.4f} runtime={info['runtime_sec']}s", flush=True)

    best_epochs = [f["best_epoch"] for f in folds]
    final_epochs = max(1, int(np.median(best_epochs)))
    all_recs = [recs[v] for v in ids]
    final_model, final_info = T.train_model(all_recs, config, seed=seed, epochs=final_epochs)
    final_ckpt = checkpoints / "final_all_dev.pt"
    save_checkpoint(final_ckpt, final_model, training_meta={
        "fold": "final_all_dev", "train": ids, "seed": seed, "config": config,
        "fixed_epochs": final_epochs, "median_fold_best_epoch": final_epochs,
        "note": "fitted on all development recordings; in-sample, not used for evaluation",
        "parameter_count": final_info["parameter_count"],
    })
    write_history_csv(out_dir / "logs" / "final_all_dev_history.csv", final_info["history"])
    plot_history(out_dir / "plots" / "final_all_dev_loss.png", final_info["history"],
                 "Final model on all development recordings (in-sample)")

    summary = {
        "schema": "tcn-pilot-training-v1",
        "protocol": protocol,
        "seed": seed,
        "config": config,
        "recordings": ids,
        "dataset_manifest_sha256": sha256(dataset_dir / "dataset_manifest.json"),
        "folds": folds,
        "final_model": {
            "checkpoint": display_path(final_ckpt),
            "checkpoint_sha256": sha256(final_ckpt),
            "fixed_epochs": final_epochs,
            "runtime_sec": final_info["runtime_sec"],
            "parameter_count": final_info["parameter_count"],
        },
        "total_training_runtime_sec": round(sum(f["runtime_sec"] for f in folds)
                                            + final_info["runtime_sec"], 3),
    }
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs" / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    (out_dir / "configs" / "training_config.json").write_text(json.dumps(
        {"protocol": protocol, "seed": seed, "config": config, "fold_plan": plan, "recordings": ids,
         "device": "cpu", "optimizer": "Adam", "loss": "masked class-balanced BCE per recording"},
        indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--protocol", choices=["v1", "v2"], default="v1")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="defaults to pilot_v1 for protocol v1 and pilot_v2/seeds/seed_<seed> for v2")
    parser.add_argument("--protocol-dir", type=Path, default=None,
                        help="protocol v2 only; defaults to results/tcn_experiment/pilot_v2/protocol")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=T.DEFAULT_CONFIG["max_epochs"])
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = DEFAULT_OUT if args.protocol == "v1" else PILOT_V2_ROOT / "seeds" / f"seed_{args.seed}"
    summary = run(args.dataset_dir, out_dir, args.seed, args.max_epochs,
                  protocol=args.protocol, protocol_dir=args.protocol_dir)
    print(json.dumps({"folds": len(summary["folds"]),
                      "final_fixed_epochs": summary["final_model"]["fixed_epochs"],
                      "total_runtime_sec": summary["total_training_runtime_sec"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
