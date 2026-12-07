import argparse
from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from robot_dynamics.data_audit import file_sha256, source_version
from robot_dynamics.formal import matrix, stable_digest, validate_completed, write_json
from robot_dynamics.learning_data import encode_sample
from robot_dynamics.learning_models import DynamicsPredictor
from robot_dynamics.train_learning import predict, setup, tensors
from robot_dynamics.windows import anchors, read_episode, window


def streak(values, frames):
    counts = np.convolve(values.astype(int), np.ones(frames, dtype=int), mode="full")
    return counts[: len(values)] == frames


def alignment_windows(episode, history, rule):
    nut = episode["nut_position"]
    height = nut[:, 2] - nut[0, 2]
    lifted = np.maximum.accumulate(
        streak(height > rule["lift_height_m"], rule["lift_frames"])
    )
    offset = np.linalg.norm(nut[:, :2] - episode["peg1/position"][:2], axis=1)
    in_alignment = (
        lifted
        & (height > rule["alignment_height_m"])
        & (offset < rule["alignment_distance_m"])
    )
    aligned = np.maximum.accumulate(streak(in_alignment, rule["alignment_frames"]))
    eligible = anchors(len(nut), history, rule["horizon_steps"])
    return eligible[lifted[eligible] & ~aligned[eligible]]


def score(run, directory, windows, horizon):
    metrics = validate_completed(run, directory)
    cfg = run["config"]
    setup(cfg["seed"], cfg["cpu_threads"])
    checkpoint = torch.load(
        directory / "best.pt", map_location="cpu", weights_only=True
    )
    stats = json.loads((directory / "normalization.json").read_text())
    states, contexts, targets = (
        np.stack(values)
        for values in zip(
            *(
                encode_sample(sample, stats, horizon, cfg["horizons"])
                for samples in windows.values()
                for sample in samples
            )
        )
    )
    arrays = {"state": states, "context": contexts, "target": targets}
    model = DynamicsPredictor(run["model"]).to(cfg["device"])
    model.load_state_dict(checkpoint["model"])
    predictions = predict(model, tensors(arrays, cfg["device"]))
    # The fixed peg position cancels when subtracting the predicted and true XY offsets.
    errors = (
        100
        * stats["position_scale"]
        * np.linalg.norm(predictions[:, 3:5] - targets[:, 3:5], axis=1)
    )
    episode_errors = np.split(
        errors, np.cumsum([len(w) for w in windows.values()])[:-1]
    )
    return {
        "run_id": run["run_id"],
        "checkpoint_sha256": metrics["best_checkpoint_sha256"],
        "seed": cfg["seed"],
        "validation_xy_error_cm": float(
            np.mean([err.mean() for err in episode_errors])
        ),
        "validation_overall_error_cm": metrics["best_score_cm"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    plan = matrix(args.protocol)
    protocol = yaml.safe_load(args.protocol.read_text())
    rule = protocol["predictor_selection"]
    seal_path = args.runs / "selection_seal.json"
    seal = json.loads(seal_path.read_text())
    if (seal["matrix_sha256"], seal["test_metrics_consulted"]) != (
        stable_digest(plan),
        False,
    ):
        raise ValueError(
            "The checkpoint seal is incompatible with the forecast protocol"
        )
    selection_path = args.runs / "predictor_selection.json"
    identity = {
        "checkpoint_seal_sha256": file_sha256(seal_path),
        "protocol_sha256": plan["protocol_sha256"],
    }
    if selection_path.exists():
        report = json.loads(selection_path.read_text())
        if report["identity"] != identity:
            raise ValueError("Saved forecast selection has different inputs")
        return
    if (args.runs / "evaluation/access.json").exists():
        raise ValueError("Freeze the forecast model before evaluation starts")
    manifest = json.loads(Path("reports/stage3/manifest.json").read_text())
    if file_sha256(args.cache) != manifest["datasets"]["square_d0"]["cache_sha256"]:
        raise ValueError("D0 cache checksum mismatch")
    with h5py.File(args.cache, "r") as cache:
        windows = {}
        for name in manifest["d0"]["validation"]:
            episode = read_episode(cache[name])
            history = protocol["training"]["history"]
            times = alignment_windows(episode, history, rule)
            if len(times):
                windows[name] = [
                    window(episode, int(t), history, rule["horizon_steps"])
                    for t in times
                ]
    if not windows:
        raise ValueError("The specified geometry proxy found no D0 validation windows")
    candidates = defaultdict(list)
    sealed = {row["run_id"]: row["checkpoint_sha256"] for row in seal["selected"]}
    for run in plan["runs"]:
        if run["config"]["train_fraction"] == rule["train_fraction"]:
            result = score(
                run, args.runs / run["run_id"], windows, rule["horizon_steps"]
            )
            if result["checkpoint_sha256"] != sealed[run["run_id"]]:
                raise ValueError("Forecast candidate differs from the checkpoint seal")
            candidates[run["model"]].append(result)
    ranking = [
        {
            "model": name,
            "validation_xy_error_cm": float(
                np.mean([row["validation_xy_error_cm"] for row in runs])
            ),
            "validation_overall_error_cm": float(
                np.mean([row["validation_overall_error_cm"] for row in runs])
            ),
            "runs": runs,
        }
        for name, runs in candidates.items()
    ]
    ranking.sort(
        key=lambda r: (
            r["validation_xy_error_cm"],
            r["validation_overall_error_cm"],
            r["model"],
        )
    )
    write_json(
        selection_path,
        {
            "identity": identity,
            "selected": ranking[0],
            "ranking": ranking,
            "dataset": "d0_validation",
            "geometry_proxy": rule,
            "windows_by_episode": {name: len(rows) for name, rows in windows.items()},
            "test_metrics_consulted": False,
            **source_version(),
        },
    )
    print(f"Selected {ranking[0]['model']} on {len(windows)} D0 validation episodes")


if __name__ == "__main__":
    main()
