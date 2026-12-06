"""Evaluate every sealed policy on common scenes and report paired differences."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from robot_dynamics.data_audit import file_sha256, source_version
from robot_dynamics.formal import write_json
from robot_dynamics.rollout_square_policy import evaluate
from robot_dynamics.square_policy import SquarePolicy
from robot_dynamics.train_learning import setup


def read(path):
    return json.loads(path.read_text())


def contrast(first, second, a, b):
    paired = 100.0 * (a - b)
    ci = None
    if len(a) >= 3:
        rng = np.random.default_rng(224)
        rows = rng.integers(0, len(a), (2000, len(a)))
        cols = rng.integers(0, a.shape[1], (2000, a.shape[1]))
        ci = np.quantile(
            paired[rows[:, :, None], cols[:, None, :]].mean((1, 2)), [0.025, 0.975]
        ).tolist()
    return {
        "difference": f"{first} minus {second}",
        "mean_difference_pp": float(paired.mean()),
        "seed_differences_pp": paired.mean(1).tolist(),
        "exploratory_ci95_pp": ci,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    root = args.runs
    manifest = read(root / "manifest.json")
    seal_path = root / "selection_seal.json"
    seal = read(seal_path)
    signature = seal["signature"]
    if signature != manifest["signature"] or signature["source"] != source_version():
        raise ValueError("Sealed training and evaluation source/metadata differ")
    for name, digest in signature["dependencies"].items():
        if file_sha256(Path("robot_dynamics") / name) != digest:
            raise ValueError(f"Dependency changed: {name}")
    cfg = signature["config"]
    stats_path = root / "normalization.json"
    if file_sha256(stats_path) != manifest["normalization_sha256"]:
        raise ValueError("Normalizer changed since training")
    stats = read(stats_path)
    output = root / "evaluation"
    output.mkdir(exist_ok=True)
    access = output / "access.json"
    token = {
        "seal_sha256": file_sha256(seal_path),
        "scenario_start": cfg["test_scene_start"],
        "scenario_count": cfg["test_episodes"],
        "scope": cfg["purpose"],
    }
    if access.exists():
        if read(access)["identity"] != token:
            raise ValueError("Existing eval identity differs")
    else:
        write_json(
            access,
            {
                "identity": token,
                "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    expected_pairs = [(m, s) for s in cfg["seeds"] for m in cfg["models"]]
    if [(r["model"], r["seed"]) for r in seal["selected"]] != expected_pairs:
        raise ValueError("Seal lacks the complete ordered matrix")
    device = torch.device(cfg["device"])
    all_rows = {name: [] for name in cfg["models"]}
    expected_ids = list(
        range(cfg["test_scene_start"], cfg["test_scene_start"] + cfg["test_episodes"])
    )
    scene_hashes = None
    for arm in seal["selected"]:
        name, seed = arm["model"], arm["seed"]
        directory = f"{name}_s{seed}"
        checkpoint = root / directory / "best.pt"
        result = output / f"{directory}.json"
        if file_sha256(checkpoint) != arm["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {directory}")
        if result.exists():
            saved = read(result)
            if saved["identity"] != token or saved["selected"] != arm:
                raise ValueError(f"Stale eval: {directory}")
            rows = saved["rollouts"]
        else:
            setup(seed, cfg["cpu_threads"])
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if ckpt["signature"] != signature or (
                ckpt["model_name"],
                ckpt["seed"],
                ckpt["epoch"],
            ) != (name, seed, arm["best_epoch"]):
                raise ValueError(f"Checkpoint metadata differs: {directory}")
            model = SquarePolicy(name, cfg["chunk"]).to(device)
            model.load_state_dict(ckpt["model"])
            stamp = time.perf_counter()
            rows = evaluate(
                manifest["environment"],
                model,
                stats,
                cfg,
                cfg["test_scene_start"],
                cfg["test_episodes"],
                device,
            )
            write_json(
                result,
                {
                    "identity": token,
                    "selected": arm,
                    "rollouts": rows,
                    "wall_seconds": time.perf_counter() - stamp,
                },
            )
        if [row["scene"] for row in rows] != expected_ids:
            raise ValueError(f"Incorrect resets: {directory}")
        hashes = [r["initial_sha256"] for r in rows]
        if scene_hashes is not None and hashes != scene_hashes:
            raise ValueError(f"Reset state changed: {directory}")
        scene_hashes = hashes
        all_rows[name].append(rows)
        print(directory, sum(r["success"] for r in rows), "/", len(rows), flush=True)
    outcomes = {
        m: np.array([[int(r["success"]) for r in seq] for seq in sets])
        for m, sets in all_rows.items()
    }
    means = {
        m: {
            "per_seed_pct": (100 * x.mean(1)).tolist(),
            "mean_pct": float(100 * x.mean()),
            "seed_sd_pp": float(100 * x.mean(1).std(ddof=1)) if len(x) > 1 else None,
            "failure_counts": {
                k: sum(int(not row[k]) for seq in all_rows[m] for row in seq)
                for k in ("approach_proxy", "lift_proxy", "align_proxy", "success")
            },
            "physics_errors": sum(
                bool(row["physics_error"]) for seq in all_rows[m] for row in seq
            ),
            "mean_replan_ms": float(
                np.mean([row["mean_replan_ms"] for seq in all_rows[m] for row in seq])
            ),
        }
        for m, x in outcomes.items()
    }
    pairs = [
        ("graph_mse", "flat_mse"),
        ("graph_flow", "flat_flow"),
        ("flat_flow", "flat_mse"),
        ("graph_flow", "graph_mse"),
    ]
    contrasts = [
        contrast(a, b, outcomes[a], outcomes[b])
        for a, b in pairs
        if a in outcomes and b in outcomes
    ]
    write_json(
        output / "summary.json",
        {
            "identity": token,
            "all_initial_state_hashes_match": True,
            "training_seeds": cfg["seeds"],
            "summary": means,
            "paired": contrasts,
        },
    )


if __name__ == "__main__":
    main()
