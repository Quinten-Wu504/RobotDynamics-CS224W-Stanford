"""Train and seal a fixed matched-input Square D1 policy matrix."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import yaml

from robot_dynamics.data_audit import file_sha256, source_version
from robot_dynamics.formal import write_json
from robot_dynamics.normalization import fit_statistics
from robot_dynamics.rollout_square_policy import evaluate
from robot_dynamics.splits import make_split, validate_split
from robot_dynamics.square_policy import MODELS, SquarePolicy, policy_arrays
from robot_dynamics.train_learning import setup


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def identity(cfg, cache_hash, source):
    return {
        "config": cfg,
        "cache_sha256": cache_hash,
        "source": source,
        "dependencies": {
            name: file_sha256(Path("robot_dynamics") / name)
            for name in (
                "square_policy.py",
                "train_square_policy.py",
                "rollout_square_policy.py",
                "graph_models.py",
                "learning_data.py",
                "equivariant_models.py",
                "normalization.py",
                "windows.py",
            )
        },
    }


def train(model_name, seed, data, stats, metadata, cfg, run, signature):
    setup(seed, cfg["cpu_threads"])
    device = torch.device(cfg["device"])
    model = SquarePolicy(model_name, cfg["chunk"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    batch_rng = torch.Generator().manual_seed(seed + 1000)
    flow_rng = torch.Generator(device=device).manual_seed(seed + 2000)
    run.mkdir(parents=True, exist_ok=True)
    first, logs, best = 0, [], (-1, -float("inf"))
    last = run / "last.pt"
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if (
            saved["signature"] != signature
            or saved["model_name"] != model_name
            or saved["seed"] != seed
        ):
            raise ValueError(f"Resume identity changed: {run}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        batch_rng.set_state(saved["batch_rng"])
        flow_rng.set_state(saved["flow_rng"])
        first, logs, best = saved["epoch"], saved["logs"], tuple(saved["best"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(first + 1, cfg["epochs"] + 1):
        model.train()
        stamp = time.perf_counter()
        batch_losses = []
        for _ in range(cfg["updates_per_epoch"]):
            picks = torch.randint(
                len(data[0]), (cfg["batch_size"],), generator=batch_rng
            )
            batch = [arr[picks].to(device) for arr in data]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(*batch, flow_rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite policy loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        row = {
            "epoch": epoch,
            "mean_training_objective": float(np.mean(batch_losses)),
            "update_seconds": time.perf_counter() - stamp,
        }
        selection = None
        if epoch % cfg["selection_period"] == 0 or epoch == cfg["epochs"]:
            stamp = time.perf_counter()
            selection = evaluate(
                metadata,
                model,
                stats,
                cfg,
                cfg["selection_scene_start"],
                cfg["selection_episodes"],
                device,
            )
            row.update(
                selection_successes=sum(r["success"] for r in selection),
                selection_seconds=time.perf_counter() - stamp,
            )
            score = (row["selection_successes"], -epoch)
            if score > best:
                best = score
                save(
                    run / "best.pt",
                    {
                        "signature": signature,
                        "model_name": model_name,
                        "seed": seed,
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "selection": selection,
                    },
                )
        logs.append(row)
        payload = {
            "signature": signature,
            "model_name": model_name,
            "seed": seed,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "batch_rng": batch_rng.get_state(),
            "flow_rng": flow_rng.get_state(),
            "epoch": epoch,
            "logs": logs,
            "best": list(best),
        }
        save(last, payload)
        print(model_name, seed, json.dumps(row), flush=True)
    result = {
        "model": model_name,
        "seed": seed,
        "best_epoch": -best[1],
        "selection_successes": best[0],
        "logs": logs,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": file_sha256(run / "best.pt"),
        "optimizer_steps": cfg["epochs"] * cfg["updates_per_epoch"],
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
        if device.type == "cuda"
        else 0,
    }
    write_json(run / "training.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if not (
        0 < cfg["execute"] <= cfg["chunk"]
        and cfg["flow_steps"] > 0
        and cfg["history"] >= 1
        and cfg["selection_episodes"] > 0
        and cfg["selection_period"] > 0
        and cfg["test_episodes"] > 0
        and cfg["rollout_horizon"] > 0
        and cfg["train_episodes"] > 0
        and cfg["epochs"] > 0
        and cfg["updates_per_epoch"] > 0
    ):
        raise ValueError("Invalid policy or rollout budget")
    if (
        not set(cfg["models"]).issubset(MODELS)
        or len(cfg["models"]) != len(set(cfg["models"]))
        or not cfg["models"]
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
        or not cfg["seeds"]
    ):
        raise ValueError("Invalid or duplicated matrix arms")
    selection_scenes = set(
        range(
            cfg["selection_scene_start"],
            cfg["selection_scene_start"] + cfg["selection_episodes"],
        )
    )
    test_scenes = set(
        range(cfg["test_scene_start"], cfg["test_scene_start"] + cfg["test_episodes"])
    )
    if selection_scenes & test_scenes:
        raise ValueError("Selection scenes overlap the test scenes")
    source = source_version()
    if source["working_tree_dirty"]:
        raise ValueError("Commit code before running a policy matrix")
    args.output.mkdir(parents=True, exist_ok=True)
    signature = identity(cfg, file_sha256(args.cache), source)
    manifest_file = args.output / "manifest.json"
    if (
        manifest_file.exists()
        and json.loads(manifest_file.read_text())["signature"] != signature
    ):
        raise ValueError("Output directory belongs to a different experiment")
    with h5py.File(args.cache, "r") as cache:
        metadata = json.loads(cache.attrs["environment"])
        audited = json.loads(Path("reports/stage3/manifest.json").read_text())[
            "datasets"
        ]["square_d1"]
        if (
            metadata["env_name"] != "Square_D1"
            or not cache.attrs["complete"]
            or cache.attrs["source_sha256"] != audited["source_sha256"]
        ):
            raise ValueError(
                "Expected numeric cache from the pinned raw Square D1 release"
            )
        split = make_split(list(cache), cfg["split_seed"])
        validate_split(split, list(cache))
        if not 0 < cfg["train_episodes"] <= len(split["train"]):
            raise ValueError("Training episode count exceeds fixed split")
        ids = split["train"][: cfg["train_episodes"]]
        stamp = time.perf_counter()
        stats = fit_statistics(cache, ids)
        data = policy_arrays(cache, ids, stats, cfg["history"], cfg["chunk"])
    stats_path = args.output / "normalization.json"
    write_json(stats_path, stats)
    write_json(
        manifest_file,
        {
            "signature": signature,
            "train_episode_ids": ids,
            "full_split": split,
            "train_windows": len(data[0]),
            "preparation_seconds": time.perf_counter() - stamp,
            "normalization_sha256": file_sha256(stats_path),
            "environment": metadata,
        },
    )
    runs = [(model, seed) for seed in cfg["seeds"] for model in cfg["models"]]
    finished = [
        train(
            model,
            seed,
            data,
            stats,
            metadata,
            cfg,
            args.output / f"{model}_s{seed}",
            signature,
        )
        for model, seed in runs
    ]
    seal = args.output / "selection_seal.json"
    selected = [
        {k: run[k] for k in ("model", "seed", "best_epoch", "checkpoint_sha256")}
        for run in finished
    ]
    if seal.exists():
        prior = json.loads(seal.read_text())
        if selected != prior["selected"]:
            raise ValueError("Existing selection seal differs")
    else:
        write_json(
            seal,
            {
                "selected": selected,
                "signature": signature,
                "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    print("All policy checkpoints selected and sealed", flush=True)


if __name__ == "__main__":
    main()
