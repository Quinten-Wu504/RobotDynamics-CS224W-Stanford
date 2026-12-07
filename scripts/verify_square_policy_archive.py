"""Recompute the Square policy study from its small JSON archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    eval_root = root / "evaluation"
    manifest = read(root / "manifest.json")
    seal_path = root / "selection_seal.json"
    seal = read(seal_path)
    signature = manifest["signature"]
    cfg = signature["config"]
    access = read(eval_root / "access.json")
    recorded = read(eval_root / "summary.json")
    require((root / "exit_code.txt").read_text().strip() == "0", "Run did not finish")
    require(seal["signature"] == signature, "Seal and manifest differ")
    require(
        seal["sealed_at_utc"] < access["opened_at_utc"],
        "Evaluation started before seal",
    )
    identity = {
        "seal_sha256": digest(seal_path),
        "scenario_start": cfg["test_scene_start"],
        "scenario_count": cfg["test_episodes"],
        "scope": cfg["purpose"],
    }
    require(
        access["identity"] == recorded["identity"] == identity,
        "Wrong evaluation identity",
    )
    normalizer = root / "normalization.json"
    require(
        digest(normalizer) == manifest["normalization_sha256"], "Wrong normalizer hash"
    )
    ids = manifest["train_episode_ids"]
    partitions = manifest["full_split"]
    all_ids = partitions["train"] + partitions["validation"] + partitions["test"]
    require(len(set(all_ids)) == len(all_ids), "Demonstration split overlaps")
    require(
        ids
        == partitions["train"][: cfg["train_episodes"]]
        == read(normalizer)["train_episode_ids"],
        "Training observations and normalizer use different episodes",
    )
    seeds, models = cfg["seeds"], cfg["models"]
    pairs = [(model, seed) for seed in seeds for model in models]
    require(
        [(r["model"], r["seed"]) for r in seal["selected"]] == pairs, "Incomplete seal"
    )
    expected = {f"{model}_s{seed}" for model, seed in pairs}
    require(
        {p.stem for p in eval_root.glob("*_s*.json")} == expected,
        "Incomplete evaluation files",
    )
    epochs = list(range(1, cfg["epochs"] + 1))
    selection_epochs = [
        e for e in epochs if e % cfg["selection_period"] == 0 or e == epochs[-1]
    ]
    scenes = list(
        range(cfg["test_scene_start"], cfg["test_scene_start"] + cfg["test_episodes"])
    )
    require(
        not set(scenes).intersection(
            range(
                cfg["selection_scene_start"],
                cfg["selection_scene_start"] + cfg["selection_episodes"],
            )
        ),
        "Selection scene appears in test set",
    )
    reset_hashes = None
    observations = {model: [] for model in models}
    timing = {"updates": 0.0, "selection": 0.0, "evaluation": 0.0}
    for arm in seal["selected"]:
        model, seed = arm["model"], arm["seed"]
        run = f"{model}_s{seed}"
        d = read(root / run / "training.json")
        e = read(eval_root / f"{run}.json")
        log = d["logs"]
        selection = [r for r in log if "selection_successes" in r]
        require([r["epoch"] for r in log] == epochs, f"Missing epochs: {run}")
        require(
            [r["epoch"] for r in selection] == selection_epochs,
            f"Wrong validation schedule: {run}",
        )
        require(
            d["optimizer_steps"] == cfg["epochs"] * cfg["updates_per_epoch"],
            f"Wrong update budget: {run}",
        )
        best = max(selection, key=lambda r: (r["selection_successes"], -r["epoch"]))
        require(
            d["best_epoch"] == arm["best_epoch"] == best["epoch"]
            and d["selection_successes"] == best["selection_successes"]
            and d["checkpoint_sha256"] == arm["checkpoint_sha256"]
            and e["selected"] == arm
            and e["identity"] == identity,
            f"Wrong selected checkpoint or evaluation identity: {run}",
        )
        rows = e["rollouts"]
        require([r["scene"] for r in rows] == scenes, f"Wrong or missing scenes: {run}")
        hashes = [r["initial_sha256"] for r in rows]
        require(
            len(set(hashes)) == len(scenes)
            and (reset_hashes is None or hashes == reset_hashes),
            f"Reset hashes differ: {run}",
        )
        reset_hashes = hashes
        require(
            all(0 < r["steps"] <= cfg["rollout_horizon"] for r in rows),
            f"Invalid rollout length: {run}",
        )
        observations[model].append(rows)
        timing["updates"] += sum(r["update_seconds"] for r in log)
        timing["selection"] += sum(r["selection_seconds"] for r in selection)
        timing["evaluation"] += e["wall_seconds"]

    outcomes = {
        m: np.array([[int(row["success"]) for row in seed_rows] for seed_rows in runs])
        for m, runs in observations.items()
    }
    values = {}
    for name, matrix in outcomes.items():
        rows = [row for seed_rows in observations[name] for row in seed_rows]
        stored = recorded["summary"][name]
        per_seed = matrix.mean(axis=1) * 100
        mean = float(per_seed.mean())
        sd = float(per_seed.std(ddof=1))
        failures = {
            key: sum(not row[key] for row in rows)
            for key in ("approach_proxy", "lift_proxy", "align_proxy", "success")
        }
        physics_errors = sum(bool(row["physics_error"]) for row in rows)
        latency = float(np.mean([row["mean_replan_ms"] for row in rows]))
        require(
            np.allclose(per_seed, stored["per_seed_pct"])
            and np.allclose(
                [mean, sd, latency],
                [stored["mean_pct"], stored["seed_sd_pp"], stored["mean_replan_ms"]],
            )
            and failures == stored["failure_counts"]
            and physics_errors == stored["physics_errors"],
            f"Rollout aggregate differs: {name}",
        )
        values[name] = {
            "successes_per_seed": matrix.sum(axis=1).tolist(),
            "total_successes": int(matrix.sum()),
            "mean_success_pct": mean,
            "seed_sd_pp": sd,
            "physics_errors": physics_errors,
            "reach_counts": {key: len(rows) - count for key, count in failures.items()},
            "mean_replan_ms": latency,
        }
    rng = np.random.default_rng(224)
    si = rng.integers(0, len(seeds), (2000, len(seeds)))
    ei = rng.integers(0, len(scenes), (2000, len(scenes)))
    contrasts = []
    for comparison in recorded["paired"]:
        first, second = comparison["difference"].split(" minus ")
        paired = 100 * (outcomes[first] - outcomes[second])
        draws = paired[si[:, :, None], ei[:, None, :]].mean(axis=(1, 2))
        ci = np.percentile(draws, [2.5, 97.5])
        require(
            np.allclose(ci, comparison["exploratory_ci95_pp"])
            and np.allclose(paired.mean(axis=1), comparison["seed_differences_pp"])
            and np.isclose(paired.mean(), comparison["mean_difference_pp"]),
            f"Paired contrast differs: {first} versus {second}",
        )
        contrasts.append(
            {
                "first": first,
                "second": second,
                "difference_pp": float(paired.mean()),
                "ci95_pp": ci.tolist(),
            }
        )
    return {
        "passed": True,
        "experiment_source_commit": signature["source"]["source_commit"],
        "configuration_count": len(pairs),
        "unique_test_scenes": len(scenes),
        "paired_rollouts": len(pairs) * len(scenes),
        "initial_state_hashes_match": True,
        "summary_matches_archive": True,
        "bootstrap_reproduced": True,
        "checkpoint_scope": "Source, selection and recorded hashes verified offline. Weight files are retained on AutoDL.",
        "cost_seconds": timing,
        "results": values,
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.archive)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
