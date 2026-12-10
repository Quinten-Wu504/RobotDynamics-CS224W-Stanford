"""Evaluate the final Square D1 checkpoints on paired held-out resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from robot_dynamics.data_audit import file_sha256
from robot_dynamics.formal import write_json


ARMS = ("rnn", "temporal_gnn", "node_gru_gnn")
FINAL_EPOCH = 2000
HORIZON = 600


def evaluate_shard(job):
    arm, seed, checkpoint, scenes, destination = job
    identity = {"arm": arm, "seed": seed, "epoch": FINAL_EPOCH,
                "checkpoint_sha256": file_sha256(checkpoint), "scenes": scenes, "horizon": HORIZON}
    episodes = []
    if destination.exists():
        previous = json.loads(destination.read_text())
        if previous["identity"] != identity:
            raise ValueError(f"Held-out evaluation identity changed: {destination}")
        episodes = previous["episodes"]
        if [episode["scene"] for episode in episodes] != scenes[:len(episodes)]:
            raise ValueError(f"Held-out episode order changed: {destination}")
    remaining = scenes[len(episodes):]
    if not remaining:
        return episodes

    import mimicgen  # noqa: F401 -- register Square_D1
    import numpy as np
    import torch
    from robomimic.algo.bc import BC_RNN_GMM
    from robomimic.utils import env_utils, file_utils

    from robot_dynamics.dynamimic_reproduction import install_graph_core
    from robot_dynamics.rollout_square_policy import fixture_features

    torch.set_num_threads(1)
    create_networks = BC_RNN_GMM._create_networks
    try:
        if arm != "rnn":
            install_graph_core(arm)
        # This checkpoint was produced by our own RoboMimic run.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        policy, _ = file_utils.policy_from_checkpoint(ckpt_dict=saved, device=torch.device("cpu"), verbose=False)
    finally:
        BC_RNN_GMM._create_networks = create_networks
    metadata = saved["env_metadata"]
    if metadata["env_name"] != "Square_D1" or metadata["env_kwargs"]["controller_configs"]["control_delta"]:
        raise ValueError("Expected a Square D1 absolute-action checkpoint")
    env = env_utils.create_env_from_metadata(env_meta=metadata, render=False, render_offscreen=False, use_image_obs=False)
    raw = env.env
    try:
        for scene in remaining:
            np.random.seed(scene)
            policy.start_episode()
            observations = env.reset()
            initial = hashlib.sha256(raw.sim.get_state().flatten().tobytes()).hexdigest()
            fixtures = hashlib.sha256(b"".join(value.tobytes() for value in fixture_features(raw).values())).hexdigest()
            torch.manual_seed(scene + 1_000_000)
            success = False
            for step in range(1, HORIZON + 1):
                observations, _, done, info = env.step(policy(ob=observations))
                success = bool(info["is_success"]["task"])
                if success or done:
                    break
            episodes.append({"scene": scene, "success": success, "steps": step,
                             "initial_sha256": initial, "fixtures_sha256": fixtures})
            write_json(destination, {"identity": identity, "episodes": episodes})
    finally:
        raw.close()
    return episodes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seeds", type=int, nargs="+", required=True)
    cli.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS[:2])
    cli.add_argument("--shards", type=int, default=3)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    scenes = list(range(2870000, 2870100))
    if not 1 <= args.shards <= len(scenes) or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        cli.error("Specify unique seeds and positive worker and shard counts")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in args.seeds:
        for arm in args.arms:
            if not (args.run / "logs" / f"{arm}_{seed}.done").is_file():
                raise ValueError(f"Training is incomplete for {arm} seed {seed}")
            candidates = list((args.run / "native" / f"{arm}_seed_{seed}").glob(f"*/models/model_epoch_{FINAL_EPOCH}.pth"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one final checkpoint for {arm} seed {seed}")
            for shard in range(args.shards):
                jobs.append((arm, seed, candidates[0], scenes[shard::args.shards],
                             args.output / f"{arm}_{seed}_shard{shard}.json"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        saved = list(pool.map(evaluate_shard, jobs))
    paired = {}
    policies = {}
    for (arm, seed, _, _, _), episodes in zip(jobs, saved):
        policies.setdefault(f"{arm}_{seed}", []).extend(episodes)
        for episode in episodes:
            scene = episode["scene"]
            state = (episode["initial_sha256"], episode["fixtures_sha256"])
            if paired.setdefault(scene, state) != state:
                raise ValueError(f"Initial state differs on paired scene {scene}")
    counts = {}
    for policy, episodes in policies.items():
        if sorted(episode["scene"] for episode in episodes) != scenes:
            raise ValueError(f"Missing or duplicate scenes for {policy}")
        counts[policy] = {"successes": sum(episode["success"] for episode in episodes), "episodes": len(episodes)}
    report = {"epoch": FINAL_EPOCH, "paired_initial_states": True, "policies": counts}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
