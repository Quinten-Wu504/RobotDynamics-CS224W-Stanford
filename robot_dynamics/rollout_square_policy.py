"""Headless Square D1 rollout adapter for the pinned robosuite release."""

from collections import deque
import hashlib
import random
import time

import numpy as np
import torch

from robot_dynamics.cache_square import check_controller
from robot_dynamics.equivariant_models import canonical_inputs
from robot_dynamics.square_policy import action_frame, observed_input
from robot_dynamics.square_state import rotations_xyzw


def make_environment(metadata, horizon):
    import mimicgen  # noqa: F401 -- registers Square_D1
    import robosuite

    check_controller(metadata)
    if (
        metadata["env_name"] != "Square_D1"
        or metadata["env_kwargs"]["control_freq"] != 20
    ):
        raise ValueError("Expected audited Square D1 at 20 Hz")
    kwargs = dict(metadata["env_kwargs"])
    kwargs.update(
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        horizon=horizon,
        ignore_done=False,
    )
    return robosuite.make(metadata["env_name"], **kwargs)


def observe(env, obs):
    sim = env.sim
    return {
        "eef_position": np.asarray(obs["robot0_eef_pos"]).copy(),
        "eef_rotation": rotations_xyzw(obs["robot0_eef_quat"]),
        "nut_position": sim.data.body_xpos[env.obj_body_id["SquareNut"]].copy(),
        "nut_rotation": sim.data.body_xmat[env.obj_body_id["SquareNut"]]
        .reshape(3, 3)
        .copy(),
        "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"]).copy(),
        "robot_joint_qpos": sim.data.qpos[env.robots[0]._ref_joint_pos_indexes].copy(),
    }


def fixture_features(env):
    sim = env.sim
    peg = sim.model.body_name2id("peg1")
    table = sim.model.geom_name2id("table_collision")
    geoms = np.flatnonzero((sim.model.geom_bodyid == peg) & (sim.model.geom_group == 0))
    if len(geoms) != 1:
        raise ValueError("Expected exactly one audited collision geom on peg1")
    geom = geoms[0]
    table_rotation = sim.data.geom_xmat[table].reshape(3, 3).copy()
    table_pos = sim.data.geom_xpos[table].copy()
    table_size = sim.model.geom_size[table].copy()
    return {
        "peg1/position": sim.data.body_xpos[peg].copy(),
        "peg1/rotation": sim.data.body_xmat[peg].reshape(3, 3).copy(),
        "peg1/geom_position": sim.data.geom_xpos[geom].copy(),
        "peg1/geom_rotation": sim.data.geom_xmat[geom].reshape(3, 3).copy(),
        "peg1/half_size": sim.model.geom_size[geom].copy(),
        "table/surface_position": table_pos + table_rotation[:, 2] * table_size[2],
        "table/normal": table_rotation[:, 2],
        "table/geom_position": table_pos,
        "table/geom_rotation": table_rotation,
        "table/half_size": table_size,
    }


@torch.no_grad()
def rollout(env, policy, stats, cfg, scene, device):
    random.seed(scene)
    np.random.seed(scene)
    obs = env.reset()
    fixtures = fixture_features(env)
    initial = observe(env, obs)
    raw = np.concatenate(
        [env.sim.get_state().flatten(), *(x.ravel() for x in fixtures.values())]
    )
    initial_hash = hashlib.sha256(raw.tobytes()).hexdigest()
    rng = torch.Generator(device=device).manual_seed(scene + 10_000_000)
    history = deque([initial] * cfg["history"], maxlen=cfg["history"])
    policy.eval()
    actions = np.empty((0, 7))
    plan_times = []
    approach = lifted = aligned = success = False
    min_xy = float("inf")
    error = None
    from mujoco import FatalError, UnexpectedError

    for t in range(cfg["rollout_horizon"]):
        if not len(actions):
            start = time.perf_counter()
            past = {k: np.stack([frame[k] for frame in history]) for k in initial}
            state, context = observed_input(past, fixtures, stats)
            state, context, frame = canonical_inputs(
                *(torch.as_tensor(x, device=device)[None] for x in (state, context))
            )
            local = policy.sample(state, context, cfg["flow_steps"], rng)
            world = action_frame(local, frame.transpose(-1, -2))[0].cpu().numpy()
            if not np.isfinite(world).all():
                raise FloatingPointError("Nonfinite action chunk")
            actions = np.clip(world[: cfg["execute"]], -1, 1)
            plan_times.append((time.perf_counter() - start) * 1000)
        try:
            obs, _, done, _ = env.step(actions[0])
        except (FatalError, UnexpectedError) as exc:
            error = str(exc)
            break
        actions = actions[1:]
        current = observe(env, obs)
        history.append(current)
        nut = current["nut_position"]
        near = np.linalg.norm(current["eef_position"] - nut)
        xy = np.linalg.norm((nut - fixtures["peg1/position"])[:2])
        height = nut[2] - initial["nut_position"][2]
        approach |= bool(near < 0.08)
        lifted |= bool(height > 0.04)
        aligned |= bool(height > 0.03 and xy < 0.03)
        min_xy = min(min_xy, xy)
        success = bool(env._check_success())
        if success or done:
            break
    return {
        "scene": scene,
        "initial_sha256": initial_hash,
        "steps": t + 1,
        "success": success,
        "approach_proxy": approach,
        "lift_proxy": lifted,
        "align_proxy": aligned,
        "min_peg_nut_xy_m": float(min_xy) if np.isfinite(min_xy) else None,
        "mean_replan_ms": float(np.mean(plan_times)),
        "physics_error": error,
    }


def evaluate(metadata, model, stats, cfg, start, count, device):
    env = make_environment(metadata, cfg["rollout_horizon"])
    try:
        return [
            rollout(env, model, stats, cfg, scene, device)
            for scene in range(start, start + count)
        ]
    finally:
        env.close()
