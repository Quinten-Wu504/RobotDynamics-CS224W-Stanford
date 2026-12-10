"""Matched low-dimensional BC policies with DynaMimicGen-style absolute labels."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import random

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from robot_dynamics.data_audit import file_sha256
from robot_dynamics.formal import write_json
from robot_dynamics.rollout_square_policy import fixture_features, make_environment
from robot_dynamics.square_graph_actor import EEF, NODES
from robot_dynamics.train_square_graph_actor import absolute_goals


ARMS = ("rnn_delta", "rnn", "gnn", "temporal_gnn")
GOAL_ARMS = ("rnn_goal", "temporal_gnn_goal")
FIELDS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
HISTORY = 10
BATCH = 100
CHECKPOINTS = (2000, 10000, 20000, 30000)
DATA_SCHEMA = 3


class SceneEncoder(nn.Module):
    """EEF, nut and peg nodes, derived entirely from the flat BC observation."""

    node_count = 3
    node_width = 64

    def __init__(self, *, pool=True):
        super().__init__()
        dim = self.node_width
        self.node = nn.Sequential(nn.Linear(17, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.messages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * dim + 3, dim), nn.ReLU(), nn.Linear(dim, dim)
                )
                for _ in range(2)
            ]
        )
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * dim, dim),
                    nn.ReLU(),
                    nn.Linear(dim, dim),
                    nn.LayerNorm(dim),
                )
                for _ in range(2)
            ]
        )
        self.register_buffer("kind", torch.eye(3))
        self.register_buffer("neighbors", 1 - torch.eye(3))
        self.output = nn.Linear(self.node_count * dim, 26) if pool else None

    def forward(self, x):
        leading = x.shape[:-1]
        x = x.reshape(-1, 26)
        tool = torch.nn.functional.pad(x[:, :9], (0, 5))
        nut = x[:, 9:23]
        peg = torch.nn.functional.pad(x[:, 23:], (0, 11))
        node = torch.stack((tool, nut, peg), dim=1)
        h = self.node(torch.cat((node, self.kind.expand(len(x), -1, -1)), dim=-1))
        rel = (node[:, :, None, :3] - node[:, None, :, :3]) * 10
        for message, update in zip(self.messages, self.updates):
            sent = h[:, :, None].expand(-1, -1, 3, -1)
            received = h[:, None].expand(-1, 3, -1, -1)
            messages = message(torch.cat((sent, received, rel), -1))
            incoming = (messages * self.neighbors[None, :, :, None]).sum(1) / 2
            h = h + update(torch.cat((h, incoming), -1))
        nodes = h.reshape(*leading, self.node_count, self.node_width)
        return self.output(nodes.flatten(-2)) if self.output is not None else nodes


class Policy(nn.Module):
    def __init__(self, arm):
        super().__init__()
        from robomimic.models.policy_nets import GMMActorNetwork, RNNGMMActorNetwork
        from robomimic.utils.obs_utils import initialize_obs_utils_with_obs_specs

        self.arm = arm
        initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["dyna_state"]}})
        flat = arm in ("rnn", "rnn_delta", "rnn_goal")
        # Preserve the same initial actor weights for the two recurrent encoders.
        with torch.random.fork_rng(devices=[]):
            self.encoder = nn.Identity() if flat else SceneEncoder()
        readout = dict(
            obs_shapes=OrderedDict(dyna_state=(26,)),
            ac_dim=7,
            mlp_layer_dims=(),
            num_modes=5,
            min_std=0.0001,
            low_noise_eval=True,
            encoder_kwargs={
                "low_dim": {
                    "core_class": None,
                    "core_kwargs": {},
                    "obs_randomizer_class": None,
                    "obs_randomizer_kwargs": {},
                }
            },
        )
        if arm == "gnn":
            readout["mlp_layer_dims"] = (400,)
            self.actor = GMMActorNetwork(**readout)
        else:
            self.actor = RNNGMMActorNetwork(
                **readout,
                rnn_hidden_dim=400,
                rnn_num_layers=2,
                rnn_type="LSTM",
                rnn_kwargs={"bidirectional": False},
            )

    def loss(self, observations, actions):
        features = self.encoder(observations)
        if self.arm == "gnn":
            features, actions = features.flatten(0, 1), actions.flatten(0, 1)
        return (
            -self.actor.forward_train({"dyna_state": features}).log_prob(actions).mean()
        )

    def action(self, observation, memory):
        features = self.encoder(observation)
        if self.arm == "gnn":
            return self.actor({"dyna_state": features})[0], None
        commands, memory = self.actor.forward_step(
            {"dyna_state": features}, rnn_state=memory
        )
        return commands[0], memory


def write_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def control_site_rotation(quaternion):
    """Convert the recorded Panda hand frame to the OSC grip-site frame."""
    return Rotation.from_quat(quaternion) * Rotation.from_rotvec([0, 0, -np.pi / 2])


def prepare(args):
    if (args.output / "data.json").is_file():
        manifest = json.loads((args.output / "data.json").read_text())
        if (
            manifest["source"] != file_sha256(args.dataset)
            or manifest["smoke"] != args.smoke
            or manifest.get("schema") != DATA_SCHEMA
        ):
            raise ValueError("Prepared source and requested data differ")
        return
    observations, actions, delta_actions, goals, ends = [], [], [], [], []
    normalized_rows = 0
    with h5py.File(args.dataset) as h5:
        dataset = h5["data"]
        metadata = json.loads(dataset.attrs["env_args"])
        controller = metadata["env_kwargs"]["controller_configs"]
        names = sorted(dataset, key=lambda name: int(name.split("_")[-1]))
        if len(names) != 1000 or metadata["env_name"] != "Square_D1":
            raise ValueError(
                "Expected the original 1,000-demonstration Square D1 dataset"
            )
        if args.smoke:
            names = names[:12]
        for name in names:
            demo = dataset[name]
            obs = demo["obs"]
            features = np.column_stack([obs[k][:-1] for k in (*FIELDS, "object")])
            # The policy learns the pose reached after the demonstrated action.
            target_pos = obs["robot0_eef_pos"][1:]
            tool_rotations = control_site_rotation(obs["robot0_eef_quat"][:])
            target_rot = tool_rotations[1:].as_rotvec()
            delta = demo["actions"][:-1].astype(np.float32)
            labels = np.column_stack((target_pos, target_rot, delta[:, -1]))
            current = np.zeros((len(delta), NODES, 12), dtype=np.float32)
            current[:, EEF, :3] = features[:, :3]
            current[:, EEF, 3:12] = tool_rotations[:-1].as_matrix().reshape(-1, 9)
            reconstructed = absolute_goals(current, delta, controller)
            goal_rot = Rotation.from_matrix(
                reconstructed[:, 3:].reshape(-1, 3, 3)
            ).as_rotvec()
            goals.append(
                np.column_stack((reconstructed[:, :3], goal_rot, delta[:, -1])).astype(
                    np.float32
                )
            )
            if (
                features.shape != (len(labels), 26)
                or not np.isfinite(features).all()
                or not np.isfinite(labels).all()
            ):
                raise ValueError(f"Bad absolute-pose data in {name}")
            normalized_rows += len(labels)
            observations.append(features.astype(np.float32))
            actions.append(labels.astype(np.float32))
            delta_actions.append(delta)
            ends.append(np.full(len(labels), normalized_rows - 1, dtype=np.int32))
    scales, normalized = {}, {}
    for label, values in (("actions", actions), ("goals", goals)):
        targets = np.concatenate(values)
        low, high = targets.min(0), targets.max(0)
        if np.any(high <= low):
            raise ValueError(f"A train action coordinate is constant in {label}")
        scales[label] = {"min": low.tolist(), "max": high.tolist()}
        normalized[label] = torch.from_numpy(
            ((targets - low) / (high - low) * 2 - 1).astype(np.float32)
        )
    args.output.mkdir(parents=True, exist_ok=True)
    pack = args.output / "arrays.pt"
    write_checkpoint(
        pack,
        {
            "observations": torch.from_numpy(np.concatenate(observations)),
            **normalized,
            "delta_actions": torch.from_numpy(np.concatenate(delta_actions)),
            "end": torch.from_numpy(np.concatenate(ends)),
        },
    )
    write_json(
        args.output / "data.json",
        {
            "source": file_sha256(args.dataset),
            "arrays_sha256": file_sha256(pack),
            "env": metadata,
            "demonstrations": len(names),
            "transitions": normalized_rows,
            "smoke": args.smoke,
            "schema": DATA_SCHEMA,
            "scales": scales,
        },
    )


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    setup(args.seed)
    source = args.data / "arrays.pt"
    data = json.loads((args.data / "data.json").read_text())
    if data["arrays_sha256"] != file_sha256(source) or data["smoke"] != args.smoke:
        raise ValueError("Training data seal differs")
    model = Policy(args.arm).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    sampler = torch.Generator(device="cuda").manual_seed(args.seed + 1000)
    pack = torch.load(source, map_location="cuda", weights_only=True)
    identity = {
        "arm": args.arm,
        "seed": args.seed,
        "data": data["arrays_sha256"],
        "source": file_sha256(__file__),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    last = args.output / "last.pt"
    first = 1
    if last.exists():
        past = torch.load(last, weights_only=True)
        if past["identity"] != identity:
            raise ValueError("Cannot resume using changed architecture or data")
        model.load_state_dict(past["model"])
        optimizer.load_state_dict(past["optimizer"])
        sampler.set_state(past["sampler"].cpu())
        first = past["step"] + 1
    steps = 4 if args.smoke else args.steps
    horizon = torch.arange(HISTORY, device="cuda")
    labels = pack[action_field(args.arm)]
    losses = torch.zeros((), device="cuda")
    for step in range(first, steps + 1):
        start = torch.randint(
            len(pack["end"]), (BATCH,), generator=sampler, device="cuda"
        )
        window = torch.minimum(start[:, None] + horizon, pack["end"][start, None])
        loss = model.loss(pack["observations"][window], labels[window])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        losses += loss.detach()
        if step % 1000 == 0 or step == steps:
            state = {"identity": identity, "step": step, "model": model.state_dict()}
            if step == steps or step in CHECKPOINTS:
                write_checkpoint(args.output / f"step{step}.pt", state)
            write_checkpoint(
                last,
                {
                    **state,
                    "optimizer": optimizer.state_dict(),
                    "sampler": sampler.get_state(),
                },
            )
            print(
                json.dumps(
                    {
                        "step": step,
                        "mean_nll": float(losses / (steps if args.smoke else 1000)),
                    }
                ),
                flush=True,
            )
            losses.zero_()


def observation_tensor(obs):
    return torch.tensor(
        np.concatenate([obs[k] for k in (*FIELDS, "object-state")]),
        dtype=torch.float32,
        device="cuda",
    )[None]


def action_field(arm):
    if arm == "rnn_delta":
        return "delta_actions"
    return "goals" if arm in GOAL_ARMS else "actions"


@torch.inference_mode()
def rollout(model, data, scene, horizon):
    import hashlib

    setup(scene)
    env = make_environment(data["env"], horizon)
    try:
        setup(scene)
        obs = env.reset()
        initial = hashlib.sha256(
            np.asarray(env.sim.get_state().flatten()).tobytes()
        ).hexdigest()
        fixtures = hashlib.sha256(
            np.concatenate(
                [a.ravel() for a in fixture_features(env).values()]
            ).tobytes()
        ).hexdigest()
        delta = model.arm == "rnn_delta"
        env.robots[0].controller.use_delta = delta
        setup(scene + 1_000_000)
        memory = None
        if not delta:
            scale = data["scales"][action_field(model.arm)]
            low, high = np.asarray(scale["min"]), np.asarray(scale["max"])
        for step in range(1, horizon + 1):
            if (step - 1) % HISTORY == 0:
                memory = None
            command, memory = model.action(observation_tensor(obs), memory)
            target = command.cpu().numpy().clip(-1, 1)
            if not delta:
                target = low + (target + 1) / 2 * (high - low)
            if not np.isfinite(target).all():
                raise FloatingPointError("Nonfinite controller target")
            obs, _, done, _ = env.step(target)
            success = bool(env._check_success())
            if success or done:
                break
        return {
            "scene": scene,
            "initial_sha256": initial,
            "fixtures_sha256": fixtures,
            "success": success,
            "steps": step,
        }
    finally:
        env.close()


def evaluate(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = json.loads((args.data / "data.json").read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["identity"]["data"] != data["arrays_sha256"]:
        raise ValueError("Checkpoint uses different action normalization or data")
    model = Policy(checkpoint["identity"]["arm"]).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    identity = {
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "step": checkpoint["step"],
        "scene_start": args.scene_start,
        "episodes": args.episodes,
        "horizon": args.horizon,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        if existing["identity"] != identity:
            raise ValueError("Evaluation identity changed")
        episodes = existing["episodes"]
    for scene in range(
        args.scene_start + len(episodes), args.scene_start + args.episodes
    ):
        episodes.append(rollout(model, data, scene, args.horizon))
        write_json(args.output, {"identity": identity, "episodes": episodes})
    print(
        checkpoint["identity"]["arm"],
        checkpoint["step"],
        sum(x["success"] for x in episodes),
        "/",
        len(episodes),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--dataset", type=Path, required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--arm", choices=(*ARMS, *GOAL_ARMS), required=True)
    fit.add_argument("--seed", type=int, default=101)
    fit.add_argument("--steps", type=int, choices=CHECKPOINTS, default=30000)
    test = commands.add_parser("evaluate")
    test.add_argument("--data", type=Path, required=True)
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--scene-start", type=int, required=True)
    test.add_argument("--episodes", type=int, required=True)
    test.add_argument("--horizon", type=int, default=600)
    for command in (prep, fit, test):
        command.add_argument("--output", type=Path, required=True)
    for command in (prep, fit):
        command.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
