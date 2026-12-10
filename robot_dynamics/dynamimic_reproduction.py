"""Replay Square D1 demonstrations and run DynaMimicGen's native BC protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from robot_dynamics.dynamimic_square import FIELDS, SceneEncoder
from robot_dynamics.formal import write_json
from robot_dynamics.rollout_square_policy import make_environment


OBS_KEYS = (*FIELDS, "object")
AUDIT_DEMOS = (0, 125, 250, 500, 750, 999)
ACTION_SOURCE = "osc_controller_goal"
ARMS = ("rnn", "temporal_gnn", "node_gru_gnn")


def restore_demonstration(env, xml, state, *, delta):
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(xml))
    env.sim.reset()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    robot = env.robots[0]
    robot.controller.use_delta = delta
    robot.controller.update_initial_joints(robot._joint_positions)
    return env._get_observations(force_update=True)


def replay_demo(job):
    source, name, metadata = job
    env = make_environment(metadata, horizon=600)
    try:
        with h5py.File(source, "r") as archive:
            demo = archive["data"][name]
            original_states = demo["states"][:]
            commands = demo["actions"][:]
            xml = demo.attrs["model_file"]

        observation = restore_demonstration(env, xml, original_states[0], delta=True)
        observations = {key: [] for key in OBS_KEYS}
        states, targets, rewards, dones = [], [], [], []
        controller = env.robots[0].controller
        success = False
        for command in commands:
            states.append(env.sim.get_state().flatten())
            for key in OBS_KEYS:
                observations[key].append(observation["object-state" if key == "object" else key].copy())
            observation, reward, _, _ = env.step(command)
            rotation = Rotation.from_matrix(controller.goal_ori).as_rotvec()
            targets.append(np.concatenate((controller.goal_pos, rotation, command[-1:])))
            completed = bool(env._check_success())
            success |= completed
            rewards.append(reward)
            dones.append(completed)

        states = np.asarray(states)
        drift = float(np.max(np.abs(original_states - states)))
        dones[-1] = True
        return name, xml, states, observations, targets, rewards, dones, success, drift
    finally:
        env.close()


def prepare(args):
    with h5py.File(args.dataset, "r") as raw:
        metadata = json.loads(raw["data"].attrs["env_args"])
        names = sorted(raw["data"], key=lambda name: int(name.rsplit("_", 1)[1]))
    if metadata["env_name"] != "Square_D1" or len(names) != 1000:
        raise ValueError("Expected the original MimicGen Square D1 dataset with 1,000 demonstrations")
    if args.audit_only:
        names = [f"demo_{index}" for index in AUDIT_DEMOS]
    absolute = deepcopy(metadata)
    absolute["env_kwargs"]["controller_configs"]["control_delta"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.hdf5")
    total = successful = 0
    with ProcessPoolExecutor(max_workers=args.workers) as processes, h5py.File(temporary, "w") as output:
        data = output.create_group("data")
        data.attrs["env_args"] = json.dumps(absolute)
        data.attrs["action_source"] = ACTION_SOURCE
        jobs = ((args.dataset, name, metadata) for name in names)
        for i, (name, xml, states, obs, actions, rewards, dones, success, drift) in enumerate(processes.map(replay_demo, jobs), 1):
            if i % 25 == 0 or i == len(names):
                print(f"Replayed {i}/{len(names)} demonstrations, {successful + int(success)} completed the task", flush=True)
            if not success:
                print(f"Excluded unsuccessful source replay {name}", flush=True)
                continue
            demo = data.create_group(name)
            demo.attrs.update(model_file=xml, num_samples=len(actions), replay_succeeded=success, replay_state_max_error=drift)
            demo.create_dataset("states", data=states, compression="lzf")
            demo.create_dataset("actions", data=np.asarray(actions, dtype=np.float32))
            demo.create_dataset("rewards", data=np.asarray(rewards, dtype=np.float32))
            demo.create_dataset("dones", data=np.asarray(dones, dtype=np.uint8))
            observations = demo.create_group("obs")
            for key, values in obs.items():
                observations.create_dataset(key, data=np.asarray(values, dtype=np.float32))
            total += len(actions)
            successful += 1
        data.attrs["total"] = total
        data.attrs["source_replays"] = len(names)
        data.attrs["successful_source_replays"] = successful
    temporary.replace(args.output)


def audit(args):
    with h5py.File(args.dataset, "r") as original, h5py.File(args.converted, "r") as converted:
        raw, targets = original["data"], converted["data"]
        metadata = json.loads(raw.attrs["env_args"])
        absolute = json.loads(targets.attrs["env_args"])
        if targets.attrs["action_source"] != ACTION_SOURCE or absolute["env_kwargs"]["controller_configs"]["control_delta"]:
            raise ValueError("Expected replayed OSC goal commands and absolute control metadata")
        env = make_environment(metadata, horizon=600)

        def play(xml, state, actions, *, delta):
            restore_demonstration(env, xml, state, delta=delta)
            site = env.robots[0].eef_site_id
            positions, solved = [], False
            for action in actions:
                env.step(action)
                positions.append(env.sim.data.site_xpos[site].copy())
                solved |= bool(env._check_success())
            return np.asarray(positions), solved

        rows = []
        try:
            for index in AUDIT_DEMOS:
                name = f"demo_{index}"
                source, goal = raw[name], targets[name]
                initial = source["states"][0]
                xml = source.attrs["model_file"]
                baseline, delta_success = play(xml, initial, source["actions"][:], delta=True)
                absolute_poses, abs_success = play(xml, initial, goal["actions"][:], delta=False)
                error = float(np.linalg.norm(baseline - absolute_poses, axis=1).mean() * 100)
                rows.append({"demo": name, "delta_success": delta_success, "absolute_success": abs_success,
                             "mean_position_error_cm": error})
        finally:
            env.close()
    result = {"source": ACTION_SOURCE, "demonstrations": rows}
    write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
    trajectory_mismatch = any(
        not row["delta_success"] or row["mean_position_error_cm"] >= 0.1 for row in rows
    )
    if trajectory_mismatch or not any(row["absolute_success"] for row in rows):
        raise ValueError("Absolute controller goals failed the paired expert replay check")


class GraphTemporalCore(nn.Module):
    """Spatial message passing followed by causal temporal convolutions."""

    def __init__(self, decoder, hidden_dim, horizon, observation_order):
        super().__init__()
        self.scene = SceneEncoder()
        self.temporal = nn.ModuleList((nn.Conv1d(26, hidden_dim, 4), nn.Conv1d(hidden_dim, hidden_dim, 3, dilation=3)))
        self.decoder = decoder
        self.horizon = horizon
        self.register_buffer("observation_order", torch.tensor(observation_order))

    def get_rnn_init_state(self, batch_size, device):
        return torch.empty(batch_size, 0, 26, device=device)

    def forward(self, inputs, rnn_init_state=None, return_state=False):
        from robomimic.utils.tensor_utils import time_distributed

        history = inputs if rnn_init_state is None else torch.cat((rnn_init_state, inputs), dim=1)
        history = history[:, -self.horizon:]
        features = self.scene(history.index_select(-1, self.observation_order)).transpose(1, 2)
        features = F.relu(self.temporal[0](F.pad(features, (3, 0))))
        features = features + F.relu(self.temporal[1](F.pad(features, (6, 0))))
        outputs = time_distributed(features.transpose(1, 2)[:, -inputs.shape[1]:], self.decoder)
        return (outputs, history) if return_state else outputs


class NodeGRUTemporalCore(nn.Module):
    """Keep one recurrent state per node with a shared GRU."""

    def __init__(self, decoder, hidden_dim, observation_order):
        super().__init__()
        self.scene = SceneEncoder(pool=False)
        width = self.scene.node_width
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.readout = nn.Linear(self.scene.node_count * width, hidden_dim)
        self.decoder = decoder
        self.register_buffer("observation_order", torch.tensor(observation_order))

    def get_rnn_init_state(self, batch_size, device):
        return torch.zeros(1, batch_size * self.scene.node_count, self.temporal.hidden_size, device=device)

    def forward(self, inputs, rnn_init_state=None, return_state=False):
        from robomimic.utils.tensor_utils import time_distributed

        batch, steps = inputs.shape[:2]
        nodes = self.scene(inputs.index_select(-1, self.observation_order))
        count, width = nodes.shape[-2:]
        sequences = nodes.transpose(1, 2).reshape(batch * count, steps, width)
        features, state = self.temporal(sequences, rnn_init_state)
        features = features.reshape(batch, count, steps, width).transpose(1, 2)
        outputs = time_distributed(self.readout(features.flatten(-2)), self.decoder)
        return (outputs, state) if return_state else outputs


def install_graph_core(arm="temporal_gnn"):
    from robomimic.algo.bc import BC_RNN_GMM

    create_networks = BC_RNN_GMM._create_networks

    def create_graph_networks(algo):
        create_networks(algo)
        policy = algo.nets["policy"]
        shapes = policy.input_obs_group_shapes["obs"]
        expected = dict(zip(OBS_KEYS, ((3,), (4,), (2,), (17,))))
        if {key: tuple(shape) for key, shape in shapes.items()} != expected:
            raise ValueError(f"Square D1 graph expects four low-dimensional fields: {shapes}")
        if algo.algo_config.actor_layer_dims or algo.algo_config.rnn.open_loop:
            raise ValueError("Expected the public closed-loop DynaMimicGen BC configuration")
        columns = {}
        offset = 0
        for key, (width,) in shapes.items():
            columns[key] = range(offset, offset + width)
            offset += width
        order = [column for key in OBS_KEYS for column in columns[key]]
        decoder = policy.nets["decoder"]
        hidden = algo.algo_config.rnn.hidden_dim
        if arm == "node_gru_gnn":
            core = NodeGRUTemporalCore(decoder, hidden, order)
        else:
            core = GraphTemporalCore(decoder, hidden, algo.algo_config.rnn.horizon, order)
        policy.nets["rnn"] = core.to(algo.device)

    BC_RNN_GMM._create_networks = create_graph_networks


def train(args):
    import mimicgen  # noqa: F401 -- registers Square_D1 for the native rollout
    from robomimic.config import config_factory
    from robomimic.scripts.train import train as official_train
    from robomimic.utils.torch_utils import get_torch_device

    if args.arm != "rnn":
        install_graph_core(args.arm)
    template = json.loads(args.template.read_text())
    dataset = {"path": str(args.dataset.resolve()), "lang": None}
    template["train"].update(data=[dataset], output_dir=str(args.output.resolve()), seed=args.seed)
    template["experiment"]["name"] = f"{args.arm}_seed_{args.seed}"
    if args.smoke:
        template["train"].update(num_epochs=1, batch_size=8)
        template["experiment"].update(epoch_every_n_steps=3)
        template["experiment"]["rollout"].update(rate=1, n=2, horizon=40)
        template["experiment"]["save"]["every_n_epochs"] = 1
        template["experiment"]["logging"]["terminal_output_to_txt"] = False
    config = config_factory(template["algo_name"])
    with config.values_unlocked():
        config.update(template)
    config.lock()
    official_train(config, device=get_torch_device(try_to_use_cuda=config.train.cuda), resume=args.resume)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--workers", type=int, default=8)
    prep.add_argument("--audit-only", action="store_true")
    verification = commands.add_parser("audit")
    verification.add_argument("--converted", type=Path, required=True)
    training = commands.add_parser("train")
    training.add_argument("--template", type=Path, required=True)
    training.add_argument("--arm", choices=ARMS, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--smoke", action="store_true")
    training.add_argument("--resume", action="store_true")
    for command in (prep, verification, training):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    {"prepare": prepare, "audit": audit, "train": train}[args.command](args)


if __name__ == "__main__":
    main()
