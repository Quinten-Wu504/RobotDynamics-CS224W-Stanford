"""Prepare shared D1 graphs and fit the three graph action policies."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from robot_dynamics.data_audit import file_sha256
from robot_dynamics.formal import write_json
from robot_dynamics.square_graph_actor import (
    ARMS,
    CHUNK,
    EEF,
    FIELDS,
    HISTORY,
    NODES,
    NUT,
    PEG,
    SEEDS,
    GraphActor,
    phase_variance,
)


UPDATES = 30000
EPOCH_UPDATES = 1000
SELECTION = (10000, 20000, 30000)
POSITION_SCALE = 0.1
BATCH = 128
PHASE_BATCH = (64, 40, 24)


def causal_phase(graph):
    nut, peg = graph[:, NUT, :3], graph[:, PEG, :3]
    ee = graph[:, EEF, :3]
    near = np.maximum.accumulate(np.linalg.norm(ee - nut, axis=1) < 0.055)
    lifted = np.maximum.accumulate(nut[:, 2] - nut[0, 2] > 0.035)
    centered = (np.linalg.norm((nut - peg)[:, :2], axis=1) < 0.025) & lifted
    count = np.convolve(centered.astype(int), np.ones(3, dtype=int), mode="full")[
        : len(nut)
    ]
    return near.astype(np.int64) + np.maximum.accumulate(count == 3).astype(np.int64)


def absolute_goals(graph, actions, controller):
    inp_min, inp_max, out_min, out_max = [
        np.broadcast_to(controller[k], 6)
        for k in (
            "input_min",
            "input_max",
            "output_min",
            "output_max",
        )
    ]
    scaled = (np.clip(actions[:, :6], inp_min, inp_max) - inp_min) * (
        out_max - out_min
    ) / (inp_max - inp_min) + out_min
    ee_rot = graph[:, EEF, 3:12].reshape(-1, 3, 3)
    orientation = Rotation.from_rotvec(scaled[:, 3:6]).as_matrix() @ ee_rot
    # OSC retains its previous orientation target for a zero rotation command.
    last = np.maximum.accumulate(
        np.where(np.any(scaled[:, 3:6] != 0, axis=1), np.arange(len(graph)), -1)
    )
    carry = np.concatenate((ee_rot[:1], orientation), 0)
    return np.concatenate(
        (graph[:, EEF, :3] + scaled[:, :3], carry[last + 1].reshape(-1, 9)), 1
    ).astype(np.float32)


def save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def prepare(args):
    fingerprints = {
        "dataset_sha256": file_sha256(args.dataset),
        "source_sha256": file_sha256(__file__),
        "smoke": args.smoke,
    }
    if (args.output / "data.json").exists():
        ready = json.loads((args.output / "data.json").read_text())
        if any(ready[k] != v for k, v in fingerprints.items()):
            raise ValueError(
                "Existing dataset uses a different source, data, or smoke mode"
            )
        return
    arrays = {
        key: [] for key in ("graph", "action", "absolute", "phase", "start", "end")
    }
    with h5py.File(args.dataset) as h5:
        data = h5["data"]
        metadata = json.loads(data.attrs["env_args"])
        kwargs = metadata["env_kwargs"]
        ctrl = kwargs["controller_configs"]
        if (
            metadata["env_name"] != "Square_D1"
            or kwargs["control_freq"] != 20
            or ctrl["type"] != "OSC_POSE"
            or not ctrl.get("control_delta", True)
            or ctrl.get("position_limits") is not None
            or ctrl.get("orientation_limits") is not None
        ):
            raise ValueError("Square's archived data uses an unexpected controller")
        names = sorted(data, key=lambda name: int(name.split("_")[-1]))
        if len(names) != 1000:
            raise ValueError(f"Expected 1,000 D1 demos, got {len(names)}")
        if args.smoke:
            names = names[:24]
        offset = 0
        for name in names:
            demo = data[name]
            action = demo["actions"][:].astype(np.float32)
            graph = demo["obs/cartesian_graph"][:].reshape(-1, NODES, FIELDS)
            if (
                len(graph) != len(action)
                or not len(action)
                or not np.isfinite(action).all()
                or not np.isfinite(graph).all()
            ):
                raise ValueError(f"Malformed trajectory {name}")
            arrays["graph"].append(graph.astype(np.float32))
            arrays["action"].append(action)
            arrays["absolute"].append(absolute_goals(graph, action, ctrl))
            arrays["phase"].append(causal_phase(graph))
            arrays["start"].append(np.full(len(graph), offset, dtype=np.int64))
            offset += len(graph)
            arrays["end"].append(np.full(len(graph), offset - 1, dtype=np.int64))
    args.output.mkdir(parents=True, exist_ok=True)
    tensors = {
        k: torch.from_numpy(np.concatenate(values)) for k, values in arrays.items()
    }
    save(args.output / "arrays.pt", tensors)
    write_json(
        args.output / "data.json",
        {
            **fingerprints,
            "arrays_sha256": file_sha256(args.output / "arrays.pt"),
            "demos": len(names),
            "windows": offset,
            "phase_counts": torch.bincount(tensors["phase"]).tolist(),
            "gripper_values": tensors["action"][:, 6].unique().tolist(),
        },
    )


def labels(absolute, action, last, phase, arm):
    if arm == "delta":
        return action[:, :, :6]
    index = torch.arange(len(last), device=last.device)
    anchor = last[index, torch.where(phase == 0, NUT, PEG)]
    frame = anchor[:, 3:12].reshape(-1, 1, 3, 3)
    local = (
        frame.transpose(-2, -1) @ (absolute[:, :, :3] - anchor[:, None, :3])[..., None]
    ).squeeze(-1)
    rotation = frame.transpose(-2, -1) @ absolute[:, :, 3:].reshape(-1, CHUNK, 3, 3)
    axes = rotation[..., :, :2].transpose(-2, -1).reshape(-1, CHUNK, 6)
    return torch.cat((local / POSITION_SCALE, axes), -1)


def train(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    sampler = torch.Generator(device=device).manual_seed(args.seed + 1000)
    slices = torch.Generator(device=device).manual_seed(args.seed + 2000)
    pack = args.data / "arrays.pt"
    stamp = json.loads((args.data / "data.json").read_text())
    if file_sha256(pack) != stamp["arrays_sha256"] or stamp["smoke"] != args.smoke:
        raise ValueError("Prepared data differs from its manifest")
    identity = {
        "seed": args.seed,
        "arm": args.arm,
        "smoke": args.smoke,
        "arrays_sha256": stamp["arrays_sha256"],
        "trainer_sha256": file_sha256(__file__),
        "model_sha256": file_sha256(Path(__file__).with_name("square_graph_actor.py")),
    }
    model = GraphActor(args.arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    args.output.mkdir(parents=True, exist_ok=True)
    last_path = args.output / "last.pt"
    step = 0
    if last_path.exists():
        state = torch.load(last_path, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Cannot resume a different policy or data revision")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"].cpu())
        slices.set_state(state["slices"].cpu())
        step = state["step"]
    data = torch.load(pack, weights_only=True, map_location=device)
    history = torch.arange(1 - HISTORY, 1, device=device)
    future = torch.arange(CHUNK, device=device)
    weights = torch.tensor([1.0, 0.75, 0.5, 0.5], device=device)
    index = torch.arange(BATCH, device=device)
    phase_windows = [
        (data["phase"] == phase).nonzero().flatten()
        for phase in range(len(PHASE_BATCH))
    ]
    if any(len(windows) == 0 for windows in phase_windows):
        raise ValueError("The dataset needs examples of all three policy phases")
    updates = 4 if args.smoke else UPDATES
    stats = torch.zeros(4, device=device)
    for step in range(step + 1, updates + 1):
        # Insertion windows are brief. Give every policy the same fixed phase-balanced sample.
        t = torch.cat(
            [
                windows[
                    torch.randint(
                        len(windows), (count,), generator=sampler, device=device
                    )
                ]
                for windows, count in zip(phase_windows, PHASE_BATCH)
            ]
        )
        start = data["start"][t]
        end = data["end"][t]
        graph = data["graph"][torch.maximum(t[:, None] + history, start[:, None])]
        action_steps = t[:, None] + future
        action_index = torch.minimum(action_steps, end[:, None])
        valid = (action_steps <= end[:, None]) * weights
        action = data["action"][action_index]
        phase = data["phase"][t]
        goal = labels(
            data["absolute"][action_index], action, graph[:, -1], phase, args.arm
        )
        plans, phase_logits, relation = model(graph, data["graph"][start, NUT, 2])
        prediction = plans[index, phase]
        error = F.smooth_l1_loss(
            prediction[:, :, :-1], goal, reduction="none", beta=0.05
        )
        if args.arm == "delta":
            motion_loss = error.mean(-1)
        else:
            motion_loss = error[..., :3].mean(-1) + 0.4 * error[..., 3:].mean(-1)
        grip = F.binary_cross_entropy_with_logits(
            prediction[:, :, -1],
            ((action[:, :, -1] + 1) / 2).clamp(0, 1),
            reduction="none",
        )
        motion_loss = (motion_loss * valid).sum() / valid.sum()
        grip_loss = (grip * valid).sum() / valid.sum()
        phase_loss = F.cross_entropy(phase_logits, phase)
        reg = motion_loss.new_zeros(())
        if args.arm == "absolute_edge_svreg":
            _, inverse = torch.unique(
                start * len(PHASE_BATCH) + phase, return_inverse=True
            )
            representative = torch.full_like(index, BATCH).scatter_reduce(
                0, inverse, index, reduce="amin", include_self=True
            )
            weight = (representative[inverse] == index).float()
            directions = F.normalize(
                torch.randn(64, 64, generator=slices, device=device), dim=-1
            )
            reg = phase_variance(relation, phase, weight, directions)
        loss = motion_loss + 0.2 * grip_loss + 0.2 * phase_loss + 0.25 * reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        stats += torch.stack((motion_loss, grip_loss, phase_loss, reg)).detach()
        if step % EPOCH_UPDATES == 0 or step == updates:
            snapshot = {"identity": identity, "step": step, "model": model.state_dict()}
            if args.smoke or step in SELECTION:
                save(args.output / f"step{step}.pt", snapshot)
            save(
                last_path,
                {
                    **snapshot,
                    "optimizer": optimizer.state_dict(),
                    "sampler": sampler.get_state(),
                    "slices": slices.get_state(),
                },
            )
            count = updates if args.smoke else EPOCH_UPDATES
            print(
                json.dumps(
                    {
                        "step": step,
                        "losses": (stats / count).tolist(),
                        "peak_gb": torch.cuda.max_memory_allocated() / 1e9
                        if device.type == "cuda"
                        else 0.0,
                    }
                ),
                flush=True,
            )
            stats.zero_()
    write_json(
        args.output / "fit.json",
        {
            **identity,
            "updates": updates,
            "checkpoints": {
                str(n): file_sha256(args.output / f"step{n}.pt")
                for n in ((updates,) if args.smoke else SELECTION)
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--dataset", type=Path, required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--device", default="cuda")
    for command in (prep, fit):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (prepare if args.command == "prepare" else train)(args)


if __name__ == "__main__":
    main()
