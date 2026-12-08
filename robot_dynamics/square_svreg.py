"""Matched five-step Square predictors with geometry, global SVReg, or edge SVReg."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from robot_dynamics.data_audit import file_sha256
from robot_dynamics.formal import write_json
from robot_dynamics.graph_models import SceneGraphPredictor, mlp, scene_nodes
from robot_dynamics.learning_data import encode_sample
from robot_dynamics.select_square_forecast import alignment_windows
from robot_dynamics.train_learning import setup
from robot_dynamics.windows import anchors, read_episode, window


MODES = ("geometry_only", "global_svreg", "edge_svreg")
SEEDS = (101, 102, 103, 104, 105)
HISTORY = 4
HORIZON = 5
WIDTH = 64
REG_WEIGHT = 0.1
BATCH = 256
EPOCHS = 40


def peg_coordinates(state, context):
    peg_rotation = context[:, 3:12].reshape(-1, 3, 3)
    nut_offset = state[:, -1, 3:6] - context[:, :3]
    relative_position = torch.einsum("bi,bij->bj", nut_offset, peg_rotation)
    return relative_position, nut_offset, peg_rotation


class GeometryPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        # Reuse the forecast's graph and shared recurrent update, without its old head.
        self.graph = SceneGraphPredictor("temporal_gnn")
        del self.graph.head
        self.relation = mlp(2 * WIDTH + 3, WIDTH, WIDTH)
        self.readout = mlp(2 * WIDTH + 73, 192, 9)

    def forward(self, state, context):
        # Future candidate actions condition the prediction, not the representation
        # on which we measure variance. The input encoder still sees the fixtures.
        observations = torch.cat(
            (context[:, :48], torch.zeros_like(context[:, 48:])), 1
        )
        h, _ = self.graph.encode_graph(scene_nodes(state, observations), observations)
        current, offset, _ = peg_coordinates(state, context)
        nut_peg = self.relation(torch.cat((h[:, 1], h[:, 2], offset), 1))
        pooled = h.mean(dim=1)
        result = self.readout(torch.cat((nut_peg, pooled, context[:, 48:]), 1))
        pose = torch.cat((result[:, :3] + current, result[:, 3:]), 1)
        return pose, pooled, nut_peg


class WorldDelta(nn.Module):
    """Adapt the peg-frame prediction to the original supervised reranker."""

    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, state, context):
        pose, _, _ = self.predictor(state, context)
        _, offset, rotation = peg_coordinates(state, context)
        world = torch.einsum("bi,bji->bj", pose[:, :3], rotation)
        return torch.cat((torch.zeros_like(world), world - offset), 1)


def variance_floor(latents, directions):
    projected = latents @ directions.T
    std = (projected.var(dim=0, unbiased=False) + 1e-4).sqrt()
    return (1 - std).clamp_min(0).mean()


def position_and_orientation(episode, indices, scale):
    rotation = episode["peg1/rotation"].reshape(3, 3)
    offset = (episode["nut_position"][indices] - episode["peg1/position"]) @ rotation
    nut_rotation = episode["nut_rotation"][indices].reshape(-1, 3, 3)
    axes = (rotation.T @ nut_rotation)[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)
    return np.concatenate((offset / scale, axes), axis=1).astype(np.float32)


def examples(cache, episode_names, stats, validation_rule=None):
    states, contexts, poses, groups = [], [], [], []
    for i, name in enumerate(episode_names):
        episode = read_episode(cache[name])
        indices = (
            anchors(len(episode["time"]), HISTORY, HORIZON)
            if validation_rule is None
            else alignment_windows(episode, HISTORY, validation_rule)
        )
        if not len(indices):
            continue
        for t in indices:
            state, context, _ = encode_sample(
                window(episode, t, HISTORY, HORIZON), stats, HORIZON
            )
            states.append(state)
            contexts.append(context)
        poses.append(
            position_and_orientation(
                episode, indices + HORIZON, stats["position_scale"]
            )
        )
        groups.append(np.full(len(indices), i, dtype=np.int32))
    return (
        np.stack(states),
        np.stack(contexts),
        np.concatenate(poses),
        np.concatenate(groups),
    )


def save_torch(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def prepare(args):
    import json

    manifest = json.loads(args.manifest.read_text())
    stats = json.loads(args.normalizer.read_text())
    cache_hash = file_sha256(args.cache)
    if cache_hash != manifest["datasets"]["square_d0"]["cache_sha256"]:
        raise ValueError("Square D0 cache no longer matches the frozen manifest")
    train, validation = (manifest["d0"][key] for key in ("train", "validation"))
    if args.smoke:
        train, validation = train[:5], validation[:5]
    elif (len(train), len(validation)) != (800, 100):
        raise ValueError("Expected 800 D0 train and 100 D0 validation demonstrations")
    rule = yaml.safe_load(args.protocol.read_text())["predictor_selection"]
    with h5py.File(args.cache) as source:
        data = {
            "train": examples(source, train, stats),
            "validation": examples(source, validation, stats, rule),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    save_torch(
        args.output / "arrays.pt",
        {
            key: tuple(torch.from_numpy(a) for a in arrays)
            for key, arrays in data.items()
        },
    )
    write_json(
        args.output / "data.json",
        {
            "stats": stats,
            "cache_sha256": cache_hash,
            "manifest_sha256": file_sha256(args.manifest),
            "normalizer_sha256": file_sha256(args.normalizer),
            "protocol_sha256": file_sha256(args.protocol),
            "arrays_sha256": file_sha256(args.output / "arrays.pt"),
            "smoke": args.smoke,
            "groups": {k: int(len(np.unique(a[3]))) for k, a in data.items()},
            "windows": {k: len(a[0]) for k, a in data.items()},
        },
    )


def rotation_axes(first_two):
    first = F.normalize(first_two[:, :3], dim=-1)
    second = first_two[:, 3:] - (first * first_two[:, 3:]).sum(1, keepdim=True) * first
    second = F.normalize(second, dim=-1)
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)


@torch.no_grad()
def diagnostics(model, arrays, scale):
    state, context, target, groups = arrays
    pred = torch.cat(
        [model(s, c)[0] for s, c in zip(state.split(512), context.split(512))]
    )
    difference = 100 * scale * (pred[:, :3] - target[:, :3])
    similarity = (rotation_axes(pred[:, 3:]) * rotation_axes(target[:, 3:])).sum((1, 2))
    degrees = ((similarity - 1) / 2).clamp(-1, 1).acos().rad2deg()
    error = torch.stack(
        (difference[:, :2].norm(dim=1), difference[:, 2].abs(), degrees), 1
    )
    if not torch.isfinite(error).all():
        raise FloatingPointError("Nonfinite validation errors")
    xy, height, orientation = (
        torch.stack([error[groups == i].mean(0) for i in groups.unique()])
        .mean(0)
        .tolist()
    )
    return {"xy_cm": xy, "height_cm": height, "rotation_deg": orientation}


def train(args):
    import json

    data_path = args.data / "data.json"
    data = json.loads(data_path.read_text())
    identity = {
        "data_sha256": file_sha256(data_path),
        "source_sha256": file_sha256(__file__),
        "mode": args.mode,
        "seed": args.seed,
        "smoke": args.smoke,
    }
    if (
        data["smoke"] != args.smoke
        or file_sha256(args.data / "arrays.pt") != data["arrays_sha256"]
    ):
        raise ValueError("Prepared arrays do not match this run")
    setup(args.seed, 2)
    device = torch.device(args.device)
    tensors = torch.load(args.data / "arrays.pt", weights_only=True)
    state, context, target, groups = tensors["train"]
    state, context, target = (a.to(device) for a in (state, context, target))
    validation = tuple(a.to(device) for a in tensors["validation"])
    model = GeometryPredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    args.output.mkdir(parents=True, exist_ok=True)
    progress = args.output / "last.pt"
    best_path = args.output / "best.pt"
    first, best, history = 1, float("inf"), []
    if progress.exists():
        saved = torch.load(progress, map_location=device, weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Cannot resume with changed data, code, seed or model")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first, history = saved["epoch"] + 1, saved["history"]
        if best_path.exists():
            best = torch.load(best_path, weights_only=True, map_location="cpu")[
                "validation"
            ]["xy_cm"]
    epochs = 1 if args.smoke else EPOCHS
    for epoch in range(first, epochs + 1):
        model.train()
        random = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
        permutation = random.permutation(len(state))
        losses = []
        for indices in np.array_split(
            permutation, (len(permutation) + BATCH - 1) // BATCH
        ):
            batch = torch.as_tensor(indices, device=device)
            pose, pooled, relation = model(state[batch], context[batch])
            training_target = target[batch]
            position = F.mse_loss(pose[:, :3], training_target[:, :3])
            orientation = F.mse_loss(pose[:, 3:], training_target[:, 3:])
            loss = position + 0.1 * orientation
            regularizer = loss.new_zeros(())
            if args.mode != "geometry_only":
                # One window per represented demonstration. Adjacent windows within
                # one trajectory cannot supply multiple members of the SVReg batch.
                _, unique = np.unique(groups[indices].numpy(), return_index=True)
                if len(unique) >= 2:
                    z = pooled if args.mode == "global_svreg" else relation
                    direction = F.normalize(
                        torch.as_tensor(
                            random.standard_normal((128, WIDTH), dtype=np.float32),
                            device=device,
                        ),
                        dim=1,
                    )
                    regularizer = variance_floor(
                        z[torch.as_tensor(unique, device=device)], direction
                    )
                    loss = loss + REG_WEIGHT * regularizer
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite geometry training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(torch.stack((position, orientation, regularizer)).detach())
            if args.smoke and len(losses) == 2:
                break
        model.eval()
        validation_metrics = diagnostics(
            model, validation, data["stats"]["position_scale"]
        )
        pos, ori, reg = torch.stack(losses).mean(0).tolist()
        result = {
            "epoch": epoch,
            "validation": validation_metrics,
            "position_loss": pos,
            "orientation_loss": ori,
            "svreg_loss": reg,
        }
        history.append(result)
        checkpoint = {
            "identity": identity,
            "model": model.state_dict(),
            "stats": data["stats"],
            **result,
        }
        if (args.smoke or epoch >= 11) and validation_metrics["xy_cm"] < best:
            best = validation_metrics["xy_cm"]
            save_torch(best_path, checkpoint)
        save_torch(
            progress,
            {**checkpoint, "history": history, "optimizer": optimizer.state_dict()},
        )
        print(args.mode, args.seed, result, flush=True)
    best_result = torch.load(best_path, weights_only=True, map_location="cpu")
    write_json(
        args.output / "metrics.json",
        {
            "identity": identity,
            "epochs": epochs,
            "best_epoch": best_result["epoch"],
            "validation": best_result["validation"],
            "best_sha256": file_sha256(best_path),
            "history": history,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pre = commands.add_parser("prepare")
    for name in ("cache", "manifest", "normalizer", "protocol"):
        pre.add_argument(f"--{name}", type=Path, required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--mode", choices=MODES, required=True)
    fit.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fit.add_argument("--device", default="cuda")
    for command in (pre, fit):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (prepare if args.command == "prepare" else train)(args)


if __name__ == "__main__":
    main()
