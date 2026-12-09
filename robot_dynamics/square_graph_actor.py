"""Graph imitation of phase-dependent Cartesian action chunks on Square D1."""

import torch
from torch import nn
from torch.nn import functional as F


BASE, EEF, TABLE, NUT, PEG = 0, 12, 13, 14, 15
NODES, FIELDS = 16, 14
HISTORY, CHUNK = 6, 4
PHASES = 3
ARMS = ("delta", "absolute", "absolute_edge_svreg")
SEEDS = (101, 102, 103, 104, 105)


def topology():
    directed = []
    for relation, pairs in enumerate(
        (
            [(i, i + 1) for i in range(9)] + [(9, i) for i in (10, 11, EEF)],
            [(i, obj) for i in (9, 10, 11, EEF) for obj in (NUT, PEG)],
            [(NUT, PEG)],
            [(TABLE, NUT), (TABLE, PEG)],
        )
    ):
        for a, b in pairs:
            directed.extend(((a, b, relation), (b, a, relation)))
    return torch.tensor(directed).T


def rotations(six):
    """Recover rotation matrices from their first two columns."""
    first = F.normalize(six[..., :3], dim=-1)
    second = six[..., 3:] - (first * six[..., 3:]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1)
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)


class GraphActor(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown action model {arm}")
        self.arm = arm
        self.pose_width = 6 if arm == "delta" else 9
        width = 64
        src, dst, relation = topology()
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("relation", F.one_hot(relation, 4).float())
        self.register_buffer(
            "degree", torch.bincount(dst, minlength=NODES).clamp_min(1)
        )
        self.node_types = nn.Embedding(NODES, 8)
        self.node = nn.Sequential(
            nn.Linear(28, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.history = nn.GRU(width, width, batch_first=True)
        self.messages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * width + 14, width), nn.SiLU(), nn.Linear(width, width)
                )
                for _ in range(2)
            ]
        )
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * width, width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                    nn.LayerNorm(width),
                )
                for _ in range(2)
            ]
        )
        self.nut_peg = nn.Sequential(
            nn.Linear(2 * width + 12, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.context = nn.Sequential(
            nn.Linear(5 * width + 1, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
        )
        self.phase = nn.Linear(192, PHASES)
        self.actions = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(192, 192),
                    nn.SiLU(),
                    nn.Linear(192, CHUNK * (self.pose_width + 1)),
                )
                for _ in range(PHASES)
            ]
        )

    def forward(self, graph, starting_height):
        batch, time, nodes, _ = graph.shape
        pos = graph[..., :3]
        peg = pos[:, :, PEG : PEG + 1]
        base = pos[:, :, BASE : BASE + 1]
        diff = torch.diff(pos, dim=1, prepend=pos[:, :1])
        features = torch.cat(
            (
                4 * (pos - base),
                8 * (pos - peg),
                graph[..., 3:12],
                20 * graph[..., 12:14],
                20 * diff,
                self.node_types.weight.expand(batch, time, -1, -1),
            ),
            -1,
        )
        encoded = self.node(features).transpose(1, 2).reshape(batch * nodes, time, -1)
        _, memory = self.history(encoded)
        h = memory[-1].reshape(batch, nodes, -1)
        pos = pos[:, -1]
        rot = graph[:, -1, :, 3:12].reshape(batch, nodes, 3, 3)
        distance = 8 * (pos[:, self.src] - pos[:, self.dst])
        relative = (rot[:, self.dst].transpose(-2, -1) @ rot[:, self.src]).flatten(-2)
        edge = torch.cat(
            (
                distance,
                relative[:, :, :6],
                distance.norm(dim=-1, keepdim=True),
                self.relation.expand(batch, -1, -1),
            ),
            -1,
        )
        for message, update in zip(self.messages, self.updates):
            msg = message(torch.cat((h[:, self.src], h[:, self.dst], edge), -1))
            incoming = (
                torch.zeros_like(h).index_add(1, self.dst, msg)
                / self.degree[None, :, None]
            )
            h = h + update(torch.cat((h, incoming), -1))
        nut_local = (
            rot[:, PEG].transpose(-2, -1) @ (pos[:, NUT] - pos[:, PEG])[..., None]
        ).squeeze(-1)
        orientation = (rot[:, PEG].transpose(-2, -1) @ rot[:, NUT]).flatten(-2)
        relation = self.nut_peg(
            torch.cat((h[:, NUT], h[:, PEG], 8 * nut_local, orientation), -1)
        )
        lift = (pos[:, NUT, 2] - starting_height)[:, None] * 10
        context = self.context(
            torch.cat((h[:, EEF], h[:, NUT], h[:, PEG], h.mean(1), relation, lift), -1)
        )
        plans = torch.stack([expert(context) for expert in self.actions], 1)
        return (
            plans.reshape(batch, PHASES, CHUNK, self.pose_width + 1),
            self.phase(context),
            relation,
        )


def phase_variance(relation, phase, trajectory_weight, directions):
    """Apply the floor within a task phase and across distinct demonstrations."""
    projected = relation @ directions.T
    weights = F.one_hot(phase, PHASES).to(projected.dtype) * trajectory_weight[:, None]
    count = weights.sum(0, keepdim=True).T
    mean = weights.T @ projected / count.clamp_min(1)
    var = (
        weights.T @ projected.square() / count.clamp_min(1) - mean.square()
    ).clamp_min(0)
    floor = (0.25 - (var + 1e-5).sqrt()).clamp_min(0).square().mean(1)
    qualified = (count[:, 0] >= 8).to(floor.dtype)
    return (floor * qualified).sum() / qualified.sum().clamp_min(1)
