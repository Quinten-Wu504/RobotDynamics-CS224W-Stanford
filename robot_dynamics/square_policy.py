"""Matched Square behavior cloning models with deterministic or flow action chunks."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from robot_dynamics.equivariant_models import canonical_inputs
from robot_dynamics.graph_models import SceneGraphPredictor, scene_nodes
from robot_dynamics.learning_data import encode_sample
from robot_dynamics.windows import FIXTURE_FIELDS, HISTORY_FIELDS, read_episode


MODELS = ("flat_mse", "graph_mse", "flat_flow", "graph_flow")


def observed_input(history, fixtures, stats):
    # Reuse the audited physical packing with zero action and horizon channels.
    sample = {
        "history": history,
        "fixtures": fixtures,
        "actions": np.zeros((1, 7)),
        "target_delta": np.zeros((2, 3)),
    }
    state, context, _ = encode_sample(sample, stats, 1)
    context[48:] = 0.0
    return state, context


def action_frame(actions, rotation):
    return torch.cat(
        [actions[..., :3] @ rotation, actions[..., 3:6] @ rotation, actions[..., 6:]],
        dim=-1,
    )


def policy_arrays(cache, ids, stats, history, chunk):
    states, contexts, targets = [], [], []
    for name in ids:
        ep = read_episode(cache[name])
        fixtures = {k: ep[k] for k in FIXTURE_FIELDS}
        for anchor in range(history - 1, len(ep["time"]) - chunk):
            past = {k: ep[k][anchor - history + 1 : anchor + 1] for k in HISTORY_FIELDS}
            state, context = observed_input(past, fixtures, stats)
            states.append(state)
            contexts.append(context)
            targets.append(ep["actions"][anchor : anchor + chunk])
    state, context = (torch.from_numpy(np.stack(x)) for x in (states, contexts))
    state, context, frame = canonical_inputs(state, context)
    target = action_frame(torch.tensor(np.asarray(targets), dtype=torch.float32), frame)
    return state, context, target


class SquarePolicy(nn.Module):
    def __init__(self, model, chunk):
        super().__init__()
        if model not in MODELS:
            raise ValueError(model)
        self.graph = model.startswith("graph_")
        self.flow = model.endswith("_flow")
        self.chunk = chunk
        if self.graph:
            self.encoder = SceneGraphPredictor("temporal_gnn")
            del self.encoder.head
        else:
            self.encoder = nn.GRU(4 * 52, 64, batch_first=True)
            self.readout = nn.Linear(64, 256)
        self.head = nn.Sequential(
            nn.Linear(256 + (7 * chunk + 1 if self.flow else 0), 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 7 * chunk),
        )

    def encode(self, state, context):
        nodes = scene_nodes(state, context)
        if self.graph:
            return self.encoder.encode_graph(nodes, context)[0].flatten(1)
        _, hidden = self.encoder(nodes.flatten(2))
        return self.readout(hidden[-1])

    def velocity(self, obs, chunk, time):
        return self.head(torch.cat([obs, chunk.flatten(1), time], dim=-1)).reshape_as(
            chunk
        )

    def loss(self, state, context, target, rng):
        obs = self.encode(state, context)
        if not self.flow:
            return F.mse_loss(self.head(obs).reshape_as(target), target)
        noise = torch.randn(target.shape, generator=rng, device=target.device)
        time = torch.rand((len(obs), 1), generator=rng, device=target.device)
        action = torch.lerp(noise, target, time[:, :, None])
        return F.mse_loss(self.velocity(obs, action, time), target - noise)

    @torch.no_grad()
    def sample(self, state, context, flow_steps, rng):
        obs = self.encode(state, context)
        if not self.flow:
            return self.head(obs).reshape(-1, self.chunk, 7)
        chunk = torch.randn((len(obs), self.chunk, 7), device=obs.device, generator=rng)
        for i in range(flow_steps):
            time = obs.new_full((len(obs), 1), i / flow_steps)
            chunk += self.velocity(obs, chunk, time) / flow_steps
        return chunk
