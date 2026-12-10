"""Build the self-contained CS224W final-project Colab notebook.

The notebook embeds verified records from the completed runs, then recomputes
every published table and figure. Model and training cells stay compact enough
for teaching while preserving the operations that determine the experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import nbformat as nbf


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTPUT = HERE / "colab" / "Robot_Scene_Graphs_for_Assembly.ipynb"


def source(text: str) -> str:
    return textwrap.dedent(text).strip() + "\n"


def load_records() -> dict:
    forecast = json.loads(
        (REPO / "reports/square_forecast/results/analysis/analysis.json").read_text()
    )
    formal = json.loads((REPO / "reports/square_bc/formal_summary.json").read_text())
    shared = json.loads(
        (REPO / "reports/square_bc/shared_pool_summary.json").read_text()
    )

    allowed_models = {
        "history_mlp",
        "gru",
        "temporal_gnn",
        "temporal_no_messages",
    }
    forecast_rows = []
    for row in forecast["summary"]:
        if row["model"] not in allowed_models or row["method"] != "supervised":
            continue
        for seed, value in zip(row["seeds"], row["seed_means_cm"]):
            forecast_rows.append(
                {
                    "split": row["split"],
                    "train_episodes": row["train_episodes"],
                    "model": row["model"],
                    "seed": seed,
                    "mean_error_cm": value,
                }
            )

    policy_labels = {
        "bc_rnn": "BC-RNN",
        "flat_gru": "Flat GRU + BC",
        "history_mlp": "History MLP + BC",
        "temporal_bc": "Temporal GNN + BC",
    }
    bc_rows = []
    for key, label in policy_labels.items():
        values = formal["policies"][key]["per_seed_success_pct"]
        for seed, value in zip(formal["training_seeds"], values):
            bc_rows.append(
                {
                    "policy_key": key,
                    "policy": label,
                    "seed": seed,
                    "success_pct": value,
                }
            )

    reranking_rows = []
    pools = {
        "Shared BC scenes": (
            shared["policies"]["temporal_bc"]["per_seed_successes"],
            shared["policies"]["rerank"]["per_seed_successes"],
        ),
        "Independent scenes": (
            formal["policies"]["pure"]["per_seed_success_pct"],
            formal["policies"]["rerank"]["per_seed_success_pct"],
        ),
    }
    for pool, (pure, reranked) in pools.items():
        for seed, first, second in zip(formal["training_seeds"], pure, reranked):
            reranking_rows.extend(
                [
                    {
                        "pool": pool,
                        "seed": seed,
                        "controller": "Pure Temporal GNN + BC",
                        "success_pct": first,
                    },
                    {
                        "pool": pool,
                        "seed": seed,
                        "controller": "BC + forecast reranking",
                        "success_pct": second,
                    },
                ]
            )

    shared_pair = next(
        item
        for item in shared["paired"]
        if item["difference"] == "rerank minus temporal_bc"
    )
    independent_pair = formal["paired_reranking"]
    reranking_summary = [
        {
            "pool": "Shared BC scenes",
            "mean_difference_pp": shared_pair["mean_difference_pp"],
            "ci95_low_pp": shared_pair["exploratory_ci95_pp"][0],
            "ci95_high_pp": shared_pair["exploratory_ci95_pp"][1],
            "rescues": shared["rescues"],
            "regressions": shared["regressions"],
        },
        {
            "pool": "Independent scenes",
            "mean_difference_pp": independent_pair["mean_difference_pp"],
            "ci95_low_pp": independent_pair["exploratory_ci95_pp"][0],
            "ci95_high_pp": independent_pair["exploratory_ci95_pp"][1],
            "rescues": independent_pair["rescues"],
            "regressions": independent_pair["regressions"],
        },
    ]

    provenance = {
        "forecast_matrix_sha256": forecast["matrix_sha256"],
        "forecast_selection_seal_sha256": forecast["selection_seal_sha256"],
        "bc_manifest_sha256": formal["manifest_sha256"],
        "bc_evaluator_sha256": formal["evaluator_sha256"],
        "shared_pool_manifest_sha256": shared["shared_pool_manifest_sha256"],
        "training_seeds": formal["training_seeds"],
    }
    return {
        "forecast": forecast_rows,
        "bc": bc_rows,
        "reranking": reranking_rows,
        "reranking_summary": reranking_summary,
        "provenance": provenance,
    }


def code_cell(code: str, cell_id: str):
    cell = nbf.v4.new_code_cell(source(code))
    cell["id"] = cell_id
    return cell


def markdown_cell(markdown: str, cell_id: str):
    cell = nbf.v4.new_markdown_cell(source(markdown))
    cell["id"] = cell_id
    return cell


def build_notebook(records: dict):
    # A single-line JSON literal keeps indentation stable inside the generated cell.
    embedded = json.dumps(records, separators=(",", ":"), sort_keys=True)
    cells = [
        markdown_cell(
            """
            # Can scene graphs help a robot choose its next move?

            **By Harish Balasubramaniam, Jinxuan Wu, and Austin Bond as part of the Stanford CS224W course project.**

            This companion notebook contains the data packing, both graph models,
            matched baselines, training and evaluation functions, candidate-action
            reranking, and the plotting pipeline used by the Blog. A quick CPU run
            checks every core code path. The completed per-seed records are embedded
            so that every published table and figure can be regenerated in
            `cs224w_final_artifacts/` without automatically launching the 80 full
            training runs and thousands of simulator rollouts.
            """,
            "title-and-scope",
        ),
        markdown_cell(
            """
            <div style="color:#b42318;">
              <p style="display:inline-block; margin:0 0 14px; padding:7px 12px; border:2px solid #b42318; border-radius:8px; background:#fff1f0; font-weight:700;">This section may need to be rewritten by Harish.</p>
              <p style="margin:0 0 8px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase;">The short answer</p>
              <h2 style="margin-top:0; color:#b42318;">Relations help prediction. Better prediction does not automatically make a better controller.</h2>
              <p>A robot assembling a square nut must reason about several moving relationships at once. The gripper must approach the nut, lift it above the table, align it with a peg, and insert it. A scene graph represents these relationships directly. We ask three connected questions:</p>
              <ol>
                <li>Does graph message passing improve action-conditioned motion forecasts?</li>
                <li>Does a temporal scene graph make a useful behavior-cloning policy?</li>
                <li>Can the best forecast improve that policy by reranking its next action?</li>
              </ol>
              <p>Across five training seeds, our Temporal GNN gives the lowest forecast error at every tested data size on both the training distribution and a shifted distribution. The same idea also produces a strong behavior-cloning policy. Yet forecast-based action reranking gives only small gains, and both paired uncertainty intervals include zero. The useful lesson is not that graphs solve control by themselves. It is that prediction quality, policy quality, and closed-loop decision quality must be measured separately.</p>
            </div>
            """,
            "short-answer",
        ),
        markdown_cell(
            """
            ## 0. Environment and outputs

            Colab already includes PyTorch, NumPy, pandas, and Matplotlib. The first
            cell installs PyTorch Geometric only when it is missing. We use PyG's
            `Data` and `Batch` objects to replicate a topology across independent
            samples and frames. Message aggregation stays in ordinary PyTorch so the
            example does not require optional scatter extensions.
            """,
            "environment-note",
        ),
        code_cell(
            """
            from pathlib import Path
            import hashlib
            import importlib.util
            import json
            import shutil
            import subprocess
            import sys
            import time

            try:
                import torch as _torch_probe
                if not hasattr(_torch_probe, "__version__"):
                    raise ImportError("incomplete torch namespace")
            except ImportError:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch"])
                sys.modules.pop("torch", None)
            if importlib.util.find_spec("torch_geometric") is None:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", "-q", "torch-geometric==2.6.1"
                ])

            import matplotlib.pyplot as plt
            from matplotlib.ticker import PercentFormatter
            import numpy as np
            import pandas as pd
            import torch
            from torch import nn
            from torch import distributions as D
            from torch.nn import functional as F
            from torch.utils.data import DataLoader, TensorDataset
            from torch_geometric.data import Batch, Data
            from IPython.display import display

            OUTPUT_DIR = Path("cs224w_final_artifacts")
            OUTPUT_DIR.mkdir(exist_ok=True)
            SEEDS = [101, 102, 103, 104, 105]
            torch.manual_seed(224)
            np.random.seed(224)
            torch.set_num_threads(2)
            print("PyTorch:", torch.__version__)
            print("Outputs:", OUTPUT_DIR)
            """,
            "environment-setup",
        ),
        markdown_cell(
            """
            ## 1. From a trajectory to an action-conditioned forecast

            The forecast model sees four normalized frames. Each frame contains the
            end-effector and nut poses, gripper state, joint state, and three useful
            relative-position vectors. The context contains static fixture geometry,
            up to ten future actions, and a one-hot horizon code for 1, 5, or 10
            control steps. The target is the future displacement of the end effector
            and nut. At 20 Hz, the three horizons are 0.05, 0.25, and 0.50 seconds.

            The following functions are the core of the preprocessing path. Position
            normalization is shared between input positions and target displacements;
            rotations and actions are left in their native representation.
            """,
            "forecast-data-note",
        ),
        code_cell(
            """
            HISTORY_FIELDS = (
                "eef_position", "nut_position", "eef_rotation", "nut_rotation",
                "gripper_qpos", "robot_joint_qpos",
            )
            FIXTURE_FIELDS = (
                "peg1/position", "peg1/rotation", "peg1/geom_position",
                "peg1/geom_rotation", "peg1/half_size", "table/surface_position",
                "table/normal", "table/geom_position", "table/geom_rotation",
                "table/half_size",
            )

            def normalize_sample(sample, statistics):
                # Normalize one causal trajectory window without crossing an episode.
                center = np.asarray(statistics["position_center"])
                scale = float(statistics["position_scale"])
                result = {**sample, "history": {}, "fixtures": {}}
                for name, values in sample["history"].items():
                    values = np.asarray(values)
                    if name.endswith("_position"):
                        values = (values - center) / scale
                    elif name in statistics.get("scalar_fields", {}):
                        stat = statistics["scalar_fields"][name]
                        values = (values - stat["mean"]) / stat["scale"]
                    result["history"][name] = values.astype(np.float32)
                for name, values in sample["fixtures"].items():
                    values = np.asarray(values)
                    if name.endswith("position"):
                        values = (values - center) / scale
                    elif name.endswith("half_size"):
                        values = values / scale
                    result["fixtures"][name] = values.astype(np.float32)
                result["actions"] = np.asarray(sample["actions"], dtype=np.float32)
                result["target_delta"] = (
                    np.asarray(sample["target_delta"], dtype=np.float32) / scale
                )
                return result

            def encode_forecast_sample(sample, statistics, horizon, horizons=(1, 5, 10)):
                # Pack one normalized four-frame window into the experiment tensors.
                normalized = normalize_sample(sample, statistics)
                history = normalized["history"]
                relative = [
                    history["nut_position"] - history["eef_position"],
                    normalized["fixtures"]["peg1/position"] - history["nut_position"],
                    normalized["fixtures"]["peg1/position"] - history["eef_position"],
                ]
                state = np.concatenate(
                    [history[name].reshape(len(history[name]), -1) for name in HISTORY_FIELDS]
                    + relative,
                    axis=-1,
                )
                padded_actions = np.zeros((max(horizons), 7), dtype=np.float32)
                padded_actions[:horizon] = normalized["actions"]
                horizon_code = np.asarray([horizon == value for value in horizons], dtype=np.float32)
                context = np.concatenate(
                    [normalized["fixtures"][name].ravel() for name in FIXTURE_FIELDS]
                    + [padded_actions.ravel(), horizon_code]
                )
                return (
                    state.astype(np.float32),
                    context.astype(np.float32),
                    normalized["target_delta"].ravel().astype(np.float32),
                )
            """,
            "forecast-preprocessing",
        ),
        markdown_cell(
            r"""
            ## 2. Four-node temporal scene graph

            The forecast graph has four nodes: end effector, nut, peg, and table.
            Every node pair exchanges messages in both directions except the static
            peg-table pair. This gives ten directed edges, including a direct
            end-effector-peg connection. PyG offsets node indices when batching
            graphs, preventing messages from crossing between samples.

            The same four-node graph is constructed for four consecutive observations,
            from t-3 through the current step t. At 20 Hz, the frames are 0.05 seconds
            apart and cover 0.15 seconds from the first observation to the current one.
            After message passing at each frame, a shared GRU reads the four embeddings
            for each node, allowing the model to infer recent motion from changes in
            pose. The proposed future actions and prediction horizon are supplied
            alongside this history. The messages-off ablation keeps the same graph
            layers and parameters but multiplies incoming messages by zero.
            """,
            "forecast-graph-note",
        ),
        markdown_cell(
            r"""
            ### Action-conditioned forecast: equations and dimensions

            The model has four stages. We use $\tau$ for an observed-frame time and
            $H$ for the future prediction horizon so that recent history and the
            prediction target remain distinct.

            #### 1. Condition every node on the proposed future actions

            \[
            c_H = \operatorname{vec}(a_t,\ldots,a_{t+H-1},\text{zero padding})
            \;\Vert\; e_H \in \mathbb{R}^{73},
            \qquad H\in\{1,5,10\},
            \]
            \[
            h_{v,\tau}^{(0)} =
            \operatorname{Encoder}(x_{v,\tau}\Vert c_H)\in\mathbb{R}^{64}.
            \]

            Here $a_j\in\mathbb{R}^{7}$ is one robot action. Ten reserved action
            slots contribute $10\times7=70$ values, and the three-dimensional one-hot
            vector $e_H$ identifies the horizon. Thus $c_H\in\mathbb{R}^{73}$.
            The index $\tau\in\{t-3,t-2,t-1,t\}$ selects one of the four observed
            frames, while $v$ selects the end-effector, nut, peg, or table node.
            Each node vector $x_{v,\tau}\in\mathbb{R}^{52}$ contains normalized state
            or fixture geometry and a node-type indicator. The shared encoder maps
            $52+73$ inputs to 64 features.

            #### 2. Exchange spatial messages

            \[
            m_{u\rightarrow v,\tau}^{(\ell)} =
            \operatorname{MLP}_{\mathrm{msg}}\!\left(
            h_{u,\tau}^{(\ell-1)}\Vert h_{v,\tau}^{(\ell-1)}
            \Vert(p_{u,\tau}-p_{v,\tau})\right)\in\mathbb{R}^{64},
            \]
            \[
            \bar m_{v,\tau}^{(\ell)} =
            \frac{1}{|N(v)|}\sum_{u\in N(v)}m_{u\rightarrow v,\tau}^{(\ell)},
            \]
            \[
            h_{v,\tau}^{(\ell)} = h_{v,\tau}^{(\ell-1)} +
            \operatorname{MLP}_{\mathrm{upd}}\!\left(
            h_{v,\tau}^{(\ell-1)}\Vert\bar m_{v,\tau}^{(\ell)}\right)
            \in\mathbb{R}^{64},\qquad \ell\in\{1,2\}.
            \]

            The source node is $u$, the destination node is $v$, and $N(v)$ is the
            set of nodes with directed edges into $v$. The normalized relative
            position $p_{u,\tau}-p_{v,\tau}\in\mathbb{R}^{3}$ describes their current
            geometry. Mean aggregation keeps the message scale comparable across
            node degrees, and the residual update preserves the previous feature.
            The same message and update networks are reused in both rounds.

            #### 3. Track each node through the four observed frames

            \[
            q_{v,\tau}=\operatorname{GRU}
            (h_{v,\tau}^{(2)},q_{v,\tau-1})\in\mathbb{R}^{64},
            \qquad s_v=q_{v,t}\in\mathbb{R}^{64}.
            \]

            The memory $q_{v,\tau}$ is updated separately for each node, although all
            nodes share the same GRU weights. The four frames are 0.05 seconds apart
            at 20 Hz and span 0.15 seconds from the first observation to the current
            one. The final memory $s_v$ therefore summarizes recent node motion after
            two spatial message-passing rounds per frame.

            #### 4. Predict displacement and optimize mean squared error

            \[
            \hat y_v^{(H)}=\operatorname{Head}(s_v\Vert c_H)\in\mathbb{R}^{3},
            \qquad v\in\{\mathrm{EEF},\mathrm{nut}\},
            \]
            \[
            \hat y^{(H)}=\hat y_{\mathrm{EEF}}^{(H)}\Vert
            \hat y_{\mathrm{nut}}^{(H)}\in\mathbb{R}^{6},
            \]
            \[
            \mathcal{L}_{\mathrm{MSE}}=
            \frac{1}{6B}\sum_{i=1}^{B}\sum_{j=1}^{6}
            \left(\hat y_{i,j}^{(H)}-y_{i,j}^{(H)}\right)^2.
            \]

            The shared head maps $64+73$ inputs through two 192-dimensional hidden
            layers to a 3D displacement. The implementation evaluates this head for
            all four nodes and retains the end-effector and nut predictions. $B$ is
            the batch size, $j$ indexes the six target coordinates, and the target is
            a normalized displacement. Evaluation converts the resulting position
            error back to centimeters.
            """,
            "forecast-equations",
        ),
        code_cell(
            """
            FORECAST_MODELS = (
                "history_mlp", "gru", "temporal_gnn", "temporal_no_messages"
            )

            def scene_nodes(state, context):
                # Map the normalized 42D history into eef, nut, peg, and table nodes.
                batch, steps, _ = state.shape
                nodes = state.new_zeros(batch, steps, 4, 52)
                nodes[:, :, 0, :3] = state[:, :, :3]
                nodes[:, :, 1, :3] = state[:, :, 3:6]
                nodes[:, :, 0, 3:12] = state[:, :, 6:15]
                nodes[:, :, 1, 3:12] = state[:, :, 15:24]
                nodes[:, :, 0, 30:39] = state[:, :, 24:33]
                nodes[:, :, 0, 43:46] = state[:, :, 33:36]
                nodes[:, :, 0, 49:52] = state[:, :, 39:42]
                nodes[:, :, 1, 46:49] = state[:, :, 36:39]
                nodes[:, :, 2, :27] = context[:, None, :27]
                nodes[:, :, 3, :3] = context[:, None, 27:30]
                nodes[:, :, 3, 27:30] = context[:, None, 30:33]
                nodes[:, :, 3, 12:27] = context[:, None, 33:48]
                nodes[:, :, :, 39:43] = torch.eye(4, device=state.device)
                return nodes

            def scene_edges():
                # Ten directed edges; omit the static peg-table relation.
                return torch.tensor(
                    [(i, j) for i in range(4) for j in range(4)
                     if i != j and {i, j} != {2, 3}],
                    dtype=torch.long,
                ).T.contiguous()

            def batched_topology(edge_index, count):
                graph = Data(num_nodes=4, edge_index=edge_index)
                return Batch.from_data_list([graph] * count)

            def mlp(input_dim, width, output_dim):
                return nn.Sequential(
                    nn.Linear(input_dim, width), nn.ReLU(), nn.Linear(width, output_dim)
                )

            class SceneGraphPredictor(nn.Module):
                # Two spatial rounds, a node-wise GRU, and per-node displacement heads.
                def __init__(self, messages=True):
                    super().__init__()
                    self.messages_enabled = messages
                    self.register_buffer("edges", scene_edges())
                    self.encoder = mlp(52 + 73, 64, 64)
                    self.message = mlp(64 * 2 + 3, 64, 64)
                    self.update = mlp(128, 64, 64)
                    self.recurrent = nn.GRU(64, 64, batch_first=True)
                    self.head = nn.Sequential(
                        nn.Linear(64 + 73, 192), nn.ReLU(),
                        nn.Linear(192, 192), nn.ReLU(), nn.Linear(192, 3),
                    )

                def forward(self, state, context):
                    nodes = scene_nodes(state, context)
                    batch, steps, node_count, _ = nodes.shape
                    actions = context[:, 48:]
                    encoded = self.encoder(torch.cat([
                        nodes,
                        actions[:, None, None].expand(batch, steps, node_count, -1),
                    ], dim=-1))
                    hidden = encoded.reshape(-1, 64)
                    positions = nodes[..., :3].reshape(-1, 3)
                    topology = batched_topology(self.edges, batch * steps)
                    src, dst = topology.edge_index
                    degree = torch.bincount(dst, minlength=len(hidden)).clamp_min(1)
                    degree = degree.to(hidden.dtype)[:, None]
                    for _ in range(2):
                        message = self.message(torch.cat([
                            hidden[src], hidden[dst], positions[src] - positions[dst]
                        ], dim=-1))
                        message = message * float(self.messages_enabled)
                        pooled = torch.zeros_like(hidden).index_add(0, dst, message) / degree
                        hidden = hidden + self.update(torch.cat([hidden, pooled], dim=-1))
                    hidden = hidden.reshape(batch, steps, node_count, 64)
                    _, last = self.recurrent(
                        hidden.permute(0, 2, 1, 3).reshape(batch * node_count, steps, 64)
                    )
                    hidden = last[-1].reshape(batch, node_count, 64)
                    output = self.head(torch.cat([
                        hidden, actions[:, None].expand(batch, node_count, -1)
                    ], dim=-1))
                    return output[:, :2].reshape(batch, 6)
            """,
            "forecast-gnn",
        ),
        markdown_cell(
            """
            ### Vector baselines

            The History MLP receives the same four 42D frames, flattened in time. The
            GRU reads the same frames sequentially. All predictors receive the same
            121D context and predict the same six normalized displacement values.
            """,
            "forecast-baseline-note",
        ),
        code_cell(
            """
            class DynamicsPredictor(nn.Module):
                # Select one matched forecast encoder and a six-value output head.
                def __init__(self, kind, history=4):
                    super().__init__()
                    self.kind = kind
                    if kind == "history_mlp":
                        self.head = nn.Sequential(
                            nn.Linear(history * 42 + 121, 224), nn.ReLU(),
                            nn.Linear(224, 224), nn.ReLU(), nn.Linear(224, 6),
                        )
                    elif kind == "gru":
                        self.recurrent = nn.GRU(42, 96, batch_first=True)
                        self.head = nn.Sequential(
                            nn.Linear(96 + 121, 192), nn.ReLU(),
                            nn.Linear(192, 192), nn.ReLU(), nn.Linear(192, 6),
                        )
                    elif kind in ("temporal_gnn", "temporal_no_messages"):
                        self.graph = SceneGraphPredictor(kind == "temporal_gnn")
                    else:
                        raise ValueError(kind)

                def forward(self, state, context):
                    if hasattr(self, "graph"):
                        return self.graph(state, context)
                    if self.kind == "history_mlp":
                        encoded = state.flatten(1)
                    else:
                        _, hidden = self.recurrent(state)
                        encoded = hidden[-1]
                    return self.head(torch.cat([encoded, context], dim=-1))

            state = torch.randn(3, 4, 42)
            context = torch.randn(3, 121)
            expected_parameters = {
                "history_mlp": 116_710,
                "gru": 120_390,
                "temporal_gnn": 126_339,
                "temporal_no_messages": 126_339,
            }
            for name in FORECAST_MODELS:
                model = DynamicsPredictor(name)
                prediction = model(state, context)
                parameter_count = sum(p.numel() for p in model.parameters())
                assert prediction.shape == (3, 6)
                assert parameter_count == expected_parameters[name]
                print(f"{name:24s} output={tuple(prediction.shape)} parameters={parameter_count:,}")
            """,
            "forecast-baselines",
        ),
        markdown_cell(
            """
            ## 3. Training and episode-balanced evaluation

            The formal runs use mean squared error on normalized position deltas and
            choose checkpoints on D0 validation error. The evaluation first averages
            errors within each episode, then across episodes and training seeds. This
            prevents long demonstrations from dominating the result.

            The small example below is only a software-path check. It creates a
            learnable synthetic relation and runs the same optimizer/loss interface.
            It is not used in the project figures.
            """,
            "training-note",
        ),
        code_cell(
            """
            def train_forecaster(model, loader, epochs=8, learning_rate=1e-3):
                # Train a forecast model and return the mean loss after each epoch.
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
                history = []
                for _ in range(epochs):
                    model.train()
                    losses = []
                    for states, contexts, targets in loader:
                        optimizer.zero_grad()
                        loss = F.mse_loss(model(states, contexts), targets)
                        loss.backward()
                        optimizer.step()
                        losses.append(float(loss.detach()))
                    history.append(float(np.mean(losses)))
                return history

            @torch.no_grad()
            def episode_balanced_error_cm(model, states, contexts, targets, episode_ids, scale):
                # Return the mean of per-episode Euclidean position errors in cm.
                model.eval()
                prediction = model(states, contexts).reshape(-1, 2, 3)
                target = targets.reshape(-1, 2, 3)
                errors = 100 * scale * torch.linalg.vector_norm(prediction - target, dim=-1)
                episode_means = []
                for episode in torch.unique(episode_ids):
                    episode_means.append(errors[episode_ids == episode].mean())
                return float(torch.stack(episode_means).mean())

            generator = torch.Generator().manual_seed(224)
            toy_state = torch.randn(96, 4, 42, generator=generator) * 0.2
            toy_context = torch.randn(96, 121, generator=generator) * 0.2
            toy_target = torch.cat([
                0.25 * toy_state[:, -1, :3] + 0.10 * toy_context[:, :3],
                0.25 * toy_state[:, -1, 3:6] + 0.10 * toy_context[:, 3:6],
            ], dim=1)
            loader = DataLoader(
                TensorDataset(toy_state, toy_context, toy_target),
                batch_size=32, shuffle=True, generator=generator,
            )
            smoke_model = DynamicsPredictor("history_mlp")
            losses = train_forecaster(smoke_model, loader)
            assert np.isfinite(losses).all() and losses[-1] < losses[0]
            print(f"Quick training check: {losses[0]:.5f} -> {losses[-1]:.5f}")
            """,
            "training-smoke",
        ),
        markdown_cell(
            """
            ## 4. A separate 16-node graph for behavior cloning

            The policy graph is intentionally richer than the four-node forecast
            graph. Its 16 nodes are the robot base, eight links, hand, two fingers,
            end-effector site, table, nut, and peg. Each node starts with position,
            a 3x3 rotation matrix, and optional gripper coordinates. Type embeddings
            and role flags distinguish robot parts and scene objects.

            Each directed edge carries relative position, distance, relative
            rotation, and four relation flags. Kinematic edges trace the robot chain
            and its hand branches. Possible-interaction edges connect the hand,
            fingers, and end-effector site to the nut and peg. Assembly compatibility
            marks the nut-peg pair, while support connects the table to both objects.
            Three spatial rounds run at each timestep. A shared 64D GRU then maintains
            a separate state for each node. End-effector, scene-object, and global
            summaries are concatenated and mapped to a five-component Gaussian
            mixture over the 7D action.

            `pack_square_graph_observation` below is the preprocessing boundary used
            for both recorded states and live rollouts: it reads current body and
            site poses plus the two finger-joint coordinates, then returns the
            flattened 16 x 14 tensor consumed by the policy. It never reads rewards,
            success labels, future states, or demonstration actions.
            """,
            "bc-graph-note",
        ),
        markdown_cell(
            r"""
            ### Behavior-cloning policy: equations and dimensions

            The policy has three stages. These equations follow the implementation
            directly and define every pooled feature before the action head.

            #### 1. Maintain one temporal memory per node

            \[
            s_{v,t}=\operatorname{GRU}(h_{v,t}^{(3)},s_{v,t-1}),
            \qquad h_{v,t}^{(3)},s_{v,t}\in\mathbb{R}^{64}.
            \]

            The index $v$ selects one of the 16 nodes, and $t$ is the control
            timestep. $h_{v,t}^{(3)}$ is the node feature after the third spatial
            message-passing layer. Every node keeps a separate state $s_{v,t}$, while
            the GRU parameters are shared across all nodes.

            #### 2. Pool task-level and scene-level context

            \[
            m_t^{\mathrm{obj}}=\tfrac{1}{2}(s_{\mathrm{nut},t}+s_{\mathrm{peg},t}),
            \qquad
            m_t^{\mathrm{all}}=\frac{1}{|V|}\sum_{v\in V}s_{v,t},\quad |V|=16,
            \]
            \[
            z_t=s_{\mathrm{EEF},t}\Vert m_t^{\mathrm{obj}}
            \Vert m_t^{\mathrm{all}}\in\mathbb{R}^{192}.
            \]

            $V$ is the complete node set. The object mean summarizes the nut and peg,
            while the global mean summarizes the articulated robot and task objects.
            Concatenating the 64-dimensional end-effector, object, and global terms
            produces the 192-dimensional policy readout $z_t$.

            #### 3. Produce a five-component distribution over 7D actions

            \[
            r_t=\operatorname{ReLU}(W_rz_t+b_r)\in\mathbb{R}^{128},
            \]
            \[
            \pi(a_t\mid G_{\le t})=
            \sum_{k=1}^{5}\alpha_{t,k}\,
            \mathcal{N}\!\left(a_t;\mu_{t,k},
            \operatorname{diag}(\sigma_{t,k}^{2})\right).
            \]

            Here $G_{\le t}$ is the graph history and $k$ selects one of five mixture
            components. Separate linear heads map $r_t$ to the parameters: softmax
            converts logits into probabilities $\alpha_{t,k}$, tanh bounds the means
            $\mu_{t,k}$, and $\operatorname{softplus}(\cdot)+10^{-4}$ makes the
            standard deviations $\sigma_{t,k}$ positive. Both $a_t$ and each
            $\mu_{t,k},\sigma_{t,k}$ lie in $\mathbb{R}^{7}$: three translation,
            three rotation, and one gripper value. The complete Temporal GNN policy
            contains 143,995 trainable parameters.
            """,
            "bc-equations",
        ),
        code_cell(
            """
            GRAPH_WIDTH = 14

            def square_graph_spec():
                # Return the fixed 16-node Square policy topology and node roles.
                names = ["robot0_base"] + [f"robot0_link{i}" for i in range(8)] + [
                    "robot0_right_hand", "gripper0_leftfinger", "gripper0_rightfinger",
                    "site:gripper0_grip_site", "site:table_top", "SquareNut_main", "peg1",
                ]
                types = [0] + [1] * 8 + [2, 3, 3, 4, 5, 6, 7]
                scene = [14, 15]
                roles = np.zeros((len(names), 3), dtype=np.float32)
                roles[13, 1] = 1
                roles[14, 0] = 1
                roles[15, 2] = 1
                edges = {}

                def add_pair(first, second, relation):
                    for src, dst in ((first, second), (second, first)):
                        edges.setdefault((src, dst), [0] * 4)[relation] = 1

                for index in range(9):
                    add_pair(index, index + 1, 0)
                for index in (10, 11, 12):
                    add_pair(9, index, 0)
                for obj in scene:
                    for robot in (9, 10, 11, 12):
                        add_pair(robot, obj, 1)
                    add_pair(13, obj, 3)
                add_pair(14, 15, 1)
                add_pair(14, 15, 2)
                return {
                    "names": names, "types": types, "roles": roles,
                    "scene": scene, "eef": 12,
                    "edges": [[src, dst, *flags] for (src, dst), flags in sorted(edges.items())],
                }

            def pack_square_graph_observation(body_poses, site_poses, gripper_coordinates):
                '''Pack current simulator poses into the exact 16 x 14 policy input.

                Each pose mapping stores ``(xyz, 3 x 3 rotation)``. Body keys use
                the names in ``square_graph_spec``; site keys omit the ``site:``
                prefix. The two current finger-joint coordinates are written only
                on the end-effector node.
                '''
                spec = square_graph_spec()
                rows = []
                for name in spec["names"]:
                    if name.startswith("site:"):
                        position, rotation = site_poses[name[5:]]
                    else:
                        position, rotation = body_poses[name]
                    rows.append(np.concatenate([
                        np.asarray(position, dtype=np.float32).reshape(3),
                        np.asarray(rotation, dtype=np.float32).reshape(9),
                        np.zeros(2, dtype=np.float32),
                    ]))
                graph = np.asarray(rows, dtype=np.float32)
                graph[spec["eef"], 12:] = np.asarray(
                    gripper_coordinates, dtype=np.float32
                ).reshape(2)
                if not np.isfinite(graph).all():
                    raise ValueError("Non-finite graph observation")
                return graph

            class CartesianGraphCore(nn.Module):
                # Three geometry-aware message rounds with eef/scene/global readout.
                def __init__(self, hidden=64, layers=3, feature_dimension=128):
                    super().__init__()
                    self.spec = square_graph_spec()
                    self.node_count = len(self.spec["names"])
                    edges = torch.tensor(self.spec["edges"])
                    self.register_buffer("src", edges[:, 0].long())
                    self.register_buffer("dst", edges[:, 1].long())
                    self.register_buffer("relations", edges[:, 2:].float())
                    self.register_buffer("types", torch.tensor(self.spec["types"]))
                    self.register_buffer("roles", torch.tensor(self.spec["roles"]).float())
                    degree = torch.bincount(self.dst, minlength=self.node_count).clamp_min(1)
                    self.register_buffer("degree", degree.float())
                    self.type_embedding = nn.Embedding(11, 16)
                    self.node = nn.Sequential(
                        nn.Linear(GRAPH_WIDTH + 16 + 3, hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden),
                    )
                    self.messages = nn.ModuleList([
                        nn.Sequential(
                            nn.Linear(2 * hidden + 17, hidden), nn.ReLU(),
                            nn.Linear(hidden, hidden),
                        ) for _ in range(layers)
                    ])
                    self.updates = nn.ModuleList([
                        nn.Sequential(
                            nn.Linear(2 * hidden, hidden), nn.ReLU(),
                            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
                        ) for _ in range(layers)
                    ])
                    self.readout = nn.Sequential(
                        nn.Linear(3 * hidden, feature_dimension), nn.ReLU()
                    )

                def forward_nodes(self, inputs):
                    values = inputs.reshape(-1, self.node_count, GRAPH_WIDTH)
                    position = values[:, :, :3] - values[:, :1, :3]
                    node_input = torch.cat([
                        position, values[:, :, 3:],
                        self.type_embedding(self.types).expand(len(values), -1, -1),
                        self.roles.expand(len(values), -1, -1),
                    ], dim=-1)
                    hidden = self.node(node_input)
                    delta = position[:, self.src] - position[:, self.dst]
                    rotations = values[:, :, 3:12].reshape(-1, self.node_count, 3, 3)
                    relative_rotation = (
                        rotations[:, self.dst].transpose(-1, -2) @ rotations[:, self.src]
                    ).flatten(-2)
                    edge_input = torch.cat([
                        delta, delta.norm(dim=-1, keepdim=True), relative_rotation,
                        self.relations.expand(len(values), -1, -1),
                    ], dim=-1)
                    for message_layer, update_layer in zip(self.messages, self.updates):
                        messages = message_layer(torch.cat([
                            hidden[:, self.src], hidden[:, self.dst], edge_input
                        ], dim=-1))
                        aggregate = torch.zeros_like(hidden).index_add(1, self.dst, messages)
                        aggregate = aggregate / self.degree[None, :, None]
                        hidden = hidden + update_layer(torch.cat([hidden, aggregate], dim=-1))
                    return hidden

            class NodeTemporalActor(nn.Module):
                # 16-node spatial encoder, shared node GRU, and five-mode GMM action head.
                def __init__(self, action_dim=7, modes=5, minimum_std=1e-4):
                    super().__init__()
                    self.core = CartesianGraphCore()
                    self.temporal = nn.GRU(64, 64, batch_first=True)
                    self.action_dim = action_dim
                    self.modes = modes
                    self.minimum_std = minimum_std
                    self.mean = nn.Linear(128, modes * action_dim)
                    self.scale = nn.Linear(128, modes * action_dim)
                    self.logits = nn.Linear(128, modes)

                def forward(self, graph_history):
                    batch, steps = graph_history.shape[:2]
                    nodes = self.core.forward_nodes(graph_history.flatten(0, 1))
                    nodes = nodes.reshape(batch, steps, self.core.node_count, 64)
                    sequence = nodes.permute(0, 2, 1, 3).reshape(
                        batch * self.core.node_count, steps, 64
                    )
                    sequence, _ = self.temporal(sequence)
                    sequence = sequence.reshape(
                        batch, self.core.node_count, steps, 64
                    ).permute(0, 2, 1, 3)
                    spec = self.core.spec
                    pooled = torch.cat([
                        sequence[:, :, spec["eef"]],
                        sequence[:, :, spec["scene"]].mean(2),
                        sequence.mean(2),
                    ], dim=-1)
                    features = self.core.readout(pooled)
                    shape = (batch, steps, self.modes, self.action_dim)
                    means = self.mean(features).reshape(shape).tanh()
                    scales = F.softplus(self.scale(features).reshape(shape)) + self.minimum_std
                    mixture = D.Categorical(logits=self.logits(features))
                    return D.MixtureSameFamily(
                        mixture, D.Independent(D.Normal(means, scales), 1)
                    )

            def example_graph_history(batch=2, steps=4):
                # Exercise the same pose-packing path used for recorded states.
                generator = torch.Generator().manual_seed(224)
                spec = square_graph_spec()
                identity = np.eye(3, dtype=np.float32)
                body_poses, site_poses = {}, {}
                for index, name in enumerate(spec["names"]):
                    pose = (np.array([0.02 * index, 0.0, 0.01 * index]), identity)
                    if name.startswith("site:"):
                        site_poses[name[5:]] = pose
                    else:
                        body_poses[name] = pose
                template = torch.from_numpy(pack_square_graph_observation(
                    body_poses, site_poses, [0.0, 0.0]
                ))
                values = template[None, None].expand(batch, steps, -1, -1).clone()
                values[..., :3] += (
                    torch.randn(batch, steps, 16, 3, generator=generator) * 0.01
                )
                values[..., spec["eef"], 12:] += (
                    torch.randn(batch, steps, 2, generator=generator) * 0.02
                )
                return values.flatten(2)

            actor = NodeTemporalActor()
            graph_history = example_graph_history()
            action_distribution = actor(graph_history)
            assert action_distribution.sample().shape == (2, 4, 7)
            actor_parameters = sum(p.numel() for p in actor.parameters())
            assert actor_parameters == 143_995
            print("Temporal GNN BC parameters:", f"{actor_parameters:,}")
            """,
            "bc-graph-model",
        ),
        markdown_cell(
            """
            ### Behavior-cloning objective and rollout interface

            Training minimizes the negative log likelihood of each demonstrated
            7D action under the predicted mixture. At evaluation time the actor
            consumes the available history and samples only the distribution at the
            last timestep. The compact check below performs a real gradient update
            through graph messages, the node-wise GRU, pooling, and the GMM head.
            """,
            "bc-objective-note",
        ),
        code_cell(
            """
            def behavior_cloning_nll(actor, graph_history, demonstrated_actions):
                distribution = actor(graph_history)
                return -distribution.log_prob(demonstrated_actions).mean()

            def train_behavior_cloning_batch(
                actor, optimizer, graph_history, demonstrated_actions
            ):
                actor.train()
                optimizer.zero_grad()
                loss = behavior_cloning_nll(
                    actor, graph_history, demonstrated_actions
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite behavior-cloning loss")
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                optimizer.step()
                return float(loss.detach()), float(gradient_norm)

            @torch.no_grad()
            def sample_last_action(actor, graph_history):
                actor.eval()
                return actor(graph_history).sample()[:, -1]

            action_generator = torch.Generator().manual_seed(225)
            demonstrated_actions = torch.tanh(torch.randn(
                graph_history.shape[0], graph_history.shape[1], 7,
                generator=action_generator,
            ) * 0.25)
            bc_optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
            bc_loss, bc_gradient_norm = train_behavior_cloning_batch(
                actor, bc_optimizer, graph_history, demonstrated_actions
            )
            rollout_action = sample_last_action(actor, graph_history)
            assert np.isfinite([bc_loss, bc_gradient_norm]).all()
            assert bc_gradient_norm > 0 and rollout_action.shape == (2, 7)
            print(f"BC check: nll={bc_loss:.4f}, gradient norm={bc_gradient_norm:.4f}")
            print("Last-step rollout action shape:", tuple(rollout_action.shape))
            """,
            "bc-objective",
        ),
        markdown_cell(
            """
            ## 5. Supervised five-step candidate reranking

            The Temporal GNN policy proposes one 7D action. We keep its rotation and
            gripper values and add six translation alternatives: plus or minus 0.08
            on one axis. Each alternative is repeated for five forecast steps. The
            selected D0 predictor estimates the nut displacement, and we choose the
            smallest predicted horizontal nut-peg distance. Only the first action is
            executed before observing and planning again. Reranking is active after a
            stable lift and before alignment; pure behavior cloning acts elsewhere.
            """,
            "reranking-note",
        ),
        code_cell(
            """
            LOOKAHEAD = 5

            def translation_candidates(action, offset=0.08):
                # Return the nominal action first, then +/- x, y, and z translations.
                choices = action.repeat(7, 1)
                for axis in range(3):
                    choices[1 + 2 * axis, axis] += offset
                    choices[2 + 2 * axis, axis] -= offset
                choices[:, :3].clamp_(-1, 1)
                return choices

            @torch.no_grad()
            def rerank_translation(
                nominal_action,
                predictor,
                state_history,
                fixture_context,
                nut_xy,
                peg_xy,
                position_scale,
            ):
                # Score seven actions with the five-step supervised nut forecast.
                candidates = translation_candidates(nominal_action)
                contexts = fixture_context.new_zeros(7, 121)
                contexts[:, :48] = fixture_context
                repeated = candidates[:, None].expand(-1, LOOKAHEAD, -1)
                contexts[:, 48:48 + LOOKAHEAD * 7] = repeated.reshape(7, -1)
                contexts[:, 118 + 1] = 1  # the horizon order is (1, 5, 10)
                states = state_history[None].expand(7, -1, -1)
                predicted_nut_delta_xy = predictor(states, contexts)[:, 3:5]
                predicted_nut_delta_xy = predicted_nut_delta_xy * position_scale
                scores = torch.linalg.vector_norm(
                    predicted_nut_delta_xy + (nut_xy - peg_xy), dim=1
                )
                selected = int(scores.argmin())  # nominal action wins an exact tie
                return candidates[selected], selected, scores

            nominal = torch.tensor([0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 1.0])
            choices = translation_candidates(nominal)
            assert choices.shape == (7, 7)
            assert torch.equal(choices[:, 3:], nominal[None, 3:].expand(7, -1))
            print("Candidate translations:\\n", choices[:, :3])
            """,
            "reranking-code",
        ),
        markdown_cell(
            """
            ## 6. Verified formal result records

            The next cell contains per-seed rows from the completed experiment
            outputs. Keeping seed rows, rather than copied aggregate means, lets this
            notebook recompute sample standard deviations and all plots. Paired
            reranking intervals, rescues, and regressions are preserved from the
            scene-level evaluator summary; they cannot be reconstructed from the
            seed aggregates alone. The recorded hashes identify the source matrices
            used to build this notebook.
            """,
            "formal-results-note",
        ),
        code_cell(
            f"""
            FORMAL_RECORDS = json.loads(r'''{embedded}''')
            forecast_by_seed = pd.DataFrame(FORMAL_RECORDS["forecast"])
            bc_by_seed = pd.DataFrame(FORMAL_RECORDS["bc"])
            reranking_by_seed = pd.DataFrame(FORMAL_RECORDS["reranking"])
            reranking_summary = pd.DataFrame(FORMAL_RECORDS["reranking_summary"])

            assert len(forecast_by_seed) == 2 * 3 * 4 * 5
            assert len(bc_by_seed) == 4 * 5
            assert len(reranking_by_seed) == 2 * 2 * 5
            assert set(forecast_by_seed["seed"]) == set(SEEDS)
            assert set(bc_by_seed["seed"]) == set(SEEDS)
            print(json.dumps(FORMAL_RECORDS["provenance"], indent=2))
            """,
            "formal-records",
        ),
        code_cell(
            """
            MODEL_LABELS = {
                "history_mlp": "History MLP",
                "gru": "GRU",
                "temporal_gnn": "Temporal GNN",
                "temporal_no_messages": "Temporal GNN, messages off",
            }
            SPLIT_LABELS = {"d0_test": "D0", "d1_final_test": "D1"}

            forecast_results = (
                forecast_by_seed.groupby(["split", "train_episodes", "model"], as_index=False)
                .agg(mean_error_cm=("mean_error_cm", "mean"),
                     seed_sd_cm=("mean_error_cm", "std"))
            )
            forecast_results["split_label"] = forecast_results["split"].map(SPLIT_LABELS)
            forecast_results["model_label"] = forecast_results["model"].map(MODEL_LABELS)

            bc_results = (
                bc_by_seed.groupby(["policy_key", "policy"], as_index=False)
                .agg(mean_success_pct=("success_pct", "mean"),
                     seed_sd_pp=("success_pct", "std"))
            )
            reranking_means = (
                reranking_by_seed.groupby(["pool", "controller"], as_index=False)
                .agg(mean_success_pct=("success_pct", "mean"),
                     seed_sd_pp=("success_pct", "std"))
            )

            forecast_by_seed.to_csv(OUTPUT_DIR / "forecast_by_seed.csv", index=False)
            forecast_results.to_csv(OUTPUT_DIR / "forecast_results.csv", index=False)
            bc_by_seed.to_csv(OUTPUT_DIR / "bc_success_by_seed.csv", index=False)
            reranking_by_seed.to_csv(OUTPUT_DIR / "reranking_by_seed.csv", index=False)
            reranking_summary.to_csv(OUTPUT_DIR / "reranking_summary.csv", index=False)

            display(forecast_results.pivot_table(
                index=["split_label", "model_label"], columns="train_episodes",
                values="mean_error_cm"
            ).round(4))
            display(bc_results[["policy", "mean_success_pct", "seed_sd_pp"]].round(2))
            display(reranking_means.round(2))
            display(reranking_summary.round(2))
            """,
            "result-tables",
        ),
        markdown_cell(
            """
            ## 7. Figures generated from the preceding cells

            These plotting cells do not read any saved project image. They use the
            topology definitions and DataFrames created above, save each result, and
            display the same files used by the companion blog.
            """,
            "figure-note",
        ),
        code_cell(
            """
            from matplotlib.patches import FancyArrowPatch

            INK = "#173042"
            TEAL = "#0b766e"
            BLUE = "#3f6f9f"
            GOLD = "#b68034"
            SLATE = "#657484"
            MODEL_COLORS = {
                "history_mlp": "#788896",
                "gru": BLUE,
                "temporal_gnn": TEAL,
                "temporal_no_messages": GOLD,
            }

            def clean_axis(axis, grid_axis="y"):
                axis.spines[["top", "right"]].set_visible(False)
                axis.grid(axis=grid_axis, color="#e2e8ec", linewidth=0.8)
                axis.set_axisbelow(True)

            def draw_graph(
                axis, coordinates, edge_pairs, names, colors, title, curved_edges=None
            ):
                curved_edges = curved_edges or {}
                for src, dst in edge_pairs:
                    pair = tuple(sorted((src, dst)))
                    curvature = curved_edges.get(pair, 0.0)
                    if curvature:
                        edge = FancyArrowPatch(
                            coordinates[src], coordinates[dst], arrowstyle="-",
                            connectionstyle=f"arc3,rad={curvature}",
                            color="#aebbc2", linewidth=1.0, zorder=1,
                        )
                        axis.add_patch(edge)
                    else:
                        x = [coordinates[src][0], coordinates[dst][0]]
                        y = [coordinates[src][1], coordinates[dst][1]]
                        axis.plot(x, y, color="#aebbc2", linewidth=1.0, zorder=1)
                for index, (x, y) in enumerate(coordinates):
                    axis.scatter(x, y, s=150, color=colors[index], edgecolor="white", zorder=2)
                    axis.text(x, y + 0.10, names[index], ha="center", va="bottom", fontsize=8)
                x_values, y_values = zip(*coordinates)
                x_span = max(x_values) - min(x_values)
                y_span = max(y_values) - min(y_values)
                axis.set_xlim(min(x_values) - 0.12 * x_span, max(x_values) + 0.12 * x_span)
                axis.set_ylim(min(y_values) - 0.18 * y_span, max(y_values) + 0.36 * y_span)
                axis.set_title(title, loc="left", pad=5, weight="bold", color=INK)
                axis.set_aspect("equal")
                axis.axis("off")

            fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
            forecast_coordinates = [(0, 1), (1, 1.25), (2, 1), (1, 0)]
            forecast_pairs = sorted({
                tuple(sorted(edge)) for edge in scene_edges().T.tolist()
            })
            draw_graph(
                axes[0], forecast_coordinates, forecast_pairs,
                ["End effector", "Nut", "Peg", "Table"],
                [BLUE, GOLD, TEAL, SLATE], "Forecast graph: 4 nodes",
            )

            spec = square_graph_spec()
            policy_coordinates = [
                (0.0, 0.30), (0.40, 0.55), (0.80, 0.85), (1.20, 1.15),
                (1.60, 1.45), (2.00, 1.70), (2.40, 1.90), (2.75, 2.05),
                (3.10, 2.15), (3.80, 2.10), (3.80, 1.70), (3.80, 0.90),
                (3.80, 1.30), (3.80, 0.42), (3.20, 0.00), (4.40, 0.00),
            ]
            policy_pairs = sorted({tuple(sorted(edge[:2])) for edge in spec["edges"]})
            policy_curves = {(9, 10): 0.20, (9, 11): -0.12, (9, 12): 0.12}
            short_names = ["base"] + [f"link {i}" for i in range(8)] + [
                "hand", "finger L", "finger R", "EEF", "table", "nut", "peg"
            ]
            policy_colors = [BLUE] * 13 + [SLATE, GOLD, TEAL]
            draw_graph(
                axes[1], policy_coordinates, policy_pairs, short_names,
                policy_colors, "Behavior-cloning graph: 16 nodes",
                curved_edges=policy_curves,
            )
            fig.suptitle(
                "Two graphs serve different prediction problems",
                y=0.99, weight="bold", color=INK,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.2)
            fig.savefig(OUTPUT_DIR / "scene_graphs.png", dpi=190, bbox_inches="tight", facecolor="white")
            plt.show()
            """,
            "scene-graph-figure",
        ),
        code_cell(
            """
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
            for axis, split in zip(axes, ("d0_test", "d1_final_test")):
                for model in MODEL_LABELS:
                    subset = forecast_results[
                        (forecast_results["split"] == split) &
                        (forecast_results["model"] == model)
                    ].sort_values("train_episodes")
                    axis.errorbar(
                        subset["train_episodes"], subset["mean_error_cm"],
                        yerr=subset["seed_sd_cm"], marker="o", capsize=3,
                        linewidth=2, color=MODEL_COLORS[model], label=MODEL_LABELS[model],
                    )
                axis.set_xscale("log")
                axis.set_xticks([80, 200, 800], labels=["80", "200", "800"])
                axis.set_xlabel("D0 training demonstrations")
                axis.set_ylabel("Mean position error (cm)")
                axis.set_title(f"Test on {SPLIT_LABELS[split]}", loc="left", weight="bold")
                clean_axis(axis)
            axes[0].legend(frameon=False, fontsize=9)
            fig.suptitle("Action-conditioned forecast error (mean +/- seed SD)", weight="bold", color=INK)
            fig.tight_layout()
            fig.savefig(
                OUTPUT_DIR / "forecast_data_efficiency.png", dpi=190,
                bbox_inches="tight", facecolor="white"
            )
            plt.show()
            """,
            "forecast-figure",
        ),
        code_cell(
            """
            order = ["bc_rnn", "flat_gru", "history_mlp", "temporal_bc"]
            fig, axis = plt.subplots(figsize=(8.5, 3.5))
            for row, key in enumerate(order):
                seed_rows = bc_by_seed[bc_by_seed["policy_key"] == key]
                aggregate = bc_results[bc_results["policy_key"] == key].iloc[0]
                color = TEAL if key == "temporal_bc" else SLATE
                offsets = row + np.linspace(-0.13, 0.13, len(seed_rows))
                axis.scatter(seed_rows["success_pct"], offsets, color=color, s=24, alpha=0.72)
                axis.errorbar(
                    aggregate["mean_success_pct"], row,
                    xerr=aggregate["seed_sd_pp"], fmt="D", color=color, capsize=4,
                )
                axis.text(
                    86, row, f'{aggregate["mean_success_pct"]:.1f}%',
                    va="center", color=color, weight="bold",
                )
            labels = [bc_by_seed[bc_by_seed["policy_key"] == key]["policy"].iloc[0] for key in order]
            axis.set(yticks=range(4), yticklabels=labels, xlim=(0, 100), ylim=(3.55, -0.55))
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=100))
            axis.set_xlabel("Official assembly success")
            axis.set_title("Square D1 behavior cloning", loc="left", weight="bold", color=INK)
            clean_axis(axis, "x")
            fig.tight_layout()
            fig.savefig(
                OUTPUT_DIR / "bc_policy_success.png", dpi=190,
                bbox_inches="tight", facecolor="white"
            )
            plt.show()
            """,
            "bc-figure",
        ),
        code_cell(
            """
            fig, axis = plt.subplots(figsize=(8.5, 3.0))
            axis.axvline(0, color="#8b98a3", linestyle="--", linewidth=1)
            for row, result in reranking_summary.iterrows():
                mean = result["mean_difference_pp"]
                low, high = result["ci95_low_pp"], result["ci95_high_pp"]
                axis.errorbar(
                    mean, row, xerr=[[mean - low], [high - mean]],
                    fmt="D", color=TEAL, capsize=4, markersize=7,
                )
                axis.text(high + 0.4, row, f"{mean:+.1f} pp", va="center", color=TEAL, weight="bold")
            axis.set(
                yticks=range(len(reranking_summary)),
                yticklabels=reranking_summary["pool"],
                ylim=(len(reranking_summary) - 0.45, -0.55),
                xlim=(-6, 9),
                xlabel="Reranking minus pure BC (percentage points), paired 95% interval",
            )
            axis.set_title("Effect of supervised forecast reranking", loc="left", weight="bold", color=INK)
            clean_axis(axis, "x")
            fig.tight_layout()
            fig.savefig(
                OUTPUT_DIR / "reranking_effect.png", dpi=190,
                bbox_inches="tight", facecolor="white"
            )
            plt.show()
            """,
            "reranking-figure",
        ),
        markdown_cell(
            """
            ## 8. Results and interpretation

            ### Message passing improves motion forecasts

            The Temporal GNN achieves the lowest mean forecast error at all three
            training-set sizes on both D0 and D1. With 800 demonstrations, it reduces
            error by 7.1% on D0 and 17.8% on D1 relative to the vector GRU. Moreover,
            disabling graph messages raises the mean error in all six comparisons.
            Therefore, the forecasting study consistently shows that relational
            message passing improves the learned motion representation.

            ### The detailed graph produces a strong behavior-cloning policy

            Temporal GNN + BC reaches 67.2% mean success. This is 37.2 percentage
            points above Flat GRU + BC and 50.8 points above History MLP + BC, even
            though all three models receive the same physical state. It also exceeds
            BC-RNN by 2.0 points in mean success. Taken together, these results show
            that the detailed graph representation substantially outperforms the
            matched flattened encoders and slightly exceeds a strong recurrent
            baseline in mean performance.

            ### Forecast reranking changes closed-loop outcomes

            Forecast reranking changes 46 of 500 outcomes on the shared scene pool
            and 44 of 500 on the independent pool. Mean success increases by 0.8
            percentage points on the shared pool and by 2.4 points on the independent
            pool. Moreover, the independent pool contains 28 rescues and 16
            regressions. Therefore, the forecast is informative enough to improve
            some local action choices, although the aggregate gains remain modest.
            """,
            "interpretation",
        ),
        markdown_cell(
            """
            <div style="color:#b42318;">
              <p style="display:inline-block; margin:0 0 14px; padding:7px 12px; border:2px solid #b42318; border-radius:8px; background:#fff1f0; font-weight:700;">The description in this section needs to be rewritten once Harish's latest experimental results are available.</p>
              <p style="margin:0 0 8px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase;">What we can and cannot conclude</p>
              <h2 style="margin-top:0; color:#b42318;">9. Limits that matter</h2>
              <ul>
                <li><strong>Privileged state:</strong> because the study uses exact simulator poses, it avoids the perception errors faced by a real robot.</li>
                <li><strong>Two graph resolutions:</strong> the forecast and policy results test different node sets and objectives. Therefore, their gains should not be attributed to one universal architecture.</li>
                <li><strong>Observation mismatch:</strong> BC-RNN is a useful standard reference. However, it is not a capacity- and information-matched ablation.</li>
                <li><strong>Distribution shift:</strong> D0-trained forecasts have much larger error on D1. The closed-loop controller therefore uses a model outside its training distribution.</li>
                <li><strong>Uncertain control gain:</strong> because both reranking intervals cross zero, more paired scenes or a stronger decision objective would be needed for a firm success-rate claim.</li>
                <li><strong>Compute:</strong> the reported study contains 80 full training runs plus thousands of simulator rollouts. Therefore, this notebook exposes and tests the complete core pipeline, then regenerates the published tables and figures from the recorded per-seed outputs.</li>
              </ul>
            </div>
            """,
            "limitations",
        ),
        markdown_cell(
            r"""
            ## 10. Full experiment entry points

            The cells above contain the model, loss, metric, and decision rule. A full
            fresh run additionally needs the public MimicGen Square datasets, the
            pinned simulator stack, and a Linux GPU runtime. From the repository root,
            the completed protocols use:

            ```bash
            # 60 forecasts: 3 data sizes x 4 models x 5 seeds, then evaluation/plots
            bash scripts/run_square_forecast.sh "$D0_CACHE" "$D1_CACHE" "$FORECAST_OUTPUT"

            # 20 BC policies: 4 models x 5 seeds
            SQUARE_BC_RAW_DATA="$RAW_D1" SQUARE_BC_MODELS=all \
              bash scripts/run_square_bc.sh "$D1_GRAPH_CACHE" "$BC_OUTPUT" --train-only

            # Reuse the sealed checkpoints for formal simulator evaluation
            SQUARE_BC_RAW_DATA="$RAW_D1" SQUARE_BC_MODELS=all \
              bash scripts/run_square_bc.sh "$D1_GRAPH_CACHE" "$BC_OUTPUT"
            ```

            Relevant implementation files are `robot_dynamics/graph_models.py`,
            `robot_dynamics/learning_models.py`, `robot_dynamics/learning_data.py`,
            `robot_dynamics/square_bc.py`, and
            `robot_dynamics/evaluate_square_bc_suite.py`. Fresh training may differ
            slightly across hardware. Treat it as a new run; do not silently replace
            the recorded formal tables.
            """,
            "full-reproduction",
        ),
        code_cell(
            """
            required = {
                "forecast_by_seed.csv", "forecast_results.csv",
                "bc_success_by_seed.csv", "reranking_by_seed.csv",
                "reranking_summary.csv", "scene_graphs.png",
                "forecast_data_efficiency.png", "bc_policy_success.png",
                "reranking_effect.png",
            }
            missing = required - {path.name for path in OUTPUT_DIR.iterdir()}
            assert not missing, f"Missing artifacts: {sorted(missing)}"

            manifest = {
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "provenance": FORMAL_RECORDS["provenance"],
                "files": {},
            }
            manifest_path = OUTPUT_DIR / "artifact_manifest.json"
            for path in sorted(OUTPUT_DIR.iterdir()):
                if path.is_file() and path != manifest_path:
                    manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\\n")

            archive = shutil.make_archive("cs224w_final_artifacts", "zip", OUTPUT_DIR)
            print("Wrote", manifest_path)
            print("Wrote", Path(archive).name)
            for path in sorted(OUTPUT_DIR.iterdir()):
                print(f"  {path.name:34s} {path.stat().st_size:>9,d} bytes")
            """,
            "artifact-manifest",
        ),
        markdown_cell(
            """
            <div style="color:#b42318;">
              <p style="display:inline-block; margin:0 0 14px; padding:7px 12px; border:2px solid #b42318; border-radius:8px; background:#fff1f0; font-weight:700;">The description in this section needs to be rewritten once Harish's latest experimental results are available.</p>
              <p style="margin:0 0 8px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase;">Conclusion</p>
              <h2 style="margin-top:0; color:#b42318;">11. Graph structure is most convincing when the comparison isolates it</h2>
              <p>Our clearest result comes from forecasting because the Temporal GNN beats the same model with messages disabled at every data size and has the best mean error on both splits. Moreover, in behavior cloning, the detailed graph policy is far stronger than matched-input flattened encoders and is competitive with the established BC-RNN. However, in action selection, the forecast changes decisions but produces only a small, uncertain net gain.</p>
              <p>These results therefore suggest a practical workflow for graph-based robotics. First, test whether relational messages improve supervised prediction. Then, test whether the representation supports a policy. Finally, evaluate any decision rule in closed loop with matched scenes. Because each stage answers a different question, success at one stage should not be used as evidence for the next.</p>
            </div>
            """,
            "conclusion",
        ),
        markdown_cell(
            """
            ## References

            1. Mandlekar et al., *MimicGen: A Data Generation System for Scalable
               Robot Learning using Human Demonstrations*, CoRL 2023.
            2. Mandlekar et al., *What Matters in Learning from Offline Human
               Demonstrations for Robot Manipulation*, CoRL 2021.
            3. Fey and Lenssen, *Fast Graph Representation Learning with PyTorch
               Geometric*, ICLR Workshop 2019.
            4. Battaglia et al., *Relational Inductive Biases, Deep Learning, and
               Graph Networks*, 2018.
            5. Shen et al., *Graph Learning in Robotics: A Survey*, 2023.
            """,
            "references",
        ),
    ]

    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "colab": {"name": OUTPUT.name, "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.x"},
        },
    )
    return notebook


def main():
    records = load_records()
    notebook = build_notebook(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(f"Wrote {OUTPUT}")
    print(f"Cells: {len(notebook.cells)}")


if __name__ == "__main__":
    main()
