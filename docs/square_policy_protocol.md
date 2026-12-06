# Square D1 closed-loop policy comparison

Square's earlier experiment predicts motion from known actions. This experiment fits policies on Square D1 demonstrations and measures completion on new simulator resets. It addresses whether learned graph messages and a multimodal action generator help when either policy has the same observations and executes its own actions. The key comparisons are within this matrix. Earlier BC-RNN and graph BC results provide context because their observations, data budget, checkpoints and resets differ.

## Observations and model matrix

All four arms use the audited four-node representation of the end effector, square nut, peg and table. The inputs include four recent frames of positions, rotations, fixture geometry, gripper and joint positions. At reset, the first observed frame fills the history. The observed peg pose defines the local coordinate frame. Flat and graph encoders receive the same packed node features. The flat encoder runs a GRU over concatenated nodes. The graph encoder applies the existing two message rounds and a shared per-node GRU. Both return a 256-element context to the action head. The graph arm also uses the fixed edge topology.

| Configuration | Encoder | Action head |
| --- | --- | --- |
| `flat_mse` | Flat GRU | Regress an action chunk with MSE |
| `graph_mse` | Temporal GNN | Regress an action chunk with MSE |
| `flat_flow` | Flat GRU | Sample an action chunk with conditional flow matching |
| `graph_flow` | Temporal GNN | Sample an action chunk with conditional flow matching |

The eight-action chunk contains seven normalized OSC_POSE commands per step. The rotation moves translation and axis-angle command vectors between local and world axes; the gripper command is preserved. Inference converts back to world axes before clipping the normalized simulator command. All arms execute two actions and replan. The flow model trains on straight interpolation from Gaussian noise to demonstration actions, uses the same four-frame observation context and integrates its learned velocity field with eight Euler steps. Demonstration actions are supervision only; no future command or observation enters the policy encoder. The two heads have different objectives, so training losses do not establish which policy is better.

## Data, budget and checkpoint selection

Use the existing hash-verified public `square_d1.hdf5` release and numeric cache. Split complete demonstrations before creating histories and eight-command chunks. The fixed split seed is 224. The formal protocol uses 800 demonstrations for training and reserves the other 200. The simulator selection and final reset sets are generated independently of the recorded demonstration split. Normalization is fit on the training subset. Only windows with eight actions and recorded successors within one episode are kept.

The [frozen matrix](../configs/square_policy.yaml) has four policies × five training seeds, AdamW at 3e-4, batch size 128, 30 epochs × 1,000 updates. All arms receive 30,000 updates with the same per-seed batch-index sequence. Flow noise and reset/sampling generators are separate. Report parameter counts, update time, replan time and peak allocated CUDA memory alongside success. Architecture-specific objectives and compute times can differ at equal update count.

Every fifth epoch evaluates 30 fixed selection resets starting at 1870000. Select highest success count and break ties in favor of the earliest checkpoint. The test set starts at 1910000 and contains 100 new reset scenes reused across models and seeds. The test runner requires the complete selection seal and checks each checkpoint, the normalizer, source identity and reset hashes before publishing a comparison. Rollouts stop at official task success, terminal state or 400 steps. Record phase proxies separately from success. Paired bootstrap resamples seed and scene axes jointly, with seed 224 and 2,000 draws. Report practical and statistical uncertainty without treating repeated scenes as independent.

The smoke configuration uses separate resets, eight demonstrations, 120 updates per policy and one seed. It checks input-to-rollout execution and measures cost. Its success counts are diagnostic. Fixed-final or best-checkpoint results from other projects require their own protocol labels.

## Running and recovering

Use the verified [Linux simulation environment](stage_1_handoff.md), including PyG 2.6.1, from the repository root. Download and process D1 if its audited cache is unavailable:

```bash
.venv/bin/python scripts/download_square.py --directory outputs/closed_loop/raw --tasks square_d1
.venv/bin/python -m robot_dynamics.cache_square outputs/closed_loop/raw/square_d1.hdf5 --output outputs/closed_loop/square_d1.hdf5
bash scripts/run_square_policy.sh outputs/closed_loop/square_d1.hdf5 configs/square_policy_smoke.yaml outputs/closed_loop/smoke
```

After the smoke check, use the full configuration and a separate directory:

```bash
mkdir -p outputs/closed_loop/formal
nohup setsid bash scripts/run_square_policy.sh outputs/closed_loop/square_d1.hdf5 configs/square_policy.yaml outputs/closed_loop/formal > outputs/closed_loop/formal/driver.log 2>&1 < /dev/null &
```

Keep the source checkout fixed. The executable uses the project-local EGL loader when installed, locks the output and saves optimizer and random-generator state at complete epoch boundaries. Reissue the same command and directory to resume. The evaluator reuses verified complete per-policy result files. `exit_code.txt` records the driver's outcome. The manifest, selection seal, per-seed training JSON, rollout JSON and `evaluation/summary.json` contain the results. Raw datasets and weights stay out of Git.

Method references are [MimicGen](https://proceedings.mlr.press/v229/mandlekar23a.html), [Diffusion Policy](https://roboticsproceedings.org/rss19/p026.html) and [Flow Matching](https://arxiv.org/abs/2210.02747). This implementation shares the project’s four-node observation decoder and does not rely on teammate code or weights.
