# Square D1 action reranking with SVReg

This follow-up asks whether SVReg improves action selection on Square, and whether applying it to the nut–peg relation helps more than applying it to a pooled graph representation. The earlier supervised reranker succeeded in 340 of 500 episodes on the common scene pool, compared with 336 of 500 for pure behavior cloning. [Existing paired results](../reports/square_bc/formal_results.md#shared-scene-policy-comparison)

## Harish's latent subgoal scorer

Train Harish's Temporal GNN from scratch on the 1,000 Square D1 demonstrations for each of seeds 101–105. Keep his training recipe and use epoch 300. The objective combines behavior cloning, action-conditioned latent prediction, and sliced variance regularization (SVReg) on the pooled graph representation. For planning, build a seed-specific subgoal library from the configured demonstration list. At each rollout reset, select the eight closest demonstrations by the nut's starting horizontal position.

The frozen pure BC policy proposes one action. The scorer predicts a latent outcome for that action and six axiswise translation perturbations. It picks the candidate closest to a phase-matched demonstration subgoal in the normalized latent space. The reference planner can intervene in all assembly stages and uses its original recurrent phase and lookahead rules. The evaluation reuses our five matched pure BC checkpoints and our shared scene pool. [Harish's implementation](https://github.com/harishbalasub/squared1-eval)

## Matched comparison of global and edge SVReg

Train all three versions of the same Temporal GNN on 800 Square D0 demonstrations using seeds 101–105. The model encodes four observed frames of the gripper, nut, peg, and table with two rounds of graph messages and a shared node-wise GRU. It combines the pooled graph with a directed nut–peg relation that uses those two node features and their relative displacement before pooling. The two representations are calculated from observations. The action sequence enters the shared prediction head.

| Variant | Training objective | Fresh fits |
| --- | --- | ---: |
| Geometry readout | Supervised nut pose in the peg frame, five steps ahead | 5 |
| Global SVReg | Same pose supervision and SVReg on the pooled graph | 5 |
| Edge SVReg | Same pose supervision and SVReg on the nut–peg relation before pooling | 5 |

For both regularized variants, sample one window per represented trajectory in each minibatch. Penalize projection standard deviations below 1 across 128 random unit directions in the 64-dimensional latent. Set the SVReg weight to 0.1 in both variants. The pose head predicts horizontal offset, relative height, and the first two axes of the relative rotation. Train for 40 epochs with AdamW, learning rate 0.001, weight decay 0.0001, and batch size up to 256. Use the earliest checkpoint from epochs 11–40 with the lowest trajectory-weighted horizontal error on the fixed D0 validation alignment windows. Report horizontal error, height error, and rotation error on those windows. [Geometry model and training code](../robot_dynamics/square_svreg.py)

For reranking, keep the earlier supervised planner's rules. Intervene between lift and alignment, repeat each candidate over five steps, and choose by the predicted world-horizontal nut–peg offset. Height and orientation are recorded as prediction diagnostics. The three variants share the same architecture, training labels, candidate set, and ranking objective, so their comparisons isolate the role and placement of SVReg. Harish's scorer also changes the data, training objective, and ranking rule, so its comparison measures the effect of that full recipe.

## Common evaluation and status

Each new row consists of 500 rollouts using the five matched Temporal GNN + BC checkpoints and 100 shared scenes (950000–950099) per checkpoint. Match the initial state and fixture hashes to the archived pure BC episodes and seed the GMM policy's sampling stream the same way. Stop at the official success flag, an environment termination, or 400 steps. Record success by seed, paired changes with bootstrap intervals over seeds and scenes, rescued and regressed episodes, and intervention counts. Reuse the archived pure BC and supervised forecast rows on this pool. The shared scenes have already been evaluated, so this is a paired follow-up on a known pool.

The short training and simulator checks passed for all four new groups, with two hash-matched rollouts per group. The full matrix of 20 fits and 2,000 new rollouts finished on December 8, 2026. All scene and fixture hashes matched the archived BC episodes. [Formal comparisons and validation errors](../reports/square_svreg/README.md)
