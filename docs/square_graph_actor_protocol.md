# Graph policies for Square D1 assembly

The previous reranker used a fixed Temporal GNN behavior cloning policy and could adjust translation during alignment. That comparison reached 69.0% with the geometry-only scorer. The new experiment lets a graph policy directly choose translation, wrist orientation, and gripper commands throughout an episode. This gives the policy control over grasping and insertion as well as alignment. [Previous paired results](../reports/square_svreg/README.md)

## Architecture

The policy observes six consecutive frames of the 16-node Cartesian scene graph. A shared GRU encodes each node's history. Two graph message layers exchange information along kinematic, manipulation, nut–peg, and table relations. The action network reads the gripper, nut, peg, a pooled scene feature, and a dedicated nut–peg edge feature. Its classifier selects one of three action experts for approach, grasp and transport, or insertion. Phase labels are computed on the training demonstrations from proximity, lift, and alignment. At rollout time the classifier uses the observed graph and the height of the nut at reset.

Each expert predicts four commands and the controller executes the first before replanning. Each command includes translation, orientation, and a separately predicted gripper command. The absolute-pose arms predict the next controller target, expressed relative to the nut during approach and relative to the peg thereafter. At execution they transform the target back into the simulator frame and limit the command to the original controller's per-step pose envelope.

The data preparation reconstructs each absolute controller target from the logged delta action and the end-effector pose at that step. A paired controller check applies equivalent delta and absolute commands to separate copies of the same simulated scene, including zero rotation commands for which the delta controller retains its previous orientation target. The live graph updates the simulator's kinematics before reading its data, as in the recorded graph cache.

## Matched comparisons

| Arm | Target | Additional loss |
| --- | --- | --- |
| Delta graph policy | Original normalized delta commands | None |
| Absolute graph policy | Object-frame Cartesian controller targets | None |
| Absolute graph policy with edge SVReg | The same absolute targets | Phase-conditioned SVReg on the nut–peg edge |

All arms use the same 1,000 generated Square D1 demonstrations, seeds 101–105, 30,000 optimizer updates per run, and a batch of 128 windows. Each batch draws 64 approach, 40 grasp and transport, and 24 insertion windows. This gives short insertion segments enough representation to train the final action expert. For SVReg, variance is measured within each phase using at most one window per demonstration in that phase. The regularizer penalizes standard deviations below 0.25 along 64 random unit directions with a squared hinge, weighted by 0.25. A phase contributes when at least eight demonstrations are represented. The edge feature also feeds the shared context used by the action and phase heads. [Graph actor](../robot_dynamics/square_graph_actor.py) · [Training code](../robot_dynamics/train_square_graph_actor.py)

## Evaluation

Select a checkpoint for each arm and seed from steps 10,000, 20,000, and 30,000 based on assembly success on 30 fixed validation resets (2710000–2710029). Break checkpoint ties in favor of the earlier one. Freeze these choices and the architecture with the highest validation mean before reading test results. Run the three new arms on the original 100 common scenes (950000–950099). Evaluate the chosen family and the frozen Temporal GNN BC control on a fresh 100-scene confirmation pool (2720000–2720099) using all five seeds. Record official assembly success, phase coverage, initial-state and fixture hashes, and policy latency. The main target is roughly 80% success across five seeds. Compare methods through paired differences and intervals on common seeds and scenes.

The closest published reference is the low-dimensional MimicGen-data Square D1 result from DynaMimicGen. It reports 88.67% for BC-RNN and 86.67% for Diffusion Policy under absolute Cartesian control, with different demonstration counts and checkpoint selection. Compose by Focus motivates task-relevant graph edges for skill learning in a different manipulation benchmark. [DynaMimicGen](https://arxiv.org/pdf/2511.16223#page=22) · [Compose by Focus](https://computationalrobotics.seas.harvard.edu/SkillComposition/)

All 15 fits and the paired simulator evaluations have finished. [Formal results](../reports/square_graph_actor/README.md)
