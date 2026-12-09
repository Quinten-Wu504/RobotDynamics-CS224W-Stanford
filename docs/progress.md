# Progress

## Roadmap

| Stage | Scope | Status |
| --- | --- | --- |
| 0 | Repository setup | DONE |
| 1 | Protocol, resource audit, minimal environment | DONE |
| 2 | Data audit, state recovery, visualization | DONE |
| 3 | Splits, windows, evaluation, non-learning baselines | DONE |
| 4 | Non-graph learning baselines | DONE |
| 5 | Scene graphs and temporal GNNs | DONE |
| 6 | Geometric equivariance | DONE |
| 7 | JEPA and pretraining controls | DONE |
| 8 | Frozen protocol and formal experiments | DONE |
| 9 | Evidence-driven robustness or extension | DONE |
| 10 | Reproduction and final deliverables | CHECKING |

## Current notes

Stage 1 checks are complete on AutoDL. Eleven tests, dependency checks, CPU/CUDA gradients, HDF5 round trips, simulation imports, and a small MuJoCo step passed. The [results](../reports/stage1/autodl/README.md) identify source commit `6344eeb`.

The Windows `egl-probe` build failure was resolved by using Linux. A missing EGL loader on AutoDL was added inside the project environment; existing system graphics packages were not upgraded. The Linux package snapshot is saved in `requirements/linux-cu121.lock.txt`.

Stage 2 scanned all 2,000 Square D0/D1 episodes, produced numeric caches, and verified six complete trajectories against restored simulator states. The [data report](../reports/stage2/README.md) records counts, checksums, coordinate conventions, plots, and replay limitations.

Stage 3 fixed the split and nested training subsets, fitted training-only normalizers, and evaluated position hold and constant velocity on D0 validation. Twenty-five tests and 600 real boundary-window checks passed. Repeated evaluation produced identical episode results and summaries. See the [baseline report](../reports/stage3/README.md).

Stage 4 completed current-state MLP, history MLP, and GRU fitting checks and seed-0 pilots on 80 training episodes. All three passed exact continuation and standalone reload checks. Twenty-nine Linux tests pass. The [learning report](../reports/stage4/README.md) records results on 100 validation episodes, measured costs, and limits. D0 test and D1 remain untouched by prediction evaluation.

Stage 5 completed single-frame and temporal graph pilots, plus message-removal and full-edge controls. All four fit checks and standalone reloads passed; both main graph architectures also passed exact continuation checks. The Linux suite has 36 passing tests. The [graph report](../reports/stage5/README.md) records the mixed comparison with GRU, motion-group results, the sparse proximity group, and actual costs. No configuration search or test-set prediction evaluation was added.

Stage 6 completed canonical-frame Temporal GNN and GRU pilots. Both passed full-chain yaw/translation checks, exact continuation, and independent reloads. The Linux suite has 39 passing tests. The [equivariance report](../reports/stage6/README.md) separates coordinate consistency from the mixed prediction result and limited real-placement diagnostic. D1 and held-out D0 remain reserved for formal testing.

Stage 7 completed six ordinary/canonical Temporal GNN pilots: JEPA, direct-state pretraining, and 40-epoch supervision for each architecture. Both JEPA variants pass the declared collapse screen, and the canonical variants retain full-chain coordinate consistency. All six exact-resume and independent reload checks pass; the Linux suite has 43 passing tests. The [pretraining report](../reports/stage7/README.md) records that JEPA beats direct-state pretraining but trails longer supervision in both architectures. No extra settings were searched to reverse that result. D0 test and D1 were kept reserved for the formal evaluation.

Stage 8 completed all 60 configurations, 84 training phases, and 124 held-out evaluation sets in 14 h 53 min. All three seeds are retained; no run failed or was retried. Ordinary supervised Temporal GNN improves over the MLP/GRU controls on both splits at all fractions, while JEPA and canonicalization do not show consistent extra benefits. All 18 collapse screens and 21 coordinate checks pass. The final audit verifies checkpoint/source/split integrity, recomputes all episode summaries, and exactly reproduces two complete held-out prediction sets. The [formal report](../reports/stage8/README.md) includes all results, costs, caveats, and reproduction commands. The Linux suite still has 48 passing tests. D0 test and D1 have now been evaluated; future test-inspired work is exploratory. No stage 9 job was started during the stage 8 closeout.

Stage 9's Stack replication is complete: 12 configurations, 28 evaluations, and 3 h 50 min of training/validation reloads. All three seeds favor supervised Temporal GNN over MLP, GRU, and its message-ablation control on the primary metric in both distributions. GNN improves over GRU by 17.2%/32.9% and over messages-closed by 13.7%/14.4% on D0/D1. All seed values and subgroup exceptions are retained in the [Stack report](../reports/stage9/README.md); position hold remains better on cube B. The Linux suite has 56 passing tests, local reanalysis reproduces all numerical summaries, and four complete held-out error-array rechecks match exactly. No Stack training/evaluation job remains running. Both Stack test sets are now used tests. The retained GRAIL item is now complete as well.

The [GRAIL report](../reports/stage9/grail/README.md) covers 12 training runs, 14 held-out evaluation sets, and four predetermined trajectory displays. Training and validation reloads took 56 min 47 s, with no failures, resumes or omitted seeds. GNN reaches 1.0109 cm versus GRU 1.0825, MLP 1.0001 and messages-disabled 0.9823. It beats GRU by 6.6% but does not reproduce Stack's message-passing benefit; the MLP and ablation contrasts have intervals crossing zero. All six graph runs selected epoch 11, the earliest allowed checkpoint, which limits the finding to the fixed training recipe. All 62 Linux tests pass; two complete held-out error-array rechecks match exactly. Offline reanalysis checks 14 episode-file hashes, independently recomputes 252 group summaries, and reproduces the numerical tables and curves. Stage 9 is complete; the final reproduction work is recorded below. No GRAIL training/evaluation job remains running and the server was not shut down. GRAIL's test assets are now used tests; later test-inspired changes are exploratory.

Stage 10 provides the [final report](../reports/stage10/README.md), [reproduction guide](reproduction.md), [Colab notebook](../notebooks/robot_dynamics_demo.ipynb), and automatic final figures/tables. A fresh Windows CPU environment and clean clone executed every notebook cell, including real Square preprocessing, four-node graph construction, five-epoch training, standalone checkpoint evaluation and plots. The two-epoch interruption/resume check matches uninterrupted predictions. Both Windows CPU and Linux pass 63 tests. An existing formal GRAIL checkpoint independently reproduces its held-out error-array hash. The exporter retains 62 aggregate rows and all 84 learned-run costs; no formal experiment was retuned or rerun. The hosted Colab interface was not executed, and formal weights remain in AutoDL storage. The notebook generates its own small checkpoint. Stage 10 is `CHECKING`; no training/evaluation process remains running and the instance was not shut down.

The follow-up [Square D1 closed-loop study](square_policy_protocol.md) is complete. It trained 20 configurations and evaluated 2,000 rollouts on 100 shared scenes. Flat GRU + MSE achieved 27.0% mean success, followed by GNN + MSE at 15.4%, flat GRU + Flow at 12.8%, and GNN + Flow at 7.4%. The [closed-loop report](../reports/square_policy/README.md) includes the full archive, paired estimates and offline numerical verification. The driver exited normally after 15 h 41 min. The tested D1 scene set has now been used for formal evaluation.

## Square action-selection follow-up

| Stage | Scope | Status |
| --- | --- | --- |
| Square forecasts | Three data sizes, four models, and five seeds | DONE |
| Square pure BC | Compare the policy encoders under the shared BC protocol | DONE |
| Square candidate reranking | Paired evaluation of one fixed BC policy and the selected forecast model | DONE |
| Square SVReg | Harish's latent scorer and matched global, edge, and geometry-only predictors | DONE |
| Square graph action policy | Phase-specific action heads, Cartesian targets, and edge SVReg | DONE |
| DynaMimicGen-style BC | Matched delta and absolute BC-RNN, BC-GNN, and BC-Temporal GNN | RUNNING |

[Experiment plan](square_prediction_control_plan.md) · [Forecast run record](../reports/square_forecast/README.md)

The Square forecast matrix finished at 06:50 UTC on December 8, 2026. All 60 training runs and 124 evaluation sets passed closeout checks. Temporal GNN had the lowest mean forecast error at every training size on D0 and D1. The D0 validation rule chose the 800-demonstration Temporal GNN for candidate reranking. [Forecast results and verification](../reports/square_forecast/README.md)

The pure-BC graph conversion finished for all 1,000 Square D1 demonstrations and 152,400 frames. Replay checks passed, all graph values were finite, and actions, rewards, and termination flags matched the raw data exactly. The rebuilt HDF5 has a different byte-level hash from the archived graph file.

The two flat encoders passed the training, checkpoint-reload, and short simulator checks. Their 10 formal training runs started on AutoDL at 04:44 UTC on December 8, 2026. Five fresh Temporal GNN + BC runs for seeds 101–105 were then queued on the same graph dataset and training protocol. The detached launcher was verified after logout and will start the five runs when all 10 flat runs finish. Each later reranking comparison uses the newly trained Temporal GNN checkpoint from the same seed in both arms. The formal simulator evaluation is pending an initial-state check. One of three sampled scenes produced a different state hash from the reference archive.

Five fresh BC-RNN runs for seeds 101–105 were queued at 05:17 UTC on December 8, 2026. They use the original low-dimensional observations from the same 1,000 D1 demonstrations and start after the Temporal GNN queue finishes. The four BC models now account for 20 formal training runs.

At 11:45 UTC on December 8, **15 of 20 pure-BC training runs** had reached their final checkpoints. All five seeds were complete for flat GRU, History MLP, and Temporal GNN. Both of their training queues exited successfully. The BC-RNN queue had started, and seed 101 had completed epoch 246 of 300. All four policies are awaiting formal simulator evaluation.

At 13:16 UTC on December 8, **all 20 pure-BC training runs had finished**. Flat GRU, History MLP, Temporal GNN, and BC-RNN each have five epoch-300 checkpoints for seeds 101–105. All three queues exited with code 0. The four-policy formal simulator evaluation and the two-arm reranking comparison are pending.

The formal simulator suite started at 15:04 UTC on December 8. It evaluates the 20 fixed-final BC checkpoints on scenes 950000–950099 and compares the Temporal GNN BC with forecast reranking on scenes 2410000–2410099. Reranking uses the matching seed of the supervised 800-demonstration Temporal GNN forecast and chooses by predicted horizontal offset after five action steps. The 14-rollout check validated the reset and fixture hashes, the rollout interface, and the scoring path before the formal run.

The suite finished at 15:40 UTC with 2,000 pure BC rollouts and 1,000 paired reranking rollouts. Initial states and fixture hashes matched within both test pools. All 3,000 rollouts were free of physics errors. Temporal GNN + BC achieved 67.2% on the four-policy comparison. Forecast reranking moved success from 63.0% to 65.4% on its own paired pool. The paired 95% interval on that difference includes zero. [Formal results and verification](../reports/square_bc/formal_results.md)

The shared-pool follow-up finished at 16:10 UTC on December 8. We ran 500 additional reranking rollouts on scenes 950000–950099 and matched all reset and fixture hashes to the completed BC rollouts. Mean success was 68.0%, up from 67.2% for the same Temporal GNN BC on those scenes. The paired 95% interval for the 0.8-point gain was −3.4 to 5.0 points. [Five-policy comparison](../reports/square_bc/formal_results.md#shared-scene-policy-comparison)

The two SVReg queues started at 16:43 UTC on December 8, 2026. The short checks ran through both training and simulator scoring, with eight rollouts across the four variants and matching reset and fixture hashes. The full queues run 20 fits and 2,000 additional rollouts on scenes 950000–950099. They write per-seed results and a paired summary to persistent storage. [SVReg protocol](square_svreg_protocol.md)

The reference and geometry queues finished at 21:08 and 22:23 UTC on December 8. Both exited normally. All 20 training runs and 2,000 new simulator rollouts passed the checkpoint and scene-pairing audit. The geometry-only reranker had the highest mean success at 69.0%, followed by edge SVReg at 68.0%, global SVReg at 67.6%, and Harish's scorer at 64.0%. The paired intervals include zero. [SVReg results and validation diagnostics](../reports/square_svreg/README.md)

The direct graph-policy comparison started at 06:29 UTC on December 9. The short checks completed training and simulation for all three arms and matched the 30-step absolute and delta controller replay. The formal queue trains 15 policies and uses fixed validation resets to choose checkpoints before the shared-scene and fresh-scene evaluations. [Graph-policy protocol](square_graph_actor_protocol.md)

The queue finished at 10:03 UTC on December 9 after 15 training runs and 3,850 new rollouts. Absolute targets had the highest observed success of the three new policies at 51.8% on the shared scenes. The validation-selected edge-SVReg policy reached 45.4% on fresh scenes, where pure graph BC reached 60.8%. All checkpoint and scene checks passed. [Direct graph-policy results](../reports/square_graph_actor/README.md)

The DynaMimicGen-style comparison runs six seed-101 policies on all 1,000 MimicGen D1 demonstrations. The first replay revealed a 90° difference between the recorded hand orientation and the OSC grip-site frame. The initial queues were stopped with their artifacts preserved. The corrected comparison checks both the end-effector pose reached at the next recorded frame and reconstructed controller targets. The rotation mapping matches all 152,400 archived grip-site rotations. [Pilot protocol](dynamimic_square_protocol.md)

`CHECKING` marks a stage's final review; `DONE` marks a closed stage.
