# Choosing the Next Action in Robot Assembly

A CS224W project on MimicGen Square. The robot has to pick up a square nut, align it with a peg, and insert it. We measure how well different models predict the effect of a robot action, compare them as behavior cloning policies, and test whether predictions help the same policy complete more assemblies.

## How the robot chooses an action

1. **Propose an action.** A behavior cloning (BC) policy learns to act from expert demonstrations. During the lift-to-alignment phase, we take its proposal and make six small variations by shifting the translation along one axis at a time. All seven candidates share the BC proposal's rotation and gripper commands.
2. **Predict and score.** Given the last four observations, the forecast model predicts where the nut would be if each candidate were repeated for five control steps (0.25 s). We rank the candidates by the predicted horizontal distance between the nut and the peg.
3. **Take one step.** The controller executes the first step of the top-ranked candidate, observes the scene, and repeats. Pure BC handles the rest of the episode.

## 1. Predicting the effect of an action

The input is four frames of simulator state and a recorded sequence of robot actions. The forecast model predicts where the gripper and nut will be after 1, 5, or 10 steps. We train on nested subsets of 80, 200, and 800 Square D0 demonstrations and test on held-out D0 and on Square D1. The graph model with messages disabled retains the model structure and sets incoming messages to zero. Each configuration uses seeds **101–105**, for 60 trained models in all. [Forecast protocol and full results](reports/square_forecast/README.md)

The table reports position error in centimeters, averaged over the gripper, the nut, and the three horizons. Each entry gives the five-seed mean ± sample standard deviation (SD). Lower is better.

| Test set | Predictor | 80 demos | 200 demos | 800 demos |
| --- | --- | ---: | ---: | ---: |
| D0 | History MLP | 0.3296 ± 0.0049 | 0.2548 ± 0.0051 | 0.1984 ± 0.0023 |
| D0 | GRU | 0.3243 ± 0.0060 | 0.2468 ± 0.0028 | 0.1806 ± 0.0018 |
| D0 | **Temporal GNN** | **0.3095 ± 0.0058** | **0.2334 ± 0.0033** | **0.1677 ± 0.0013** |
| D0 | Temporal GNN, messages off | 0.3253 ± 0.0015 | 0.2505 ± 0.0033 | 0.1824 ± 0.0024 |
| D1 | History MLP | 2.5218 ± 0.2770 | 2.2051 ± 0.1550 | 2.6104 ± 0.4003 |
| D1 | GRU | 1.7248 ± 0.1803 | 1.5360 ± 0.0605 | 1.4381 ± 0.0627 |
| D1 | **Temporal GNN** | **1.2005 ± 0.0275** | **1.1715 ± 0.0649** | **1.1815 ± 0.0377** |
| D1 | Temporal GNN, messages off | 1.2552 ± 0.0490 | 1.1831 ± 0.0524 | 1.2094 ± 0.0467 |

![Learning curves for D0 and D1, with error bars showing standard deviation across five training seeds](reports/square_forecast/results/analysis/data_efficiency.png)

Temporal GNN had the lowest mean error at all three data sizes on both test sets. With 800 demonstrations, its error was **7.1% lower on D0** and **17.8% lower on D1** than GRU's. Turning messages off increased the mean error in all six comparisons. The paired intervals exclude zero for all three D0 comparisons and for D1 at 80 demonstrations. [Per-seed errors and paired intervals](reports/square_forecast/results/analysis/analysis.json)

<details>
<summary>Forecast error by prediction horizon and object</summary>

![Gripper and square nut forecast errors at 0.05, 0.25, and 0.50 seconds on D0 and D1](reports/square_forecast/results/analysis/horizons.png)

</details>

## 2. Choosing actions with behavior cloning

We train four policies on the same 1,000 Square D1 demonstrations. Flat GRU, History MLP, and Temporal GNN use the same physical state information and the same type of action head. BC-RNN is the LSTM baseline with the original low-dimensional observations. Each trained policy runs on the same **100 initial scenes (950000–950099)**, with up to 400 simulation steps per episode. The entries below are official assembly success rates. Seed SD is shown in percentage points (pp). [Simulator protocol and results](reports/square_bc/formal_results.md#shared-scene-policy-comparison)

| Policy | 101 | 102 | 103 | 104 | 105 | Mean success ± seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC-RNN | 67% | 72% | 68% | 63% | 56% | 65.2% ± 6.1 pp |
| Flat GRU + BC | 31% | 25% | 22% | 35% | 37% | 30.0% ± 6.4 pp |
| History MLP + BC | 20% | 18% | 21% | 11% | 12% | 16.4% ± 4.6 pp |
| **Temporal GNN + BC** | **68%** | **65%** | **63%** | **72%** | **68%** | **67.2% ± 3.4 pp** |

![Success rates for the four BC policies. Small dots show individual seeds and diamonds with bars show the mean and one seed standard deviation](reports/square_bc/policy_success.png)

Temporal GNN improved on Flat GRU by **37.2 pp** (paired 95% interval **29.0 to 45.2**) and on History MLP by **50.8 pp** (**41.0 to 60.0**). Its **2.0 pp** advantage over BC-RNN has a paired interval of **−8.2 to 11.4 pp**, so the comparison leaves the ordering of those two policies uncertain. [Formal simulator summary](reports/square_bc/formal_summary.json)

## 3. Choosing actions with predicted outcomes

We hold the Temporal GNN + BC policy fixed and let the corresponding seed of the forecast model score its proposed actions. The D0 validation set selected the **Temporal GNN trained on 800 demonstrations**. Its mean five-step horizontal prediction error during alignment was **0.1609 cm** on D0 validation. The controller was evaluated on the original BC scene pool and on a separate 100-scene pool. Within each pool, the two methods share the same BC weights, initial states, and policy sampling seeds. [Forecast selection](reports/square_forecast/results/predictor_selection.json) · [Paired simulator results](reports/square_bc/formal_results.md)

| Scene pool | Policy | 101 | 102 | 103 | 104 | 105 | Mean success ± seed SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared with BC (950000–950099) | Pure BC | 68% | 65% | 63% | 72% | 68% | 67.2% ± 3.4 pp |
| Shared with BC (950000–950099) | BC + forecast reranking | 70% | 65% | 65% | 76% | 64% | 68.0% ± 5.0 pp |
| Independent (2410000–2410099) | Pure BC | 64% | 55% | 73% | 73% | 50% | 63.0% ± 10.4 pp |
| Independent (2410000–2410099) | BC + forecast reranking | 65% | 60% | 71% | 75% | 56% | 65.4% ± 7.8 pp |

| Scene pool | Failure → success | Success → failure | Mean change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Shared with BC | 25 | 21 | +0.8 pp | −3.4 to +5.0 pp |
| Independent | 28 | 16 | +2.4 pp | −1.8 to +6.8 pp |

![Mean paired effect of forecast reranking on both scene pools. Both 95 percent intervals cross zero](reports/square_bc/reranking_effect.png)

On the shared pool, **46 of 500 paired episodes** changed outcome, for a net gain of four successes. Both paired intervals include zero, so the gain from the strongest offline predictor remains uncertain. [Shared-scene evaluation](reports/square_bc/shared_pool_summary.json) · [Independent evaluation](reports/square_bc/formal_summary.json)

## 4. SVReg follow-up

We evaluate Harish's latent subgoal scorer and three geometric predictors on the shared BC scene pool. All four rerankers use the same frozen BC proposer per seed. The three geometric predictors share the training data, architecture, and scoring rule. The original forecast and pure BC rows provide the matched reference rates. [SVReg protocol](docs/square_svreg_protocol.md)

| Policy | 101 | 102 | 103 | 104 | 105 | Mean success ± seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Temporal GNN + BC | 68% | 65% | 63% | 72% | 68% | 67.2% ± 3.4 pp |
| BC + original supervised forecast | 70% | 65% | 65% | 76% | 64% | 68.0% ± 5.0 pp |
| BC + Harish's latent SVReg scorer | 67% | 67% | 63% | 69% | 54% | 64.0% ± 6.0 pp |
| **BC + geometry only** | **70%** | **67%** | **66%** | **77%** | **65%** | **69.0% ± 4.8 pp** |
| BC + geometry with global SVReg | 66% | 66% | 66% | 76% | 64% | 67.6% ± 4.8 pp |
| BC + geometry with edge SVReg | 69% | 68% | 66% | 76% | 61% | 68.0% ± 5.4 pp |

Geometry only had the highest observed success rate, **+1.8 pp** versus pure BC (paired 95% interval **−2.6 to +6.4 pp**). Edge SVReg had lower D0 validation errors than global SVReg, and their assembly success difference was **+0.4 pp** (paired 95% interval **−3.6 to +3.8 pp**). This comparison leaves the effect of SVReg on assembly success uncertain. [Full SVReg results and verification](reports/square_svreg/README.md)

## 5. Direct graph policies for the full assembly

We trained a graph actor with separate action heads for approach, grasp and transport, and insertion. It chooses translation, rotation, and the gripper command at every step. We compared original delta commands, object-frame absolute targets, and absolute targets plus edge SVReg. Each arm used seeds 101–105 and the same shared scenes as pure BC. [Direct graph-policy protocol](docs/square_graph_actor_protocol.md)

| Policy | Shared scenes | Fresh confirmation scenes |
| --- | ---: | ---: |
| **Pure Temporal GNN + BC** | **67.2% ± 3.4 pp** | **60.8% ± 5.8 pp** |
| GNN + delta actions | 45.0% ± 10.8 pp | — |
| GNN + absolute pose targets | 51.8% ± 7.6 pp | — |
| GNN + absolute targets and edge SVReg | 48.6% ± 9.2 pp | 45.4% ± 3.7 pp |

The phase-conditioned actor had lower observed success than pure graph BC on both pools. Validation selected the edge-SVReg policy for fresh-scene confirmation. Its paired difference from pure BC on that pool was **−15.4 pp** (95% interval **−25.4 to −6.2 pp**). [Per-seed results and verification](reports/square_graph_actor/README.md)

## Earlier work and reproduction

The earlier Square, Stack, and GRAIL forecasting studies and a separate Square policy comparison are documented in the archive. The reproduction guide covers data, setup, and evaluation. [Archived README](README_OLD.md) · [Reproduction guide](docs/reproduction.md) · [Project progress](docs/progress.md)

The two control figures can be regenerated from the published JSON summaries with `python -m robot_dynamics.plot_square_control`.
