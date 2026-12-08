# Choosing the Next Action in Robot Assembly

A CS224W project on MimicGen Square. The robot must grasp a square nut, align it with a peg, and insert it. We ask whether predicting how each possible action will move the nut helps the robot choose its next action and complete more assemblies.

## Approach

A policy trained by behavior cloning (BC) uses recent observations of the robot and scene to propose a single action. During alignment, we consider that action and six small translation adjustments. A dynamics model predicts where the nut would be five steps after each candidate. The controller chooses the candidate with the smallest predicted horizontal offset from the peg, executes its first step, and observes the scene again. The BC policy controls the rest of the episode.

## Experiments and results

### Predicting the effect of an action

Given the recent scene history and a sequence of actions, History MLP, GRU, and Temporal GNN models predict the positions of the end effector and nut. We compare prediction error at different training set sizes and use a Temporal GNN with messages disabled to test the contribution of message passing.

Across five training seeds, the Temporal GNN had the lowest mean prediction error at all three demonstration counts on both D0 and D1. The table shows mean position errors at 800 D0 training demonstrations, in centimeters across the end effector, nut, and three prediction horizons.

| Predictor | Held-out D0 | D1 |
| --- | ---: | ---: |
| History MLP | 0.1984 | 2.6104 |
| GRU | 0.1806 | 1.4381 |
| Temporal GNN | **0.1677** | **1.1815** |
| Temporal GNN, messages disabled | 0.1824 | 1.2094 |

With 800 demonstrations, the Temporal GNN reduced mean error relative to GRU by 7.1% on D0 and 17.8% on D1. The message-passing ablation favors the full graph model across all three D0 training sizes. On D1, the paired intervals for the ablation exclude zero at 80 demonstrations and include zero at 200 and 800. [Full forecast results](reports/square_forecast/README.md)

### Choosing actions with behavior cloning

We compare an LSTM-based BC-RNN, flat GRU, History MLP, and Temporal GNN on Square D1. The flat GRU, History MLP, and Temporal GNN receive the same physical state information and use the same type of action head. Each policy executes one action at a time. The outcome is assembly success in simulation.

On 100 shared D1 scenes per checkpoint, the mean assembly success rates across five seeds were **67.2%** for Temporal GNN + BC, **65.2%** for BC-RNN, **30.0%** for flat GRU + BC, and **16.4%** for History MLP + BC. The paired 95% intervals favor Temporal GNN over both flat encoders. Its 2.0-point difference from BC-RNN has an interval of −8.2 to 11.4 points. [Simulator results](reports/square_bc/formal_results.md#shared-scene-policy-comparison)

### Choosing actions with predicted outcomes

We compare the same BC policy with and without prediction-based reranking on paired initial scenes. The D0 validation demonstrations selected the Temporal GNN as the predictor. The primary outcome is the difference in assembly success rate. This experiment tests whether using predicted outcomes to choose between nearby actions helps the robot finish the task.

On the same scenes as the four-policy comparison, forecast reranking raised mean success from **67.2% to 68.0%** (paired 95% interval **−3.4 to 5.0 percentage points**). On the independent 100-scene pool, it raised success from **63.0% to 65.4%** (paired interval **−1.8 to 6.8 points**). [Results on both pools](reports/square_bc/formal_results.md#shared-scene-policy-comparison)

We are testing whether regularizing the forecast representation with SVReg helps the robot choose actions. One comparison uses Harish's pooled latent representation and demonstration subgoals. The other uses the same geometry predictor to compare SVReg on the pooled graph and on the nut–peg relation, with an unregularized geometry control. All four variants use the same 100 initial scenes and five pure BC checkpoints as the shared-scene comparison. [SVReg experiments](docs/square_svreg_protocol.md)

## Earlier work and reproduction

The [archived README](README_OLD.md) documents earlier experiments, including the Square, Stack, and GRAIL forecasting studies and a separate Square policy comparison. The [reproduction guide](docs/reproduction.md) covers data, setup, and evaluation for those experiments.
