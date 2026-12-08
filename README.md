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

**Result.** The matched four-policy comparison is pending.

### Choosing actions with predicted outcomes

We compare the same BC policy with and without prediction-based reranking on paired initial scenes. The D0 validation demonstrations selected the Temporal GNN as the predictor. The primary outcome is the difference in assembly success rate. This experiment tests whether using predicted outcomes to choose between nearby actions helps the robot finish the task.

**Result.** The paired simulation comparison is pending.

## Earlier work and reproduction

The [archived README](README_OLD.md) documents earlier experiments, including the Square, Stack, and GRAIL forecasting studies and a separate Square policy comparison. The [reproduction guide](docs/reproduction.md) covers data, setup, and evaluation for those experiments.
