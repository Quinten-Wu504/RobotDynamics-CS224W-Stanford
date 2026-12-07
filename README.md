# Choosing the Next Action in Robot Assembly

A CS224W project on MimicGen Square. The robot must grasp a square nut, align it with a peg, and insert it. We ask whether predicting how each possible action will move the nut helps the robot choose its next action and complete more assemblies.

## Approach

A policy trained by behavior cloning (BC) uses recent observations of the robot and scene to propose a single action. During alignment, we consider that action and six small translation adjustments. A dynamics model predicts where the nut would be five steps after each candidate. The controller chooses the candidate with the smallest predicted horizontal offset from the peg, executes its first step, and observes the scene again. The BC policy controls the rest of the episode.

## Experiments and results

### Predicting the effect of an action

Given the recent scene history and a sequence of actions, History MLP, GRU, and Temporal GNN models predict the positions of the end effector and nut. We compare prediction error at different training set sizes and use a Temporal GNN with messages disabled to test the contribution of message passing.

**Available result.** In the earlier three-seed experiment, the Temporal GNN had lower mean position error than the History MLP and GRU at all three training set sizes on both D0 and D1. The table shows the 800-demonstration comparison. Models were trained on D0. Each entry is the mean position error in centimeters across the end effector, nut, and three prediction horizons.

| Predictor | Held-out D0 | D1 |
| --- | ---: | ---: |
| History MLP | 0.197 | 2.414 |
| GRU | 0.179 | 1.451 |
| Temporal GNN | **0.167** | **1.201** |

The five-seed comparison, including the message-passing control, is pending. [Earlier Square prediction results](reports/stage8/README.md)

### Choosing actions with behavior cloning

We compare an LSTM-based BC-RNN, flat GRU, History MLP, and Temporal GNN on Square D1. The flat GRU, History MLP, and Temporal GNN receive the same physical state information and use the same type of action head. Each policy executes one action at a time. The outcome is assembly success in simulation.

**Result.** The matched four-policy comparison is pending.

### Choosing actions with predicted outcomes

We compare the same BC policy with and without prediction-based reranking on paired initial scenes. We select the prediction model using D0 validation demonstrations. The primary outcome is the difference in assembly success rate. This experiment tests whether using predicted outcomes to choose between nearby actions helps the robot finish the task.

**Result.** The paired simulation comparison is pending.

## Earlier work and reproduction

The [archived README](README_OLD.md) documents earlier experiments, including the Square, Stack, and GRAIL forecasting studies and a separate Square policy comparison. The [reproduction guide](docs/reproduction.md) covers data, setup, and evaluation for those experiments.
