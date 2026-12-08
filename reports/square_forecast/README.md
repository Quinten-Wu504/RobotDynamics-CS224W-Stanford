# Square action-conditioned forecasts

The comparison uses 80, 200, and 800 nested D0 training demonstrations, four supervised models, and seeds 101–105. It adds the messages-disabled Temporal GNN control to the History MLP, flat GRU, and Temporal GNN. The held-out reports measure location errors on recorded D0 and D1 actions. A separate D0 validation selection chooses the forecast model for the later action-reranking experiment. [Experiment plan](../../docs/square_prediction_control_plan.md)

## Results

All **60 training runs and 124 evaluation sets** completed on AutoDL in 11 h 53 min 50 s. The run used clean commit `b1daabf289ec6a537f94bb05423d5c6081edd898`. The numbers below are mean position error in cm ± sample standard deviation across training seeds 101–105.

| Evaluation split | Predictor | 80 demonstrations | 200 demonstrations | 800 demonstrations |
| --- | --- | ---: | ---: | ---: |
| D0 | History MLP | 0.3296 ± 0.0049 | 0.2548 ± 0.0051 | 0.1984 ± 0.0023 |
| D0 | GRU | 0.3243 ± 0.0060 | 0.2468 ± 0.0028 | 0.1806 ± 0.0018 |
| D0 | Temporal GNN | **0.3095 ± 0.0058** | **0.2334 ± 0.0033** | **0.1677 ± 0.0013** |
| D0 | Temporal GNN, messages disabled | 0.3253 ± 0.0015 | 0.2505 ± 0.0033 | 0.1824 ± 0.0024 |
| D1 | History MLP | 2.5218 ± 0.2770 | 2.2051 ± 0.1550 | 2.6104 ± 0.4003 |
| D1 | GRU | 1.7248 ± 0.1803 | 1.5360 ± 0.0605 | 1.4381 ± 0.0627 |
| D1 | Temporal GNN | **1.2005 ± 0.0275** | **1.1715 ± 0.0649** | **1.1815 ± 0.0377** |
| D1 | Temporal GNN, messages disabled | 1.2552 ± 0.0490 | 1.1831 ± 0.0524 | 1.2094 ± 0.0467 |

The Temporal GNN gives the lowest mean error at every data size on both splits. Using 800 D0 demonstrations, it reduces mean error by 7.1% on held-out D0 and 17.8% on D1 relative to GRU. Its D1 mean stays near 1.2 cm across all three training sizes.

The message-enabled model has lower mean error than its messages-disabled control in all six comparisons. The paired 95% intervals exclude zero at all three D0 sizes and at 80 demonstrations on D1. The D1 intervals include zero at 200 and 800 demonstrations. [Per-seed data and paired intervals](results/analysis/analysis.json)

![Forecast error across D0 training set sizes](results/analysis/data_efficiency.png)

## Forecast model for reranking

The D0 validation rule chose the **800-demonstration Temporal GNN**. On 2,308 alignment windows from 100 validation episodes, its five-step horizontal error averaged **0.1609 cm**, followed by GRU at 0.1651 cm, History MLP at 0.1768 cm, and Temporal GNN with messages disabled at 0.1859 cm. The five seed-matched checkpoints were recorded before D0/D1 test access. The next closed-loop comparison measures how this predictor affects assembly success. [Validation selection and checkpoint hashes](results/predictor_selection.json)

## Verification and artifacts

The closeout checked all 60 checkpoint reloads and 124 episode-file hashes. It independently recalculated each evaluation set's primary score from episode records and reproduced all 24 aggregate means and sample standard deviations. The run exited with code 0. Full checkpoints and episode records are retained on AutoDL. [Verification](results/verification.json) · [Summary table](results/analysis/summary.csv) · [Per-horizon and per-entity metrics](results/analysis/groups.csv) · [Paired contrasts](results/analysis/paired_contrasts.csv)

## Running the matrix

From a clean checkout, run with the two numeric caches recorded in [the split manifest](../stage3/manifest.json). Set `SQUARE_FORECAST_PYTHON` to the training Python executable when it lives outside the checkout.

```bash
mkdir -p "$RUN_OUTPUT"
nohup setsid bash scripts/run_square_forecast.sh "$D0_CACHE" "$D1_CACHE" "$RUN_OUTPUT" \
  >> "$RUN_OUTPUT/driver.log" 2>&1 < /dev/null &
```

The pipeline writes per-epoch checkpoints and runs all 60 configurations, independent validation reloads, forecast selection, test evaluation, analysis, and plots. It reuses verified completed work when restarted from the same checkout and output directory. The output lock prevents duplicate jobs. `progress.json` records the active run and completed count. A successful pipeline writes `0` to `pipeline.exit` after the analysis and plots finish.

The current output directory is `/root/autodl-fs/RobotDynamics-CS224W-Stanford-forecast/b1daabf/formal`. The driver uses the separate pinned checkout on AutoDL. Checkpoints and logs are on persistent storage so the same queue can resume there if the instance is interrupted.

The forecast selection measures five-step horizontal nut displacement errors on lifted, not-yet-aligned D0 validation windows. The geometric filter requires five consecutive frames more than 4 cm above the initial nut height. Alignment is reached after three consecutive frames above 3 cm and within 3 cm horizontally of the peg after lift. It uses recorded positions and serves as a proxy for the simulator's contact-based monitoring. `predictor_selection.json` records window counts, the ranking, and the five checkpoint hashes for the selected model.
