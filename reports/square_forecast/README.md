# Square action-conditioned forecasts

The comparison uses 80, 200, and 800 nested D0 training demonstrations, four supervised models, and seeds 101–105. It adds the messages-disabled Temporal GNN control to the History MLP, flat GRU, and Temporal GNN. The held-out reports measure location errors on recorded D0 and D1 actions. A separate D0 validation selection chooses the forecast model for the later action-reranking experiment. [Experiment plan](../../docs/square_prediction_control_plan.md)

## Status

The full matrix started on AutoDL at **2026-12-07 18:57 UTC** from clean commit `b1daabf289ec6a537f94bb05423d5c6081edd898`. The first active run was `temporal_gnn_supervised_n80_s101`. A separate SSH connection verified that the driver (PID 3860) had its own session, no terminal, and standard input connected to `/dev/null`. The formal results are pending.

The workflow check completed all four model variants and 12 prediction sets using D0 validation episodes. It passed checkpoint reload, forecast selection, evaluation, and generation of the three analysis figures. The validation geometry filter identified 2,308 windows across 100 episodes. These checks establish that the pipeline runs end to end. The formal D0 test and D1 evaluation are separate. Both numeric cache hashes matched the split manifest, and the repository test suite passed 69 tests before launch.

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
