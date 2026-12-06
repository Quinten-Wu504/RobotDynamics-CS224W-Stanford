# Square D1 policy experiment

The four-arm CUDA-to-MuJoCo smoke matrix passed on the existing RTX 4090 D server. It used eight training demonstrations, 1,094 valid action windows, one training seed and 120 optimizer updates per policy. The frozen [five-seed protocol](../../docs/square_policy_protocol.md) is prepared. The formal 800-demonstration runs and their final scene set remain pending confirmation of the run-time budget.

| Policy | Trainable parameters | Update time for 120 steps | Validation successes | Separate smoke successes | Mean replan time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat GRU + MSE | 166,456 | 2.82 s | 0/3 | 0/3 | 3.88 ms |
| Temporal GNN + MSE | 159,416 | 4.72 s | 0/3 | 0/3 | 5.57 ms |
| Flat GRU + Flow | 177,400 | 2.46 s | 0/3 | 0/3 | 5.99 ms |
| Temporal GNN + Flow | 170,360 | 3.98 s | 0/3 | 0/3 | 7.45 ms |

Selection used smoke scenes 1790000–1790002. Standalone evaluation loaded all four sealed checkpoints and used smoke scenes 1790100–1790102. Initial state hashes matched across arms, including the peg and table geometry. All 12 final smoke rollouts reached their recorded termination without a MuJoCo physics exception. These four zero-success counts have no comparative value at this training budget. The [evaluation summary](smoke/evaluation/summary.json) and per-arm records retain progress proxies and replan timings.

The [live observation check](observation_parity.json) compares restored simulator observations with the existing D1 numeric cache on three frames each from `demo_0` and `demo_499`. The largest difference is `3.33e-16`. An [expert playback check](expert_playback.json) recovered simulator success for two of three fixed recorded initial states using their recorded actions. A restored state does not include the recorded controller's entire history, and the remaining replay failed to reproduce success. This playback check verifies that the evaluator detects completion in the working environment. The Windows CPU and Linux suites each passed 68 tests. The sealed training/evaluation source is `8c3b795fed432ea147b7ea34be53f908507d9a8b`.

Measured update and rollout times scale to roughly 16 hours for the five-seed protocol on this instance. The estimate includes about 4.9 hours of updates, 7.3 hours of validation rollouts and 3.5–4 hours of final rollouts. It excludes variable startup and I/O overhead. Policy success can shorten rollout time, while concurrent workloads or reinitialization may increase it. Peak PyTorch allocation during the small check was about 90 MiB, which describes those short runs.

The [manifest](smoke/manifest.json), [selection seal](smoke/selection_seal.json) and [access record](smoke/evaluation/access.json) identify the source, data, settings and checkpoint hashes. Only the smoke reset sets were evaluated by these new policies.
