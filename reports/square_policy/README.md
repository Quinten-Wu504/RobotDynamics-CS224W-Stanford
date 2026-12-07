# Square D1 closed-loop results

Flat GRU with a deterministic action head obtained the highest average test success rate at **27.0%**. The Temporal GNN and Flow variants achieved lower mean success under this matched-observation protocol. The full run completed all 20 configurations and 2,000 final rollouts, with no recorded physics exceptions. The driver ran for 15 h 41 min on an RTX 4090 D and exited normally.

## Formal setup

Each policy uses the same 800 Square D1 training demonstrations, 113,139 training windows and four-frame input. Observations comprise the end effector, nut, peg and table. Both encoder variants use coordinates relative to the observed peg. All policies predict eight actions and execute two before replanning. Training used five seeds, 30 epochs and 30,000 updates per configuration. Every fifth epoch used 30 validation resets for model selection, with ties resolved in favor of the earlier epoch. The final 100 resets were shared across all models and seeds and opened after checkpoint selection was sealed. [Frozen protocol](../../docs/square_policy_protocol.md)

## Final test results

Each seed column reports successes out of 100. The standard deviation is across training seeds, in percentage points. Test scenes are repeated across seeds, so 500 rollouts per model still represent 100 distinct initial scenes.

| Policy | Seed 101 | 102 | 103 | 104 | 105 | Mean ± seed SD | Mean replan time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat GRU + MSE | 34 | 40 | 19 | 14 | 28 | **27.0% ± 10.6 pp** | 5.20 ms |
| Temporal GNN + MSE | 19 | 19 | 4 | 16 | 19 | 15.4% ± 6.5 pp | 7.29 ms |
| Flat GRU + Flow | 16 | 11 | 13 | 12 | 12 | 12.8% ± 1.9 pp | 7.90 ms |
| Temporal GNN + Flow | 4 | 4 | 9 | 11 | 9 | 7.4% ± 3.2 pp | 10.10 ms |

| Matched comparison | Difference in success | Exploratory 95% interval |
| --- | ---: | ---: |
| Graph minus flat, with MSE | −11.6 pp | [−21.4, −2.0] pp |
| Graph minus flat, with Flow | −5.4 pp | [−11.8, +1.2] pp |
| Flow minus MSE, with flat GRU | −14.2 pp | [−25.4, −3.6] pp |
| Flow minus MSE, with GNN | −8.0 pp | [−16.8, +0.8] pp |

Intervals jointly resample paired training seeds and shared reset scenes. With five training seeds they are approximate, and they are reported without a multiple-comparison adjustment. The observed graph and Flow differences are strongest with an MSE head and a flat encoder, respectively. Flat MSE led on four of the five individual seeds. Performance varies substantially across seeds and the finding applies to these four implementations and their fixed settings. The encoder comparison changes how history and entities are processed and does not isolate graph messages from every other encoder difference.

## What the rollouts show

| Policy | Reached approach proxy | Reached lift proxy | Reached alignment proxy | Completed assembly |
| --- | ---: | ---: | ---: | ---: |
| Flat GRU + MSE | 426 | 260 | 208 | 135 |
| Temporal GNN + MSE | 433 | 192 | 133 | 77 |
| Flat GRU + Flow | 419 | 175 | 121 | 64 |
| Temporal GNN + Flow | 452 | 192 | 111 | 37 |

Counts are out of 500 for each policy. Approach, lift and alignment are geometric indicators recorded whenever a threshold is reached during a rollout. They are not contact labels or a strictly nested sequence. Graph Flow approached the nut most often and completed assembly least often. The stronger separation shows up in the later indicators and success, which motivates inspecting grasp, transport and insertion behavior. These counts alone cannot identify which action caused a failed assembly.

This is a D1-trained policy tested on new D1 resets. The earlier Square report trains on D0, supplies recorded future actions, and measures D1 position prediction errors. The two studies ask different questions. Harish's separate Square D1 policies also differ in observation fields, demonstrator count, action head, checkpoint rule and reset seeds. Their success rates are contextual references. The present results do not establish a general ranking of graph models or flow matching, and do not test JEPA, SVReg or SADL in this matrix. [Earlier forecasting report](../stage10/README.md)

## Archive and checks

- [Manifest](formal/manifest.json), [normalizer](formal/normalization.json), [selection seal](formal/selection_seal.json) and [test access record](formal/evaluation/access.json) retain the data, source and checkpoint identities.
- [Formal directory](formal/) contains every training record, all 20 evaluation files and the original [server summary](formal/evaluation/summary.json). The [offline verification](formal_verification.json) independently recomputes the rates, phase counts, replan times and the four paired intervals, and checks all 2,000 rollout records. It confirms that the archived reset hashes match for all methods and seeds and that checkpoint selection matches the validation rule.
- Logged computation took about 5.08 h of updates, 6.83 h of validation and 3.77 h of final simulation. The [exit marker](formal/exit_code.txt) records a clean finish. The finish time was read from that marker's modification time on AutoDL.
- Formal training and evaluation used clean commit `8c3b795fed432ea147b7ea34be53f908507d9a8b`. All 20 weight hashes were checked on the server against the seal. Weights are retained in `/root/autodl-tmp/square-policy-8c3b795/outputs/formal`. The audited D1 cache is in the original repository's `outputs/stage8/square_d1.hdf5` on the same server.

Recompute the archived results locally with the base environment and no simulator:

```bash
python scripts/verify_square_policy_archive.py reports/square_policy/formal
```

## Earlier smoke and observation checks

The four-arm CUDA-to-MuJoCo smoke matrix used eight demonstrations, 1,094 action windows, seed 101 and 120 optimizer updates per policy. The scores below were only used to verify execution and estimate runtime.

| Policy | Trainable parameters | Update time for 120 steps | Validation successes | Separate smoke successes | Mean replan time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat GRU + MSE | 166,456 | 2.82 s | 0/3 | 0/3 | 3.88 ms |
| Temporal GNN + MSE | 159,416 | 4.72 s | 0/3 | 0/3 | 5.57 ms |
| Flat GRU + Flow | 177,400 | 2.46 s | 0/3 | 0/3 | 5.99 ms |
| Temporal GNN + Flow | 170,360 | 3.98 s | 0/3 | 0/3 | 7.45 ms |

Selection used smoke scenes 1790000–1790002. Standalone evaluation loaded all four sealed checkpoints and used smoke scenes 1790100–1790102. Initial state hashes matched across arms, including the peg and table geometry. All 12 final smoke rollouts reached their recorded termination without a MuJoCo physics exception. These four zero-success counts have no comparative value at this training budget. The [evaluation summary](smoke/evaluation/summary.json) and per-arm records retain progress proxies and replan timings.

The [live observation check](observation_parity.json) compares restored simulator observations with the D1 numeric cache on three frames each from `demo_0` and `demo_499`. The largest difference is `3.33e-16`. An [expert playback check](expert_playback.json) recovered simulator success for two of three fixed recorded initial states using their recorded actions. A restored state does not include the recorded controller's entire history, and the remaining replay did not reproduce success. The Windows CPU and Linux suites each passed 68 tests before the formal launch.
