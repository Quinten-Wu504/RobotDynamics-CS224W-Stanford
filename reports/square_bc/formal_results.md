# Square D1 simulator results

The original simulator suite completed 3,000 rollouts, and a follow-up added 500 reranking rollouts on the shared BC scene pool. All 3,500 rollouts completed with zero physics errors. Each row uses seeds 101–105 and 100 scenes per seed. Initial-state and fixture hashes matched within each scene pool. [Original suite](formal_summary.json) · [Shared-pool follow-up](shared_pool_summary.json)

## Shared-scene policy comparison

The four BC policies use checkpoints from epoch 300. The flat GRU, History MLP, and Temporal GNN use the same physical state information. BC-RNN uses the original low-dimensional observations. The evaluation scenes were 950000–950099 for all five rows. Reranking uses the same Temporal GNN BC checkpoint per seed and the forecast selected on D0.

| Policy | 101 | 102 | 103 | 104 | 105 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC-RNN | 67% | 72% | 68% | 63% | 56% | 65.2% ± 6.1 pp |
| Flat GRU + BC | 31% | 25% | 22% | 35% | 37% | 30.0% ± 6.4 pp |
| History MLP + BC | 20% | 18% | 21% | 11% | 12% | 16.4% ± 4.6 pp |
| Temporal GNN + BC | 68% | 65% | 63% | 72% | 68% | 67.2% ± 3.4 pp |
| Temporal GNN + BC with forecast reranking | 70% | 65% | 65% | 76% | 64% | 68.0% ± 5.0 pp |

Temporal GNN improved on flat GRU by 37.2 percentage points (paired 95% interval 29.0 to 45.2) and on History MLP by 50.8 points (41.0 to 60.0). Its difference from BC-RNN was 2.0 points (−8.2 to 11.4). The current four policies shared all 100 initial states. Of those, 89 had the same state hash as in the earlier archive.

The follow-up kept the predictor and candidate-scoring rule from the independent evaluation. On the shared BC pool, reranking raised success from 336/500 to 340/500. It turned 25 failures into successes and 21 successes into failures. The mean paired gain was **0.8 percentage points** (95% interval **−3.4 to 5.0 points**).

## Candidate reranking with a supervised forecast

The paired comparison uses scenes 2410000–2410099. For each seed, both arms use the same Temporal GNN BC checkpoint. The reranking arm uses the corresponding seed of the supervised Temporal GNN forecast selected on D0 validation data. The candidate scorer runs between lift and alignment and minimizes predicted horizontal nut–peg offset five steps ahead. We create a fresh simulator per rollout and use a reproducible policy sampling seed for both arms. [Forecast selection](../square_forecast/results/predictor_selection.json)

| Policy | 101 | 102 | 103 | 104 | 105 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Temporal GNN + BC | 64% | 55% | 73% | 73% | 50% | 63.0% ± 10.4 pp |
| Temporal GNN + BC with forecast reranking | 65% | 60% | 71% | 75% | 56% | 65.4% ± 7.8 pp |

Reranking turned 28 baseline failures into successes and 16 baseline successes into failures. The net gain was 12 successes across 500 paired rollouts, or **2.4 percentage points**. The paired 95% interval was **−1.8 to 6.8 points**. The bootstrap resamples both training seeds and scenes. Four seeds improved, with changes of +1, +5, −2, +2, and +6 points in seed order.

The controller scored candidates 24,070 times, averaging 4.2 ms per decision during the parallel run. The logs, per-episode records, and evaluated checkpoints are retained on AutoDL.
