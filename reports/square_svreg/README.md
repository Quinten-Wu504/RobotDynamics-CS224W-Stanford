# Square D1 SVReg results

All 20 training runs and 2,000 new simulator rollouts completed on December 8, 2026. We compared four new rerankers and reused the results for pure Temporal GNN + BC and supervised forecast reranking. Each method uses training seeds 101–105, 100 scenes per seed (950000–950099), and the same BC proposer checkpoint for a given seed. [Protocol](../../docs/square_svreg_protocol.md) · [Machine-readable results](summary.json)

## Assembly success

| Policy | 101 | 102 | 103 | 104 | 105 | Successes | Mean success ± seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Temporal GNN + BC | 68% | 65% | 63% | 72% | 68% | 336/500 | 67.2% ± 3.4 pp |
| BC + original supervised forecast | 70% | 65% | 65% | 76% | 64% | 340/500 | 68.0% ± 5.0 pp |
| BC + Harish's latent SVReg scorer | 67% | 67% | 63% | 69% | 54% | 320/500 | 64.0% ± 6.0 pp |
| **BC + geometry only** | **70%** | **67%** | **66%** | **77%** | **65%** | **345/500** | **69.0% ± 4.8 pp** |
| BC + geometry with global SVReg | 66% | 66% | 66% | 76% | 64% | 338/500 | 67.6% ± 4.8 pp |
| BC + geometry with edge SVReg | 69% | 68% | 66% | 76% | 61% | 340/500 | 68.0% ± 5.4 pp |

| Paired comparison | Failure → success | Success → failure | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Harish's scorer vs. pure BC | 64 | 80 | −3.2 pp | −11.6 to +5.2 pp |
| Geometry only vs. pure BC | 29 | 20 | +1.8 pp | −2.6 to +6.4 pp |
| Global SVReg vs. pure BC | 26 | 24 | +0.4 pp | −4.2 to +4.8 pp |
| Edge SVReg vs. pure BC | 27 | 23 | +0.8 pp | −4.6 to +5.6 pp |
| Geometry only vs. original forecast | 16 | 11 | +1.0 pp | −1.8 to +3.8 pp |
| Global SVReg vs. geometry only | 10 | 17 | −1.4 pp | −4.2 to +1.8 pp |
| Edge SVReg vs. geometry only | 9 | 14 | −1.0 pp | −4.0 to +1.8 pp |
| Edge SVReg vs. global SVReg | 18 | 16 | +0.4 pp | −3.6 to +3.8 pp |

Geometry only had the highest observed success rate. Its advantage over pure BC corresponds to nine net successes, and its advantage over the original forecast reranker corresponds to five. The paired intervals include zero throughout. Harish's scorer had the largest turnover in outcomes, with 144 flips versus pure BC and 16 fewer net successes. Its intervention schedule, training data, and scoring rule differ from those of the geometric models.

## Geometry prediction on D0 validation

These are five-step errors on the 2,308 alignment windows from 100 held-out D0 validation demonstrations. The checkpoint for each seed was selected on horizontal error on these same windows. These figures describe validation performance. The simulator table is the D1 closed-loop result.

| Geometry predictor | Horizontal error (cm) | Height error (cm) | Relative rotation error (°) |
| --- | ---: | ---: | ---: |
| Geometry only | **0.179 ± 0.003** | **0.112 ± 0.018** | **1.54 ± 0.07** |
| Global SVReg | 0.396 ± 0.007 | 0.219 ± 0.025 | 4.78 ± 0.44 |
| Edge SVReg | 0.270 ± 0.009 | 0.159 ± 0.013 | 2.53 ± 0.25 |

Edge SVReg retained more geometric accuracy than global SVReg at the tested weight. Both regularized variants had higher validation error than geometry only, and the closed-loop comparison leaves the effect of the regularizer uncertain.

## Verification

Both queues exited with code 0. The reference queue finished at 21:08 UTC and the geometry queue at 22:23 UTC on December 8. The audit verified all 20 selected checkpoint hashes and matched the initial-state and fixture fingerprints across 2,000 new and 1,000 reused rollouts. All 3,000 compared rollout records were free of physics errors. The audit also independently reproduced all seed success counts and 11 paired bootstrap contrasts. The shared scene pool was previously used for the pure BC and original forecast comparison. [Original shared-pool results](../square_bc/formal_results.md#shared-scene-policy-comparison)
