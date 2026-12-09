# Square D1 direct graph policy results

The full matrix completed on December 9, 2026 at 10:03 UTC. It trained 15 policies for 30,000 updates each. The simulator ran 1,350 validation episodes, 1,500 new shared-scene episodes, and 1,000 fresh confirmation episodes. The same five training seeds (101–105) are reported throughout. [Protocol](../../docs/square_graph_actor_protocol.md) · [Machine-readable results](summary.json)

## Shared scenes

Each seed uses the original 100 common scenes (950000–950099). The pure BC row reuses the archived Temporal GNN policy with a single-step GMM action head. All three new policies use the phase-conditioned graph actor.

| Policy | 101 | 102 | 103 | 104 | 105 | Mean success ± seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure Temporal GNN + BC** | **68%** | **65%** | **63%** | **72%** | **68%** | **67.2% ± 3.4 pp** |
| GNN + delta actions | 28% | 45% | 57% | 51% | 44% | 45.0% ± 10.8 pp |
| GNN + absolute pose targets | 52% | 47% | 61% | 57% | 42% | 51.8% ± 7.6 pp |
| GNN + absolute targets and edge SVReg | 49% | 42% | 37% | 57% | 58% | 48.6% ± 9.2 pp |

| Paired comparison | Mean difference | Paired 95% interval |
| --- | ---: | ---: |
| Delta actions vs. pure BC | −22.2 pp | −34.4 to −9.8 pp |
| Absolute targets vs. pure BC | −15.4 pp | −25.0 to −4.8 pp |
| Absolute targets and edge SVReg vs. pure BC | −18.6 pp | −27.4 to −9.4 pp |
| Absolute targets vs. delta actions | +6.8 pp | −4.2 to +18.0 pp |
| Edge SVReg vs. the same absolute policy | −3.2 pp | −16.6 to +9.6 pp |

## Fresh confirmation scenes

Validation selected one checkpoint per seed and chose the absolute-target policy with edge SVReg as the family for confirmation. Its 89 successes out of 150 validation runs led delta actions (86) and absolute targets alone (84). The family and checkpoints were fixed before the 100 confirmation scenes (2720000–2720099) were evaluated.

| Policy | 101 | 102 | 103 | 104 | 105 | Mean success ± seed SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure Temporal GNN + BC** | **64%** | **60%** | **64%** | **65%** | **51%** | **60.8% ± 5.8 pp** |
| GNN + absolute targets and edge SVReg | 48% | 43% | 40% | 48% | 48% | 45.4% ± 3.7 pp |

The new policy fell **15.4 pp** below pure BC on this pool (paired 95% interval **−25.4 to −6.2 pp**). It also had fewer lifted episodes (402 versus 444) and fewer episodes that reached the alignment threshold (325 versus 379). These are progress indicators and describe outcomes along the executed trajectories.

## Interpretation and verification

All three phase-conditioned graph policies underperformed the original single-step graph BC on the shared pool. Absolute targets had the best observed mean among the new policies there. The matched intervals leave the effects of absolute targets and of adding edge SVReg uncertain. The comparison with pure BC evaluates the full new actor, which also changes the temporal window, phase heads, training sampling, and action objective.

The audit verified the 45 evaluated checkpoint hashes, the validation choices, and the initial-state and fixture hashes across paired methods. It independently recalculated the success counts and six paired intervals. All 3,850 new episodes ran without physics errors.
