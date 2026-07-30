# R2f redistribution — base -> R2f transition matrix (EXPLORATORY)

> Pre-registered W1-W4 verdict (FAIL, W4) is unchanged; this is post-hoc analysis.

## Public, by group

| group | n | fixed | broken | unchanged_pass | unchanged_fail | net |
|---|---|---|---|---|---|---|
| **ALL PUBLIC** | 155 | 13 | 10 | 49 | 83 | +3 |
| counters | 10 | 4 | 0 | 1 | 5 | +4 |
| edge | 21 | 2 | 1 | 2 | 16 | +1 |
| fsm | 29 | 3 | 1 | 1 | 24 | +2 |
| non_sequential | 82 | 4 | 7 | 43 | 28 | -3 |
| other_sequential | 3 | 0 | 0 | 1 | 2 | +0 |
| shift | 10 | 0 | 1 | 1 | 8 | -1 |

## Public, by both_fail membership

| set | n | fixed | broken | unchanged_pass | unchanged_fail | net |
|---|---|---|---|---|---|---|
| in_both_fail_91 | 91 | 10 | 0 | 0 | 81 | +10 |
| not_both_fail_64 | 64 | 3 | 10 | 49 | 2 | -7 |

## Cross-cutting 2x2: sequential x both_fail membership (public)

> The two partitions RESULTS.md quoted (`not_both_fail net -7`, `non_sequential net -3`) cross-cut. These four disjoint cells reconcile both.

| row \\ col | in_both_fail (base_pass, r2f_pass, fixed, broken, net) | not_both_fail (base_pass, r2f_pass, fixed, broken, net) |
|---|---|---|
| sequential | 0, 7, 7, 0, +7 | 9, 8, 2, 3, -1 |
| non_sequential | 0, 3, 3, 0, +3 | 50, 44, 1, 7, -6 |

_Reconciliation: sum fixed=13 (expect 13), broken=10 (expect 10), net=+3 (expect +3), n=155 (expect 155); non_sequential row net=-3 (expect W4 -3) => OK._

## Named regressions

| id | split | category | base_rung | r2f_rung | failure note |
|---|---|---|---|---|---|
| Prob008_m2014_q4h | public | arithmetic | tests_passed | synthesizes | compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic) |
| Prob030_popcount255 | public | counters | tests_passed | simulates | simulates but no clean synthesis; fails functional tests |
| Prob036_ringer | public | combinational_gates | tests_passed | synthesizes | compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic) |
| Prob050_kmap1 | public | combinational_gates | tests_passed | synthesizes | compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic) |
| Prob097_mux9to1v | public | mux_decoder_encoder | tests_passed | synthesizes | compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic) |
| Prob126_circuit6 | public | combinational_gates | tests_passed | synthesizes | compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic) |
| Prob131_mt2015_q4 | public | combinational_gates | tests_passed | synthesizes | testbench does not compile |
| xnor2 | held | comparators | tests_passed | synthesizes | compiles/simulates/synthesizes but fails functional tests (fluent, wrong logic) |

_7 non-seq broke, 4 fixed => W4 net regression = 3; non-seq fixes (offsetting): Prob029_m2014_q4g, Prob079_fsm3onehot, Prob100_fsm3comb, Prob123_bugs_addsubz._

## Abstention / latches / synthesis (public)

- abstention base 0/155 vs R2f 0/155
- latches_inferred base 7 vs R2f 8
- synthesizes base 143 vs R2f 146

## Claim

SUPPORTED: targeted imitation SFT moved capability between categories rather than adding it. Net public change is +3 problems (indistinguishable from noise, McNemar p~0.68), decomposing into 13 fixed and 10 broken. The fixes are localized to the sequential shared-ceiling both_fail set (all 10 both_fail fixes, 0 both_fail regressions), while the breaks fall on previously-passing (mostly combinational) problems ({'non_sequential': 7, 'edge': 1, 'shift': 1, 'fsm': 1}). Non-seq shows 7 regressions offset by 4 fixes (W4 net -3). Capability was redistributed toward the trained distribution, not increased.
