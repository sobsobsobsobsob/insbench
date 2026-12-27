::: {#tbl-acceptance}
Table: The acceptance criteria of v0.1 to v0.4 and their recorded results. A criterion must hold in every world of the row unless it names a smaller number. Worlds are given by their `dgp_seed`.

| Stage | Criterion | Worlds | Recorded result | Verdict | Source |
| ------ | -------------------------------------------- | ------------ | ---------------------------------- | --------- | -------------- |
| v0.1 | Level 0: linear ceiling 1 up to rounding; Score of `PoissonGLM` at least 0.95; Wald $p$ of its coefficients at least 0.001 | 1000-1019 | smallest Score 0.9848, smallest $p$ 0.196; 20 / 20 worlds | holds | §9 |
| v0.1 | Level 1: additive ceiling at least 0.98; additive minus linear at least 0.08 | 1000-1019 | smallest additive ceiling 0.999983, smallest difference 0.1024; 20 / 20 worlds | holds | §9 |
| v0.1 | Level 2: one minus additive at least 0.08 | 1000-1019 | smallest value 0.1905; 20 / 20 worlds | holds | §9 |
| v0.1 | Levels 0-2: claim frequency of 1 000 000 policies within ±2 % of the target | 1000 | +0.23 %, −0.22 % and +0.32 % | holds | §9 |
| v0.2 | Levels 0-2: mean severity of 1 000 000 policies within ±5 % of the target, in three settings | 1000 | recorded as met, without values | holds | §10.10 |
| v0.2 | The severity knobs leave the features, the true frequency and the split unchanged | snapshots | recorded as met | holds | §10.10 |
| v0.2 | Level 0: Wald $p$ of the severity coefficients at least 0.001, on 200 000 policies | 1000-1019 | 19 of 20 worlds; $p$ = 1.06e-4 in world 1015 | **fails** | §10.10 |
| v0.2, amended | The same criterion on 1 000 000 policies, a size decided after that failure | 1000-1019 | 20 of 20 worlds; smallest $p$ 0.0453, world 1015 $p$ = 0.331 | holds | §10.10, D-179 |
| v0.2, amended | The same criterion on 1 000 000 policies in fresh worlds | 5000-5019 | 20 of 20 worlds; smallest $p$ 0.0645 | holds | §10.10, D-179 |
| v0.3 | L3.1: `PoissonGLMM` has a higher Score than the flat `PoissonGLM` in at least 18 of the 20 worlds | 2000-2019 | 20 of 20 worlds; smallest difference 0.4254, median 0.5535 | holds | §12.12, §13.12 |
| v0.3 | L3.2: the same against `PoissonGLM` without the columns `vehicle_model` and `postcode` | 2000-2019 | 20 of 20 worlds; smallest difference 0.0613, median 0.0763 | holds | §12.12, §13.12 |
| v0.3 | L3.3: the vehicle-model and postcode effects carry at least 0.08 of the variance of the true log frequency | 2000-2019 | 20 of 20 worlds; smallest share 0.1679 | holds | §12.12, §13.12 |
| v0.3 | Level 3: claim frequency of 1 000 000 policies within ±2 % of the target; new knobs leave unrelated outputs unchanged | 2000 | recorded as met | holds | §12.12, §13.12 |
| v0.3 | With drift switched on, every model scores lower out of time than on the random split, at levels 0-3 and in every world | 2000-2019 | 12 of 12 tests pass; smallest loss of a fitted model 0.1280 | holds | §12.12, §13.12 |
| v0.4 | A1: without defects the data are those of v0.3, bit for bit | fast tests | recorded as met | holds | §13.12 |
| v0.4 | A2: defects change the observed records only, in seven settings | 3000 | met in every setting | holds | §13.12 |
| v0.4 | A3: every evaluation uses the clean truth, and the oracle scores exactly 1 | 3000-3019 | no failure, both splits, three targets | holds | §13.12 |
| v0.4 | L4.1: every baseline fits the defective data and predicts finite positive values | 3000-3019 | every fit in every world | holds | §13.12 |
| v0.4 | L4.2: each of six models scores lower with the defects than without, in at least 18 of the 20 worlds | 3000-3019 | 20 of 20 worlds for each model; smallest drop 0.033 (`PoissonGAM` without the two columns) | holds | §13.12 |
| v0.4 | L4.3: vehicle-model and postcode share at least 0.08; one minus additive at least 0.08; the frozen-time oracle loses out of time; the severity tail is on | 3000-3019 | smallest share 0.160; smallest value 0.268; smallest loss 0.0098; tail on in 20 of 20 worlds | holds | §13.12 |
| v0.4 | Level 4: claim frequency of 1 000 000 policies within ±2 % of its expectation | 3000 | −1.04 % | holds | §13.12 |
:::

The criteria of v0.1 to v0.3 were run again with the code of v0.4 (§13.12): 4493 passed and 1 failed, the failure being the severity criterion in world 1015; the drift criterion was run separately.
