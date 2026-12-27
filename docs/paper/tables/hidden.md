::: {#tbl-hidden-frequency}
Table: Frequency Scores of the reference entries on the hidden tasks of `suite-2027.1`, as the leaderboard publishes them: mean ± standard deviation over the 12 hidden worlds of a cell, to two decimals. A Score below 0 counts as 0; (n*) is the number of worlds in which that happened.

| Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| `baseline-null` | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) | 0.00 ± 0.00 (12*) |
| `baseline-glm` | 0.99 ± 0.00 | 0.78 ± 0.08 | 0.72 ± 0.03 | 0.12 ± 0.07 (1*) | 0.02 ± 0.04 (6*) | 0.01 ± 0.02 (9*) |
| `baseline-gam` | 0.97 ± 0.00 | 0.97 ± 0.04 | 0.74 ± 0.02 | 0.13 ± 0.08 (1*) | 0.06 ± 0.06 (3*) | 0.02 ± 0.03 (5*) |
| `baseline-lightgbm` | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.90 ± 0.01 | 0.77 ± 0.03 | 0.66 ± 0.02 | 0.65 ± 0.02 |
| `baseline-glmm` | 0.99 ± 0.00 | 0.78 ± 0.08 | 0.72 ± 0.03 | 0.65 ± 0.03 | 0.54 ± 0.03 | 0.54 ± 0.03 |
| `family-prior` | 0.90 ± 0.07 | 0.93 ± 0.10 | 0.76 ± 0.02 | 0.60 ± 0.05 | 0.52 ± 0.05 | 0.52 ± 0.05 |
| `family-dictionary` | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.92 ± 0.03 | 0.77 ± 0.03 | 0.64 ± 0.02 | 0.61 ± 0.02 |
:::

::: {#tbl-hidden-amounts}
Table: Severity and pure premium on the same tasks, in the same form. The Score of `baseline-null` is 0 in every cell and is left out.

| Target | Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| -------------- | ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| severity | `baseline-glm` | 0.96 ± 0.01 | 0.84 ± 0.03 | 0.72 ± 0.03 | 0.61 ± 0.03 | 0.43 ± 0.07 | 0.36 ± 0.08 |
| pure premium | `baseline-glm` | 0.99 ± 0.00 | 0.82 ± 0.04 | 0.79 ± 0.03 | 0.40 ± 0.04 | 0.26 ± 0.06 | 0.26 ± 0.04 |
| pure premium | `baseline-lightgbm` | 0.81 ± 0.03 | 0.89 ± 0.01 | 0.79 ± 0.02 | 0.68 ± 0.03 | 0.51 ± 0.04 | 0.50 ± 0.05 |
:::

::: {#tbl-differences}
Table: Mean Score over the 8 open worlds minus mean Score over the 12 hidden worlds; a plus sign means a lower Score on the hidden worlds. In brackets the same difference in standard errors, from the two standard deviations over worlds.

| Target | Entry | L0 | L1 | L2 | L3 | L4 | L4T |
| -------------- | ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| frequency | `baseline-glm` | 0.00 (+0.6) | +0.06 (+2.4) | −0.02 (−1.0) | +0.03 (+1.0) | +0.03 (+1.2) | −0.01 (−1.4) |
| frequency | `baseline-gam` | +0.01 (+3.8) | +0.01 (+1.0) | −0.01 (−0.4) | +0.03 (+0.9) | +0.02 (+0.7) | 0.00 (+0.2) |
| frequency | `baseline-lightgbm` | 0.00 (+0.9) | 0.00 (+0.3) | 0.00 (0.0) | 0.00 (−0.1) | +0.01 (+0.9) | −0.01 (−0.6) |
| frequency | `baseline-glmm` | 0.00 (+0.6) | +0.06 (+2.4) | −0.02 (−1.0) | +0.02 (+1.8) | +0.03 (+2.3) | 0.00 (−0.1) |
| frequency | `family-prior` | +0.03 (+1.4) | +0.03 (+1.0) | −0.03 (−1.5) | +0.03 (+1.3) | +0.01 (+0.4) | −0.05 (−2.1) |
| frequency | `family-dictionary` | +0.01 (+1.4) | 0.00 (−1.0) | 0.00 (−0.3) | 0.00 (+0.2) | +0.01 (+0.6) | 0.00 (0.0) |
| severity | `baseline-glm` | 0.00 (−0.3) | +0.01 (+0.8) | −0.01 (−1.1) | −0.02 (−2.0) | +0.02 (+0.7) | +0.05 (+1.6) |
| pure premium | `baseline-glm` | 0.00 (−0.5) | +0.03 (+2.3) | −0.02 (−1.1) | −0.01 (−0.8) | +0.04 (+1.8) | 0.00 (−0.2) |
| pure premium | `baseline-lightgbm` | +0.01 (+0.5) | 0.00 (+0.8) | 0.00 (+0.2) | −0.01 (−1.2) | +0.01 (+0.3) | −0.01 (−0.5) |
:::

::: {#tbl-exceptions}
Table: The differences of more than two standard errors. The last column is the range that is left when the hidden mean and the hidden standard deviation are each up to 0.005 away from the printed number.

| Target | Entry | Cell | Hidden | Open | Open − hidden | In standard errors | Range given the rounding |
| -------------- | ---------------------- | ------ | -------------- | ------------------ | ---------- | ---------- | ---------------- |
| frequency | `baseline-glm` | L1 | 0.78 ± 0.08 | 0.8397 ± 0.0244 | +0.06 | +2.42 | +2.1 to +2.8 |
| frequency | `baseline-gam` | L0 | 0.97 ± 0.00 | 0.9758 ± 0.0043 | +0.01 | +3.82 | +0.4 to +7.1 |
| frequency | `baseline-glmm` | L4 | 0.54 ± 0.03 | 0.5693 ± 0.0255 | +0.03 | +2.34 | +1.8 to +3.0 |
| frequency | `family-prior` | L4T | 0.52 ± 0.05 | 0.4732 ± 0.0488 | −0.05 | −2.08 | −2.4 to −1.8 |
| severity | `baseline-glm` | L3 | 0.61 ± 0.03 | 0.5885 ± 0.0170 | −0.02 | −2.04 | −2.8 to −1.4 |
| pure premium | `baseline-glm` | L1 | 0.82 ± 0.04 | 0.8509 ± 0.0197 | +0.03 | +2.29 | +1.8 to +2.9 |
:::

6 of 51 differences are larger than two standard errors. In `L0` to `L2` `baseline-glmm` is the same model as `baseline-glm` and is counted once.
