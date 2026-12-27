::: {#tbl-prior}
Table: The rule R-FR1 (run W3 of the specification) on the 1000 family worlds 10000-10999 of each level. The limit is $S_\text{ref}$ minus 0.08, with $S_\text{ref}$ from the tuning worlds 0-19. The standard error is that of FR1 and takes the limit as given.

| Level | FR1 | Standard error | Median | Share of worlds above the limit | $S_\text{ref}$ (baseline) | Limit | FR1 minus limit | R-FR1 |
| ------- | -------- | ---------- | -------- | -------------- | -------------------------- | -------- | ---------- | -------- |
| 0 | 0.9177 | 0.0011 | 0.9243 | 0.681 | 0.9886 (`PoissonGLM`) | 0.9086 | 0.0090 | fails |
| 1 | 0.9508 | 0.0012 | 0.9620 | 0.919 | 0.9786 (`PoissonGAM`) | 0.8986 | 0.0522 | fails |
| 2 | 0.7338 | 0.0017 | 0.7366 | 0.048 | 0.8907 (`LightGBMPoisson`) | 0.8107 | −0.0769 | holds |
| 3 | 0.6225 | 0.0016 | 0.6233 | 0.178 | 0.7555 (`LightGBMPoisson`) | 0.6755 | −0.0531 | holds |
| 4 | 0.6393 | 0.0016 | 0.6403 | 0.882 | 0.6597 (`LightGBMPoisson`) | 0.5797 | 0.0597 | fails |
:::

::: {#tbl-dictionary}
Table: The rule R-FR2 (run W4 of the specification) on the 8 open tasks of each cell, and the resulting mark. R-FR2 holds when FR2 is at most −0.02. A cell is marked when one of the two rules fails.

| Cell | Dictionary model | Best fitted baseline | FR2 | Tasks in which the dictionary model scores higher | R-FR2 | R-FR1 | Mark `family-informative` |
| ------ | ----------- | ---------------------------- | --------- | ------------------ | -------- | -------- | ------------ |
| `L0` | 0.9358 | 0.9904 (`baseline-glm`) | −0.0546 | 0 of 8 | holds | fails | yes |
| `L1` | 0.9463 | 0.9817 (`baseline-gam`) | −0.0354 | 0 of 8 | holds | fails | yes |
| `L2` | 0.9166 | 0.8998 (`baseline-lightgbm`) | 0.0169 | 7 of 8 | fails | holds | yes |
| `L3` | 0.7727 | 0.7692 (`baseline-lightgbm`) | 0.0034 | 5 of 8 | fails | holds | yes |
| `L4` | 0.6476 | 0.6734 (`baseline-lightgbm`) | −0.0258 | 0 of 8 | holds | fails | yes |
| `L4T` | 0.6099 | 0.6439 (`baseline-lightgbm`) | −0.0339 | 0 of 8 | holds | fails | yes |
:::
