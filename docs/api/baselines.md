# insbench.baselines

Baseline models of the claim frequency, the severity and the pure premium, the oracle, and
coefficient recovery. Stable (see [Stability](../stability.md)): the class names, the
constructor arguments, `fit`, `predict` and the documented attributes are covered; the numbers
the models produce are results, not part of the contract.

Importing `insbench.baselines` needs only the core dependencies, and so does `PoissonGLMM`.
`PoissonGLM`, `PoissonGAM` and `GammaGLM` need statsmodels (and patsy for `PoissonGAM`);
`LightGBMPoisson` and `LightGBMTweedie` need lightgbm: `pip install "insbench[baselines]"`.

::: insbench.baselines
    options:
      members: false
      show_root_heading: false

## Protocols

::: insbench.baselines.Model

::: insbench.baselines.FrequencyModel

## Reference points

::: insbench.baselines.Null

::: insbench.baselines.Oracle

## Frequency models

::: insbench.baselines.PoissonGLM

::: insbench.baselines.PoissonGAM

::: insbench.baselines.PoissonGLMM

!!! warning "A separated fixed part"
    On a separated or near-singular fixed part `PoissonGLMM` can return a fit marked converged
    with an absurd Score (−6.03e109 was observed, D-117). A refusal may come in a minor release
    ([Limitations](../limitations.md#baseline-models)).

::: insbench.baselines.LightGBMPoisson

## Severity and pure premium

::: insbench.baselines.GammaGLM

::: insbench.baselines.LightGBMTweedie

## Coefficient recovery

::: insbench.baselines.coefficient_recovery

::: insbench.baselines.CoefficientRecovery
