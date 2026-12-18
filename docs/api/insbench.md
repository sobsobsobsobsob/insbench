# insbench

The top level of the package: tasks, datasets, scoring, evaluation results and world cards.
Stable (see [Stability](../stability.md)). `insbench.__all__` has 15 entries (spec §14.10.1):
the 14 names documented on this page and `__version__`, the PEP 440 version string of the
package (for example `1.0.0.dev0`).

## Tasks

::: insbench.make_task

::: insbench.Task

::: insbench.list_levels

## Data

`Dataset` is the only data class with a public constructor. `Dataset.from_frame` builds one
from a table, for example from the files written by `insbench generate`; a dataset without
claim counts is *unlabelled* (the test part of a hidden suite task): models can predict on it,
but nothing that needs labels accepts it.

::: insbench.Dataset

::: insbench.postcode_table

## Scoring without a task

The three scorers take the prediction by position and the truth, the clean exposure and the
claim data by keyword; the caller aligns the rows by `policy_id`. On the test part of a task
they return the same `Report` as `Task.evaluate`, `Task.evaluate_severity` and
`Task.evaluate_pure_premium`.

::: insbench.evaluate

::: insbench.evaluate_severity

::: insbench.evaluate_pure_premium

## Results

::: insbench.Report

::: insbench.Calibration

::: insbench.Ceilings

## World cards

::: insbench.Card

## Errors and warnings

::: insbench.WorldError

::: insbench.ReproducibilityWarning
