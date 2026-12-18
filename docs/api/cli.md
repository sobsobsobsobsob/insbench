# Command line

The command `insbench`, also `python -m insbench`. Options are never abbreviated.

## `insbench generate`

Generates a task with `make_task` and writes its tables and its card to a directory.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out DIR` | output directory, created if missing | required |
| `--level L` | difficulty level | 0 |
| `--n-policies N` | number of policies | 100000 |
| `--dgp-seed D` | seed of the world | 0 |
| `--seed S` | seed of the sample | 0 |
| `--set KEY=VALUE ...` | override a knob; `VALUE` is parsed as JSON when possible and taken as a string otherwise; repeatable | none |
| `--format {csv,parquet}` | format of the tables; `parquet` needs the extra `parquet` | `csv` |
| `--overwrite` | replace the existing files in `DIR` | off |

Files: `policies.<ext>`, `claims.<ext>`, `truth.<ext>` and `card.json`; in addition
`policies_clean.<ext>` (the clean policies) when a defect knob (`missing_rate`, `error_rate`,
`duplicate_rate`, `exposure_error_rate`) is positive, and `postcodes.<ext>` (`postcode_table`)
when the knob `n_postcodes` is positive.

CSV conventions: UTF-8, `\n` line ends, the shortest float representation that reads back
exactly, dates `YYYY-MM-DD`, an empty field for a missing value. pandas reads the floats
exactly from pandas 3.1 on; before 3.1 pass `float_precision="round_trip"` to
`pandas.read_csv`.

```bash
insbench generate --out data --level 2 --dgp-seed 7 --seed 42 --set severity_family=lognormal --set tail_prob=0.05
```

## `insbench levels`

Prints every column of `list_levels()`, one block per level.

## Exit status

| Status | Meaning |
| --- | --- |
| 0 | success (also for `--help` and `--version`) |
| 1 | the output cannot be written (existing files without `--overwrite`, `DIR` is a file or cannot be created, a write error), memory runs out, or `--format parquet` lacks pyarrow |
| 2 | invalid arguments or knobs |
| 130 | interrupted |

Errors are reported as one line on standard error, without a traceback. A failed run leaves
`DIR` as it was.

## What is stable

The commands `generate` and `levels`, `--version`, `python -m insbench`, the options above and
their defaults, the exit status, the output file names, the column names and their order, the
CSV conventions and the column types of the Parquet files are stable
([Stability](../stability.md#command-line-and-files)). The text written to stdout, the help
text, the summary line and the bytes of a Parquet file are not.

## `insbench suite` (provisional)

!!! note "To be completed by the package CLI"
    The command `insbench suite` does not exist yet in this development version. Its
    sub-commands are specified in spec §14.6.10 and §14.7.6: `list`, `build`, `verify`,
    `fetch`, `keygen`, `truth`, `reveal`, `pack`, `finalize`, `check-submission` and `score`.
    Every one of them is provisional, and its help text starts with `Provisional (spec §14):`.
