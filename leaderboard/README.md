# Leaderboard tooling

The code and the data behind the leaderboard of the benchmark suites. **The leaderboard is
switched off** until the owner of the project opens it: no submission is scored before that.

- Rules: [docs/leaderboard/rules.md](../docs/leaderboard/rules.md).
- Submission format: [docs/leaderboard/submit.md](../docs/leaderboard/submit.md).
- Specification: [docs/spec.md](../docs/spec.md), §14.8 (scoring and rules) and §14.9 (pipeline,
  ledger and site); decisions D-166 to D-170, D-186 and D-202 in
  [docs/decisions.md](../docs/decisions.md).

This directory is not part of the package `insbench`: it is neither installed nor in the source
distribution, and its names are internal. The workflows run it from a checkout of `main` as
`python -m leaderboard.<module>`.

| Path | Content |
| --- | --- |
| `ledger.py` | Files of the ledger: schemas of events, results, rules and amendments; reading; appending; the MAC of the results; the sketches of copy detection |
| `quotas.py` | The limits E501 to E504 and the rule for stale pull requests |
| `comments.py` | Every message and comment of the bot |
| `forge.py` | What the pipeline asks of GitHub: pull requests, check runs, head commits; the same on a local directory for tests and the rehearsal |
| `sweep.py` | The steps of a scoring run: `plan`, `validate`, `reserve`, `truth`, `score`; and `check-pr`, the check of a pull request |
| `record.py` | The last step: writes results and events to the ledger, then comments |
| `build_site.py` | The results page from the ledger |
| `rehearsal.py` | A whole round on a local ledger with the practice key |
| `rules/<suite>.json` | The rules file of a suite: version, limits, link hosts and the marks `family-informative` |
| `amendments/` | Corrections of results ([README](amendments/README.md)) |
| `submissions/` | Always empty on `main` ([README](submissions/README.md)) |
| `practice.key` | The key of the practice suites, public by design; the only key in this repository |

All modules but `rehearsal.py` import only the standard library and each other when they are
loaded; `validate`, `truth`, `score` and `check-pr` of `sweep.py` also need insbench. `ledger.py`,
`quotas.py` and `comments.py` never read a clock: the caller passes the time.

## The ledger

The results are not on `main`. The branch `leaderboard-data` holds one file per event and one
per result; the bot only adds files, and refuses a commit that would change or delete one:

```text
leaderboard/results/<suite>/<submission_id>.json          revision 1
leaderboard/results/<suite>/<submission_id>.r<K>.json     revision K >= 2
leaderboard/events/<YYYY-MM>/<pr>-<head_sha[:12]>-<run_id>-<outcome>.json
```

A later attempt K of the same run writes `<run_id>.<K>` in the name of its events. Every file is
canonical JSON (sorted keys, no spaces, ASCII) and a newline. Each result carries a MAC under a
key that only the scoring step derives, and every run verifies the results of the suite before
it scores.

## Tests

```bash
python -m pytest tests/leaderboard
```
