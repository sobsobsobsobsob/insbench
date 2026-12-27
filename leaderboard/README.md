# Leaderboard tooling

The code and the data behind the leaderboard of the benchmark suites. **The leaderboard of
`suite-2027.1` is open.** The practice suites are for tests and rehearsals and are not scored.

- Rules: [docs/leaderboard/rules.md](../docs/leaderboard/rules.md).
- Submission format: [docs/leaderboard/submit.md](../docs/leaderboard/submit.md).
- Specification: [docs/spec.md](../docs/spec.md), §14.8 (scoring and rules) and §14.9 (pipeline,
  ledger and site); decisions D-166 to D-170, D-186, D-202, D-219 to D-225, D-247 and D-249 in
  [docs/decisions.md](../docs/decisions.md).

This directory is not part of the package `insbench`: it is neither installed nor in the source
distribution, and its names are internal. The workflows run it from a checkout of `main` as
`python -m leaderboard.<module>`.

| Path | Content |
| --- | --- |
| `ledger.py` | Files of the ledger: schemas of events, results, rules and amendments; reading; appending; the MAC of the results; the comparison of prediction files |
| `quotas.py` | The limits E501 to E504 and the rule for stale pull requests |
| `comments.py` | Every message and comment of the bot |
| `forge.py` | What the pipeline asks of GitHub: pull requests, check runs, head commits; the same on a local directory for tests and the rehearsal |
| `sweep.py` | The steps of a scoring run: `plan`, `validate`, `reserve`, `truth`, `score`; and `check-pr`, the check of a pull request |
| `record.py` | The last step: writes results and events to the ledger, then comments |
| `build_site.py` | The results page from the ledger |
| `rehearsal.py` | A whole round on a local ledger with the practice key |
| `baselines/` | The runner of the reference rows ([README](baselines/README.md)) |
| `env/` | What the workflows install, pinned by hash: `<suite>.txt` beside the key of a suite, `build.txt` to build the wheel |
| `rules/<suite>.json` | The rules file of a suite: version, limits, link hosts and the marks `family-informative` |
| `amendments/` | Corrections of results ([README](amendments/README.md)) |
| `submissions/` | Always empty on `main` ([README](submissions/README.md)) |
| `practice.key` | The key of the practice suites, public by design; the only key in this repository |

All modules but `rehearsal.py` and `baselines/run.py` import only the standard library and each
other when they are loaded; `validate`, `truth`, `score` and `check-pr` of `sweep.py` also need insbench. `ledger.py`,
`quotas.py` and `comments.py` never read a clock: the caller passes the time.

## The ledger

The results are not on `main`. The branch `leaderboard-data` holds one file per event and one
per result; the bot only adds files, and refuses a commit that would change or delete one:

```text
leaderboard/results/<suite>/<submission_id>.json          revision 1
leaderboard/results/<suite>/<submission_id>.r<K>.json     revision K >= 2
leaderboard/events/<YYYY-MM>/<pr>-<head_sha[:12]>-<run_id>-<outcome>.json
```

The ledger is append-only and keeps every record. This includes a withdrawn result with all its
texts: the site stops showing it, the git history of the branch does not lose it.

A later attempt K of the same run writes `<run_id>.<K>` in the name of its events. Every file is
canonical JSON (sorted keys, no spaces, ASCII) and a newline. Each result carries a MAC under a
key that only the scoring step derives, and every run verifies the results of the suite before
it scores.

## The order of a scoring run

`plan` takes up to `max_candidates_per_sweep` pull requests. The place of a pull request is the
time at which GitHub created the first run of "Submission check" for its current head commit; only
runs of the author from the head repository count. Not the opening of the pull request and not
the date of a commit: a new commit takes a new place.

1. Pull requests with a completed run come first, by turns of the accounts: the oldest of every
   account, then the second oldest of every account, and so on; within a turn by place.
2. Behind them, in the same order, come those whose current head has the outcome `void`: a run
   reserved a quota for it and did not finish.
3. Those without a completed run come last. They are never taken; they are told E504.

GitHub deletes a run after 90 days. An event of the ledger then stands for it: mode `sweep` writes
E501, E502, `reserved` or `void` for a head commit only after it has found a completed run
(`check_proof` in `ledger.py`). Such a head belongs to the first or second group, no run of it has to
exist or to be readable, and no job is looked up. The time of the first such event counts like the
time of a run. It is later than the run, so a pull request can fall behind others when its run is
gone; of equal places the lower number goes first. A head without such an event, for example because
the leaderboard was off all the time, gets E504 and needs a new commit.

An account with `rejected_per_account` rejections in `rejected_window_days` days gets E503 before
the files of its pull requests are listed, and the rejections of the running `plan` count. When
two pull requests of one run have the same submission id or the same files, the one with the
earlier place has priority, whichever turn it had. Between runs there is no such priority: files
are compared with results, so a pull request that waits (for its check run, for a quota or for a
slot) can be overtaken by another account with the same files. A maintainer can withdraw that
result; if the first pull request has got E405 by then, its author pushes a new commit.

A pull request that waits is told each reason once per head commit. The ledger gets an event
whenever the reason is another than that of the last event of this head, so the last event says
why it waits now.

## Files that agree

A result keeps 64 predictions of every file, at rows that depend only on the task and the number
of rows. Two files agree when at least three quarters of these (48 of 64) are equal within 0.1 %.
Files whose kept predictions are all equal within 0.1 % are not compared. `derived_auto` of a
result lists the earlier entries of other accounts with agreeing files and the number of the
files; the comment and the site say "n of m files agree with `<id>`", and the row has the badge
`similar`. The badge `derived` stands for what the submitter declared in `derived_from`.

This is a statement about the files, not about their origin: two people who fit the same model to
the same training part get the same predictions, and nearly the same ones when their models differ
only in a column without effect. The absence of `similar` shows nothing either: which rows are kept
is public, so a copy can differ in these. A withdrawn result is compared with nothing.

## Scoring again

The mode `rescore` scores every entry again after the rules changed. It leaves out withdrawn
entries, and those named in the environment variable `LB_SKIP` (submission ids separated by
spaces; the input `skip` of the workflow). It stops when the files of an entry cannot be read
from GitHub, and names the entry: start it again with this id in `LB_SKIP` to keep the entry as
it is. An id that has no result is an error.

`plan` and `validate` read which results are withdrawn from `leaderboard/amendments` of the
checkout, or from the directory given with `--amendments`.

## Changing the rules

A new version of the rules is a decision of the owner (specification, section 14.8.6). The scoring
environment of a suite pins a released insbench, which knows only the versions of its day. So the
scoring constants (floor, decimals, power) of every version are in `SCORING` of `ledger.py`, and
insbench need not change. For every new version, also when only a limit changes:

1. Add the version to `SCORING`. When only a limit changes, its constants are those of the version
   before. Never change or remove an entry: the results of the ledger name it.
2. Set `rules` and the limits in every file of `leaderboard/rules`.
3. Change the texts that name the version or a limit: `docs/leaderboard/rules.md` (title, table),
   its title in `mkdocs.yml`, `docs/leaderboard/submit.md`, `submissions/README.md` (E503),
   `docs/release.md` (stale days, account age), `docs/stability.md` and section 14.8.5 of the
   specification. No test finds a limit that you forget there.
4. Change `test_rules_files_of_the_specification`, which states the version and the limits. The other
   tests keep the limits of the first version (`FIRST_RULES` in `tests/leaderboard/conftest.py`).
   `CASES` of `rehearsal.py` are made for the limits in force: with another number of scored entries
   per account the entries of one account have to change.

A new floor, other decimals or another power need more:

5. Some texts say the constants in words: `_READING` in `build_site.py`, `baselines/README.md`,
   `baselines/run.py` with the page that it writes (`docs/results/suite-2027.1-open.md`),
   `docs/leaderboard/rules.md`, `docs/leaderboard/submit.md`, sections 14.8.2 and 14.8.3 of the
   specification and `docs/paper/paper.md`. The test
   `test_what_the_texts_say_of_the_constants_is_true` fails until you have gone through them.
6. `insbench suite check-submission --score-open`, `insbench suite score` and `baselines/run.py` score
   with the default rules of the installed insbench. They show the Scores of `2027.1-r1` until a
   release has another default, so do not check a record of the new version with them. "Submission
   check" and the scoring run use the version in force.
7. Switch the leaderboard off, merge, start the mode `rescore`, read the table, and switch it on again.
   Otherwise a sweep can put an entry under the new version next to entries under the old one. The
   table shows the version of every row, and the decimals of its cells and its sort key follow from it.
   The ranks compare all rows. An entry that `LB_SKIP` left out keeps its old numbers, so its rank is
   not comparable: say so in a note of the row (`annotate`, [amendments](amendments/README.md)).

`validate` stops, and rejects nobody, when the pinned insbench has the version with other constants
or does not take a constant, for example a new one that it does not know.

## Tests

```bash
python -m pytest tests/leaderboard
```
