# Rules 2027.1-r1

The rules of the leaderboard of `suite-2027.1`, version `2027.1-r1` (spec §14.8, D-168, D-170). The
owner approved them on 2026-12-17 (D-167); the later changes of D-223 (the order of the queue, the
comparison of files, withdrawal) were adopted on 2026-12-22 (D-239). Values marked *(prov.)* are
provisional: a limit of the rules changes only with a new rules version ([Rules
versions](#rules-versions)). The machine-readable rules file `leaderboard/rules/suite-2027.1.json`
holds the limits of this page. The data are synthetic: a rank says nothing about real tariffs or
portfolios.

## The number per task

For every task and target the leaderboard computes the Score of the specification and nothing
else: Score 1 is the oracle, Score 0 the best constant prediction.

| Target | Truth | Weight | Deviance |
| --- | --- | --- | --- |
| `frequency` | `lambda_true` | exposure | Poisson |
| `severity` | `mu_true` | exposure × `lambda_true` | gamma |
| `pure_premium` | `pp_true` | exposure | Tweedie with power 1.5 |

No other quantity of a hidden task is ever computed or returned: no per-world Score, no Gini,
no calibration table, no claim count.

## Aggregation per cell

For a cell (suite cell, target, part) with the world Scores S:

- each world Score is floored at 0: max(S, 0);
- the cell mean and the spread (the standard deviation over worlds, not a standard
  error) are computed from the floored Scores, and the number of floored worlds is published;
- hidden cells are published to **2 decimals**, and never per world;
- open cells are published to **4 decimals**, with the unfloored Score of every world.

Rounding is half-even on the exact binary value (Python's `round`).

## What the table shows

- One table per target, frequency first; the columns are the six suite cells `L0`, `L1`, `L2`,
  `L3`, `L4`, `L4T` with the hidden `mean ± sd`, an asterisk and the count when worlds were
  floored, and the mark `family-informative` on the header of each marked cell.
- The **sort key** of the frequency table is the mean of the six published hidden frequency
  cell means (computed exactly over their integer hundredths), shown to three decimals and
  labelled "sort key", not "Score". Rows with all six cells are ranked by it, descending, with
  competition ranks ("1, 2, 2, 4"); among equal keys the earlier scoring time comes first. Rows
  that lack a cell have no sort key and no rank and follow the ranked rows, by the number of
  hidden frequency cells entered, then by scoring time. The severity and pure-premium tables
  are ordered by the same rule applied to their own six hidden cell means and show no rank.
- Per-cell views sort by that cell's hidden mean; rows without the cell come last.
- The three targets are never averaged or combined: there is no overall Score.
- "open" is the mean of the open cell means present; "open − hidden" is the mean over the cells
  that have both parts, with its standard error, both to 0.01. It is the transfer check from
  open to hidden worlds.
- Reference rows are interleaved by sort key, marked "ref", and not ranked.

**Reading the table.** The `sd` is a spread over worlds; the standard error of a hidden
cell mean is about `sd` / √12, while two entries share their worlds, so their difference is more precise than
the two spreads suggest. The floor biases the mean upward for a model whose world Scores lie
near or below 0; `n_floored` is printed next to every such mean. **Differences of 0.01–0.02 on
the table are not evidence** (see the residual below).

## Tracks and declarations

The track is declared in `submission.json` and shown in a column headed "declared track";
declarations cannot be verified without the code and are not enforced.

| Track | Who | Condition |
| --- | --- | --- |
| `blind` | participants | `uses_generator_code`, `uses_other_worlds` and `uses_open_truth` all `false` |
| `open` | participants | none |
| `reference` | maintainers | a pull request with the label `leaderboard:reference` by an owner, member or collaborator of the repository; outside the quotas |

The reference rows are `baseline-null`, `baseline-glm`, `baseline-gam`, `baseline-lightgbm`,
`baseline-glmm`, `family-prior` and `family-dictionary`, all made from the data of the published files
([Results](../results/index.md)); the two family rows also use the generator code and other worlds
that it makes, which is their point.

| Declaration | `true` means |
| --- | --- |
| `uses_generator_code` | the code, the specification or the documentation of the generator of insbench (worlds, portfolios, claims, observation layer; spec §1–§14) informed the predictions, the features, the model structure or the priors. Building the files of a practice suite with `insbench suite build`, loading files with `load_part`, writing with `write_predictions`, scoring open tasks, and fitting the classes of `insbench.baselines` as published are not such use. Neither is knowing what the pages Home, Quickstart and Suite of this site say about the levels |
| `uses_other_worlds` | fitted state from data of any world other than the task's own training part enters the predictions of a task: parameters, priors, embeddings, pre-training or tuning on other tasks' files or on worlds generated with insbench. Choosing the method and its fixed settings while looking at one's own Scores on open tasks is not such use |
| `uses_open_truth` | the per-policy truth (`truth.csv.gz`: `lambda_true`, `mu_true`, `pp_true`) or the card (`card.json`) of an open task was used as model input or training target |
| `uses_external_data` | data other than the published files of the suite (real portfolios included) were used |
| `per_task_manual_tuning` | settings were chosen by hand per task after looking at that task's data |
| `derived_from` | the predictions use predictions of the listed entries (averages, blends, edits) |

The badge "derived" is shown when `derived_from` is not empty: it is what the submitter
declared.

The badge "similar" is a finding of the leaderboard: files of the entry agree with those of an
entry of another account that was scored before. Every prediction file is compared at 64 fixed
rows, and two files of the same name agree when at least 48 of the 64 predictions are the same
within 0.1 %. A file with one constant prediction is not compared, nor is anything compared with
a withdrawn entry. The comment and a note of the row say "n of m files agree with" that entry.

"similar" is no accusation and changes no rank. Two people who fit the same model to the same
training part get the same predictions, and nearly equal models often agree too: on 160,000
training rows, a `PoissonGLM` with and one without a single useless column agreed in up to 64 of
the 64 rows. Different kinds of models agreed in at most 4 rows, with one exception: at levels 0 to 2
`PoissonGLM` and `PoissonGLMM` are the same model and agree in all 64. The absence of the badge shows
nothing either: averages of entries and copies with enough changes are not found. Whatever is
built on predictions of other entries must be declared in `derived_from`.

**The mark `family-informative`.** Hidden seeds hide the world of a task, not the family of worlds
that the generator draws from. A cell is marked when knowing the family helps on it: a prediction
that sees the features of the task but none of its claims, with only its total set to the true one, comes within 0.08 of the best fitted baseline (rule R-FR1), or a
model that learned its pair effects from other worlds comes within 0.02 of it or beats it (rule
R-FR2; spec §14.3). The mark is set once, from a measured run, before the leaderboard
opens, and never changed for the suite; until then it is shown as "mark pending".

## Accounts and quotas

Identity is the GitHub account that opens the pull request (its numeric id, stable under
renames), never the commit author and never a field of `submission.json`. One account per team.
Every count is scoped to the suite.

| Code | Rule | Outcome |
| --- | --- | --- |
| E501 | at most 3 scored submissions per account in any 90 days | deferred until a slot opens |
| E502 | at most 3 scored submissions per UTC day over all accounts *(prov.)* | deferred to the next UTC day |
| E503 | at most 10 rejected submissions per account in any 7 days | deferred until fewer than 10 lie in the last 7 days; until then the files of the pull request are not looked at |
| E504 | the check "Submission check" of the current head commit has run and is completed, started by the author of the pull request | deferred until it has run; GitHub can ask a maintainer to approve the run, also after a new push |
| E504 | the account was created at least 30 days *(prov.)* before the pull request was opened, or a maintainer adds the label `leaderboard:allow-new-account` | deferred until the label is added |

Quotas defer a submission; they never reject it, so it need not be pushed again. With E501 and E502
this holds however long it waits. GitHub deletes the runs of "Submission check" after about 90 days, but
once the bot has told a pull request E501, E502 or E900, its current head commit does not need the run
any more. An entry that got none of these answers in all that time, for example because the
leaderboard was off, gets E504 and needs a new commit, which starts a new run. A reservation
counts from the moment it is made, before any Score exists; a reservation voided by an
internal error (E900) does not count; withdrawn results keep counting, so a probe cannot be
erased by withdrawing it. Reference rows and rescoring runs count against nothing. If the
creation date of an account cannot be read, the label is required.

A pull request whose last check rejected it, or that waits because of E504, is closed after 30
days *(prov.)* without a new commit; push a new commit and open a new pull request to try again.

**Order of the queue.** The place of a pull request is the time of the first "Submission check"
run of its current head commit. When GitHub has deleted that run, the place is the time at which a
scoring run first told this commit E501 or E502 or reserved a slot for it. That is later than the
run, so the entry can then fall behind others. Of two equal places the lower number of the pull
request goes first. A new commit takes a new place; the time at which the pull request was opened
gives none. A scoring run takes the first pull request of every account, then the second of every
account, and so on. A pull request whose scoring failed with E900 goes behind the others until it
has a new commit.

If two pull requests in one scoring run have the same submission id or files that agree, the one
with the earlier place is scored first, and the other one waits for the next run. There is no
such priority between runs. While your pull request waits, for example for the approval of its
first check run, its files are public, and another account can have the same files scored
before. If that happens, open a dispute: a maintainer can withdraw the copy, and your files are
then no longer compared with it. If your pull request was rejected with E405 by then, push a new
commit.

## Rules versions

A rules version is `<suite year>.<suite number>-r<k>`; a new version is an owner decision. A
change of the floor, the decimals or the power makes a new version and a rescore under it of
every entry that is not withdrawn (an entry whose files can no longer be fetched keeps its old
result); the old records are kept, the table shows the latest revision of each entry with a
footnote naming its rules, and each record names the rules under which it was scored. A change
of a limit alone (quotas, account age, stale days, link hosts) also takes a new version string
but needs no rescore. Writing the mark `family-informative` once, from "pending", is not a
change of the rules.

## Probing and selection

A hidden cell mean printed to 0.01, the floor at 0 per world, whole cells and the quotas limit
what submissions can learn about the hidden truth (spec §14.8.7). What remains:

**Differences of 0.01 to 0.02 on the table are not evidence.** The twelve worlds of a hidden cell
can leave a difference of that size open: the half-width of a 95 % interval is 0.006 to 0.031
between `baseline-lightgbm` and `baseline-glmm`, depending on the cell. Every printed mean is
rounded to 0.01. And many submissions add a little:

| Scored submissions | Choosing among variants of one model | Choosing among models of different kinds | Probing |
| --- | --- | --- | --- |
| 12: one account, one year | 0.001 (0.004) | 0.005 (0.011) | 0.0005 to 0.001 (0.001) |
| 90: every slot of a month | 0.002 (0.005) | 0.010 (0.016) | 0.003 to 0.007 (0.011) |
| 1,095: every slot of a year | 0.003 (0.007) | 0.019 (0.028) | 0.025 to 0.035 (0.054) |

The numbers are gains on a hidden cell mean of the frequency, averaged over the six cells; in
brackets, the largest value for a single cell.

- **Choosing** means taking the luckiest of many good candidates, for a whole cell or world by
  world. The numbers assume that all candidates are equally good. Real ones are not, so they
  gain less.
- **Probing** means submissions made to learn about the hidden truth. The lower number is a
  simple prober that reads one total per submission. The higher one is the best use of the
  information that the count of floored worlds returns. Both use `baseline-lightgbm`; the
  regression baselines gain about as much (up to 0.004 in one cell with 12 submissions).

Submissions made to learn about the hidden truth are out of bounds in every track and a reason
for withdrawal. A probe that floors a world is visible as `n_floored` ≥ 1 in a public record next to
public prediction files. Other methods leave no such mark. The daily limit E502 bounds what all
accounts together can learn.

The numbers were measured with fitted baselines on the 48 open tasks, eight worlds per cell
(`benchmarks/probing.py`). They hold for the methods that we tried and are not a proven limit. If
every printed digit could be used, probing would gain about 0.02 in a month and 0.06 in a year
(up to 0.11 in one cell). We know no way to do that.

## Licence, publicity, conduct

- **Licence.** By opening the pull request the submitter releases the prediction files and the
  metadata of `submission.json` under CC0-1.0, the licence of the generated data, and states
  the right to do so; `licence` must be `"CC0-1.0"` and has no default. Code behind `code_url`
  keeps its own licence.
- **Everything is public and permanent**: the pull request with the prediction files, the
  metadata, the GitHub login, the commit author of the pull request's commits, the result
  record, the event log and the bot's comments. The commits carry the e-mail address that your Git is set to; no
  other address is collected. A maintainer
  can hide fields on the site; removal from git history is an owner action.
- **Out of bounds in every track**: recovering seeds, keys or generator state; exploiting
  identifiers or file artefacts; probing the scorer with submissions made to learn about the
  hidden truth; automated or coordinated submissions; more than one account per team.
  Weaknesses are reported privately (private vulnerability reporting), not exploited.
- **Disputes**: a public issue with the form ["Leaderboard dispute"](https://github.com/sobsobsobsobsob/insbench/issues/new?template=leaderboard.yml),
  which sets the label `leaderboard-dispute`; maintainers answer in the
  issue; the outcome is an amendment, which the site shows; the owner decides appeals. Grounds
  for withdrawal: false declarations, more than one account, out-of-bounds behaviour, a text that
  breaks the [code of conduct](https://github.com/sobsobsobsobsob/insbench/blob/main/CODE_OF_CONDUCT.md).
  A rescore after a defect applies to every entry that is not withdrawn.
- **Withdrawal**: you can also ask for it yourself, with the issue form
  ["Contact the maintainers"](https://github.com/sobsobsobsobsob/insbench/issues/new?template=contact.yml). The entry leaves the tables.
  The site then shows only the number of the pull request, the date and a fixed reason, without
  your method, your name or the submission id. The record stays in the public ledger, and so do
  the pull request and its files; the submission id stays taken, and the submission still counts
  for the quotas.
- **Operation**: scoring is unattended. The owner can switch it off. While it is off, the scoring runs
  do not look at waiting pull requests, and these stay open. The 30 days for rejected entries and for
  E504 go on.
