# Rules 2027.1-r1

The rules of the leaderboard of `suite-2027.1`, version `2027.1-r1`, approved by the owner
(spec §14.8, D-167, D-168, D-170). Values marked *(prov.)* are provisional: a limit of the rules
changes only with a new rules version ([Rules versions](#rules-versions)), and the numbers of
the probing analysis are re-measured before this page is final. The data are synthetic: a rank
says nothing about real tariffs or portfolios.

!!! note "To be completed by the packages LB and BASE"
    The leaderboard is not switched on. The machine-readable rules file
    `leaderboard/rules/suite-2027.1.json` (package LB) holds the same values; the probing
    numbers below are re-measured with the fitted baselines on the open worlds of the suite
    (package BASE) before this page is final, and are printed as provisional until then.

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

For a cell (suite cell, target, part) with the world Scores $S_w$:

- each world Score is floored at 0: $S^+_w = \max(S_w, 0)$;
- the cell mean $m_c$ and the spread $s_c$ (the standard deviation over worlds, not a standard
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

**Reading the table.** $s_c$ is a spread over worlds; the standard error of $m_c$ is about
$s_c/\sqrt{12}$, while two entries share their worlds, so their difference is more precise than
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
`baseline-glmm`, `family-prior` and `family-dictionary`, all made from the published files
([Results](../results/index.md)); the two family rows also use the generator code, which is
their point.

| Declaration | `true` means |
| --- | --- |
| `uses_generator_code` | the code, the specification or the documentation of the generator of insbench (worlds, portfolios, claims, observation layer; spec §1–§14) informed the predictions, the features, the model structure or the priors. Loading files with `load_part`, writing with `write_predictions`, scoring open tasks, and fitting the classes of `insbench.baselines` as published are not such use |
| `uses_other_worlds` | fitted state from data of any world other than the task's own training part enters the predictions of a task: parameters, priors, embeddings, pre-training or tuning on other tasks' files or on worlds generated with insbench. Choosing the method and its fixed settings while looking at one's own Scores on open tasks is not such use |
| `uses_open_truth` | the per-policy truth (`truth.csv.gz`: `lambda_true`, `mu_true`, `pp_true`) or the card (`card.json`) of an open task was used as model input or training target |
| `uses_external_data` | data other than the published files of the suite (real portfolios included) were used |
| `per_task_manual_tuning` | settings were chosen by hand per task after looking at that task's data |
| `derived_from` | the predictions use predictions of the listed entries (averages, blends, edits) |

The badge "derived" is shown when `derived_from` is not empty or when copy detection flags the
entry: a prediction file that agrees, on a fixed sample of its rows, with the file of the same
name of an earlier entry of another account. Averages of entries are not caught by copy
detection; they must be declared in `derived_from`.

**The mark `family-informative`.** Hidden seeds hide the world of a task, not the family of worlds
that the generator draws from. A cell is marked when knowing the family helps on it: a prediction
without any data of the task comes within 0.08 of the best fitted baseline (rule R-FR1), or a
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
| E503 | at most 10 rejected submissions per account in any 7 days | deferred until the oldest leaves the window |
| E504 | the account was created at least 30 days *(prov.)* before the pull request was opened, or a maintainer adds the label `leaderboard:allow-new-account` | deferred until the label is added |

Quotas defer a submission; they never reject it, so it need not be pushed again. A reservation
counts from the moment it is made, before any Score exists; a reservation voided by an
internal error (E900) does not count; withdrawn results keep counting, so a probe cannot be
erased by withdrawing it. Reference rows and rescoring runs count against nothing. If the
creation date of an account cannot be read, the label is required.

A pull request whose last check rejected it, or that waits for the label of E504, is closed
after 30 days *(prov.)* without a new commit; push a new commit and reopen it to try again.

## Rules versions

A rules version is `<suite year>.<suite number>-r<k>`; a new version is an owner decision. A
change of the floor, the decimals or the power makes a new version and a rescore of every entry
under it; the old records are kept, the table shows the latest revision of each entry with a
footnote naming its rules, and each record names the rules under which it was scored. A change
of a limit alone (quotas, account age, stale days, link hosts) also takes a new version string
but needs no rescore. Writing the mark `family-informative` once, from "pending", is not a
change of the rules.

## Probing and selection

A hidden cell mean printed to 0.01, the floor at 0 per world, whole cells and the quotas bound
what submissions can learn about the hidden truth (spec §14.8.7). What remains:

**Choosing among many submissions gains about 0.01 to 0.02 *(prov.)* on a hidden cell mean, so
differences of that size on the table are not evidence.** Probing reaches that scale for a
strong model, and about 0.05 *(prov.)* for a weak one, only when every scored slot of a year is
spent on deliberately degraded submissions (each probe floors a world of the probed cell,
visible as `n_floored` ≥ 1 in a public record next to public prediction files); it is out of
bounds in every track and a reason for withdrawal.

These numbers come from one synthetic model and one fitted tuning world and are provisional
until they are re-measured with the fitted baselines on the open worlds of the suite.

## Licence, publicity, conduct

- **Licence.** By opening the pull request the submitter releases the prediction files and the
  metadata of `submission.json` under CC0-1.0, the licence of the generated data, and states
  the right to do so; `licence` must be `"CC0-1.0"` and has no default. Code behind `code_url`
  keeps its own licence.
- **Everything is public and permanent**: the pull request with the prediction files, the
  metadata, the GitHub login, the commit author of the pull request's commits, the result
  record, the event log and the bot's comments. No e-mail address is collected. A maintainer
  can hide fields on the site; removal from git history is an owner action.
- **Out of bounds in every track**: recovering seeds, keys or generator state; exploiting
  identifiers or file artefacts; probing the scorer with submissions made to learn about the
  hidden truth; automated or coordinated submissions; more than one account per team.
  Weaknesses are reported privately (private vulnerability reporting), not exploited.
- **Disputes**: a public issue with the label `leaderboard-dispute`; maintainers answer in the
  issue; the outcome is an amendment with a public note; the owner decides appeals. Grounds for
  withdrawal: false declarations, more than one account, out-of-bounds behaviour. A rescore
  after a defect applies to every entry.
- **Operation**: scoring is unattended; the leaderboard stays switched off until the owner
  switches it on.
