# Security policy

insbench is a benchmark. Besides ordinary software vulnerabilities, anything
that weakens the benchmark itself is a security problem here: the hidden
worlds of a suite are only worth something while their truth stays hidden.

## Supported versions

| Version | Supported |
| --- | --- |
| The latest 1.x minor release | yes |
| Before 1.0.0: the `main` branch and the latest release candidate | yes |
| Anything older | no |

The hidden tasks of a suite are supported while its manifest has the status
`complete`, that is until the suite is retired (status `retired`).

## What to report

**Software vulnerabilities**, for example a crafted input file that makes
`insbench` or a workflow of this repository run code, write outside its
output directory, or read files it should not.

**Benchmark integrity**, for example anything that

- reveals or narrows down a hidden truth, a seed, the key of a suite, a task
  key or the relabelling of the policy ids of a hidden task (from the
  published files, the manifest, a log, an artifact or a timing);
- lets a submission run code in the scoring workflow, or makes the scorer
  read anything other than the prediction files as data;
- defeats a limit of the leaderboard rules (quotas, account age, the
  one-account rule) or changes a recorded result without a trace;
- lets the scorer give a different Score than `insbench` itself gives for
  the same predictions.

Not a vulnerability: the practice key of `suite-practice` and `suite-tiny`
is public by design (`leaderboard/practice.key`); the seeds of open tasks,
the open manifests and every leaderboard record are public; a submission
pull request and its files are public and permanent.

## How to report

Use GitHub's private vulnerability reporting: on the repository page, open
the **Security** tab and choose **Report a vulnerability**. The report and
the discussion stay private between you and the maintainers until a fix or
an advisory is published.

If that form is not available (it needs a public repository with the
feature switched on), open an issue with the form "Contact the maintainers"
that says only that you have something to report privately, with no details; a
maintainer then opens a private security advisory and invites you to it.

**Do not open a public issue or pull request that demonstrates a leak**, and
do not submit predictions to the leaderboard that use one. Probing the scorer
to learn about the hidden truth is out of bounds under the leaderboard rules
in every track.

Reports and answers are in English. There is no bounty.

## What happens next

- We confirm the report, reproduce it, and agree with you on what may be
  disclosed and when.
- A software vulnerability is fixed in a patch release and described in a
  GitHub security advisory and in `CHANGELOG.md`.
- If the key of a suite or a task key has leaked, or there is a well-founded
  suspicion that it has, the suite is retired with the date of the leak: no
  hidden result after that date is accepted, its table stays on the site
  marked as retired, and a new suite (for example `suite-2027.2`) is built
  with a new key and new hidden worlds; the reference entries are scored
  again. A leak of the practice key is not an event.
- You are credited in the advisory unless you ask not to be.
