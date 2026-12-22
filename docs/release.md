# Release runbook (owner)

What only the owner of the repository can do for insbench 1.0: the clicks and
commands of spec §14.13 (D-164, D-181, D-185, D-186), in order. The specification
cites these steps as "runbook step N"; the numbers never change, and a step that no
longer applies stays as "(void)".

- `OWNER/REPO` is the repository (the `Source` URL in `pyproject.toml`). Inside a
  checkout, `gh` finds the repository itself and `--repo OWNER/REPO` may be left out.
- Menu labels are GitHub's and PyPI's as read on 2026-12-17; a label may have been
  renamed since. The `gh` command beside a click does the same thing.
- Steps 1-4 make CI run now; steps 5-16 belong to `1.0.0rc1` (5, 6 and 16 are void);
  steps 17-26 are the release. Every step is yours; where the lead prepares a pull
  request or a record for it, the step says so. No agent creates a key, a secret, a
  tag, a release, or anything public.

## Which commit each gate runs on

The tag of 1.0.0 goes on the manifest commit X+1 (step 20), never on the head of
`main` after the release record (X+2) and never on the release merge X (D-164).

| Gates | Workflow | Must be green on |
| --- | --- | --- |
| G1, G2, G3, G6 | `CI` (`ci.yml`): the run that the push of X+1 to `main` starts (a push to `main` also runs `test-os`), or `gh workflow run ci.yml --ref main` while `main` is at X+1 | the tagged commit X+1 |
| G5 | `Suite (open)`; `Suite (hidden)` in mode `verify` (step 21) | the tagged commit X+1 |
| G4, G7 | `Weekly` (`nightly.yml`) started by `gh workflow run nightly.yml --ref main` | X+1, or X: X..X+1 changes only the manifest of `suite-2027.1` and `CHANGELOG.md` (check M1), so the weekly run may start right after step 18 while the hidden build waits |

- Before you approve anything, the lead checks the commit of every run with
  `gh run view <run id> --json headSha,conclusion` and writes the links into
  `docs/release-records/1.0.0.md` (format: `docs/release-records/README.md`).
  `release.yml` refuses the tag unless that record, read from `main`, names the tagged
  commit and gives a green run for every gate (checks T1-T4 of
  `tools/release_check.py`).
- Runs on `stage/v1.0` or on a release candidate show progress; they are not gate
  evidence (X9 of spec §14.14 needs them on the release commit).
- A release without a new suite (1.0.1 and later) has no steps 17, 19, 20 and 22:
  the release merge is the tagged commit, every gate runs on it, and the record is
  merged after it.

## Now

### Step 1. Make Actions run

Actions has refused every job since 2026-12-16 for billing (D-185). Profile picture →
Settings → Billing and licensing → Payment information: fix the payment method; then
Budgets and alerts: set a budget for Actions above zero. The repository stays private
until `1.0.0rc1` (step 8).

Check: `gh workflow run ci.yml --ref stage/v1.0`, then `gh run watch`.

### Step 2. Require pinned actions

Settings → Actions → General → Actions permissions → tick "Require actions to be
pinned to a full-length commit SHA". Every workflow on `stage/v1.0` pins its actions
by SHA (`tests/test_hygiene.py` checks it). The workflows of v0.4 that are still on
`main` do not, so their own runs on `main` fail this check until the stage is merged
(step 7); runs of `stage/v1.0` and of its pull request are not affected.

### Step 3. Token and fork settings

Settings → Actions → General → Workflow permissions → "Read repository contents and
packages permissions"; untick "Allow GitHub Actions to create and approve pull
requests". On the same page, under fork pull request workflows: "Require approval for
all external contributors".

### Step 4. First cross-platform run

`gh workflow run ci.yml --ref stage/v1.0` and `gh workflow run nightly.yml --ref
stage/v1.0`. Send the lead the links of red jobs; the lead repairs them inside the
stage. `release.yml` cannot be started by hand before it is on `main` (GitHub starts
`workflow_dispatch` only for workflows of the default branch); until then its build
steps run in the job `package` of `ci.yml`.

## For rc1

### Step 5. (void: answered on 2026-12-17)

The questions on widening and the public interface (OQ1, OQ2) were answered on
2026-12-17 (O1, O2 of spec §14). The widening was then tried and not adopted
(2026-12-22, D-217).

### Step 6. (void: answered on 2026-12-17)

Keyed sample streams were approved on 2026-12-17 (O5); they are part of the stage, not
a separate pull request.

### Step 7. Merge the stage

Read the pull request `stage/v1.0` → `main`: its text is the stage report (X1-X8 and
X12 with their evidence; X9-X11, X13 and X14 with their state and the step of each).
Merge it. `main` then carries version `1.0.0rc1`.

### Step 8. Make the repository public

`gh repo edit OWNER/REPO --visibility public --accept-visibility-change-consequences`.

Before you do: the draft preprint in `docs/paper/` and the whole history become
visible; no secret has ever been configured. Do step 15 on the same day. A pending
publisher does not reserve the name `insbench` on PyPI: until the first upload
(step 23) anyone can register it, and the pending publisher then lapses. From here
`ci.yml` runs every job on every pull request without any edit.

### Step 9. Rulesets

Settings → Rules → Rulesets.

- New branch ruleset `main` (target: the default branch): Restrict deletions; Block
  force pushes; Require a pull request before merging (0 approvals); Require status
  checks to pass, with exactly these checks (the jobs `lint`, `test`, `core-only`,
  `minimum-versions`, `golden`, `docs` and `package` of `ci.yml`; `golden-numpy` and
  `test-os` are not required):

  ```text
  Lint and types
  Test (Linux, Python 3.11)
  Test (Linux, Python 3.12)
  Test (Linux, Python 3.13)
  Test (Linux, Python 3.14)
  Core dependencies only (Python 3.12)
  Minimum versions (Linux, Python 3.11)
  Golden (ubuntu-24.04, Python 3.11, lowest-direct)
  Golden (ubuntu-24.04, Python 3.14, highest)
  Golden (macos-15, Python 3.11, lowest-direct)
  Golden (macos-15, Python 3.14, highest)
  Golden (windows-2025, Python 3.11, lowest-direct)
  Golden (windows-2025, Python 3.14, highest)
  Documentation site
  Package
  ```

  Leave "Require review from Code Owners" off while you are the only maintainer: the
  author of a pull request cannot approve it.
- New tag ruleset `release-tags` (targets `v*` and `suite-*`): Restrict creations,
  Restrict updates, Restrict deletions; bypass list: Repository admin. Only you can
  then create, move or delete a release tag.
- New branch ruleset `leaderboard-data` (target: the branch `leaderboard-data`):
  Restrict deletions, Block force pushes.

### Step 10. Private vulnerability reporting

Settings → Code security → Private vulnerability reporting → Enable, or
`gh api -X PUT repos/OWNER/REPO/private-vulnerability-reporting`. `SECURITY.md` and
`CODE_OF_CONDUCT.md` send private reports there.

### Step 11. Pages

Settings → Pages → Build and deployment → Source: "GitHub Actions", or
`gh api -X POST repos/OWNER/REPO/pages -f build_type=workflow`.

### Step 12. Environments

Settings → Environments → New environment. Deployment branches and tags: "Selected
branches and tags", with the rules given here, so that a workflow on any other branch
cannot use the environment. If one of these environments already exists, open it and set its
rule before you put a secret into it: GitHub creates a missing environment without any
protection when a run names it, and the monthly run of `suite-hidden.yml` may have done so.

| Environment | Rule | Required reviewers | Secret |
| --- | --- | --- | --- |
| `suite-practice` | branch `main` | none | `INSBENCH_SUITE_KEY` = the public practice key |
| `suite-2027-1` | branch `main` | none (unattended scoring, O7) | set in step 17 |
| `suite-2027-1-build` | branch `main` | yourself; "Prevent self-review" off | set in step 17 |
| `pypi` | tag `v*` only (no branch) | yourself | none (trusted publishing) |
| `github-pages` | branch `main` (created by step 11) | none | none |

The secret of `suite-practice`:
`gh secret set INSBENCH_SUITE_KEY --env suite-practice --repo OWNER/REPO < leaderboard/practice.key`.

### Step 13. Variables and labels

```bash
gh variable set LEADERBOARD_SUITE --body suite-practice
gh variable set LEADERBOARD_ENV --body suite-practice
gh variable set LEADERBOARD_ENABLED --body true
gh label create leaderboard:reference
gh label create leaderboard:allow-new-account
gh label create leaderboard-dispute
gh label create reproducibility
```

This switches on the practice leaderboard only. The leaderboard of `suite-2027.1`
stays off until step 25 (O7).

### Step 14. Practice round in public

The acceptance clause "an external participant submits without help" (X10).
`gh workflow run suite-hidden.yml --ref main -f mode=build -f suite=suite-practice`.
The run writes a draft release `suite-practice`; publish it so that participants can
download the files (`gh release edit suite-practice --draft=false --repo OWNER/REPO`):
it holds nothing secret, since the practice key is public. The files name the insbench
version that wrote them, so their checksums are not those of the practice manifest in
the package: [How to submit](leaderboard/submit.md) tells participants to build the
files themselves, or to pass the `manifest.json` of this release with `--manifest`
(D-233). Find one outside person and send only the link to the documentation site; do
not answer questions. The lead records what the person had to ask.

In this round the lead also checks on GitHub what could only be tried locally (D-224):

- a pull request from a fork starts "Submission check", and its summary names the right suite;
- the scoring run finds that check, scores the entry and opens or closes the pull request;
- a run whose job `score` fails leaves the outcomes that spec §14.9.2 gives for `record`;
- the times of all jobs against their time limits, which are provisional.

### Step 15. PyPI

pypi.org → Your account → Publishing → Add a new pending publisher: PyPI project name
`insbench`, owner `OWNER`, repository `REPO`, workflow name `release.yml`, environment
name `pypi`. The name is reserved only by the first upload (step 23).

### Step 16. (void: answered on 2026-12-17)

The questions on keyed streams, the data freeze, the leaderboard rules and D-071
(OQ5-OQ8) were answered on 2026-12-17 (O5-O8 of spec §14).

## Release

### Step 17. Create the key

In your own terminal, never inside an agent session, in an up-to-date checkout of
`main`:

```bash
uv run insbench suite keygen --out ~/suite-2027.1.key --suite suite-2027.1
gh secret set INSBENCH_SUITE_KEY --env suite-2027-1 --repo OWNER/REPO < ~/suite-2027.1.key
gh secret set INSBENCH_SUITE_KEY --env suite-2027-1-build --repo OWNER/REPO < ~/suite-2027.1.key
```

The first command prints only `suite-2027.1 key commitment <64 hex>`. Copy the key
file to an offline store (a password manager and one paper copy), then
`rm ~/suite-2027.1.key`. Give the lead the commitment, never the key, and merge the
pull request "suite-2027.1 key commitment". It changes one field, `key_commitment`, in
two files: the definition and the open-only manifest of the suite.

### Step 18. Merge "Release 1.0.0"

Merge the pull request "Release 1.0.0". **Do not tag.** This merge is commit X. To let
gates G4 and G7 run while the hidden build waits, start the weekly workflow on X right
away: `gh workflow run nightly.yml --ref main`.

### Step 19. Hidden build

`gh workflow run suite-hidden.yml --ref main -f mode=build -f suite=suite-2027.1`.
The workflow has no input `sample_streams`: the definition of the suite fixes the keyed
streams. On the run page: Review deployments → `suite-2027-1-build` → Approve. Result:
a draft release `suite-2027.1` with 12 archives and `manifest.json`. Nothing is public
yet.

### Step 20. Merge the manifest

Merge the pull request "suite-2027.1 manifest", which the lead prepares from the run's
artifact; it changes the manifest of `suite-2027.1` (and `CHANGELOG.md`) only, and
`python tools/release_check.py manifest-commit --suite suite-2027.1` holds on it. This
merge is commit X+1, the commit that will be tagged. From here until the tag nothing
is merged into `main` except the release record of step 21.

### Step 21. Gates on X+1 and the release record

While `main` is at X+1:

```bash
gh workflow run suite-open.yml --ref main
gh workflow run suite-hidden.yml --ref main -f mode=verify -f suite=suite-2027.1
gh workflow run ci.yml --ref main   # unless the run started by the push of X+1 is used
```

If the weekly workflow did not run on X after step 18, start it now:
`gh workflow run nightly.yml --ref main`. When every gate is green, the lead writes
`docs/release-records/1.0.0.md` with "Tagged commit" X+1 and the run links; merge that
pull request (it changes only that file; commit X+2, not tagged).

### Step 22. Publish the suite

`gh release edit suite-2027.1 --draft=false --repo OWNER/REPO`. From here the hidden
training files of this key are public and the suite id is used up.

### Step 23. Tag X+1

Tag the commit named as "Tagged commit" in the record, not the head of `main`:

```bash
git switch main && git pull
X1=$(git show origin/main:docs/release-records/1.0.0.md | sed -n 's/^- Tagged commit: //p')
git tag -s v1.0.0 -m "insbench 1.0.0" "$X1"   # -s signs the tag; use -a without a signing key
git push origin v1.0.0
```

The push starts `release.yml`. On its run: Review deployments → `pypi` → Approve. Then
check `pip install insbench==1.0.0` in a fresh environment, and publish the draft
GitHub release `v1.0.0` that the workflow prepared.

### Step 24. Start 1.0.1.dev0

Merge the pull request "Start 1.0.1.dev0" (it pins the hash of the PyPI wheel in
`leaderboard/env/suite-2027.1.txt`).

### Step 25. Open the leaderboard

```bash
gh variable set LEADERBOARD_ENABLED --body false
gh variable set LEADERBOARD_SUITE --body suite-2027.1
gh variable set LEADERBOARD_ENV --body suite-2027-1
```

The lead opens the reference pull requests (label `leaderboard:reference`); then
`gh workflow run leaderboard-score.yml --ref main -f mode=reference` (the first run
creates the branch `leaderboard-data`). Check that the run really started and was not
cancelled: GitHub keeps one waiting run per group, so a sweep can replace it while it waits;
then start it again. Read the table on the site. Check that no
cell of `leaderboard/rules/suite-2027.1.json` on `main` has `family_informative`
`null` (the lead writes the marks once, from the results of W3 and W4, before
the leaderboard opens; D-170, D-174); then
`gh variable set LEADERBOARD_ENABLED --body true`.

### Step 26. Afterwards

Preprint: read `docs/paper/`, set the authors, decide whether and where to publish it;
any announcement is yours. GitHub disables scheduled workflows of a public repository
after 60 days without activity: `gh workflow enable leaderboard-score.yml` (likewise
`nightly.yml` and `ci.yml` if they were disabled).

## Dry run of the release workflow

Once `release.yml` is on `main` (after step 7):
`gh workflow run release.yml --ref main -f dry_run=true` builds the wheel and the
sdist, checks them and uploads them as the artifact `dist`; it publishes nothing.
With `dry_run=false` the run fails on purpose: publishing happens only from a pushed
tag.
