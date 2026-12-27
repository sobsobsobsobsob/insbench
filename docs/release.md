# Release runbook (owner)

What the owner of the repository does, or tells the lead to do, for insbench 1.0: the clicks and
commands of spec §14.13 (D-164, D-181, D-185, D-186), in order. The specification
cites these steps as "runbook step N"; the numbers never change, and a step that no
longer applies stays as "(void)".

- `OWNER/REPO` is the repository (the `Source` URL in `pyproject.toml`). Inside a
  checkout, `gh` finds the repository itself and `--repo OWNER/REPO` may be left out.
- Menu labels are GitHub's and PyPI's as read on 2026-12-17; a label may have been
  renamed since. The `gh` command beside a click does the same thing.
- State of 2026-12-26 (D-244): insbench 1.0.0 and `suite-2027.1` are published. Steps 1-4, 7-13,
  15 and 17-24 are done (5, 6 and 16 are void), and step 14 stays open until an outside person has
  submitted (D-242, D-247). Step 25 is done too: the leaderboard is open (D-248). Step 26 is left.
  Every step is yours; the lead carries one out only when you say so, as you did for steps 2, 4 and
  9-14 and for the fork setting of step 8. No agent ever creates, sees or stores the master key
  (step 17), approves the hidden build of `suite-2027.1` (19), publishes that suite (22) or the tag
  `v1.0.0` (23).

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
  commit and gives a green run for every gate (checks T1-T5 of
  `tools/release_check.py`).
- Runs on `stage/v1.0` or on a release candidate show progress; they are not gate
  evidence (X9 of spec §14.14 needs them on the release commit).
- A release without a new suite (1.0.1 and later) has no steps 17, 19, 20 and 22:
  the release merge is the tagged commit, or a repair that follows it (D-252), every gate
  runs on that commit, and the record is merged after it. Its steps stand in ["Release without a new suite"](#release-without-a-new-suite).

## Now

### Step 1. Make Actions run

(done: the repository is public since 2026-12-22, and Actions runs; D-238)

Standard runners cost nothing in a public repository. Should it become private again:
profile picture → Settings → Billing and licensing → Payment information and Budgets
and alerts.

### Step 2. Require pinned actions

(done on 2026-12-22; D-239)

Settings → Actions → General → Actions permissions → tick "Require actions to be
pinned to a full-length commit SHA". Every workflow pins its actions by SHA
(`tests/test_hygiene.py` checks it).

### Step 3. Token and fork settings

(done; read back on 2026-12-22)

Settings → Actions → General → Workflow permissions → "Read repository contents and
packages permissions"; untick "Allow GitHub Actions to create and approve pull
requests". The setting for pull requests from forks exists only for a public
repository: step 8.

### Step 4. First cross-platform run

(done: `ci.yml` was green on the head of the stage, and the weekly workflow was started on `main`
after the merge; its acceptance jobs passed; D-239, D-241)

`ci.yml` runs on every push to the pull request (D-238). The long jobs are yours to
start: `gh workflow run nightly.yml --ref stage/v1.0`. Send the lead the links of red
jobs; the lead repairs them inside the stage. `release.yml` cannot be started by hand before it is on `main` (GitHub starts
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

(done by the owner on 2026-12-22: merge commit `96b3d94`)

Read the pull request `stage/v1.0` → `main`: its text is the stage report (X1-X8 and
X12 with their evidence; X9-X11, X13 and X14 with their state and the step of each).
Merge it with "Create a merge commit", not with squash or rebase: the decision log cites
commits of the stage. `main` then carries version `1.0.0rc1`.

- GitHub at times has no free macOS runner and cancels the job after 15 minutes to more than an hour. Start
  the cancelled jobs again (`gh run rerun <run id> --failed`) until the checks of step 9
  are green. The same holds for the gates of step 21.
- The merge starts the workflow `Site`. Its last job deploys to GitHub Pages and fails,
  harmlessly, if step 11 has not been done.

### Step 8. Make the repository public

(done by the owner on 2026-12-22, before the release candidate; D-238. For pull requests from
forks the second setting below was chosen; D-239)

The draft preprint in `docs/paper/` and the whole history are visible; no secret had been
configured before that. A pending
publisher does not reserve the name `insbench` on PyPI: until the first upload
(step 23) anyone can register it, and the pending publisher then lapses. From here
`ci.yml` runs every job on every pull request without any edit, since D-246 except the macOS cells
of `golden-numpy`.

Then Settings → Actions → General → "Approval for running fork pull request workflows from
contributors". The choice is yours:

- "Require approval for all external contributors": every run of "Submission check" of an
  outside pull request waits for your click, also after each new push. Submissions are never
  merged, so "first-time contributors" has the same effect here.
- "Require approval for first-time contributors who are new to GitHub": scoring is
  unattended, as O7 says. The run has a read token and no secret, and E504 asks for an
  account of 30 days in any case.

The second one is set. Steps 14 and 25 say how to approve a run that waits.

### Step 9. Rulesets

(done on 2026-12-22; D-239)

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

(done on 2026-12-22; D-239)

Settings → Code security → Private vulnerability reporting → Enable, or
`gh api -X PUT repos/OWNER/REPO/private-vulnerability-reporting`. `SECURITY.md` and
`CODE_OF_CONDUCT.md` send private reports there.

### Step 11. Pages

(done on 2026-12-22; D-239: <https://sobsobsobsobsob.github.io/insbench/>)

Settings → Pages → Build and deployment → Source: "GitHub Actions", or
`gh api -X POST repos/OWNER/REPO/pages -f build_type=workflow`.

### Step 12. Environments

(done on 2026-12-22; D-239. The two environments of `suite-2027.1` hold no secret until step 17.)

Settings → Environments → New environment. Deployment branches and tags: "Selected
branches and tags", with the rules given here, so that a workflow on any other branch
cannot use the environment. If one of these environments already exists, open it and set its
rule before you put a secret into it: GitHub creates a missing environment without any
protection when a run names it, and the workflow `Site` (after step 7) or the monthly run of
`suite-hidden.yml` may have done so.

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

(done on 2026-12-22; D-239)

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

Then publish the site: `gh workflow run pages.yml --ref main`, wait for the job "Deploy the
site", open the address that it shows and check that the table page names `suite-practice`.

### Step 14. Practice round in public

(ended with step 25 without an outside person: the files were published, the pull request "Practice
round" merged and two reference rows scored; D-241, D-242. X10 stays open: the first outside entry for
`suite-2027.1` that needs no help meets it. Of the checks below, the first three and the second attempt
of a check run have not been seen on GitHub yet; D-247.)

The acceptance clause "an external participant submits without help" (X10).
`gh workflow run suite-hidden.yml --ref main -f mode=build -f suite=suite-practice`.
The run writes a draft release `suite-practice`; publish it so that participants can
download the files (`gh release edit suite-practice --draft=false --repo OWNER/REPO`):
it holds nothing secret, since the practice key is public. The files name the insbench
version that wrote them, so their checksums are not those of the practice manifest in
the package: [How to submit](leaderboard/submit.md) tells participants to build the
files themselves, or to pass the `manifest.json` of this release with `--manifest`
(D-233). Before you look for a participant, merge the pull request "Practice round", which the
lead prepares: it changes the notes that say that nothing is scored (`docs/leaderboard/submit.md`,
`docs/leaderboard/rules.md`, `docs/index.md`, `docs/suite.md`, `leaderboard/README.md`,
`leaderboard/submissions/README.md`, `README.md`) to say that `suite-practice` is scored now. Find one outside
person and send only the link to the documentation site; do not answer questions. The lead
records in `docs/acceptance.md` (X10) what the person had to ask.

If the run "Submission check" waits for approval (step 8), open the pull request and approve it;
that is not an answer to a question. Waiting runs:
`gh run list --workflow submission-check.yml --status action_required`. If the bot gives E504 for
the age of the account, add the label `leaderboard:allow-new-account`.

In this round the lead also checks on GitHub what could only be tried locally (D-224):

- a pull request from a fork starts "Submission check", and the log of its step "Check the pull
  request" names the right suite (`LB_SUITE`);
- the scoring run finds that check, scores the entry and opens or closes the pull request;
- a run whose job `score` fails leaves the outcomes that spec §14.9.2 gives for `record`;
- the scoring run can push to `leaderboard-data` under the ruleset of step 9, and after a second
  attempt of a check run the listing still gives the right place in the queue (D-223);
- after the scoring run the workflow "Site" starts by itself and the site shows the new row; if
  not, the commented `schedule` in `pages.yml` is switched on (D-169);
- the times of all jobs against their time limits, which are provisional.

### Step 15. PyPI

(done by the owner on 2026-12-22)

pypi.org → Your account → Publishing → Add a new pending publisher: PyPI project name
`insbench`, owner `OWNER`, repository `REPO`, workflow name `release.yml`, environment
name `pypi`. The name is reserved only by the first upload (step 23).

### Step 16. (void: answered on 2026-12-17)

The questions on keyed streams, the data freeze, the leaderboard rules and D-071
(OQ5-OQ8) were answered on 2026-12-17 (O5-O8 of spec §14).

## Release

### Step 17. Create the key

(done by the owner on 2026-12-24)

This step does not wait for X10 any more (D-242). In your own terminal, never
inside an agent session, in an up-to-date checkout of `main` with insbench installed in its `.venv`:

```bash
uv run --no-sync insbench suite keygen --out ~/suite-2027.1.key --suite suite-2027.1
gh secret set INSBENCH_SUITE_KEY --env suite-2027-1 --repo OWNER/REPO < ~/suite-2027.1.key
gh secret set INSBENCH_SUITE_KEY --env suite-2027-1-build --repo OWNER/REPO < ~/suite-2027.1.key
```

The first command prints only `suite-2027.1 key commitment <64 hex>`. Copy the key
file to an offline store (a password manager and one paper copy). GitHub never shows a secret
again, so check each copy before you delete the file. Type or paste the key of the copy; nothing is
shown and nothing is written to the disk:

```bash
read -rs KEY; export KEY
uv run --no-sync python -c "from insbench.suite._keys import key_commitment, read_key; print(key_commitment(read_key(key_env='KEY'), 'suite-2027.1'))"
unset KEY
```

It must print the same 64 characters as `keygen`, for the paper copy and for the password manager.
Only then `rm ~/suite-2027.1.key`. Give the lead the commitment, never the key, and merge the
pull request "suite-2027.1 key commitment". It changes one field, `key_commitment`, in
two files: the definition and the open-only manifest of the suite.

### Step 18. Merge "Release 1.0.0"

(done by the owner on 2026-12-25: merge commit `acd0d02`, X)

After the merge of step 17 the lead merges `main` into the branch of the pull request "Release
1.0.0" and sets the date; this push starts its checks again. When they are green, merge the pull
request. **Do not tag.** This merge is commit X. Until the manifest of step 20 is merged, merge nothing
else into `main`, Dependabot included (check M1). Read its README, `docs/index.md`,
`docs/suite.md` and `docs/api/cli.md` before you merge: they have to be true for the published 1.0.0
(`pip install insbench`, the files in the release `suite-2027.1`, the leaderboard opens later),
because PyPI shows the README and never lets the text of a version change. To let
gates G4 and G7 run while the hidden build waits, start the weekly workflow on X right
away: `gh workflow run nightly.yml --ref main`.

### Step 19. Hidden build

(done on 2026-12-25: run 51870610694, approved by the owner)

`gh workflow run suite-hidden.yml --ref main -f mode=build -f suite=suite-2027.1`.
The workflow has no input `sample_streams`: the definition of the suite fixes the keyed
streams. On the run page: Review deployments → `suite-2027-1-build` → Approve.

**This click is the point of no return.** The repository is public, so from here every signed-in
GitHub user can read the hidden training files through the artifact of the run (spec §14.9.10).
Approve only when `CI`, `Suite (open)` and `Weekly` are green on X (`gh run list --commit <X>`),
and within 3 days: after that the wheel of the run is gone. Then use "Re-run all jobs", never only
the failed ones; the approval is asked again.

Result: a draft release `suite-2027.1` with 15 files (12 archives, `manifest.json`,
`postcodes-2000.csv.gz` and `README.txt`). The release itself is still a draft.

### Step 20. Merge the manifest

(done by the owner on 2026-12-25: merge commit `814fdd4`, X+1)

Merge the pull request "suite-2027.1 manifest", which the lead prepares from the run's
artifact, byte for byte; it changes the manifest of `suite-2027.1` (and `CHANGELOG.md`) only, and
`python tools/release_check.py manifest-commit --suite suite-2027.1` holds on it. This
merge is commit X+1, the commit that will be tagged. From here until the tag nothing
is merged into `main` except the release record of step 21.

From this merge on `suite-hidden.yml` refuses to build the suite again, because its manifest is
complete. The 15 files are then in two places only: the draft release, and the artifact of the run,
which GitHub deletes after 7 days. Keep a copy of them until the suite is published.

### Step 21. Gates on X+1 and the release record

(done on 2026-12-26: `docs/release-records/1.0.0.md`, merge commit `d5f962a`)

While `main` is at X+1:

```bash
gh workflow run suite-hidden.yml --ref main -f mode=verify -f suite=suite-2027.1
```

`ci.yml` and `suite-open.yml` have started by themselves with the push of X+1. If such a run cannot
be used: `gh workflow run ci.yml --ref main`, `gh workflow run suite-open.yml --ref main`.

If the weekly workflow did not run on X after step 18, start it now:
`gh workflow run nightly.yml --ref main`. When every gate is green, the lead writes
`docs/release-records/1.0.0.md` with "Tagged commit" X+1 and the run links; merge that
pull request (it changes only that file; commit X+2, not tagged).

**If a gate is red:**

- A job that is "cancelled" with no step at all waited for a runner in vain, for 15 minutes to more
  than an hour, which happens with macOS. Nothing was tested: `gh run rerun RUN_ID --failed`, more than once if needed.
- "the key does not match the key commitment" in `Suite (hidden)`: the secret of `suite-2027-1` is
  not the key of the suite. Set it again from your copy (step 17) and start the run again; no commit
  is needed.
- A new feature release of numpy (or a new scipy) came out meanwhile: the checks install the newest
  versions, so they can turn red with no change in `main`. Look at PyPI before each step from 18 to
  23. The repair adds the numpy release to `VERIFIED_NUMPY`, to `docs/stability.md` and the one
  before it to the matrix of `golden-numpy`; it is a repair of the next kind.
- A repair that changes no generated data is merged after X+1. Then every gate G1-G7 runs again on
  the repair commit, the weekly workflow included, and the record names that commit as the tagged
  commit (D-235). If a record was merged already, merge a new one.
- A repair before X+1 (check M1 refuses it between X and X+1): delete the draft
  (`gh release delete suite-2027.1`), the repaired `main` is the new X, and step 19 is repeated.
- A repair that changes generated data: stop and ask the lead. The hidden files of step 19 were
  readable, so this suite id cannot be used again.

### Step 22. Publish the suite

(done by the owner on 2026-12-26)

This step and step 23 cannot be undone. Check first, in an up-to-date checkout of `main`:

```bash
git switch main && git pull
X1=$(git show origin/main:docs/release-records/1.0.0.md | sed -n 's/^- Tagged commit: //p')
git switch --detach "$X1" && python tools/release_check.py source --tag v1.0.0
gh release list --repo OWNER/REPO
gh release download suite-2027.1 --dir ../suite-draft --repo OWNER/REPO
cmp ../suite-draft/manifest.json insbench/suite/data/suite-2027.1/manifest.json
uv run --no-sync insbench suite verify ../suite-draft --suite suite-2027.1 --all --files \
    --manifest insbench/suite/data/suite-2027.1/manifest.json
git switch main
```

Go on only if `release_check.py` says `every check holds (S1-S10, T1-T5) for v1.0.0`, the list shows
exactly one draft `suite-2027.1` (delete any other), `cmp` prints nothing and `verify` ends with `0 mismatches`.
The workflow writes only the name of the suite as the text of the release: the lead sets a description
first (`gh release edit suite-2027.1 --draft --notes-file FILE`). Then
`gh release edit suite-2027.1 --draft=false --repo OWNER/REPO`. From here everybody can download the
files without an account, and the suite id is used up. If wrong files were published, replace them
with `gh release upload suite-2027.1 FILE ... --clobber` from the artifact of the right run, which
GitHub keeps for 7 days (not tried). `--clobber` deletes the old file first.

### Step 23. Tag X+1

(done by the owner on 2026-12-26: tag `v1.0.0` on `814fdd4`, run 51929738237, insbench 1.0.0 on PyPI)

Tag the commit named as "Tagged commit" in the record, not the head of `main`:

```bash
git switch main && git pull
X1=$(git show origin/main:docs/release-records/1.0.0.md | sed -n 's/^- Tagged commit: //p')
git tag -s v1.0.0 -m "insbench 1.0.0" "$X1"
git push origin v1.0.0
```

`-s` signs the tag; without a signing key write `-a` instead. The push starts `release.yml`. On its run: Review deployments → `pypi` → Approve. Then
check `pip install insbench==1.0.0` in a fresh environment, and publish the draft
GitHub release `v1.0.0` that the workflow prepared.

If the job "Build and check" or "Check the files" is red, nothing was published. Delete the tag
(`git push --delete origin v1.0.0 && git tag -d v1.0.0`), repair as in step 21, merge a record that
names the new commit, and tag that commit. If "Publish to PyPI" is red, keep the
tag: repair the cause (for example the publisher of step 15) and use "Re-run failed jobs" on the same
run within 7 days; it asks for your approval again and uploads the files that were checked (not
tried). Once a file is on PyPI, the version 1.0.0 is used up: PyPI never takes a file name twice.

### Step 24. Start 1.0.1.dev0

(done by the owner on 2026-12-26: merge commit `22f08a4` of pull request #19. Afterwards
`Suite (hidden)` in mode `verify` ran on `main` with the wheel 1.0.0 from PyPI:
`verified 72 tasks: 0 mismatches`, run 51941052785)

Merge the pull request "Start 1.0.1.dev0" (it pins the hash of the PyPI wheel in
`leaderboard/env/suite-2027.1.txt`). From then on this wheel runs beside the key. So build it
yourself at the tagged commit first and compare its SHA-256 with the hash in the pull request and on
PyPI:

```bash
git switch --detach v1.0.0
uv build --wheel --build-constraints leaderboard/env/build.txt --require-hashes --out-dir ../wheel-check
shasum -a 256 ../wheel-check/insbench-1.0.0-py3-none-any.whl; git switch main
```

If the hashes differ, compare the members of the two ZIP files, names and bytes: another zlib gives
another hash for the same content. Merge only if every member is equal.

### Step 25. Open the leaderboard

(done on 2026-12-26: the seven reference rows are scored, runs 52040793819 and 52041359766, D-247;
you merged #29, and the lead switched the leaderboard on at your word, D-248. The commands stay here
for the next suite.)

```bash
gh variable set LEADERBOARD_ENABLED --body false
gh variable set LEADERBOARD_SUITE --body suite-2027.1
gh variable set LEADERBOARD_ENV --body suite-2027-1
```

The lead opens the reference pull requests (label `leaderboard:reference`); then
`gh workflow run leaderboard-score.yml --ref main -f mode=reference` (the run creates the
branch `leaderboard-data` if there is none). Check that the run really started and was not
cancelled: GitHub keeps one waiting run per group, so a sweep can replace it while it waits;
then start it again. Score one row first (`-f pr=NUMBER`), because the ledger keeps every failure.
Delete the branches of the rows afterwards: they are large, and GitHub keeps the files at
`refs/pull/<N>/head`. Read the table on the site. Check that no
cell of `leaderboard/rules/suite-2027.1.json` on `main` has `family_informative`
`null` (the lead writes the marks once, from the results of W3 and W4, before
the leaderboard opens; D-170, D-174). Merge the pull request "Open the leaderboard", which the lead
prepares: it replaces the notes on the practice round and makes `suite-2027.1` the fallback of
`submission-check.yml` again (D-240). Then
`gh variable set LEADERBOARD_ENABLED --body true`. The variable starts nothing by itself, so start one
sweep: `gh workflow run leaderboard-score.yml --ref main -f mode=sweep`. Without an open entry it runs
only the jobs "Wheel" and "Validate" and writes nothing. Waiting runs and the label for a young account:
step 14.

**To stop the leaderboard at once:**

```bash
gh variable set LEADERBOARD_ENABLED --body false
gh run list --workflow leaderboard-score.yml --limit 5
gh run cancel RUN_ID
```

The variable stops every new run, but not one that is going on; the last command does that. Its job
"Record" still runs, on purpose: it opens the pull requests again whose scoring did not finish, with
E900 and without using a quota. Do not force the cancellation, or a pull request stays closed
without a result (`-f mode=rescore -f pr=NUMBER` then completes it). If the key may be known to somebody:
`gh secret delete INSBENCH_SUITE_KEY --env suite-2027-1`. A result that is in the ledger cannot be removed,
only withdrawn (`leaderboard/amendments/README.md`). "Submission check" goes on for forks while the
leaderboard is off; it sees no secret. After a pause of more than 30 days look at the waiting pull
requests before you switch on again: the first sweep closes those that were rejected or had E504.
After a pause of about 90 days GitHub has deleted check runs: a pull request that no sweep had answered
with E501, E502 or E900 before the pause then gets E504 and needs a new commit (D-249).

### Step 26. Afterwards

Preprint: read `docs/paper/`, set the authors, decide whether and where to publish it;
any announcement is yours. GitHub disables scheduled workflows of a public repository
after 60 days without activity: `gh workflow enable leaderboard-score.yml` (likewise
`nightly.yml`, `ci.yml`, `suite-open.yml` and `suite-hidden.yml` if they were disabled).

## Release without a new suite

These are the steps of 1.0.1 (D-251). A later release puts its own version in their place.

1. **You merge "Release 1.0.1"** ("Create a merge commit"). This merge is the commit that gets the
   tag. From here until the tag nothing is merged into `main` but the record of point 3 (check T4)
   and, if a gate is red, a repair: then every gate runs again on the merge of the repair, and that
   commit gets the tag (D-252). Entries on the leaderboard are never merged, so scoring goes on.
2. **The lead runs the gates on this commit.** `CI` and `Suite (open)` start by themselves. The two
   others are started by hand:

   ```bash
   gh workflow run nightly.yml --ref main
   gh workflow run suite-hidden.yml --ref main -f mode=verify -f suite=suite-2027.1
   ```

   `Suite (hidden)` rebuilds the hidden tasks with the pinned wheel of the scoring environment,
   insbench 1.0.0. It shows that scoring still works; that the new version makes the same data is
   shown by the golden tests and by `Suite (open)`. If a gate is red, see step 21.
3. **You merge the record** `docs/release-records/1.0.1.md`, which the lead writes when all gates
   are green. The pull request changes only that file.
4. **You tag and publish.** This cannot be undone: PyPI never takes a version twice.

   ```bash
   git switch main && git pull
   C=$(git show origin/main:docs/release-records/1.0.1.md | sed -n 's/^- Tagged commit: //p')
   git switch --detach "$C" && python3 tools/release_check.py source --tag v1.0.1; git switch main
   git tag -a v1.0.1 -m "insbench 1.0.1" "$C"
   git push origin v1.0.1
   ```

   Go on to the tag only if the check says `every check holds (S1-S10, T1-T5) for v1.0.1`. The push
   starts the workflow "Release": on its run, Review deployments → `pypi` → Approve. Then check
   `pip install insbench==1.0.1` in a fresh environment and publish the draft GitHub release
   `v1.0.1`. If something is red: step 23.
5. **You merge "Start 1.0.2.dev0"**, which the lead prepares. The scoring environment keeps the
   wheel 1.0.0: the Scores are the same, and nothing new runs beside the key.

## Dry run of the release workflow

Once `release.yml` is on `main` (after step 7):
`gh workflow run release.yml --ref main -f dry_run=true` builds the wheel and the
sdist, checks them and uploads them as the artifact `dist`; it publishes nothing.
With `dry_run=false` the run fails on purpose: publishing happens only from a pushed
tag.
