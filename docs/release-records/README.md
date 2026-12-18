# Release records

One file per tagged version, `docs/release-records/<version>.md` (for example
`1.0.0.md`), written by the lead after the gates G1-G7 have run (spec §14.13.5,
§14.13.8; D-181). The pull request that adds a record changes nothing else and is
merged into `main` before the tag is pushed. The tagged commit itself does not
contain its record: `release.yml` runs `python tools/release_check.py source --tag
vX.Y.Z`, which reads the record from `origin/main` (check T3) and refuses the tag if
`origin/main` differs from the tagged commit in any other file (check T4).

## Format

Exactly this, with the values in angle brackets filled in:

```markdown
# Release record: insbench <version>

- Tagged commit: <40 hex>
- Release merge (X): <40 hex>
- Manifest commit (X+1): <40 hex>
- Suites: suite-2027.1 (complete)
- Verified numpy releases: 2.1, 2.2, 2.3, 2.4, 2.5
- Written: <YYYY-MM-DD>

| Gate | Workflow and jobs | Run | Result |
| --- | --- | --- | --- |
| G1 | CI: lint, test, core-only, minimum-versions | <run URL> | green |
| G2 | CI: golden, golden-numpy | <run URL> | green |
| G3 | CI: test-os | <run URL> | green |
| G4 | Weekly: slow, v03, v04, wide | <run URL> | green |
| G5 | Suite (open); Suite (hidden), mode verify | <run URL>; <run URL> | green |
| G6 | CI: docs, package, test | <run URL> | green |
| G7 | Weekly: slow, the D-071 criterion (D-179) | <run URL> | run and reported: <result per world set> |

## Local checks

| Check | Date | Versions | Result |
| --- | --- | --- | --- |
| L1 | ... | ... | ... |
```

## Rules

- **Tagged commit** is the full SHA of the commit that receives the tag. For 1.0.0 it
  is the manifest commit X+1 (D-164); for a release without a new suite it is the
  release merge. T3 compares it with the checked-out commit of the tag.
- **Release merge (X)** is the merge of the pull request "Release X.Y.Z". The line
  **Manifest commit (X+1)** exists only when a suite manifest becomes complete in the
  release; `python tools/release_check.py manifest-commit --suite <suite>` holds for it
  (M1-M4: X..X+1 changes only the manifest and `CHANGELOG.md`).
- **Verified numpy releases** equals the line of `docs/stability.md` at the tagged
  commit, without the label "CI pending". The list above is an example.
- **Run** holds at least one URL of the form
  `https://github.com/OWNER/REPO/actions/runs/<run id>` per gate (two for G5). Each run
  must have run on the commit the gate names (check the head SHA with
  `gh run view <run id> --json headSha`): G1, G2, G3, G5 and G6 on the tagged commit;
  G4 and G7 on the tagged commit or, for 1.0.0, on X (spec §14.13.5).
- **Result** is `green` for G1, G2, G3, G5 and G6. For G4 it is `green`, or `green
  except the D-071 criterion (G7)` when the only failed tests of the job `slow` are
  the two tests of the D-071 criterion. For G7 it begins with `run and reported` and
  gives the result per world set (1000-1019 and 5000-5019), pass or fail. A gate whose
  run is red is not recorded: the release waits.
- A run of the job `wide` that shows the warning "No wide tests" (pytest selected no
  test marked `wide`) is not evidence for G4 after the registration entry of D-174.
- A local check (L1-L5) never stands in for a gate (D-184); the table "Local checks"
  lists what ran before rc1, with the date, the versions and the result.
