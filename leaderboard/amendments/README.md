# Amendments

A result in the ledger is never edited or deleted. A correction is a file in this directory,
added by a maintainer in a reviewed pull request (spec §14.9.5):
`<YYYYMMDD>-<submission_id>.json`, one JSON object with exactly these keys.

| Key | Value |
| --- | --- |
| `schema` | `1` |
| `result` | `"<suite>/<submission_id>"`, a result of the ledger |
| `action` | one of the four actions below |
| `track` | `"blind"` or `"open"` for `retrack`, else `null` |
| `fields` | what `redact` hides, else `[]` |
| `note` | the public note, 1 to 500 characters in one line |
| `issue` | the URL of the public issue on GitHub |
| `by` | the login of the maintainer |
| `date` | `"YYYY-MM-DD"`, the day of the file name |

| Action | Effect on the site |
| --- | --- |
| `withdraw` | The row leaves every table and is listed under "Withdrawn" with the note. Its quota events keep counting |
| `annotate` | The note is shown as a footnote of the row |
| `retrack` | The row is shown in the track `track`, with a footnote |
| `redact` | The fields listed (`method`, `authors`, `team`, `description`, `code_url`, `paper_url`, `login`) are shown as `[redacted]`. The git history keeps them; removing them there is an action of the owner |

Several amendments of one result apply in file-name order, so there is at most one per result
and day. The site is not built while a file here is invalid or names an unknown result.

The file is in canonical form: sorted keys, no spaces, ASCII, one newline at the end. Write a
draft in any form and convert it:

```bash
python3 -m json.tool --sort-keys --compact draft.json \
    leaderboard/amendments/20270301-ridge-glm-v2.json
```

A draft:

```json
{
  "schema": 1,
  "result": "suite-2027.1/ridge-glm-v2",
  "action": "withdraw",
  "track": null,
  "fields": [],
  "note": "Withdrawn at the request of the submitter.",
  "issue": "https://github.com/<owner>/<repo>/issues/12",
  "by": "alice",
  "date": "2027-03-01"
}
```
