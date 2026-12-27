# Submissions

This directory stays empty on `main`. A submission is a pull request that adds one directory
`leaderboard/submissions/<submission_id>/` with `submission.json` and the prediction files, and
nothing else. It is scored and then closed, never merged; its files stay at
`refs/pull/<N>/head`.

The leaderboard of `suite-2027.1` is open. It scores entries for that suite only; an entry for a
practice suite is rejected (E207).

What to know before you open one:

- Your place in the queue is the time of the first "Submission check" run of your current head
  commit. A new commit takes a new place; the time at which you opened the pull request gives none.
  GitHub deletes that run after about 90 days; "Order of the queue" in the rules says which time
  counts then.
- A scoring run takes the oldest pull request of every account first, then the second oldest of
  every account, and so on. If the scoring of your head commit fails on our side (E900), your pull
  request goes behind the others, unless you push a new commit.
- After 10 rejections in 7 days your pull requests wait (E503): their files are not looked at
  before fewer than 10 rejections lie in the last 7 days.
- If your files agree with those of an earlier entry of another account, the comment and the
  site say so: "n of m files agree with `<id>`". That is a comparison of numbers and not an
  accusation; the same model fitted to the same data gives the same predictions, and a model that
  differs little can too. Name the entries that you did build on in `derived_from`.
- You can ask for the withdrawal of your result in an issue. The site then shows only the number
  of the pull request, the date and a fixed reason. The record itself stays in the ledger, which
  is public and append-only, and so do the pull request and its files. A withdrawn result keeps
  its id and counts for the quota.

Format: [docs/leaderboard/submit.md](../../docs/leaderboard/submit.md). Rules:
[docs/leaderboard/rules.md](../../docs/leaderboard/rules.md).
