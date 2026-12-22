# Submissions

This directory stays empty on `main`. A submission is a pull request that adds one directory
`leaderboard/submissions/<submission_id>/` with `submission.json` and the prediction files, and
nothing else. It is scored and then closed, never merged; its files stay at
`refs/pull/<N>/head`.

The leaderboard is switched off until the owner of the project opens it: a pull request is not
scored before that.

Format: [docs/leaderboard/submit.md](../../docs/leaderboard/submit.md). Rules:
[docs/leaderboard/rules.md](../../docs/leaderboard/rules.md).
