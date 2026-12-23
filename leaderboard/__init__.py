"""Tooling of the insbench leaderboard (spec §14.8-§14.9; not part of the package insbench).

The modules `ledger`, `quotas` and `comments` import only the standard library
and `leaderboard`; so do the parts of the pipeline that hold a write token.
They are run by the workflows of this repository as ``python -m
leaderboard.<module>`` and are neither installed nor covered by the stability
contract of insbench. The leaderboard is switched off until the owner opens it
(D-202).
"""
