"""``python -m insbench``: the ``insbench`` command line (spec §10.9).

The same program as the console script; see `insbench.cli`.
"""

from insbench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
