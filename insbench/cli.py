r"""The ``insbench`` command line (spec §10.9, §12.11, §13.11).

Two stable commands::

    insbench generate --out DIR [--level L] [--n-policies N] [--dgp-seed D]
                      [--seed S] [--set KEY=VALUE ...] [--format csv|parquet]
                      [--overwrite]
    insbench levels

``generate`` calls `make_task` and writes four files to ``DIR``:
``policies.<ext>`` (``Dataset.to_frame()`` of ``Task.data``: ``policy_id``,
the columns of ``X``, with ``vehicle_model`` and ``postcode`` before the
noise features when present, ``exposure``, ``claim_count`` and
``start_date``), ``claims.<ext>`` (``Dataset.claims``: ``policy_id``,
``claim_id``, ``amount`` and ``claim_date``), ``truth.<ext>``
(``Task.truth`` of ``Task.data``) and ``card.json`` (``Card.to_json()``);
and, when the knob ``n_postcodes`` is positive (whatever
``postcode_weight`` is), the file ``postcodes.<ext>``
(`insbench.postcode_table` of ``n_postcodes``: the labels, regions and
coordinates of the postcodes, which the card does not hold; spec §12.11).

When a defect knob (``missing_rate``, ``error_rate``, ``duplicate_rate``,
``exposure_error_rate``) is positive, the task's data are its observed
records (spec §13.11): ``policies.<ext>`` holds every record, the zero-claim
copies (``policy_id`` 1000000000 + i, right after the original record of
policy i) included, with the observed features and the recorded exposure;
``claims.<ext>`` the claims of the policies, each once; ``truth.<ext>`` one
row per record, a copy under its own id with the truth of its policy. One
more table, ``policies_clean.<ext>``
(``Task.clean_data(Task.data).to_frame()``), then holds the clean policies,
the same bytes as the ``policies.<ext>`` of the task with every defect knob
at 0; comparing the two tables by ``policy_id`` (a copy with the policy
``policy_id - 1000000000``) shows every defect. The summary line counts the
rows of ``policies.<ext>``, records then, and the claims.

``levels`` prints `list_levels`, one block per level: its number and name,
then one line per column, long text wrapped. ``insbench --version`` prints
the version. ``python -m insbench`` is the same program. The parser is the
standard library's `argparse` (D-070). A third command, ``insbench suite``, is
provisional: the frozen benchmark suites (`insbench.suite._cli`; spec §14.6.10,
§14.7.6), with an exit status 3 of its own.

Files
-----
CSV is written by pandas without the index, with ``\n`` line endings and
UTF-8. Every float is written as the shortest text that reads back exactly
with a correctly rounding reader, such as Python's ``float``,
``pandas.read_csv`` from pandas 3.1 on, or ``pandas.read_csv(...,
float_precision="round_trip")`` before. The default CSV float parser of pandas
before 3.1 is faster but does not round correctly: for numbers of magnitude
below 0.1 written without an exponent it can be off by about 1e-12 relative,
thousands of units in the last place, still far inside the ``rtol`` 1e-10 of
invariant 1. Categorical columns are written as their labels, and the dates
``start_date`` and ``claim_date`` as ISO dates ``YYYY-MM-DD`` (every value is
a midnight; the format is fixed, so it does not depend on the pandas
version). A missing value is an empty field. When ``missing_rate`` is
positive, the four integer columns that may be missing (``licence_years``,
``bonus_malus``, ``vehicle_age`` and ``vehicle_power``, float64 in memory)
are written as integers, through pandas' nullable ``Int64``; no other column
changes, so the CSV files of a task without missing values have the bytes
they would have without this rule. ``pandas.read_csv`` infers the dtypes;
pass the card's ``corruption["missing"]["dtypes"]`` as ``dtype`` to read
them back as the task holds them. Parquet (the ``parquet`` extra, pyarrow)
keeps the dtypes, categories included, and writes NaN as a null; the dates
are time-zone-naive timestamp columns, which a reader may return in another
``datetime64`` unit. ``Dataset`` accepts the dates in either form once
parsed: ``Dataset(..., claims=claims, start_date=policies["start_date"])``
with ``pandas.read_csv(..., parse_dates=["start_date"])`` and
``parse_dates=["claim_date"]`` (spec §12.9).

Existing files are not replaced without ``--overwrite``; all targets (four,
or five or six with ``policies_clean.<ext>`` and the postcodes) are checked
before anything is generated. ``card.json`` is shared by the two formats:
tables of the other format in ``DIR`` are left in place, and after every
successful run a warning on standard error names them, since the new
``card.json`` does not describe them; so are a ``policies_clean.<ext>`` and
a ``postcodes.<ext>`` left from an earlier run when the new task has no data
defects or no postcodes. Such files are never deleted. The files are first
written under hidden temporary names in ``DIR`` (``.<name>.<random>.tmp``) and
renamed into place only when all are complete; with ``--overwrite`` the old
files are moved aside first and moved back if a rename fails. So a run that
fails (invalid knobs, an error while generating or writing, Ctrl-C) leaves
``DIR`` as it was, without a partial set; directories the run created are
removed again. Only a hard kill between the renames can leave a mixed set,
or a stray temporary file.

Exit status
-----------
0 on success; 1 if the output cannot be written (existing files without
``--overwrite``, ``DIR`` is a file or cannot be created, a write error),
memory runs out or ``--format parquet`` lacks pyarrow; 2 for invalid
arguments or knobs, with a one-line message on standard error (the
``TypeError``, ``ValueError`` or ``NotImplementedError`` of `make_task`,
without a traceback); 130 if interrupted.
"""

import argparse
import contextlib
import errno
import importlib
import json
import math
import os
import sys
import textwrap
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, NoReturn

import pandas as pd

from insbench import __version__
from insbench.config import check_copy_ids, check_n_policies, list_levels, resolve_knobs
from insbench.corruption import has_defects
from insbench.geography import postcode_table
from insbench.missingness import INTEGER_COLUMNS
from insbench.rng import check_seed
from insbench.suite import _cli as suite_cli
from insbench.task import claim_counts, make_task

__all__ = ["main"]

PROG: Final = "insbench"
"""Program name in messages, also under ``python -m insbench``."""

FORMATS: Final = ("csv", "parquet")
"""Table formats of ``generate``; the extension of the table files is the format name."""

TABLES: Final = ("policies", "claims", "truth", "policies_clean")
"""Table files of ``generate``, in the order they are written; the last only with data defects."""

POLICIES_CLEAN: Final = "policies_clean"
"""Name of the clean policies of ``generate``, written when a defect knob is positive."""

POSTCODES: Final = "postcodes"
"""Name of the postcode table of ``generate``, written when ``n_postcodes`` is positive."""

CARD_FILE: Final = "card.json"
"""Name of the card file of ``generate``."""

PARQUET_EXTRA: Final = "insbench[parquet]"
"""The optional extra that provides pyarrow."""

CSV_DATE_FORMAT: Final = "%Y-%m-%d"
"""Form of the dates in CSV: ISO ``YYYY-MM-DD`` (spec §12.9); every date is a midnight."""

LEVELS_WIDTH: Final = 88
"""Line width to which ``insbench levels`` wraps long values."""

EXIT_OK: Final = 0
"""Exit status of a successful run, also of ``--help`` and ``--version``."""

EXIT_OUTPUT: Final = 1
"""Exit status when the output cannot be written or ``--format parquet`` lacks pyarrow."""

EXIT_USAGE: Final = 2
"""Exit status for invalid arguments or knobs."""

EXIT_INTERRUPTED: Final = 130
"""Exit status after Ctrl-C (128 + SIGINT, the shell convention)."""


class _UsageError(Exception):
    """Invalid arguments or knobs: exit status 2."""


class _OutputError(Exception):
    """The output cannot be written: exit status 1."""


class _Parser(argparse.ArgumentParser):
    """An `argparse.ArgumentParser` whose errors are one line and do not exit."""

    def error(self, message: str) -> NoReturn:
        raise _UsageError(f"{self.prog}: error: {message} (see {self.prog} --help)")


def _one_line(error: BaseException) -> str:
    return " ".join(str(error).split()) or type(error).__name__


def _count(n: int, singular: str, plural: str) -> str:
    """Return `n` with its noun, such as ``1 policy`` or ``1,000 policies``."""
    return f"{n:,} {singular if n == 1 else plural}"


# --- arguments -------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog=PROG,
        description=(
            "Synthetic insurance datasets with known ground truth and tunable difficulty."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    generate = commands.add_parser(
        "generate",
        help="generate a task and write it to files",
        description=(
            "Generate a task with make_task and write DIR/policies.<ext>, DIR/claims.<ext>, "
            "DIR/truth.<ext> and DIR/card.json, DIR/policies_clean.<ext> (the clean "
            "policies) when a defect knob (missing_rate, error_rate, duplicate_rate, "
            "exposure_error_rate) is positive, and DIR/postcodes.<ext> (postcode_table) when "
            "the knob n_postcodes is positive. Tables of the other format in DIR, and a "
            "policies_clean.<ext> or postcodes.<ext> of an earlier run when the task has no "
            "data defects or no postcodes, are left in place, with a warning, since the new "
            "card.json does not describe them."
        ),
        epilog=(
            "Example: insbench generate --out data --level 2 --dgp-seed 7 --seed 42 "
            "--set severity_family=lognormal --set tail_prob=0.05; or --level 3, or "
            "--set n_postcodes=2000 postcode_weight=0.15; or --level 4, or --set "
            "missing_rate=0.05 missing_mechanism=MAR. "
            "pandas.read_csv reads CSV floats exactly from pandas 3.1 on; before 3.1, pass "
            "float_precision='round_trip'."
        ),
        allow_abbrev=False,
    )
    generate.add_argument(
        "--out", required=True, metavar="DIR", help="output directory, created if missing"
    )
    generate.add_argument(
        "--level", type=int, default=0, metavar="L", help="difficulty level (default: 0)"
    )
    generate.add_argument(
        "--n-policies",
        type=int,
        default=100_000,
        metavar="N",
        help="number of policies (default: 100000)",
    )
    generate.add_argument(
        "--dgp-seed", type=int, default=0, metavar="D", help="seed of the world (default: 0)"
    )
    generate.add_argument(
        "--seed", type=int, default=0, metavar="S", help="seed of the sample (default: 0)"
    )
    generate.add_argument(
        "--set",
        action="extend",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        dest="overrides",
        help=(
            "override a knob; VALUE is parsed as JSON when possible (tail_prob=0.05, "
            "weights=[0.3,0.3,0.4]) and taken as a string otherwise "
            "(severity_family=lognormal); repeatable"
        ),
    )
    generate.add_argument(
        "--format",
        choices=FORMATS,
        default="csv",
        dest="file_format",
        help="format of the tables (default: csv; parquet needs insbench[parquet])",
    )
    generate.add_argument(
        "--overwrite", action="store_true", help="replace the existing files in DIR"
    )
    generate.set_defaults(handler=_generate)

    levels = commands.add_parser(
        "levels",
        help="print the difficulty levels: every column of list_levels()",
        description=(
            "Print every column of list_levels(), one block per level: its number and "
            "name, then one line per other column (since, available, structure, "
            "description and the preset knobs; - where a level has no value yet)."
        ),
        allow_abbrev=False,
    )
    levels.set_defaults(handler=_levels)
    suite_cli.register(commands)
    return parser


def _parse_value(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:  # json.JSONDecodeError
        return text


def _parse_overrides(items: Sequence[str], prog: str) -> dict[str, object]:
    """Turn ``--set KEY=VALUE`` items into knob overrides."""
    overrides: dict[str, object] = {}
    for item in items:
        key, separator, text = item.partition("=")
        if not separator or not key:
            raise _UsageError(f"{prog}: error: --set expects KEY=VALUE, got {item!r}")
        if key in overrides:
            raise _UsageError(f"{prog}: error: --set gives the knob {key!r} more than once")
        overrides[key] = _parse_value(text)
    return overrides


# --- output ----------------------------------------------------------------------


def _require_pyarrow(prog: str) -> None:
    try:
        importlib.import_module("pyarrow.parquet")
    except ImportError as error:
        raise _OutputError(
            f"{prog}: error: --format parquet needs pyarrow, which is not installed "
            f"({_one_line(error)}); install the extra: pip install '{PARQUET_EXTRA}'"
        ) from error


def _missing_directories(out: Path) -> list[Path]:
    """Return `out` and those of its parents that do not exist, innermost first.

    Raises
    ------
    FileNotFoundError
        If not even the anchor of `out` exists, such as an unmapped drive or
        an unreachable network share on Windows.
    """
    path = out.absolute()
    missing: list[Path] = []
    for directory in (path, *path.parents):  # a finite walk that ends at the anchor
        if os.path.lexists(directory):
            return missing
        missing.append(directory)
    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(missing[-1]))


def _after_creation(out: Path) -> Path:
    """Return the directory that `out` names once its missing directories are created.

    With ``new`` missing, ``new/..`` does not exist yet on POSIX, so files
    under such an `out` cannot be looked up as given. Once ``new`` is created
    as a directory, ``new/..`` is the directory it was created in; such pairs
    are cancelled here. Every other ``..`` is left to the operating system,
    which follows symbolic links.
    """
    absolute = out.absolute()
    path = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        if part == ".." and not os.path.lexists(path):
            path = path.parent
        else:
            path /= part
    return path


def _check_output(out: Path, targets: Sequence[Path], *, overwrite: bool, prog: str) -> None:
    """Refuse an output that cannot be written, before anything is generated."""
    try:
        absolute = out.absolute()
    except OSError as error:  # os.getcwd() fails, for example in a deleted directory
        if isinstance(error, FileNotFoundError):
            reason = "the current directory does not exist"
        else:
            reason = f"the current directory cannot be read: {error.strerror or _one_line(error)}"
        raise _OutputError(f"{prog}: error: cannot create --out {out}: {reason}") from error
    where = _after_creation(absolute)
    try:
        missing = _missing_directories(where)
    except FileNotFoundError as error:
        raise _OutputError(
            f"{prog}: error: cannot create --out {out}: {error.filename} does not exist"
        ) from error
    if missing:
        ancestor = missing[-1].parent
        if not ancestor.is_dir():
            raise _OutputError(
                f"{prog}: error: cannot create --out {out}: {ancestor} is not a directory"
            )
        return
    if not where.is_dir():
        raise _OutputError(f"{prog}: error: --out {out} exists and is not a directory")
    existing = [target for target in targets if os.path.lexists(where / target.name)]
    directories = [target for target in existing if (where / target.name).is_dir()]
    if directories:
        raise _OutputError(
            f"{prog}: error: {directories[0]} is a directory; remove it or choose another --out"
        )
    if existing and not overwrite:
        names = ", ".join(target.name for target in existing)
        raise _OutputError(
            f"{prog}: error: {out} already holds {names}; pass --overwrite to replace "
            f"{'it' if len(existing) == 1 else 'them'}"
        )


def _make_directories(out: Path) -> list[Path]:
    """Create `out` and missing parents; return the created ones, outermost first."""
    created: list[Path] = []
    try:
        for directory in reversed(_missing_directories(out)):
            try:
                directory.mkdir()
            except FileExistsError:
                # "new/.." exists once "new" is created, and another program may create
                # a directory meanwhile; neither is this run's to remove.
                if not directory.is_dir():
                    raise
                continue
            created.append(directory)
    except BaseException:
        _remove_directories(created)
        raise
    return created


def _remove_directories(created: Sequence[Path]) -> None:
    for directory in reversed(created):
        with contextlib.suppress(OSError):
            directory.rmdir()


def _reserve(directory: Path, name: str) -> Path:
    """Create an empty hidden file next to `name` that no other run uses."""
    while True:
        path = directory / f".{name}.{uuid.uuid4().hex[:12]}.tmp"
        try:
            with open(path, "x"):
                pass
        except FileExistsError:  # pragma: no cover - a 48-bit collision
            continue
        return path


def _remove(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _reported_at(path: Path, error: OSError) -> OSError:
    """Return `error` reported for `path`, a target, instead of a temporary name."""
    return OSError(error.errno, error.strerror or _one_line(error), str(path))


def _install(staged: Sequence[tuple[Path, Path]], *, overwrite: bool) -> None:
    """Rename each temporary file to its target, all or none."""
    moved: list[tuple[Path, Path]] = []
    placed: list[Path] = []
    try:
        for _, target in staged:
            if not os.path.lexists(target):
                continue
            if not overwrite:
                message = "the file appeared during the run; pass --overwrite to replace it"
                raise FileExistsError(errno.EEXIST, message, str(target))
            try:
                backup = _reserve(target.parent, target.name)
                try:
                    os.replace(target, backup)
                except BaseException:
                    _remove(backup)
                    raise
            except OSError as error:
                raise _reported_at(target, error) from error
            moved.append((target, backup))
        for temporary, target in staged:
            try:
                os.replace(temporary, target)
            except OSError as error:
                raise _reported_at(target, error) from error
            placed.append(target)
    except BaseException:
        for target in placed:
            _remove(target)
        for target, backup in reversed(moved):
            with contextlib.suppress(OSError):
                os.replace(backup, target)
        raise
    for _, backup in moved:
        _remove(backup)


def _write_files(
    out: Path, writers: Sequence[tuple[Path, Callable[[Path], None]]], *, overwrite: bool
) -> None:
    """Write every target through a temporary file, then rename them all."""
    created = _make_directories(out)
    staged: list[tuple[Path, Path]] = []
    try:
        for target, write in writers:
            try:
                temporary = _reserve(out, target.name)
                staged.append((temporary, target))
                write(temporary)
            except OSError as error:
                raise _reported_at(target, error) from error
        _install(staged, overwrite=overwrite)
    except BaseException:
        for temporary, _ in staged:
            _remove(temporary)
        _remove_directories(created)
        raise


def _csv_integers(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the observed policies with the integer columns that may be missing as ``Int64``.

    At ``missing_rate`` > 0 the four columns of `INTEGER_COLUMNS` are float64
    holding exact integers and NaN (spec §13.6); as nullable integers, CSV
    writes them as integers and NaN as an empty field (spec §13.11). The other
    columns are unchanged.
    """
    return frame.astype({name: "Int64" for name in INTEGER_COLUMNS if name in frame.columns})


def _table_writer(frame: Any, file_format: str, prog: str) -> Callable[[Path], None]:
    def write(path: Path) -> None:
        if file_format == "csv":
            frame.to_csv(
                path,
                index=False,
                lineterminator="\n",
                encoding="utf-8",
                date_format=CSV_DATE_FORMAT,
            )
            return
        try:
            frame.to_parquet(path, engine="pyarrow", index=False)
        except ImportError as error:  # for example a pyarrow that pandas finds too old
            raise _OutputError(
                f"{prog}: error: --format parquet: {_one_line(error)}; "
                f"install the extra: pip install '{PARQUET_EXTRA}'"
            ) from error

    return write


def _text_writer(text: str) -> Callable[[Path], None]:
    def write(path: Path) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)

    return write


# --- commands --------------------------------------------------------------------


def _generate(args: argparse.Namespace) -> int:
    prog = f"{PROG} generate"
    if not args.out:
        raise _UsageError(f"{prog}: error: --out must not be empty")
    overrides = _parse_overrides(args.overrides, prog)
    # The validation of make_task, before the output is checked and anything is generated.
    try:
        knobs = resolve_knobs(args.level, overrides)
        n_policies = check_n_policies(args.n_policies)
        check_seed(args.dgp_seed, "dgp_seed")
        check_seed(args.seed, "seed")
        check_copy_ids(n_policies, knobs)
    except (TypeError, ValueError, NotImplementedError) as error:
        raise _UsageError(f"{prog}: error: {_one_line(error)}") from error
    if args.file_format == "parquet":
        _require_pyarrow(prog)

    out = Path(args.out)
    defects = has_defects(knobs)
    table_targets = [
        out / f"{name}.{args.file_format}" for name in TABLES if defects or name != POLICIES_CLEAN
    ]
    postcode_target = out / f"{POSTCODES}.{args.file_format}" if knobs.n_postcodes > 0 else None
    targets = [*table_targets, out / CARD_FILE]
    if postcode_target is not None:
        targets.append(postcode_target)
    _check_output(out, targets, overwrite=args.overwrite, prog=prog)

    try:
        n_rows, n_claims = _write_task(
            args, overrides, out, table_targets, postcode_target, prog, clean=defects
        )
    except MemoryError as error:  # also pyarrow's ArrowMemoryError, a subclass
        policies = _count(args.n_policies, "policy", "policies")
        raise _OutputError(f"{prog}: error: not enough memory for {policies}") from error
    names = ", ".join(target.name for target in targets)
    # The rows of policies.<ext>: the records of a defect task, copies included (spec §13.11).
    rows = _count(n_rows, "record", "records") if defects else _count(n_rows, "policy", "policies")
    print(f"wrote {names} to {out} ({rows}, {_count(n_claims, 'claim', 'claims')})")
    others = _other_tables(
        out, args.file_format, postcodes=postcode_target is not None, clean=defects
    )
    if others:
        print(
            f"{prog}: warning: {out} also holds {', '.join(path.name for path in others)}, "
            f"which the new {CARD_FILE} does not describe",
            file=sys.stderr,
        )
    return EXIT_OK


def _write_task(
    args: argparse.Namespace,
    overrides: dict[str, object],
    out: Path,
    table_targets: Sequence[Path],
    postcode_target: Path | None,
    prog: str,
    *,
    clean: bool,
) -> tuple[int, int]:
    """Generate the task, write its files and return the numbers of rows and claims.

    `table_targets` are the paths of the tables of `TABLES` to write, the
    clean policies last and only when `clean` is true (a task with data
    defects); `postcode_target` is the path of the postcode table, or
    ``None`` when the task has no postcodes. The rows are those of
    ``policies.<ext>``: the policies, or the records of a task with data
    defects. A failure leaves ``DIR`` as it was (`_write_files`); a
    `MemoryError` from any step propagates to the caller.
    """
    try:
        task = make_task(
            args.level,
            n_policies=args.n_policies,
            dgp_seed=args.dgp_seed,
            seed=args.seed,
            overrides=overrides,
        )
    except (TypeError, ValueError, NotImplementedError) as error:
        raise _UsageError(f"{prog}: error: {_one_line(error)}") from error
    data = task.data
    policies = data.to_frame()
    if args.file_format == "csv" and task.knobs["missing_rate"] > 0.0:
        policies = _csv_integers(policies)
    tables = [policies, data.claims, task.truth(data)]
    if clean:  # a task with data defects (spec §13.11)
        tables.append(task.clean_data(data).to_frame())
    writers = [
        (target, _table_writer(frame, args.file_format, prog))
        for target, frame in zip(table_targets, tables, strict=True)
    ]
    writers.append((out / CARD_FILE, _text_writer(task.card().to_json() + "\n")))
    if postcode_target is not None:
        table = postcode_table(task.knobs["n_postcodes"])
        writers.append((postcode_target, _table_writer(table, args.file_format, prog)))

    try:
        _write_files(out, writers, overwrite=args.overwrite)
    except OSError as error:
        where = error.filename if error.filename is not None else out
        raise _OutputError(
            f"{prog}: error: cannot write {where}: {error.strerror or _one_line(error)}"
        ) from error
    return len(data), int(claim_counts(data, "insbench generate").sum())  # data has counts


def _other_tables(out: Path, file_format: str, *, postcodes: bool, clean: bool) -> list[Path]:
    """Return the tables in `out` that the new card does not describe.

    These are the tables of the other formats, clean policies and postcode
    tables included, and, of `file_format`, the clean policies left by an
    earlier run when the run wrote none (`clean` false, a task without data
    defects) and a postcode table left by an earlier run when the run wrote
    none (`postcodes` false).
    """
    others = [
        out / f"{name}.{ext}"
        for ext in FORMATS
        if ext != file_format
        for name in (*TABLES, POSTCODES)
    ]
    if not clean:
        others.append(out / f"{POLICIES_CLEAN}.{file_format}")
    if not postcodes:
        others.append(out / f"{POSTCODES}.{file_format}")
    return [path for path in others if os.path.lexists(path)]


def _text(value: object) -> str:
    """Return the text of one value of `list_levels`; ``-`` for a missing one."""
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return str(value)


def _format_levels(levels: Any) -> str:
    """Return `list_levels` as text: per level a header, then one line per column."""
    blocks = []
    for row in levels.to_dict("records"):
        lines = [f"level {row.pop('level')}: {row.pop('name')}"]
        lines.extend(
            textwrap.fill(
                f"{column}: {_text(value)}",
                width=LEVELS_WIDTH,
                initial_indent="    ",
                subsequent_indent="        ",
                break_long_words=False,
                break_on_hyphens=False,
            )
            for column, value in row.items()
        )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _levels(args: argparse.Namespace) -> int:
    print(_format_levels(list_levels()))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``insbench`` command line and return its exit status.

    The console script ``insbench`` and ``python -m insbench`` call this
    function; the module docstring describes the commands, the files and the
    exit statuses (spec §10.9).

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments after the program name; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        The exit status: 0 on success (also for ``--help`` and
        ``--version``); 1 if the output cannot be written, for example
        because ``DIR`` already holds one of the files and ``--overwrite`` is
        not given, if memory runs out or ``--format parquet`` lacks pyarrow;
        2 for invalid arguments or knobs; 130 if interrupted. Errors are
        reported as one line on standard error, without a traceback.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from insbench.cli import main
    >>> with tempfile.TemporaryDirectory() as out:  # doctest: +ELLIPSIS
    ...     status = main(["generate", "--out", out, "--n-policies", "1000",
    ...                    "--set", "severity_family=lognormal", "tail_prob=0.05"])
    ...     names = sorted(path.name for path in Path(out).iterdir())
    wrote policies.csv, claims.csv, truth.csv, card.json to ... (1,000 policies, ... claims)
    >>> status, names
    (0, ['card.json', 'claims.csv', 'policies.csv', 'truth.csv'])

    A knob out of range is reported on standard error, here redirected,
    before anything is written:

    >>> import contextlib, sys
    >>> with contextlib.redirect_stderr(sys.stdout):
    ...     main(["generate", "--out", "never-created", "--set", "tail_prob=0.7"])
    insbench generate: error: tail_prob must be in [0, 0.5], got 0.7
    2
    >>> Path("never-created").exists()
    False
    """
    arguments = sys.argv[1:] if argv is None else list(argv)
    parser = _build_parser()
    try:
        refusal = suite_cli.key_refusal(arguments)
        if refusal is not None:  # before argparse, whose messages repeat an argument
            raise _UsageError(refusal)
        try:
            args = parser.parse_args(arguments)
        except SystemExit as stop:  # --help and --version
            return stop.code if isinstance(stop.code, int) else EXIT_OK
        status: int = args.handler(args)
        return status
    except _UsageError as error:
        print(str(error), file=sys.stderr)
        return EXIT_USAGE
    except _OutputError as error:
        print(str(error), file=sys.stderr)
        return EXIT_OUTPUT
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
