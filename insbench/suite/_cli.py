"""The commands ``insbench suite ...`` (internal; spec §14.6.10, §14.7.6; provisional, D-175).

`register` adds the command group to the parser of `insbench.cli`; the
commands are thin. What may be built, verified, scored or written is decided
by the library (`insbench.suite._build`, ``_manifest``, ``_files``,
``_submission``, ``_scoring``, ``_keys``); a command parses its arguments, puts
the checks in the order of the specification, prints and returns an exit status:

* 0: success;
* 1: a mismatch, a failed task, a file that cannot be read or written;
* 2: invalid arguments, an invalid submission, a missing or refused key, a
  refusal of D-164;
* 3: ``score`` only, the fixed text of E900;
* 130: Ctrl-C (`insbench.cli.main`).

Secrecy (D-165, D-213). A key is given as a file or as the name of a
variable, never as a value: `key_refusal` looks at the arguments before
argparse does, whose messages repeat them. Everything that can be refused is
refused before a key is read. From then on a failure is reported as a task
label and an exception class (`_failure`) and a warning as its class
(`_no_messages`): a message could carry a seed or a truth value. No command
prints a seed, not even an open one.
"""

import argparse
import contextlib
import errno
import functools
import gzip
import http.client
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.parse
import uuid
import warnings
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, TextIO

import numpy as np
import pandas as pd

from insbench import __version__
from insbench.suite import _submission
from insbench.suite._build import (
    BuiltTask,
    _move_into_place,
    build_refusals,
    build_suite,
    truth_table,
)
from insbench.suite._definition import _SUITE_NAME, SuiteDefinition, get_suite, list_suites
from insbench.suite._files import _SCHEMES, EXACT_FLOATS, download, extract_archive
from insbench.suite._keys import (
    _KEY_ITSELF_ERROR,
    check_key,
    generate_key,
    key_commitment,
    read_key,
    task_commitment,
    task_key,
    write_key,
)
from insbench.suite._manifest import (
    MANIFEST_SCHEMA,
    Manifest,
    SuiteMismatch,
    manifest_file,
    packaged_manifest,
    read_manifest,
    run_verification,
    write_manifest,
)
from insbench.suite._scoring import CellScore, published_scores, score_submission
from insbench.suite._submission import (
    DECLARATIONS,
    LICENCE,
    MAX_JSON_BYTES,
    PARTS,
    SUBMISSION_JSON,
    TARGETS,
    Submission,
    SubmissionError,
    finalize_submission,
    read_submission,
    suite_layout,
    write_predictions,
)
from insbench.suite._truth import TruthSource, TruthTable, write_truth

__all__ = ["COMMANDS", "E900", "REVEAL_SCHEMA", "key_refusal", "register"]

DEFAULT_SUITE: Final = "suite-2027.1"
"""The suite of every command whose ``--suite`` is optional."""
REVEAL_SCHEMA: Final = "insbench.suite.reveal/1"
"""The schema string of the file that ``reveal`` writes."""
E900: Final = (
    "E900 internal scoring error in run {run_id}; nothing was scored and no quota was used. "
    "The maintainers see this run"
)
"""The only text of ``score`` after a failure (spec §14.7.4)."""

OK: Final = 0
FAILED: Final = 1
REFUSED: Final = 2
NOT_SCORED: Final = 3

_BOOLEANS: Final = tuple(name for name in DECLARATIONS if name != "derived_from")
_KEY_RUN: Final = re.compile(r"[0-9a-fA-F]{32,}")  # as `read_key`: half a key and more
_COMMIT: Final = re.compile(r"[0-9a-f]{40}")
_COMMIT_OPTIONS: Final = ("--commit", "--code-url", "--paper-url")
"""Options whose value may hold a git commit: exactly 40 hexadecimal characters."""
_GUARDED: Final = re.compile(r"task [A-Z][A-Z0-9]{0,7}-[OH][0-9]{2}: [A-Za-z_][A-Za-z0-9_]*")
"""What `insbench.suite._build.guarded` says of a hidden task: its label and a class."""

Command = Callable[[argparse.Namespace, str], int]


class _RefusedError(Exception):
    """Invalid arguments or input: exit status 2."""


class _FailedError(Exception):
    """A failure: exit status 1. The text follows ``insbench suite <command>: ``."""


# --- keys in arguments ----------------------------------------------------------------------


def _shows_key(argument: str, option: str | None) -> bool:
    """Whether an argument holds 32 or more consecutive hexadecimal characters.

    Two things that do are let through: a git commit of exactly 40 characters
    after an option of `_COMMIT_OPTIONS`, and the name of something that exists
    in a path, except after ``--key-env``, which takes no path.
    """
    for run in _KEY_RUN.finditer(argument):
        if option in _COMMIT_OPTIONS and len(run[0]) == 40:
            continue
        rest = re.search(r"[/\\]", argument[run.end() :])
        name = argument if rest is None else argument[: run.end() + rest.start()]
        if option == "--key-env" or not os.path.lexists(name):
            return True
    return False


def key_refusal(argv: Sequence[str]) -> str | None:
    """Return the error line for a command line that seems to hold a key, or None.

    `insbench.cli.main` asks before it parses: argparse repeats an argument
    that it does not understand. The stable commands are left alone.

    Parameters
    ----------
    argv : sequence of str
        The arguments after the program name.

    Returns
    -------
    str or None
        The fixed text of spec §14.5.7, which repeats no argument.
    """
    if not argv or argv[0] in ("generate", "levels"):
        return None
    option: str | None = None
    for argument in argv:
        name, separator, value = argument.partition("=")
        joined = argument.startswith("--") and bool(separator)
        if _shows_key(value if joined else argument, name if joined else option) or (
            joined and _shows_key(name, None)
        ):
            break
        option = argument if argument.startswith("--") else None
    else:
        return None
    prog = "insbench"
    if argv[0] == "suite":
        prog += " suite"
        if len(argv) > 1 and argv[1] in COMMANDS:
            prog += f" {argv[1]}"
    return _refusal(prog, _KEY_ITSELF_ERROR)


# --- errors -----------------------------------------------------------------------------------


def _one_line(error: BaseException) -> str:
    return " ".join(str(error).split()) or type(error).__name__


def _reason(error: OSError) -> str:
    """Return why the system refused, without the path that it names."""
    return error.strerror or type(error).__name__


def _refusal(prog: str, message: str) -> str:
    return f"{prog}: error: {message} (see {prog} --help)"


def _say(line: str) -> None:
    try:
        print(line, file=sys.stderr, flush=True)
    except OSError:  # as in `2>&1 | head -1`: nobody is left to be told, the status stays
        _drop(sys.stderr)


class _StdoutError(_FailedError):
    """Standard output cannot be written: no fault of a file that a command reads or writes.

    `quiet` says that nothing needs to be told: the reader has closed the pipe, as ``head``
    does. Windows can report that as EINVAL (python/cpython#79935).
    """

    def __init__(self, error: OSError) -> None:
        super().__init__(f"error: cannot write the output: {_reason(error)}")
        self.quiet = isinstance(error, BrokenPipeError) or error.errno == errno.EINVAL


def _show(text: str, end: str = "\n") -> None:
    """Print a result at once, so that a lost reader is noticed here and not at exit."""
    try:
        print(text, end=end, flush=True)
    except OSError as error:
        raise _StdoutError(error) from None


def _report(text: str) -> None:
    """Print a line of a command that writes files: if it cannot, the command stops and says so."""
    try:
        _show(text)
    except _StdoutError as error:
        error.quiet = False
        raise


def _drop(stream: TextIO) -> None:
    """Send what is left of a standard stream to the null device.

    Otherwise the interpreter fails to write it at exit, says so and ends with status 120.
    """
    with contextlib.suppress(OSError, ValueError):  # a replaced stream has no descriptor
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, stream.fileno())
        finally:
            os.close(null)


@contextlib.contextmanager
def _checking() -> Iterator[None]:
    """Report what the library refuses, with its message: nothing secret is at hand yet."""
    try:
        yield
    except SubmissionError:
        raise
    except ValueError as error:
        raise _RefusedError(_one_line(error)) from None
    except OSError as error:
        where = "" if error.filename is None else f" {error.filename}"
        raise _FailedError(f"error: cannot read{where}: {_reason(error)}") from None


def _failure(error: Exception, label: str | None, *, secret: bool, action: str) -> _FailedError:
    """Return what may be said about a failure while tasks are built, verified or scored.

    Names and a class, never the message: it could hold a seed. Only an error of
    the operating system says why, and only while no key is loaded.
    """
    if isinstance(error, _FailedError):
        return error
    if isinstance(error, SuiteMismatch):
        return _FailedError(f"task {error.task}: SuiteMismatch {error.kind}")
    if type(error) is RuntimeError and _GUARDED.fullmatch(str(error)):
        return _FailedError(str(error))
    if isinstance(error, OSError) and not secret:
        return _FailedError(f"error: cannot {action}: {_reason(error)}")
    name = type(error).__name__
    return _FailedError(f"error: {name}" if label is None else f"task {label}: {name}")


@contextlib.contextmanager
def _no_messages(prog: str, *, secret: bool, silent: bool = False) -> Iterator[None]:
    """Show a warning by its class only while a key is loaded; `silent` shows none.

    The filters stay as they are: under ``-W error`` a warning is a failure.
    """
    if not secret:
        yield
        return
    shown: set[str] = set()

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        if not silent and category.__name__ not in shown:
            shown.add(category.__name__)
            _say(f"{prog}: warning: {category.__name__}")

    with warnings.catch_warnings():
        warnings.showwarning = show
        yield


def _handler(command: Command, prog: str) -> Callable[[argparse.Namespace], int]:
    """Return the handler of a command: its errors as one line each, never a traceback."""

    def attempt(args: argparse.Namespace) -> int:
        try:
            return command(args, prog)
        except SubmissionError as error:
            _show(str(error))
            return REFUSED
        except _RefusedError as error:
            _say(_refusal(prog, str(error)))
            return REFUSED
        except _StdoutError:
            raise
        except _FailedError as error:
            _say(f"{prog}: {error}")
            return FAILED
        except Exception as error:  # a defect: its message could hold a seed
            _say(f"{prog}: error: {type(error).__name__}")
            return FAILED

    def handle(args: argparse.Namespace) -> int:
        try:
            return attempt(args)
        except _StdoutError as error:
            _drop(sys.stdout)
            if not error.quiet:
                _say(f"{prog}: {error}")
            return FAILED

    return handle


# --- suites, manifests, selections and keys ---------------------------------------------------


def _suite(name: str) -> SuiteDefinition:
    with _checking():
        return get_suite(name)


def _manifest(
    suite: str, *, root: str | None = None, path: str | None = None, folder: bool = False
) -> Manifest:
    """Return the manifest that a command uses; an unknown suite gets the message of `get_suite`.

    `folder` says that `root` is the ``--suite-dir`` of a fetched suite, which must exist.
    """
    if folder and root is not None and not Path(root).is_dir():
        raise _FailedError(f"error: cannot read --suite-dir {root}: not a directory")
    with _checking():
        if suite not in list_suites() and manifest_file(root, path) is None:
            get_suite(suite)
        return read_manifest(suite, root=root, path=path)


def _submission_manifest(args: argparse.Namespace) -> Manifest:
    """Return the manifest for the files of a submission; one without hidden tasks is refused.

    Every entry predicts hidden tasks (E308), and against the open tasks alone
    each of its files would be an unexpected one (E102), which misleads.
    """
    manifest = _manifest(args.suite, root=args.suite_dir, folder=True)
    if manifest.status == "open-only":
        raise _RefusedError(
            f"the manifest of {args.suite} lists the open tasks only (status open-only), so no "
            "hidden task is known: pass --suite-dir DIR of the fetched suite, or install a "
            "release that contains the complete manifest"
        )
    return manifest


def _entries(manifest: Manifest) -> dict[str, Mapping[str, Any]]:
    return {str(entry["task"]): entry for entry in manifest.document["tasks"]}


def _described(manifest: Manifest) -> str:
    return f"the manifest of {manifest.suite} (status {manifest.status})"


def _select(
    listed: Mapping[str, str], selection: str, labels: Sequence[str] | None, what: str
) -> list[str]:
    """Return the tasks of a selection, narrowed by ``--tasks``, in the order of `listed`.

    `listed` maps a label to its visibility. A label outside the selection and an
    empty selection are errors: neither may pass for a check of zero tasks.
    """
    for label in labels or ():
        if label not in listed:
            raise _RefusedError(f"task {label!r} is not in {what}")
        if selection not in ("all", listed[label]):
            raise _RefusedError(f"task {label} is {listed[label]}: not in --{selection}")
    chosen = [
        label
        for label, visibility in listed.items()
        if selection in ("all", visibility) and (labels is None or label in labels)
    ]
    if not chosen:
        kind = "" if selection == "all" else f" {selection}"
        raise _RefusedError(f"{what} has no{kind} task")
    return chosen


def _has_key(args: argparse.Namespace) -> bool:
    return args.key_file is not None or args.key_env is not None


def _key(args: argparse.Namespace, definition: SuiteDefinition) -> bytes:
    """Read the key and apply the practice rules; every message is a fixed text of `_keys`."""
    try:
        key = read_key(key_file=args.key_file, key_env=args.key_env)
        check_key(key, definition)
    except ValueError as error:
        raise _RefusedError(_one_line(error)) from None
    except OSError as error:
        raise _RefusedError(f"cannot read the file of --key-file: {_reason(error)}") from None
    return key


def _check_generator(definition: SuiteDefinition) -> None:
    """Refuse hidden truth of a real suite under another version of insbench (spec §14.9.7)."""
    with _checking():
        build_refusals(
            definition,
            selection="hidden",
            writes_files=True,
            packaged_status=None,  # truth is made for a complete suite
            running_version=__version__,
        )


def _needs_key(entry: Mapping[str, Any]) -> bool:
    """Whether a task of a manifest is hidden and its task key is not revealed."""
    return entry["visibility"] == "hidden" and entry["task_key"] is None


def _truth_of(
    definition: SuiteDefinition, manifest: Manifest, key: bytes | None
) -> Callable[[str], TruthTable]:
    """Return the function label -> truth table, behind the gate of D-162 for every task."""

    def table(label: str) -> TruthTable:
        used = key if _needs_key(manifest.task(label)) else None
        return truth_table(definition.task(label), manifest, key=used, definition=definition)

    return table


# --- output -------------------------------------------------------------------------------------


@contextlib.contextmanager
def _directory(out: Path, mode: int = 0o777) -> Iterator[None]:
    """Create a directory and its parents; after a failure remove those that are still empty."""
    missing: list[Path] = []
    for folder in (out.absolute(), *out.absolute().parents):
        if os.path.lexists(folder):
            break
        missing.append(folder)
    try:
        out.mkdir(mode=mode, parents=True, exist_ok=True)
        yield
    except BaseException:
        for folder in missing:
            with contextlib.suppress(OSError):
                folder.rmdir()
        raise


@contextlib.contextmanager
def _staged(out: Path) -> Iterator[Path]:
    """Yield a new hidden directory in `out`; move its entries into `out` at the end, all or none.

    Nothing is written below an entry that exists in `out`, so a link there leads nowhere.
    """
    with _directory(out):
        staging = out / f".insbench-suite-{uuid.uuid4().hex}.tmp"
        staging.mkdir()
        try:
            yield staging
            _move_into_place(staging, out)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def _check_directory(out: str) -> None:
    if os.path.lexists(out) and not Path(out).is_dir():
        raise _FailedError(f"error: --out {out} exists and is not a directory")


def _check_targets(out: str, names: Iterable[str], *, overwrite: bool) -> None:
    """Refuse to replace what exists in the output directory without ``--overwrite``."""
    _check_directory(out)
    existing = [name for name in names if os.path.lexists(Path(out) / name)]
    if existing and not overwrite:
        shown = ", ".join(existing[:4]) + (", ..." if len(existing) > 4 else "")
        raise _FailedError(f"error: {out} already holds {shown}; pass --overwrite to replace")


def _check_new_file(path: str) -> None:
    """Refuse a file that exists or whose directory does not, before anything is computed."""
    if os.path.lexists(path):
        raise _FailedError(f"error: {path} exists; it is never replaced")
    if not Path(path).absolute().parent.is_dir():
        raise _FailedError(f"error: cannot write {path}: its directory does not exist")


def _json_text(document: object) -> str:
    return json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n"


# --- list ----------------------------------------------------------------------------------------


def _list(args: argparse.Namespace, prog: str) -> int:
    rows: list[dict[str, Any]] = []
    lines: list[str] = []
    if args.suite is None:
        for name in list_suites():
            definition = _suite(name)
            with _checking():
                packaged = packaged_manifest(name)
            row = {
                "suite": name,
                "cells": list(definition.cells),
                "open": len(definition.select(visibility="open")),
                "hidden": len(definition.select(visibility="hidden")),
                "practice": definition.practice,
                "manifest": None if packaged is None else packaged.status,
            }
            rows.append(row)
            practice = ", practice" if definition.practice else ""
            lines.append(
                f"{name}: cells {' '.join(definition.cells)}, {row['open']} open and "
                f"{row['hidden']} hidden tasks{practice}, manifest {row['manifest'] or 'none'}"
            )
    else:
        for spec in _suite(args.suite).tasks:
            overrides = dict(spec.overrides)
            rows.append(
                {
                    "task": spec.task,
                    "cell": spec.cell,
                    "level": spec.level,
                    "split": {"kind": spec.split_kind, "test_size": spec.test_size},
                    "visibility": spec.visibility,
                    "overrides": overrides,
                }
            )
            lines.append(
                f"{spec.task}: cell {spec.cell}, level {spec.level}, split {spec.split_kind} "
                f"{spec.test_size}, {spec.visibility}, overrides "
                f"{json.dumps(overrides, sort_keys=True)}"
            )
    _show(_json_text(rows) if args.json else "".join(f"{line}\n" for line in lines), end="")
    return OK


# --- build ---------------------------------------------------------------------------------------


def _base_url(text: str) -> str:
    """Return a base URL with a final slash; only the schemes of `download` are accepted."""
    try:
        parts = urllib.parse.urlsplit(text)
    except ValueError:
        parts = urllib.parse.SplitResult("", "", "", "", "")
    plain = text.isprintable() and " " not in text and not parts.query and not parts.fragment
    # without a host the name of the first file would become one
    if parts.scheme not in _SCHEMES or not plain or (parts.scheme == "https" and not parts.netloc):
        raise _RefusedError("the base URL must be an https or file URL without a query")
    return text if text.endswith("/") else f"{text}/"


def _build(args: argparse.Namespace, prog: str) -> int:
    selection = args.selection or "open"
    if args.manifest_only and (selection != "open" or args.tasks or args.archives):
        raise _RefusedError("--manifest-only goes with --open, without --tasks and --archives")
    if args.archives and args.tasks:
        raise _RefusedError("--archives is for whole groups: it does not go with --tasks")
    if args.commit is not None and _COMMIT.fullmatch(args.commit) is None:
        raise _RefusedError("--commit must be 40 lower-case hexadecimal characters")
    if args.base_url is not None:
        _base_url(args.base_url)
    if args.lock is not None and not Path(args.lock).is_file():  # else found out after the build
        raise _RefusedError(f"--lock {args.lock} is not a file")
    definition = _suite(args.suite)
    listed = {spec.task: spec.visibility for spec in definition.tasks}
    chosen = _select(listed, selection, args.tasks, definition.suite)
    if selection == "open" and _has_key(args):
        raise _RefusedError("an open build takes no key: use --hidden or --all")
    if selection != "open" and not _has_key(args):
        raise _RefusedError(f"--{selection} needs --key-file or --key-env")
    key = None if selection == "open" else _key(args, definition)
    with _checking():
        packaged = None if definition.practice else packaged_manifest(definition.suite)
        build_refusals(
            definition,
            selection=selection,
            writes_files=not args.manifest_only,
            packaged_status=None if packaged is None else packaged.status,
            running_version=__version__,
        )
    _check_directory(args.out)

    waiting = list(chosen)

    def report(built: BuiltTask) -> None:
        waiting.remove(built.spec.task)
        if not args.quiet:
            _report(f"{built.spec.task} ok")

    with _no_messages(prog, secret=key is not None):
        try:
            with _directory(Path(args.out)):
                build_suite(
                    definition,
                    args.out,
                    selection=selection,
                    tasks=args.tasks,
                    key=key,
                    archives=args.archives,
                    manifest_only=args.manifest_only,
                    base_url=args.base_url,
                    commit=args.commit,
                    lock=args.lock,
                    overwrite=args.overwrite,
                    on_task=report,
                )
        except Exception as error:
            if isinstance(error, FileExistsError) and error.errno is None:  # of `build_suite`
                raise _FailedError(
                    f"error: {args.out} already holds files of this build; pass --overwrite to "
                    "replace them"
                ) from None
            label = waiting[0] if waiting else None
            action = f"write to {args.out}"
            raise _failure(error, label, secret=key is not None, action=action) from None
    hidden = sum(listed[label] == "hidden" for label in chosen)
    _report(
        f"built {len(chosen)} tasks ({len(chosen) - hidden} open, {hidden} hidden) in {args.out}"
    )
    return OK


# --- verify --------------------------------------------------------------------------------------


def _verify(args: argparse.Namespace, prog: str) -> int:
    root: str | None = args.dir
    mode = args.mode or ("regenerate" if root is None else "files")
    if root is None and mode != "regenerate":
        raise _RefusedError(f"--{mode} needs DIR")
    manifest = _manifest(args.suite, root=root, path=args.manifest)
    entries = _entries(manifest)
    if root is not None and Path(root).is_file():  # one archive: its own tasks
        for record in manifest.document["archives"]:
            if record["name"] == Path(root).name:
                entries = {label: entries[label] for label in record["tasks"]}
    selection = args.selection or "all"
    listed = {label: str(entry["visibility"]) for label, entry in entries.items()}
    chosen = _select(listed, selection, args.tasks, _described(manifest))
    by_files: list[str] = []  # mode full without a key: hidden tasks that cannot be rebuilt
    if mode != "files" and not _has_key(args):
        by_files = [label for label in chosen if _needs_key(entries[label])]
        if by_files and (mode == "regenerate" or args.tasks or selection == "hidden"):
            raise _RefusedError(
                "regenerating hidden tasks needs --key-file or --key-env; use --open"
            )
    # comparing files needs no definition, so a manifest of a later suite can be used
    definition = _suite(args.suite) if mode != "files" or _has_key(args) else None
    options: dict[str, Any] = {"suite": args.suite, "mode": mode, "manifest": args.manifest}
    with _checking():  # every refusal of the library, before a key is read or a task built
        run_verification(root, tasks=[], **options)
    key = None if definition is None or not _has_key(args) else _key(args, definition)

    used = manifest_file(root, args.manifest)
    _show(f"manifest: {'packaged' if used is None else used} ({manifest.status})")
    if by_files and not args.quiet:
        _show(f"{len(by_files)} hidden tasks are checked by their files only: no key")
    waiting = list(chosen)
    reported = 0

    def report(label: str, lines: list[str]) -> None:
        nonlocal reported
        waiting.remove(label)
        reported += len(lines)
        for line in lines:
            _show(line)
        if not lines and not args.quiet:
            _show(f"{label} ok")

    tasks = None if by_files else chosen
    with _no_messages(prog, secret=key is not None):
        try:
            lines = run_verification(root, tasks=tasks, key=key, report=report, **options)
        except ValueError as error:
            if mode == "files" and key is None:  # nothing is generated: a refusal of the library
                raise _RefusedError(_one_line(error)) from None
            raise _failure(error, waiting[0] if waiting else None, secret=True, action="") from None
        except Exception as error:
            label = waiting[0] if waiting else None
            action = f"read {root}"
            raise _failure(error, label, secret=key is not None, action=action) from None
    for line in lines[: len(lines) - reported]:  # the suite level, which `report` does not get
        _show(line)
    _show(f"verified {len(chosen)} tasks: {len(lines)} mismatches")
    return FAILED if lines else OK


# --- fetch ---------------------------------------------------------------------------------------


def _download(base: str, record: Mapping[str, Any], target: Path) -> None:
    """Download one asset of a manifest entry; every failure is one line."""
    name = target.name
    try:
        download(base + name, target, size=record["bytes"], sha256=record["sha256"])
    except urllib.error.HTTPError as error:
        raise _FailedError(f"error: cannot download {name}: HTTP status {error.code}") from None
    except urllib.error.URLError as error:
        why = error.reason
        reason = _reason(why) if isinstance(why, OSError) else " ".join(str(why).split())
        raise _FailedError(f"error: cannot download {name}: {reason}") from None
    except (OSError, http.client.HTTPException) as error:
        reason = _reason(error) if isinstance(error, OSError) else type(error).__name__
        raise _FailedError(f"error: cannot download {name}: {reason}") from None
    except ValueError as error:  # "<asset>: bytes", or a redirect that is not https
        raise _FailedError(f"error: {_one_line(error)}") from None


def _fetch(args: argparse.Namespace, prog: str) -> int:
    manifest = _manifest(args.suite, path=args.manifest)
    if manifest.status == "open-only":
        raise _RefusedError(f"{args.suite} has no published files yet (status open-only)")
    cells = list(dict.fromkeys(entry["cell"] for entry in manifest.document["tasks"]))
    for cell in args.cells or ():
        if cell not in cells:
            raise _RefusedError(f"unknown cell {cell!r} in {args.suite}; one of {' '.join(cells)}")
    selection = args.selection or "all"
    archives = [
        record
        for record in manifest.document["archives"]
        if record["cell"] in (args.cells or cells) and selection in ("all", record["visibility"])
    ]
    if not archives:
        raise _RefusedError(f"{_described(manifest)} lists no archive of this selection")
    url = args.base_url if args.base_url is not None else manifest.document["base_url"]
    if url is None:
        raise _RefusedError(f"{_described(manifest)} records no base URL: pass --base-url")
    base = _base_url(url)
    shared = manifest.document["shared"]
    labels = [label for record in archives for label in record["tasks"]]
    names = [*(r["name"] for r in archives), *(r["path"] for r in shared), "manifest.json"]
    _check_targets(args.out, [*names, *labels], overwrite=args.overwrite)
    try:
        with _staged(Path(args.out)) as staging:
            for record in shared:
                _download(base, record, staging / str(record["path"]))
            for record in archives:
                name = str(record["name"])
                _download(base, record, staging / name)
                files = [
                    file for label in record["tasks"] for file in manifest.task(label)["files"]
                ]
                expected = {str(file["path"]): int(file["bytes"]) for file in files}
                try:
                    members = extract_archive(staging / name, staging, expected=expected)
                except ValueError as error:
                    raise _FailedError(f"error: {_one_line(error)}") from None
                if set(members) != set(expected):
                    raise _FailedError(f"error: a file of the manifest is missing in {name}")
                _report(f"{name} ok")
            write_manifest(staging / "manifest.json", dict(manifest.document))
    except OSError as error:
        raise _failure(error, None, secret=False, action=f"write to {args.out}") from None
    _report(f"fetched {len(archives)} archives ({len(labels)} tasks) to {args.out}")
    return OK


# --- keygen, truth, reveal ------------------------------------------------------------------------


def _keygen(args: argparse.Namespace, prog: str) -> int:
    definition = _suite(args.suite)
    if definition.practice:
        raise _RefusedError("practice suites use the public practice key")
    _check_new_file(args.out)
    with _no_messages(prog, secret=True):
        try:
            write_key(args.out, generate_key())
            # of the file, not of the key in memory: the file is what will be used
            commitment = key_commitment(read_key(key_file=args.out), definition.suite)
            _report(f"{definition.suite} key commitment {commitment}")
        except FileExistsError:  # it appeared meanwhile: not this run's to remove
            raise _FailedError(f"error: {args.out} exists; it is never replaced") from None
        except BaseException as error:  # Ctrl-C too: no key without its commitment
            with contextlib.suppress(OSError):
                os.unlink(args.out)
            if not isinstance(error, Exception):
                raise
            raise _failure(error, None, secret=True, action="") from None
    return OK


def _release_directory(out: Path, labels: Iterable[str]) -> Path | None:
    """Return the directory at or above `out` that holds published files of a suite, if any.

    Those are a manifest.json, or a folder of a task: a build of some tasks writes no manifest.
    """
    resolved = out.resolve()
    tasks = [Path(label) / "task.json" for label in labels]
    for folder in (resolved, *resolved.parents):
        if any((folder / task).is_file() for task in tasks):
            return folder
        file = folder / "manifest.json"
        if file.is_file():
            if folder == resolved:
                return folder
            with contextlib.suppress(OSError):
                if MANIFEST_SCHEMA.encode() in file.read_bytes():
                    return folder
    return None


def _truth(args: argparse.Namespace, prog: str) -> int:
    definition = _suite(args.suite)
    manifest = _manifest(args.suite, path=args.manifest)
    entries = _entries(manifest)
    listed = {label: str(entry["visibility"]) for label, entry in entries.items()}
    chosen = _select(listed, "all", args.tasks, _described(manifest))
    if any(_needs_key(entries[label]) for label in chosen) and not _has_key(args):
        raise _RefusedError("the truth of hidden tasks needs --key-file or --key-env")
    if any(_needs_key(entries[label]) for label in chosen):
        _check_generator(definition)
    release = _release_directory(Path(args.out), entries)
    if release is not None:
        raise _RefusedError(
            f"{release} holds a manifest.json or the folder of a task: truth files never go into "
            "a release directory"
        )
    files = {label: f"{label}.truth.npz" for label in chosen}
    _check_targets(args.out, files.values(), overwrite=args.overwrite)
    key = _key(args, definition) if _has_key(args) else None

    out = Path(args.out)
    table = _truth_of(definition, manifest, key)
    failed = 0
    with _no_messages(prog, secret=key is not None):
        try:
            with _directory(out, mode=0o700):
                for label in chosen:
                    try:
                        write_truth(out / files[label], table(label))
                    except Exception as error:
                        failed += 1
                        action = f"write to {args.out}"
                        _say(f"{prog}: {_failure(error, label, secret=True, action=action)}")
                        with contextlib.suppress(OSError):  # no truth of an earlier run stays
                            os.unlink(out / files[label])
                        continue
                    if not args.quiet:
                        _report(f"{label} ok")
                if failed == len(chosen):
                    raise _FailedError(f"error: {failed} of {len(chosen)} tasks failed")
        except Exception as error:
            action = f"write to {args.out}"
            raise _failure(error, None, secret=key is not None, action=action) from None
    _report(f"wrote {len(chosen) - failed} truth tables to {args.out}")
    if failed:
        raise _FailedError(f"error: {failed} of {len(chosen)} tasks failed")
    return OK


def _reveal(args: argparse.Namespace, prog: str) -> int:
    if args.confirm != args.suite:
        raise _RefusedError("--confirm must repeat the name of --suite")
    definition = _suite(args.suite)
    manifest = _manifest(args.suite, path=args.manifest)
    if manifest.status == "open-only":
        raise _RefusedError(f"{_described(manifest)} records no task commitment")
    listed = {label: str(entry["visibility"]) for label, entry in _entries(manifest).items()}
    chosen = _select(listed, "hidden", args.tasks, _described(manifest))
    _check_new_file(args.out)
    key = _key(args, definition)
    label = None
    with _no_messages(prog, secret=True):
        try:
            tasks = []
            for label in chosen:
                entry = manifest.task(label)
                secret = task_key(key, definition.task(label))
                if task_commitment(secret) != entry["task_commitment"]:
                    raise SuiteMismatch(label, "descriptor")
                tasks.append(
                    {
                        "task": label,
                        "task_key": secret.hex(),
                        "task_commitment": entry["task_commitment"],
                        "world_attempt": entry["world_attempt"],
                    }
                )
            label = None
            text = _json_text({"schema": REVEAL_SCHEMA, "suite": args.suite, "tasks": tasks})
            descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(descriptor, "w", encoding="ascii", newline="") as handle:
                    handle.write(text)
                _report(f"wrote {args.out}: {len(tasks)} task keys")
            except BaseException:
                os.unlink(args.out)
                raise
        except Exception as error:
            raise _failure(error, label, secret=True, action="") from None
    return OK


# --- submissions ----------------------------------------------------------------------------------


def _read_predictions(path: Path) -> pd.DataFrame:
    """Read a CSV file with exactly the columns ``policy_id`` and ``prediction``.

    An id may be written as a number such as ``1e+05``, as R does.
    """
    try:
        frame = pd.read_csv(path, **EXACT_FLOATS)
        if list(frame.columns) != ["policy_id", "prediction"] or not isinstance(
            frame.index, pd.RangeIndex
        ):
            raise ValueError("the columns must be exactly policy_id,prediction (no row names)")
        ids = frame["policy_id"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(ids)) or np.any(ids != np.floor(ids)) or np.any(ids >= 2**53):
            raise ValueError("policy_id must hold whole numbers")
        predictions = frame["prediction"].to_numpy(dtype=np.float64)
    except OSError as error:
        if isinstance(error, gzip.BadGzipFile):
            raise _RefusedError(f"{path.name}: not a gzip file") from None
        raise _FailedError(f"error: cannot read {path}: {_reason(error)}") from None
    except OverflowError:  # pandas 3.0 raises in read_csv, 3.1 in to_numpy, 2.x reads infinity
        raise _RefusedError(
            f"{path.name}: policy_id must hold whole numbers and prediction finite numbers"
        ) from None
    except (ValueError, EOFError, zlib.error) as error:
        raise _RefusedError(f"{path.name}: {_one_line(error)}") from None
    return pd.DataFrame({"policy_id": ids.astype(np.int64), "prediction": predictions})


def _pack(args: argparse.Namespace, prog: str) -> int:
    source = Path(args.from_csv)
    manifest = _manifest(args.suite, root=args.suite_dir, folder=True)
    known = suite_layout(manifest).names
    with _checking():
        found = sorted(source.iterdir())
    files: dict[str, Path] = {}
    for path in found:
        stem = re.sub(r"\.csv(\.gz)?$", "", path.name)
        name = f"{stem}.npy"
        if stem == path.name or not path.is_file():
            raise _RefusedError(
                f"unexpected file {_submission.show(path.name)}: {source} may hold only "
                "<task>.<target>.csv and <task>.<target>.csv.gz"
            )
        if name not in known:
            label, _, target = stem.partition(".")
            if manifest.status == "open-only" and target in TARGETS:
                _submission_manifest(args)  # says that --suite-dir is needed
            raise _RefusedError(
                f"{_submission.show(path.name)}: no task and target of {args.suite} "
                f"(targets: {', '.join(TARGETS)})"
            )
        if name in files:
            raise _RefusedError(f"{stem} is there twice, as .csv and as .csv.gz")
        files[name] = path
    if not files:
        raise _RefusedError(f"{source} holds no <task>.<target>.csv file")
    _check_directory(args.out)
    try:
        with _staged(Path(args.out)) as staging:
            for name, path in files.items():
                label, target = known[name]
                frame = _read_predictions(path)
                with _checking():
                    write_predictions(
                        staging,
                        label,
                        target,
                        policy_id=frame["policy_id"].to_numpy(),
                        prediction=frame["prediction"].to_numpy(),
                        suite=args.suite,
                        suite_dir=args.suite_dir,
                    )
    except OSError as error:
        raise _failure(error, None, secret=False, action=f"write to {args.out}") from None
    _report(f"wrote {len(files)} prediction files to {args.out}; next: insbench suite finalize")
    return OK


def _declared(items: Sequence[str]) -> dict[str, bool]:
    """Return the declarations of ``--declare KEY=true|false``."""
    declared: dict[str, bool] = {}
    for item in items:
        key, _, value = item.partition("=")
        if key not in _BOOLEANS or value not in ("true", "false"):
            raise _RefusedError(
                f"--declare expects KEY=true or KEY=false, KEY one of {', '.join(_BOOLEANS)}; "
                f"got {_submission.show(item)}"
            )
        if key in declared:
            raise _RefusedError(f"--declare gives {key} more than once")
        declared[key] = value == "true"
    return declared


def _check_submission_directory(folder: str) -> None:
    if not Path(folder).is_dir():
        raise _FailedError(f"error: cannot read {folder}: not a directory")


def _existing(folder: Path) -> dict[str, Any]:
    """Return the ``submission.json`` that a refresh starts from; empty without one."""
    path = folder / SUBMISSION_JSON
    if not os.path.lexists(path):
        return {}
    with _checking(), open(path, "rb") as handle:
        data = handle.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise _RefusedError(f"{path} is larger than {MAX_JSON_BYTES} bytes: remove it")
    document, reason = _submission._parse(data)
    if reason is not None:
        raise _RefusedError(f"{path} cannot be refreshed ({reason}): correct or remove it")
    return dict(document)


def _finalize(args: argparse.Namespace, prog: str) -> int:
    declared = _declared(args.declare)
    folder = Path(args.directory)
    _check_submission_directory(args.directory)
    _submission_manifest(args)
    old = _existing(folder)
    # Values that are not given are kept from the existing file (spec §14.7.6).
    given = {
        "submission_id": args.id,
        "method": args.method,
        "authors": args.author,
        "track": args.track,
        "team": args.team,
        "description": args.description,
        "code_url": args.code_url,
        "paper_url": args.paper_url,
    }
    values: dict[str, Any] = {
        key: old.get(key) if value is None else value for key, value in given.items()
    }
    options = {"submission_id": "--id", "method": "--method", "authors": "--author"}
    missing = [
        option
        for key, option in {**options, "track": "--track"}.items()
        if values[key] is None and key not in old
    ]
    if missing:
        raise _RefusedError(f"the first call needs {', '.join(missing)}")
    if not isinstance(values["authors"], list):  # of a file that something else wrote
        raise _RefusedError(f"{folder / SUBMISSION_JSON} holds no list of authors: give --author")
    for key in ("team", "code_url", "paper_url"):
        values[key] = values[key] or None  # "" removes the value
    if values["description"] is None:
        values["description"] = ""
    kept = old.get("declarations")
    declarations: dict[str, Any] = dict(kept) if isinstance(kept, dict) else {}
    declarations.update(declared)
    undeclared = [key for key in _BOOLEANS if key not in declarations]
    if undeclared:
        raise _RefusedError(
            f"declare each of these once with --declare KEY=true|false: {', '.join(undeclared)}"
        )
    if args.derived_from is not None:
        declarations["derived_from"] = args.derived_from
    declarations.setdefault("derived_from", [])
    try:
        with _checking():
            path = finalize_submission(
                folder,
                suite=args.suite,
                declarations=declarations,
                licence=args.licence,
                suite_dir=args.suite_dir,
                **values,
            )
    except SubmissionError:
        _say(f"{prog}: wrote {folder / SUBMISSION_JSON}, but the submission is not valid yet:")
        raise
    count = len(json.loads(path.read_text(encoding="utf-8"))["files"])
    _report(f"wrote {path}: {count} prediction files")
    return OK


def _cells(submission: Submission) -> str:
    """Return the cells of a submission as text, such as ``L0 frequency (hidden, open)``."""
    return ", ".join(
        f"{cell} {target} ({', '.join(part for part in PARTS if part in parts)})"
        for target, cells in submission.cells.items()
        for cell, parts in cells.items()
    )


def _score_lines(scores: Mapping[str, Mapping[str, CellScore]]) -> Iterator[str]:
    for target, cells in scores.items():
        for cell, score in cells.items():
            for label, value in (score.per_world or {}).items():
                yield f"{label} {target}: Score {value:.4f}"
            yield (
                f"{cell} {target}, open tasks: Score {score.mean:.4f}, sd {score.sd:.4f}, "
                f"{score.n_worlds} worlds, {score.n_floored} below the floor"
            )


def _source(
    definition: SuiteDefinition, manifest: Manifest, key: bytes | None, asked: list[str]
) -> TruthSource:
    """Return a truth source that builds every task once; `asked` holds the last label."""
    table = functools.cache(_truth_of(definition, manifest, key))

    def source(label: str) -> TruthTable:
        asked[:] = [label]
        return table(label)

    return source


def _check_submission(args: argparse.Namespace, prog: str) -> int:
    _check_submission_directory(args.directory)
    manifest = _submission_manifest(args)
    try:
        with _checking():
            submission = read_submission(args.directory, manifest)
    except SubmissionError as error:
        if not args.json:
            raise
        problems = [list(problem) for problem in error.problems]
        _show(_json_text({"valid": False, "problems": problems, "open": {}}), end="")
        return REFUSED
    scores: Mapping[str, Mapping[str, CellScore]] = {}
    if args.score_open:
        definition = _suite(args.suite)
        asked: list[str] = []
        try:
            source = _source(definition, manifest, None, asked)
            scores = score_submission(submission, manifest, source, part="open")
        except Exception as error:
            label = asked[0] if asked else None
            raise _failure(error, label, secret=True, action="") from None
    if args.json:
        document = {"valid": True, "problems": [], "open": published_scores(scores)}
        _show(_json_text(document), end="")
        return OK
    _show(f"valid: {len(submission.files)} files, cells {_cells(submission)}")
    if args.score_open and not scores:
        _show("no open-task files to score")
    for line in _score_lines(scores):
        _show(line)
    return OK


def _run_id() -> str:
    text = os.environ.get("GITHUB_RUN_ID", "")
    return text if re.fullmatch(r"[0-9]{1,20}", text) else "local"


def _score(args: argparse.Namespace, prog: str) -> int:
    parts: tuple[Literal["hidden", "open"], ...]
    parts = ("hidden", "open") if args.part == "both" else (args.part,)
    _check_submission_directory(args.directory)
    definition = _suite(args.suite)
    manifest = _submission_manifest(args)
    needed = "hidden" in parts and any(map(_needs_key, manifest.document["tasks"]))
    if needed and not _has_key(args):
        raise _RefusedError(f"--part {args.part} needs --key-file or --key-env")
    if needed:
        _check_generator(definition)
    with _checking():
        submission = read_submission(args.directory, manifest)
    _check_new_file(args.out)
    key = _key(args, definition) if _has_key(args) else None
    # From here on nothing but the text of E900 is printed after a failure (spec §14.7.4).
    try:
        with _no_messages(prog, secret=True, silent=True):
            source = _source(definition, manifest, key, [])
            scores = {
                part: published_scores(score_submission(submission, manifest, source, part=part))
                for part in parts
            }
            _submission._write_atomically(Path(args.out), _json_text(scores).encode("ascii"))
    except Exception:
        _say(E900.format(run_id=_run_id()))
        return NOT_SCORED
    _report(f"wrote {args.out}")
    return OK


# --- the parser -----------------------------------------------------------------------------------

COMMANDS: Final[Mapping[str, tuple[Command, str, str]]] = {
    "list": (
        _list,
        "list the suites, or the tasks of one",
        "print one line per suite of the installed insbench (cells, open and hidden tasks, "
        "status of its manifest) or, with --suite, one line per task (cell, level, split, "
        "visibility, overrides).",
    ),
    "build": (
        _build,
        "build the files of a suite",
        "build tasks of a suite and write DIR/<task>/<file> for each, the postcode table, "
        "README.txt and, for --open or --all without --tasks, DIR/manifest.json. Hidden tasks "
        "need the key of the suite. Nothing is left in DIR when a run fails.",
    ),
    "verify": (
        _verify,
        "check files, or the code, against a manifest",
        "check a suite against its manifest: --files (default with DIR) compares size and "
        "SHA-256 of every file in DIR; --regenerate (default without DIR) rebuilds the tasks in "
        "memory and compares their digests; --full does both and compares the values in the "
        "files. The first line names the manifest: --manifest PATH, else DIR/manifest.json, else "
        "the packaged one. A manifest found in DIR must agree with a complete packaged one.",
    ),
    "fetch": (
        _fetch,
        "download the published files of a suite",
        "download the archives of a suite, check their size and SHA-256 against the packaged "
        "manifest (or --manifest) and extract them into DIR. Nothing is left in DIR when a run "
        "fails.",
    ),
    "keygen": (
        _keygen,
        "create the key of a suite (its owner only)",
        "write a new key to a new file with mode 0600 and print its commitment, and nothing "
        "else. Run it in your own terminal and keep an offline copy.",
    ),
    "truth": (
        _truth,
        "write the truth tables of test parts (maintainers)",
        "rebuild tasks, compare them with the manifest and write DIR/<task>.truth.npz with mode "
        "0600 for those that agree. DIR must not lie in a directory with the manifest.json or "
        "the task folders of a suite.",
    ),
    "reveal": (
        _reveal,
        "reveal task keys of a retired suite (maintainers)",
        "write the task keys of hidden tasks to a new file, for the retirement of a suite. "
        "Whoever has the file can compute the truth of these tasks.",
    ),
    "pack": (
        _pack,
        "turn CSV predictions into prediction files",
        "read CSVDIR/<task>.<target>.csv or .csv.gz with the columns policy_id,prediction, align "
        "them with the test policies and write SUBDIR/<task>.<target>.npy. It never writes "
        "submission.json.",
    ),
    "finalize": (
        _finalize,
        "write submission.json",
        "write or refresh SUBDIR/submission.json and check the submission. The first call needs "
        f"--id, --method, --author, --track and --declare for each of {', '.join(_BOOLEANS)}; a "
        "later call keeps what is not given.",
    ),
    "check-submission": (
        _check_submission,
        "check a submission directory",
        "check SUBDIR as the leaderboard does: one line per problem, or the cells it enters. "
        "--score-open also rebuilds the open tasks that are predicted and prints their Scores.",
    ),
    "score": (
        _score,
        "score a submission (maintainers)",
        "score a valid submission and write the scores to a new FILE. Hidden tasks need the key "
        "of the suite. A failure prints the text of E900 only (exit status 3).",
    ),
}
"""The commands: name -> (function, one-line help, description)."""


def _path(text: str) -> str:
    """Refuse an empty path, such as that of an unset variable: it would mean ``.``."""
    if not text:
        raise argparse.ArgumentTypeError("the path must not be empty")
    return text


def _suite_name(text: str) -> str:
    """Refuse what cannot be a suite name: the name becomes part of file names."""
    if _SUITE_NAME.fullmatch(text) is None:
        raise argparse.ArgumentTypeError(f"not a suite name: {_submission.show(text)}")
    return text


def _add_suite(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    text = "the suite" if required else f"the suite (default: {DEFAULT_SUITE})"
    default = None if required else DEFAULT_SUITE
    parser.add_argument(
        "--suite", type=_suite_name, metavar="NAME", required=required, default=default, help=text
    )


def _add_selection(parser: argparse.ArgumentParser, default: str) -> None:
    group = parser.add_mutually_exclusive_group()
    for name, what in (("open", "open tasks"), ("hidden", "hidden tasks"), ("all", "both")):
        note = " (default)" if name == default else ""
        group.add_argument(
            f"--{name}", dest="selection", action="store_const", const=name, help=what + note
        )


def _add_tasks(parser: Any, text: str) -> None:
    parser.add_argument(
        "--tasks", nargs="+", action="extend", metavar="LABEL", help=f"{text}, such as L2-O03"
    )


def _add_key(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument(
        "--key-file", type=_path, metavar="PATH", help="file with the key (never the key itself)"
    )
    group.add_argument(
        "--key-env",
        metavar="NAME",
        help="name of the environment variable with the key (never the key itself)",
    )


def _add_manifest(parser: argparse.ArgumentParser, text: str) -> None:
    parser.add_argument("--manifest", type=_path, metavar="PATH", help=text)


def _add_suite_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite-dir",
        type=_path,
        metavar="DIR",
        help="directory of the fetched suite, whose manifest.json is used if it has one",
    )


def _flag(parser: argparse.ArgumentParser, name: str, text: str) -> None:
    parser.add_argument(name, action="store_true", help=text)


_QUIET: Final = "print the summary and the errors only"
_OVERWRITE: Final = "replace existing files"


def _list_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--suite", type=_suite_name, metavar="NAME", help="list the tasks of this suite"
    )
    _flag(parser, "--json", "print the same rows as JSON")


def _build_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=_path, required=True, metavar="DIR", help="output directory")
    _add_suite(parser)
    _add_tasks(parser, "build only these tasks of the selection")
    _add_selection(parser, "open")
    _add_key(parser)
    _flag(parser, "--archives", "also write one ZIP archive per cell and visibility")
    _flag(parser, "--manifest-only", "write only manifest.json, for the open tasks")
    parser.add_argument(
        "--base-url", metavar="URL", help="download location to record in the manifest"
    )
    parser.add_argument(
        "--commit", metavar="SHA", help="git commit to record (default: the variable GITHUB_SHA)"
    )
    parser.add_argument(
        "--lock", type=_path, metavar="PATH", help="lock file whose SHA-256 is recorded"
    )
    _flag(parser, "--overwrite", _OVERWRITE)
    _flag(parser, "--quiet", _QUIET)


def _verify_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "dir", nargs="?", type=_path, metavar="DIR", help="directory of the suite, or one archive"
    )
    _add_suite(parser)
    _add_tasks(parser, "check only these tasks of the selection")
    _add_selection(parser, "all")
    group = parser.add_mutually_exclusive_group()
    for name, text in (
        ("files", "compare the files with the manifest (default with DIR)"),
        ("regenerate", "rebuild the tasks and compare them (default without DIR)"),
        ("full", "both, and compare the values in the files"),
    ):
        group.add_argument(f"--{name}", dest="mode", action="store_const", const=name, help=text)
    _add_manifest(parser, "compare with this manifest, a copy that you trust")
    _add_key(parser)
    _flag(parser, "--quiet", _QUIET)


def _fetch_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=_path, required=True, metavar="DIR", help="output directory")
    _add_suite(parser)
    parser.add_argument(
        "--cells", nargs="+", action="extend", metavar="CELL", help="cells to fetch (default: all)"
    )
    _add_selection(parser, "all")
    parser.add_argument(
        "--base-url", metavar="URL", help="https or file URL (default: that of the manifest)"
    )
    _add_manifest(parser, "use this manifest instead of the packaged one")
    _flag(parser, "--overwrite", _OVERWRITE)


def _keygen_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out", type=_path, required=True, metavar="PATH", help="file to create; never replaced"
    )
    _add_suite(parser, required=True)


def _truth_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out",
        type=_path,
        required=True,
        metavar="DIR",
        help="output directory, created with mode 0700; never a release directory",
    )
    _add_suite(parser)
    _add_tasks(parser, "write only these tasks")
    _add_manifest(parser, "compare with this manifest instead of the packaged one")
    _add_key(parser)
    _flag(parser, "--overwrite", _OVERWRITE)
    _flag(parser, "--quiet", _QUIET)


def _reveal_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out", type=_path, required=True, metavar="PATH", help="file to create; never replaced"
    )
    _add_suite(parser, required=True)
    parser.add_argument("--confirm", required=True, metavar="NAME", help="the suite name again")
    group = parser.add_mutually_exclusive_group(required=True)
    _add_tasks(group, "reveal these hidden tasks")
    group.add_argument("--all-hidden", action="store_true", help="reveal every hidden task")
    _add_key(parser, required=True)
    _add_manifest(parser, "compare with this manifest instead of the packaged one")


def _pack_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--from-csv", type=_path, required=True, metavar="CSVDIR", help="directory of CSV files"
    )
    parser.add_argument(
        "--out", type=_path, required=True, metavar="SUBDIR", help="submission directory"
    )
    _add_suite(parser)
    _add_suite_dir(parser)


def _submission_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("directory", type=_path, metavar="SUBDIR", help="submission directory")


def _finalize_options(parser: argparse.ArgumentParser) -> None:
    _submission_argument(parser)
    parser.add_argument("--id", metavar="ID", help="submission id: the name of SUBDIR")
    parser.add_argument("--method", metavar="TEXT", help="name of the method, 3-80 characters")
    parser.add_argument(
        "--author", action="append", metavar="NAME", help="an author; repeat for each"
    )
    parser.add_argument("--track", choices=("blind", "open"), help="track of the entry")
    parser.add_argument(
        "--licence",
        choices=(LICENCE,),
        required=True,
        help="releases the files under CC0-1.0; needed at every call",
    )
    parser.add_argument(
        "--declare",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=BOOL",
        help=f"KEY=true or KEY=false; KEY one of {', '.join(_BOOLEANS)}",
    )
    parser.add_argument(
        "--derived-from",
        nargs="*",
        action="extend",
        metavar="ID",
        help="submissions that this one builds on (no ID: none)",
    )
    parser.add_argument("--team", metavar="TEXT", help="team ('' removes it)")
    parser.add_argument("--description", metavar="TEXT", help="plain text, at most 1000 characters")
    parser.add_argument("--code-url", metavar="URL", help="https URL ('' removes it)")
    parser.add_argument("--paper-url", metavar="URL", help="https URL ('' removes it)")
    _add_suite(parser)
    _add_suite_dir(parser)


def _check_options(parser: argparse.ArgumentParser) -> None:
    _submission_argument(parser)
    _add_suite(parser)
    _add_suite_dir(parser)
    _flag(parser, "--score-open", "rebuild the open tasks that are predicted and score them")
    _flag(parser, "--json", "print one JSON object: valid, problems, open")


def _score_options(parser: argparse.ArgumentParser) -> None:
    _submission_argument(parser)
    parser.add_argument(
        "--out", type=_path, required=True, metavar="FILE", help="file to create; never replaced"
    )
    parser.add_argument(
        "--part", choices=("open", "hidden", "both"), default="both", help="default: both"
    )
    _add_suite(parser)
    _add_suite_dir(parser)
    _add_key(parser)


_OPTIONS: Final[Mapping[str, Callable[[argparse.ArgumentParser], None]]] = {
    "list": _list_options,
    "build": _build_options,
    "verify": _verify_options,
    "fetch": _fetch_options,
    "keygen": _keygen_options,
    "truth": _truth_options,
    "reveal": _reveal_options,
    "pack": _pack_options,
    "finalize": _finalize_options,
    "check-submission": _check_options,
    "score": _score_options,
}


def register(commands: Any) -> None:
    """Add the command group ``suite`` to the commands of `insbench.cli`.

    Parameters
    ----------
    commands : argparse sub-parsers action
        What ``add_subparsers`` of the main parser returned. Its parser class
        reports errors as one line. Every command sets ``handler``, a function
        of the parsed arguments that returns the exit status.
    """
    suite = commands.add_parser(
        "suite",
        help="provisional: build, check, fetch and score the frozen benchmark suites",
        description=(
            "Provisional (spec §14): the frozen benchmark suites. The commands may change in a "
            "minor release."
        ),
        allow_abbrev=False,
    )
    group = suite.add_subparsers(dest="suite_command", metavar="COMMAND", required=True)
    for name, (command, text, description) in COMMANDS.items():
        parser = group.add_parser(
            name,
            help=text,
            description=f"Provisional (spec §14): {description}",
            allow_abbrev=False,
        )
        _OPTIONS[name](parser)
        parser.set_defaults(handler=_handler(command, f"insbench suite {name}"))
