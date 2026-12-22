"""Building suite tasks and their published files (internal; spec §14.4-§14.6).

`build_task` generates one task of a definition: an open task with its
published seeds, a hidden task from the suite's key (`insbench.suite._keys`)
with keyed sample streams (``KeyedSeed``), the recorded or the first world
attempt that builds, and the secret relabelling of its policies.
`published_frames` turns the two split parts into exactly the frames that
are written (interface C3): it receives no task, no world, no truth and no
seed. `open_frames` (truth and clean policies of an open task),
`task_document` (``task.json``) and `scoring_table` (the truth of the test
part, interface C2) receive the task. `truth_table` regenerates a task and
applies the truth gate of D-162 before it computes the scoring table.
`build_suite` writes a whole suite: task folders, suite-level files, archives
and the manifest.

Nothing here prints. Whatever fails while a hidden task is generated, turned
into its files or scored is replaced by ``RuntimeError("task <label>:
<exception class>")`` (`guarded`): the message of the failure, and the
failure itself, could carry a seed or a truth value.
"""

import hashlib
import json
import math
import os
import platform
import shutil
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray

import insbench
from insbench.card import DATA_LICENSE, DISCLAIMER
from insbench.components import WorldError
from insbench.config import COPY_ID_OFFSET, Knobs
from insbench.corruption import has_defects
from insbench.geography import postcode_table
from insbench.portfolio import feature_dag
from insbench.rng import KeyedSeed
from insbench.suite._definition import SuiteDefinition, TaskSpec, get_suite
from insbench.suite._files import TASK_SCHEMA, csv_gz_bytes, readme_text, write_archive
from insbench.suite._keys import (
    MAX_WORLD_ATTEMPTS,
    check_descriptor,
    check_key,
    descriptor_sha256,
    relabelling,
    sample_seed,
    task_commitment,
    task_key,
    world_seed,
)
from insbench.suite._manifest import (
    FILE_ORDER,
    MANIFEST_SCHEMA,
    SHARED_FILES,
    Manifest,
    SuiteMismatch,
    archive_name,
    check_truth_gate,
    csv_entry,
    json_entry,
    manifest_text,
    packaged_manifest,
)
from insbench.suite._truth import TruthTable
from insbench.task import Dataset, Task, _corruption_description, make_task

__all__ = [
    "POSTCODES",
    "README",
    "SELECTIONS",
    "BuiltTask",
    "build_refusals",
    "build_suite",
    "build_task",
    "file_entries",
    "guarded",
    "open_frames",
    "open_task",
    "payload_bytes",
    "published_columns",
    "published_frames",
    "rebuild_task",
    "scoring_table",
    "shared_entries",
    "shared_payloads",
    "task_document",
    "task_payloads",
    "truth_table",
    "write_task",
]

POSTCODES: Final = SHARED_FILES[0]
"""The suite-level postcode table, ``postcode_table(2000)``."""
POSTCODE_COUNT: Final = 2000
README: Final = SHARED_FILES[1]
"""The suite-level reading notes."""
SELECTIONS: Final = ("open", "hidden", "all")
"""The selections of `build_suite`."""

_HIDDEN_STEMS: Final = ("train_policies", "train_claims", "test_policies")
_OPEN_STEMS: Final = (*_HIDDEN_STEMS, "test_labels", "test_claims")
_CLAIM_COLUMNS: Final = ("policy_id", "claim_id", "amount", "claim_date")

_Result = TypeVar("_Result")


@dataclass(frozen=True, eq=False, repr=False)
class BuiltTask:
    """A task of a suite, built in memory (spec §14.6.9).

    Attributes
    ----------
    spec : TaskSpec
        The task of the definition.
    task : Task
        The generated task (a hidden one has a keyed sample seed).
    train, test : Dataset
        The two parts of its split, with generator ids.
    published_id : numpy.ndarray or None
        The relabelling of a hidden task (``published_id[i]`` for generator id
        ``i + 1``); ``None`` for an open task.
    world_attempt : int or None
        The world attempt of a hidden task; ``None`` for an open task.
    task_commitment : str or None
        The commitment of the task key of a hidden task; ``None`` for an open
        task.
    """

    spec: TaskSpec
    task: Task
    train: Dataset
    test: Dataset
    published_id: NDArray[np.int64] | None
    world_attempt: int | None
    task_commitment: str | None

    def __repr__(self) -> str:
        """Name the task only: the repr of a hidden `Task` would show its world seed."""
        return f"BuiltTask({self.spec.suite} {self.spec.task})"


def guarded(spec: TaskSpec, step: Callable[[], _Result]) -> _Result:
    """Return ``step()``; for a hidden task a failure keeps its class only.

    Parameters
    ----------
    spec : TaskSpec
        The task the step works on.
    step : callable
        A step that holds unpublished values: seeds, the world, the truth.

    Returns
    -------
    object
        The result of the step.

    Raises
    ------
    SuiteMismatch
        As the step raises it: its text holds names only.
    RuntimeError
        ``"task <label>: <exception class>"`` for any other failure of a
        hidden task. The failure is not attached to it (no cause and no
        context), so no logger or debugger finds its message there.
    """
    if spec.visibility != "hidden":
        return step()
    try:
        return step()
    except SuiteMismatch:
        raise
    except Exception as error:
        failure = type(error).__name__
    raise RuntimeError(f"task {spec.task}: {failure}") from None  # outside: no context either


def build_task(
    spec: TaskSpec,
    *,
    key: bytes | None = None,
    task_key: bytes | None = None,
    world_attempt: int | None = None,
    commitment: str | None = None,
    definition: SuiteDefinition | None = None,
) -> BuiltTask:
    """Generate one task of a suite and split it (spec §14.5.3, §14.6.9).

    Parameters
    ----------
    spec : TaskSpec
        The task.
    key : bytes, optional
        The master key of the suite, for a hidden task; checked by
        `insbench.suite._keys.check_key` against `definition`.
    task_key : bytes, optional
        A revealed task key T, for a hidden task of a retired suite. Nothing
        but `commitment` can tell a right one from a wrong one.
    world_attempt : int, optional
        The recorded world attempt of a hidden task; ``None`` searches the
        attempts 0 to 15 for the first world that builds (a build only).
    commitment : str, optional
        The recorded commitment of the task key of a hidden task; it is
        compared before anything is generated.
    definition : SuiteDefinition, optional
        The definition of the suite, for the key check; by default
        ``get_suite(spec.suite)``.

    Returns
    -------
    BuiltTask

    Raises
    ------
    ValueError
        For an open task given a key, an attempt or a commitment, a hidden
        task without exactly one of `key` and `task_key`, or a key refused by
        the practice rules.
    SuiteMismatch
        Of kind ``"descriptor"`` when the descriptor check fails, the task
        key does not have the `commitment`, or the recorded attempt raises
        `insbench.WorldError`.
    RuntimeError
        For a hidden task whose 16 world attempts all raise, or any other
        failure while it is generated (`guarded`).
    """
    check_descriptor(spec)
    if spec.visibility == "open":
        if any(value is not None for value in (key, task_key, world_attempt, commitment)):
            raise ValueError(f"task {spec.task} is open: it takes no key and no world attempt")
        task = _open(spec)
        train, test = task.split(spec.split_kind, float(spec.test_size))
        return BuiltTask(spec, task, train, test, None, None, None)
    if (key is None) == (task_key is None):
        raise ValueError(f"task {spec.task} is hidden: give exactly one of key and task_key")
    if key is not None:
        suite = definition if definition is not None else get_suite(spec.suite)
        if spec not in suite.tasks:
            raise ValueError(f"task {spec.task} is not a task of {suite.suite}")
        check_key(key, suite)
        secret = _derive_task_key(key, spec)
    else:
        assert task_key is not None
        secret = task_key
    if commitment is not None and task_commitment(secret) != commitment:
        raise SuiteMismatch(spec.task, "descriptor")
    if world_attempt is None:
        attempts: Iterable[int] = range(MAX_WORLD_ATTEMPTS)
    else:
        if isinstance(world_attempt, bool) or not 0 <= int(world_attempt) < MAX_WORLD_ATTEMPTS:
            raise ValueError(f"task {spec.task}: world_attempt must be in 0..15")
        attempts = (int(world_attempt),)
    built = guarded(spec, lambda: _first_world(spec, secret, attempts))
    if built is not None:
        return built
    if world_attempt is not None:
        raise SuiteMismatch(spec.task, "descriptor")
    raise RuntimeError(f"task {spec.task}: no world builds in {MAX_WORLD_ATTEMPTS} attempts")


def _first_world(spec: TaskSpec, secret: bytes, attempts: Iterable[int]) -> BuiltTask | None:
    """Return a hidden task in the first of the `attempts` that builds, or None."""
    sample = KeyedSeed(sample_seed(secret))
    for attempt in attempts:
        try:
            task = make_task(
                spec.level,
                n_policies=spec.n_policies,
                dgp_seed=world_seed(secret, attempt),
                seed=sample,
                overrides=dict(spec.overrides),
            )
        except WorldError:
            continue
        train, test = task.split(spec.split_kind, float(spec.test_size))
        published_id = relabelling(secret, spec.n_policies)
        return BuiltTask(spec, task, train, test, published_id, attempt, task_commitment(secret))
    return None


def rebuild_task(
    spec: TaskSpec,
    manifest: Manifest,
    *,
    key: bytes | None = None,
    task_key: bytes | None = None,
    definition: SuiteDefinition | None = None,
) -> BuiltTask:
    """Return a task as its manifest records it, for verification and truth (spec §14.6.8).

    The recorded world attempt is never searched past, and the task key must
    have the recorded commitment.

    Parameters
    ----------
    spec : TaskSpec
        The task.
    manifest : Manifest
        The manifest of its suite.
    key, task_key, definition
        As for `build_task`.

    Returns
    -------
    BuiltTask

    Raises
    ------
    SuiteMismatch
        Of kind ``"descriptor"`` as `build_task` raises it, and when the world
        of an open task raises `insbench.WorldError`.
    """
    entry = manifest.task(spec.task)
    try:
        return build_task(
            spec,
            key=key,
            task_key=task_key,
            world_attempt=entry["world_attempt"],
            commitment=entry["task_commitment"],
            definition=definition,
        )
    except WorldError:  # an open task: a hidden one never lets it through
        raise SuiteMismatch(spec.task, "descriptor") from None


def _derive_task_key(key: bytes, spec: TaskSpec) -> bytes:
    return task_key(key, spec)


def _open(spec: TaskSpec) -> Task:
    """Return ``make_task`` of an open task with its recorded seeds."""
    assert spec.dgp_seed is not None
    assert spec.seed is not None
    return make_task(
        spec.level,
        n_policies=spec.n_policies,
        dgp_seed=spec.dgp_seed,
        seed=spec.seed,
        overrides=dict(spec.overrides),
    )


def open_task(task: str, *, suite: str = "suite-2027.1") -> Task:
    """Return an open task of a suite, ``make_task`` with its published seeds. Provisional.

    Provisional (spec §14).

    Parameters
    ----------
    task : str
        The task label, for example ``"L2-O03"``.
    suite : str, default "suite-2027.1"
        The suite.

    Returns
    -------
    Task
        ``make_task(level, n_policies=..., dgp_seed=..., seed=...,
        overrides=...)`` with the values of the definition; its parts are
        ``task.split(split_kind, float(test_size))``.

    Raises
    ------
    ValueError
        For an unknown suite or task, or a hidden task (its seeds are not
        published).

    Examples
    --------
    >>> from insbench.suite import open_task
    >>> task = open_task("L0-O01", suite="suite-tiny")
    >>> task.n_policies, task.dgp_seed, task.seed
    (2000, 27950001, 27950501)
    """
    spec = get_suite(suite).task(task)
    if spec.visibility != "open":
        raise ValueError(f"task {spec.task} is hidden: its seeds are not published")
    check_descriptor(spec)
    return _open(spec)


# --- published frames (interface C3) -----------------------------------------------------------


def _publish_check(
    train: Dataset, test: Dataset, published_id: NDArray[np.int64] | None, visibility: str
) -> NDArray[np.int64] | None:
    if visibility == "open":
        if published_id is not None:
            raise ValueError("open tasks are never relabelled: published_id must be None")
    elif visibility == "hidden":
        if published_id is None:
            raise ValueError("a hidden task is always relabelled: published_id is needed")
    else:
        raise ValueError(f"visibility must be 'open' or 'hidden', got {visibility!r}")
    if train.claims is None or test.claims is None or test.claim_count is None:
        raise ValueError("published_frames needs the labelled parts of a split, with claims")
    if published_id is None:
        return None
    ids = np.asarray(published_id)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("published_id must be a one-dimensional integer array")
    n = ids.size
    if n < 1 or not np.array_equal(np.sort(ids), np.arange(1, n + 1)):
        raise ValueError("published_id must be a permutation of 1, ..., n")
    return ids.astype(np.int64, copy=False)


def _publish_ids(
    record_id: NDArray[np.int64], published_id: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Return the published record ids, the published id of each record's policy, the copy flags."""
    is_copy = record_id >= COPY_ID_OFFSET
    policy = np.where(is_copy, record_id - COPY_ID_OFFSET, record_id)
    if policy.size and (int(policy.min()) < 1 or int(policy.max()) > published_id.size):
        raise ValueError("a policy id lies outside 1, ..., n of the relabelling")
    policy_published = published_id[policy - 1]
    record = np.where(is_copy, policy_published + COPY_ID_OFFSET, policy_published)
    return record.astype(np.int64), policy_published.astype(np.int64), is_copy


def _publish_policies(frame: pd.DataFrame, published_id: NDArray[np.int64] | None) -> pd.DataFrame:
    """Relabel a policies table and sort it by published id, a copy right after its original."""
    if published_id is None:
        frame.index = pd.RangeIndex(len(frame))
        return frame
    record, policy, is_copy = _publish_ids(frame["policy_id"].to_numpy(), published_id)
    order = np.lexsort((is_copy, policy))
    out = frame.take(order)
    out["policy_id"] = record[order]
    out.index = pd.RangeIndex(len(out))
    return out


def _publish_claims(claims: pd.DataFrame, published_id: NDArray[np.int64] | None) -> pd.DataFrame:
    """Relabel a claims table, sort it and renumber its claims 1, ..., m (spec §14.5.4)."""
    if list(claims.columns) != list(_CLAIM_COLUMNS):
        raise ValueError("the claims must have the columns policy_id, claim_id, amount, claim_date")
    if published_id is None:
        out = claims.copy()
        out.index = pd.RangeIndex(len(out))
        return out
    _, policy, _ = _publish_ids(claims["policy_id"].to_numpy(), published_id)
    dates = claims["claim_date"].to_numpy().astype("datetime64[s]")
    order = np.lexsort((claims["claim_id"].to_numpy(), dates.view(np.int64), policy))
    return pd.DataFrame(
        {
            "policy_id": policy[order],
            "claim_id": np.arange(1, len(claims) + 1, dtype=np.int64),
            "amount": claims["amount"].to_numpy()[order],
            "claim_date": dates[order],
        }
    )


def published_frames(
    train: Dataset,
    test: Dataset,
    published_id: NDArray[np.int64] | None,
    *,
    visibility: str,
) -> dict[str, pd.DataFrame]:
    """Return the published tables of a task: file stem -> exactly the frame that is written.

    Interface C3 (spec §14.6.1): it receives the two parts of the split and
    the relabelling, nothing else.

    Parameters
    ----------
    train, test : Dataset
        The labelled parts of the split, with generator ids.
    published_id : numpy.ndarray or None
        ``published_id[i]`` is the published id of the policy with generator
        id ``i + 1`` (a hidden task); ``None`` keeps the generator ids and the
        native order (an open task).
    visibility : str
        ``"hidden"`` (with `published_id`) or ``"open"`` (with ``None``).

    Returns
    -------
    dict of str to pandas.DataFrame
        ``train_policies``, ``train_claims``, ``test_policies``, and for an
        open task ``test_labels`` and ``test_claims``; each with a fresh
        ``RangeIndex``. ``test_policies`` never holds a claim field. With a
        relabelling, rows are in ascending published id, a copy record keeps
        the offset rule on the published id and follows its original, and the
        claims are renumbered 1, ..., m in (published policy id, claim date,
        original claim id) order.

    Raises
    ------
    ValueError
        For another combination of `visibility` and `published_id`, a
        `published_id` that is not a permutation of ``1, ..., n``, or parts
        without labels or claims.
    """
    ids = _publish_check(train, test, published_id, visibility)
    assert train.claims is not None
    assert test.claims is not None
    train_policies = _publish_policies(train.to_frame(), ids)
    test_frame = test.to_frame()
    test_policies = _publish_policies(test_frame.drop(columns=["claim_count"]), ids)
    frames = {
        "train_policies": train_policies,
        "train_claims": _publish_claims(train.claims, ids),
        "test_policies": test_policies,
    }
    if visibility == "open":
        labels = test_frame[["policy_id", "claim_count"]].copy()
        labels.index = pd.RangeIndex(len(labels))
        frames["test_labels"] = labels
        frames["test_claims"] = _publish_claims(test.claims, None)
    return frames


# --- frames and documents that need the task ---------------------------------------------------


def open_frames(task: Task, train: Dataset, test: Dataset) -> dict[str, pd.DataFrame]:
    """Return the truth table of an open task and, with data defects, its clean policies.

    Parameters
    ----------
    task : Task
        The open task.
    train, test : Dataset
        The parts of its split (only the test ids are read).

    Returns
    -------
    dict of str to pandas.DataFrame
        ``truth``: one row per policy in ascending ``policy_id`` with ``part``
        (``"train"`` or ``"test"``), the clean ``exposure``, ``lambda_true``,
        ``mu_true`` and ``pp_true``; ``clean_policies``
        (``task.clean_data(task.data).to_frame()``) when a defect knob is
        positive (the cells ``L4`` and ``L4T``).
    """
    clean = task.clean_data(task.data)
    truth = task.truth(clean)
    in_test = np.isin(clean.policy_id, test.policy_id)
    frames = {
        "truth": pd.DataFrame(
            {
                "policy_id": clean.policy_id.copy(),
                "part": pd.Series(np.where(in_test, "test", "train"), dtype=object),
                "exposure": clean.exposure.copy(),
                "lambda_true": truth["lambda_true"].to_numpy(copy=True),
                "mu_true": truth["mu_true"].to_numpy(copy=True),
                "pp_true": truth["pp_true"].to_numpy(copy=True),
            }
        )
    }
    if has_defects(Knobs.from_dict(task.knobs)):
        frames["clean_policies"] = clean.to_frame()
    return frames


def _dtype_name(column: pd.Series) -> str:
    """Return the dtype of a published column as ``task.json`` records it."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return "category"
    if dtype == np.dtype("datetime64[s]"):
        return "datetime64[s]"
    if dtype == np.dtype(np.int64):
        return "int64"
    if dtype == np.dtype(np.float64):
        return "float64"
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        return "str"
    raise TypeError(f"column {column.name} has a dtype that a suite file cannot hold: {dtype}")


def published_columns(
    frames: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, list[list[str]]], dict[str, dict[str, Any]]]:
    """Return the ``columns`` and ``categories`` blocks of a ``task.json`` for some tables."""
    columns: dict[str, list[list[str]]] = {}
    categories: dict[str, dict[str, Any]] = {}
    for stem, frame in frames.items():
        columns[stem] = [[str(name), _dtype_name(frame[name])] for name in frame.columns]
        for name in frame.columns:
            dtype = frame[name].dtype
            if isinstance(dtype, pd.CategoricalDtype):
                entry = {
                    "labels": [str(label) for label in dtype.categories],
                    "ordered": bool(dtype.ordered),
                }
                if categories.setdefault(str(name), entry) != entry:
                    raise ValueError(f"column {name} has different categories in two files")
    return columns, categories


def task_document(
    spec: TaskSpec,
    task: Task,
    frames: Mapping[str, pd.DataFrame],
    *,
    world_attempt: int | None,
) -> dict[str, Any]:
    """Return the ``task.json`` document of a task (schema ``insbench.suite.task/1``).

    It reads from `task` only its knobs; every other value comes from `spec`,
    the published `frames` and the recorded attempt (spec §14.6.2). A hidden
    task's document holds no seed, no world, no statistic of a test count, a
    test claim, a truth value or a clean value.

    Parameters
    ----------
    spec : TaskSpec
        The task of the definition.
    task : Task
        The generated task (its knobs only).
    frames : mapping of str to pandas.DataFrame
        Every CSV table of the task by file stem, as written.
    world_attempt : int or None
        The recorded attempt of a hidden task; ``None`` for an open task.

    Returns
    -------
    dict
        The document, with JSON values only.
    """
    knobs = Knobs.from_dict(task.knobs)
    recorded = spec.knobs()
    train_policies, train_claims = frames["train_policies"], frames["train_claims"]
    test_policies = frames["test_policies"]
    names = [str(name) for name in train_policies.columns]
    x_columns = tuple(names[1 : names.index("exposure")])
    columns, categories = published_columns(frames)
    ids = train_policies["policy_id"].to_numpy()
    n_records = len(train_policies)
    n_policies = int(np.count_nonzero(ids < COPY_ID_OFFSET))
    n_claims = len(train_claims)
    total_exposure = math.fsum(train_policies["exposure"].to_numpy().tolist())
    hidden = spec.visibility == "hidden"
    document: dict[str, Any] = {
        "schema": TASK_SCHEMA,
        "suite": spec.suite,
        "task": spec.task,
        "cell": spec.cell,
        "world": spec.world,
        "visibility": spec.visibility,
        "level": spec.level,
        "n_policies": spec.n_policies,
        "split": {"kind": spec.split_kind, "test_size": spec.test_size},
        "targets": list(spec.targets),
        "build": spec.build,
        "generator": spec.generator,
        "knob_names": list(spec.knob_names),
        "knobs": recorded,
        "knobs_sha256": descriptor_sha256(recorded),
        "descriptor_sha256": spec.descriptor_sha256 if hidden else None,
        "sample_streams": spec.sample_streams,
        "ids": "relabelled" if hidden else "generator",
        "dgp_seed": None if hidden else str(spec.dgp_seed),
        "seed": None if hidden else str(spec.seed),
        "world_attempt": world_attempt if hidden else None,
        "feature_dag": feature_dag(knobs),
        "corruption": _corruption_description(knobs, x_columns),
        "columns": columns,
        "categories": categories,
        "train": {
            "n_records": n_records,
            "n_policies": n_policies,
            "n_copies": n_records - n_policies,
            "n_claims": n_claims,
            "total_exposure": total_exposure,
            "observed_frequency": n_claims / total_exposure,
            "total_amount": math.fsum(train_claims["amount"].to_numpy().tolist()),
        },
        "test": {
            "n_policies": len(test_policies),
            "total_exposure": math.fsum(test_policies["exposure"].to_numpy().tolist()),
        },
        "insbench_version": insbench.__version__,
        "numpy_version": np.__version__,
        "data_license": DATA_LICENSE,
        "disclaimer": DISCLAIMER,
    }
    # JSON values only (lists, not tuples), exactly as the file reads back.
    loaded: dict[str, Any] = json.loads(json.dumps(document, allow_nan=False))
    return loaded


def scoring_table(task: Task, test: Dataset, published_id: NDArray[np.int64] | None) -> TruthTable:
    """Return the truth of the test part in the published test order (interface C2).

    Parameters
    ----------
    task : Task
        The task.
    test : Dataset
        Its test part, with generator ids.
    published_id : numpy.ndarray or None
        The relabelling of a hidden task, ``None`` for an open task.

    Returns
    -------
    TruthTable
        ``policy_id`` (published), the clean exposure and the three true
        values, rows sorted by published id: the rows of ``test_policies``.
    """
    truth = task.truth(test)
    exposure = task.clean_data(test).exposure
    ids = test.policy_id if published_id is None else np.asarray(published_id)[test.policy_id - 1]
    order = np.argsort(ids, kind="stable")
    return TruthTable(
        policy_id=np.ascontiguousarray(ids[order], dtype=np.int64),
        exposure=np.ascontiguousarray(exposure[order], dtype=np.float64),
        lambda_true=np.ascontiguousarray(truth["lambda_true"].to_numpy()[order], dtype=np.float64),
        mu_true=np.ascontiguousarray(truth["mu_true"].to_numpy()[order], dtype=np.float64),
        pp_true=np.ascontiguousarray(truth["pp_true"].to_numpy()[order], dtype=np.float64),
    )


def truth_table(
    spec: TaskSpec,
    manifest: Manifest,
    *,
    key: bytes | None = None,
    task_key: bytes | None = None,
    definition: SuiteDefinition | None = None,
) -> TruthTable:
    """Regenerate a task, pass the truth gate and return its scoring table (D-162).

    The task is rebuilt with the recorded world attempt (the descriptor
    check runs first); a hidden task's commitment must equal the manifest's;
    then `insbench.suite._manifest.check_truth_gate` compares the regenerated
    published frames with the manifest. Only then is `scoring_table`
    computed: the gate fails closed.

    Parameters
    ----------
    spec : TaskSpec
        The task.
    manifest : Manifest
        The committed manifest of its suite.
    key : bytes, optional
        The master key (hidden tasks of a suite that is not retired).
    task_key : bytes, optional
        A revealed task key; by default that of a retired manifest.
    definition : SuiteDefinition, optional
        The definition for the key check; by default ``get_suite(spec.suite)``.

    Returns
    -------
    TruthTable

    Raises
    ------
    SuiteMismatch
        Of kind ``descriptor``, ``rows``, ``exact`` or ``float`` at the first
        difference.
    RuntimeError
        For any other failure of a hidden task (`guarded`).
    """
    entry = manifest.task(spec.task)
    if spec.visibility == "hidden" and key is None and task_key is None:
        revealed = entry["task_key"]
        if revealed is None:
            raise ValueError(f"task {spec.task} is hidden: its truth needs the key")
        task_key = bytes.fromhex(str(revealed))
    built = rebuild_task(spec, manifest, key=key, task_key=task_key, definition=definition)

    def gated() -> TruthTable:
        frames = published_frames(
            built.train, built.test, built.published_id, visibility=spec.visibility
        )
        check_truth_gate(spec.task, frames, manifest)
        return scoring_table(built.task, built.test, built.published_id)

    return guarded(spec, gated)


# --- files ---------------------------------------------------------------------------------------


def task_payloads(built: BuiltTask) -> dict[str, Any]:
    """Return every file of a task as its content: file name -> frame or JSON document.

    In the order of the file table (spec §14.6.1): ``task.json``, the
    published frames, and for an open task ``truth``, ``clean_policies``
    (with data defects) and ``card.json``.
    """
    spec = built.spec
    frames: dict[str, pd.DataFrame] = published_frames(
        built.train, built.test, built.published_id, visibility=spec.visibility
    )
    if spec.visibility == "open":
        frames.update(open_frames(built.task, built.train, built.test))
    content: dict[str, Any] = {
        "task.json": task_document(spec, built.task, frames, world_attempt=built.world_attempt)
    }
    for stem, frame in frames.items():
        content[f"{stem}.csv.gz"] = frame
    if spec.visibility == "open":
        content["card.json"] = json.loads(built.task.card().to_json())
    return {name: content[name] for name in FILE_ORDER if name in content}


def payload_bytes(name: str, payload: Any) -> bytes:
    """Return the bytes of a task file from its content.

    ``task.json``: indented JSON with sorted keys and a final newline;
    ``card.json``: ``Card.to_json()`` and a newline; a ``.csv.gz`` file:
    `insbench.suite._files.csv_gz_bytes`.
    """
    if name == "task.json":
        text = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False)
        return (text + "\n").encode("ascii")
    if name == "card.json":
        text = json.dumps(payload, allow_nan=False, ensure_ascii=True, indent=2)
        return (text + "\n").encode("ascii")
    if name.endswith(".csv.gz"):
        frame: pd.DataFrame = payload
        return csv_gz_bytes(frame)
    raise ValueError(f"unknown task file {name}")


def file_entries(
    label: str, payloads: Mapping[str, Any], data: Mapping[str, bytes] | None
) -> list[dict[str, Any]]:
    """Return the manifest entries of the files of a task, in the order of the file table.

    Parameters
    ----------
    label : str
        The task label.
    payloads : mapping
        `task_payloads` of the task.
    data : mapping or None
        The written bytes per file name; ``None`` leaves sizes and hashes null.
    """
    entries = []
    for name, payload in payloads.items():
        path = f"{label}/{name}"
        written = None if data is None else data[name]
        if name.endswith(".json"):
            entries.append(json_entry(path, payload, written))
        else:
            entries.append(csv_entry(path, payload, written))
    return entries


def write_task(built: BuiltTask, out: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Write the files of a task into ``<out>/<task>/`` and return their manifest entries.

    Parameters
    ----------
    built : BuiltTask
        The task.
    out : str or os.PathLike
        The directory that receives the task folder.

    Returns
    -------
    list of dict
        The entries, with sizes and hashes.
    """

    def produce() -> tuple[dict[str, bytes], list[dict[str, Any]]]:
        payloads = task_payloads(built)
        data = {name: payload_bytes(name, payload) for name, payload in payloads.items()}
        return data, file_entries(built.spec.task, payloads, data)

    data, entries = guarded(built.spec, produce)
    folder = Path(out) / built.spec.task
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        (folder / name).write_bytes(content)
    return entries


def shared_payloads(suite: str) -> dict[str, tuple[bytes, pd.DataFrame | None]]:
    """Return the suite-level files: name -> (bytes, frame or None for a text file)."""
    postcodes = postcode_table(POSTCODE_COUNT)
    return {
        POSTCODES: (csv_gz_bytes(postcodes), postcodes),
        README: (readme_text(suite).encode("utf-8"), None),
    }


def shared_entries(
    shared: Mapping[str, tuple[bytes, pd.DataFrame | None]], with_bytes: bool
) -> list[dict[str, Any]]:
    """Return the manifest entries of `shared_payloads`; sizes and hashes null without bytes."""
    entries = []
    for name, (content, frame) in shared.items():
        written = content if with_bytes else None
        if frame is not None:
            entries.append(csv_entry(name, frame, written))
        else:
            size = None if written is None else len(written)
            sha = None if written is None else _sha256(written)
            entries.append({"path": name, "bytes": size, "sha256": sha, "rows": None})
    return entries


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- whole suites ----------------------------------------------------------------------------


def build_refusals(
    definition: SuiteDefinition,
    *,
    selection: str,
    writes_files: bool,
    packaged_status: str | None,
    running_version: str,
) -> None:
    """Apply the build refusals of D-164 to a suite that is not a practice suite.

    Parameters
    ----------
    definition : SuiteDefinition
        The suite.
    selection : str
        ``"open"``, ``"hidden"`` or ``"all"``.
    writes_files : bool
        Whether the build writes task files (not ``manifest_only``).
    packaged_status : str or None
        The status of the packaged manifest, or ``None`` without one.
    running_version : str
        ``insbench.__version__``.

    Raises
    ------
    ValueError
        ``"<suite> is complete: a hidden build is refused"`` (a hidden or full
        build while the packaged manifest is complete or retired) or
        ``"<suite> is built by insbench <generator> only, running <version>"``.
    """
    if definition.practice:
        return
    suite = definition.suite
    if selection in ("hidden", "all") and packaged_status in ("complete", "retired"):
        raise ValueError(f"{suite} is {packaged_status}: a hidden build is refused")
    if writes_files and running_version != definition.generator:
        raise ValueError(
            f"{suite} is built by insbench {definition.generator} only, running {running_version}"
        )


def _select(
    definition: SuiteDefinition, selection: str, tasks: Iterable[str] | None
) -> list[TaskSpec]:
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {', '.join(SELECTIONS)}, got {selection!r}")
    visibility = None if selection == "all" else selection
    chosen = list(definition.select(visibility=visibility))
    if tasks is None:
        return chosen
    labels = list(tasks)
    for label in labels:
        spec = definition.task(label)
        if spec not in chosen:
            raise ValueError(f"task {label} is not in the selection {selection!r}")
    wanted = set(labels)
    return [spec for spec in chosen if spec.task in wanted]


def _generator_block(commit: str | None, lock: str | os.PathLike[str] | None) -> dict[str, Any]:
    lock_sha = None if lock is None else _sha256(Path(lock).read_bytes())
    return {
        "commit": commit if commit is not None else os.environ.get("GITHUB_SHA"),
        "insbench_version": insbench.__version__,
        "lock_sha256": lock_sha,
        "numpy_version": np.__version__,
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
    }


def build_suite(
    definition: SuiteDefinition,
    out: str | os.PathLike[str],
    *,
    selection: str = "open",
    tasks: Iterable[str] | None = None,
    key: bytes | None = None,
    archives: bool = False,
    manifest_only: bool = False,
    base_url: str | None = None,
    commit: str | None = None,
    lock: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
    on_task: Callable[[BuiltTask], None] | None = None,
    packaged_status: str | None = None,
) -> dict[str, Any] | None:
    """Build the files of a suite into a directory (spec §14.6.10, ``build``).

    Checks, in order: the arguments; the labels; the key (a hidden or full
    selection needs one, an open one refuses one; `check_key`); the
    refusals of D-164 (`build_refusals`); the output targets; then
    generation. Writes are all-or-nothing: everything is written under a
    hidden temporary directory in `out` and moved into place at the end; any
    failure removes it.

    Parameters
    ----------
    definition : SuiteDefinition
        The suite.
    out : str or os.PathLike
        The output directory.
    selection : str, default "open"
        ``"open"``, ``"hidden"`` or ``"all"``.
    tasks : iterable of str, optional
        Narrows the selection to these labels.
    key : bytes, optional
        The master key; needed iff hidden tasks are selected.
    archives : bool, default False
        Also write one stored ZIP per (cell, visibility) group.
    manifest_only : bool, default False
        Build every open task in memory and write only ``manifest.json``
        (status ``open-only``, no sizes, hashes or generator).
    base_url, commit, lock : optional
        Recorded in the manifest (``lock``: the SHA-256 of that file).
    overwrite : bool, default False
        Replace existing files.
    on_task : callable, optional
        Called with every built task after its files are written.
    packaged_status : str, optional
        The status of the packaged manifest for the refusals of D-164; by
        default read from the package data.

    Returns
    -------
    dict or None
        The manifest written to ``<out>/manifest.json``, or ``None`` when the
        selection writes no manifest (``tasks`` given, or ``"hidden"`` alone).

    Raises
    ------
    ValueError
        For invalid arguments, an unknown label, a missing, superfluous or
        refused key, or a refusal of D-164.
    FileExistsError
        If a target exists and `overwrite` is false.
    """
    if manifest_only and (selection != "open" or tasks is not None or archives):
        raise ValueError("manifest_only goes with the open selection, without tasks and archives")
    if archives and tasks is not None:
        raise ValueError("archives are written for whole groups only, not with tasks")
    labels = None if tasks is None else list(tasks)
    specs = _select(definition, selection, labels)
    needs_key = selection in ("hidden", "all")
    if needs_key and key is None:
        raise ValueError(f"building hidden tasks of {definition.suite} needs the key")
    if not needs_key and key is not None:
        raise ValueError("an open build takes no key")
    if key is not None:
        check_key(key, definition)
    status = packaged_status
    if status is None and not definition.practice:
        # a packaged manifest that breaks a rule raises here: the refusal of D-164 fails closed
        packaged = packaged_manifest(definition.suite)
        status = None if packaged is None else packaged.status
    build_refusals(
        definition,
        selection=selection,
        writes_files=not manifest_only,
        packaged_status=status,
        running_version=insbench.__version__,
    )
    status_written: str | None = None
    if labels is None and selection == "open":
        status_written = "open-only"
    elif labels is None and selection == "all":
        status_written = "complete"
    target = Path(out)
    if target.exists() and not target.is_dir():
        raise FileExistsError(f"{os.fspath(out)} exists and is not a directory")
    shared = shared_payloads(definition.suite)
    groups: dict[tuple[str, str], list[str]] = {}
    for spec in specs:
        groups.setdefault((spec.cell, spec.visibility), []).append(spec.task)
    targets: list[Path] = []
    if status_written is not None:
        targets.append(target / "manifest.json")
    if not manifest_only:
        targets.extend(target / name for name in shared)
        targets.extend(target / spec.task for spec in specs)
        if archives:
            targets.extend(
                target / archive_name(definition.suite, cell, visibility)
                for cell, visibility in groups
            )
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{len(existing)} target(s) exist in {os.fspath(out)}")
    created = not target.exists()
    target.mkdir(parents=True, exist_ok=True)
    staging = target / f".insbench-suite-{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    try:
        entries: dict[str, list[dict[str, Any]]] = {}
        attempts: dict[str, int | None] = {}
        commitments: dict[str, str | None] = {}
        for spec in specs:
            hidden_key = key if spec.visibility == "hidden" else None
            built = build_task(spec, key=hidden_key, definition=definition)
            if manifest_only:
                entries[spec.task] = file_entries(spec.task, task_payloads(built), None)
            else:
                entries[spec.task] = write_task(built, staging)
            attempts[spec.task] = built.world_attempt
            commitments[spec.task] = built.task_commitment
            if on_task is not None:
                on_task(built)
            del built
        archive_entries = []
        if not manifest_only:
            for name, (content, _) in shared.items():
                (staging / name).write_bytes(content)
            if archives:
                for (cell, visibility), members in groups.items():
                    name = archive_name(definition.suite, cell, visibility)
                    contents = {
                        f"{label}/{file.name}": file.read_bytes()
                        for label in members
                        for file in sorted((staging / label).iterdir())
                    }
                    write_archive(staging / name, contents)
                    del contents  # up to 0.45 GB for a cell of suite-2027.1 (prov.)
                    with open(staging / name, "rb") as handle:
                        archive_sha = hashlib.file_digest(handle, "sha256").hexdigest()
                    archive_entries.append(
                        {
                            "bytes": (staging / name).stat().st_size,
                            "cell": cell,
                            "name": name,
                            "sha256": archive_sha,
                            "tasks": list(members),
                            "visibility": visibility,
                        }
                    )
        document: dict[str, Any] | None = None
        if status_written is not None:
            document = {
                "archives": archive_entries,
                "base_url": base_url,
                "generator": None if manifest_only else _generator_block(commit, lock),
                "key_commitment": definition.key_commitment,
                "retired": None,
                "schema": MANIFEST_SCHEMA,
                "shared": shared_entries(shared, not manifest_only),
                "status": status_written,
                "suite": definition.suite,
                "tasks": [
                    {
                        "cell": spec.cell,
                        "files": entries[spec.task],
                        "task": spec.task,
                        "task_commitment": commitments[spec.task],
                        "task_key": None,
                        "visibility": spec.visibility,
                        "world_attempt": attempts[spec.task],
                    }
                    for spec in specs
                ],
            }
            (staging / "manifest.json").write_text(
                manifest_text(document), encoding="utf-8", newline="\n"
            )
        _move_into_place(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if created:
            shutil.rmtree(target, ignore_errors=True)
        raise
    shutil.rmtree(staging, ignore_errors=True)
    return document


def _move_into_place(staging: Path, target: Path) -> None:
    """Move every entry of `staging` into `target`, all or none, replacing what is there.

    A replaced entry is first moved aside into `staging`. If a rename fails,
    every entry already placed goes back to `staging` and every replaced one
    back to its place; the caller then removes `staging`.
    """
    aside = staging / ".replaced"
    aside.mkdir()
    done: list[tuple[Path, Path, Path]] = []
    try:
        for item in sorted(staging.iterdir()):
            if item == aside:
                continue
            destination, moved = target / item.name, aside / item.name
            done.append((item, destination, moved))
            if os.path.lexists(destination):
                os.replace(destination, moved)
            os.replace(item, destination)
    except BaseException:
        for item, destination, moved in reversed(done):
            if not os.path.lexists(item):
                os.replace(destination, item)
            if os.path.lexists(moved):
                os.replace(moved, destination)
        raise
