"""Fit the seven reference rows, write them as submissions, score their open tasks (D-182).

The rows (spec §14.8.4, D-170) are `entries`: the five baselines of
`insbench.baselines` with the library defaults, and the two family rows
``family-prior`` and ``family-dictionary``, which are the functions of
``benchmarks/family_risk.py`` (spec §14.3.5). Steps, each its own command on
one output directory OUT::

    python -m leaderboard.baselines.run fit OUT [--suite NAME] [--suite-dir DIR] \
        [--tasks LABEL ...] [--entries ENTRY ...] [--workers N] [--null-for-refused]
    python -m leaderboard.baselines.run finalize OUT [--suite-dir DIR] [--entries ENTRY ...] \
        [--code-url URL]
    python -m leaderboard.baselines.run score OUT [--suite-dir DIR] [--workers N]
    python -m leaderboard.baselines.run table OUT --page FILE [--partial]

* ``fit`` reads the two parts of every task, from the published files of
  ``--suite-dir`` with `insbench.suite.load_part`, or without it from
  `insbench.suite.open_task` (open tasks only; the two are equal, spec
  §14.6.6). It drops the labels of the test part before a model sees it, fits
  on the training part and writes one prediction file per task and target. A
  task and entry that is done is skipped, so the same command resumes an
  interrupted run.
* ``finalize`` writes ``submission.json`` of every row, with the declarations
  that are true for it, and validates the directory as the leaderboard does in
  its mode ``reference``. It needs the hidden tasks: a submission without a
  complete hidden cell is not valid (E308).
* ``score`` scores the predictions of the open tasks against their
  regenerated truth (the truth gate included) and adds the class ceilings, into
  ``OUT/open_scores.jsonl``. ``benchmarks/family_risk.py mark --rows`` reads the
  same file.
* ``table`` writes the page of these Scores. It reads that file only: the same
  file gives the same text.

The family rows learn from other worlds of the family of the cell. Only the
tuning worlds 0-99 are ever built (D-157). A world does not depend on the
task, so every world is built once per cell structure and level and kept in
``OUT/cache/worlds`` as the JSON form of `insbench.world.World`.

Run it as a script: it then sets one numerical thread per process, which makes
two runs on one machine give the same files.
"""

from __future__ import annotations

import os
import sys

if __name__ in ("__main__", "__mp_main__"):
    # One numerical thread per process (and per spawned worker), set before numpy is imported.
    for _name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[_name] = "1"

import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import statistics
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import combinations
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

import insbench
from insbench import Dataset
from insbench.baselines import (
    GammaGLM,
    LightGBMPoisson,
    LightGBMTweedie,
    Null,
    PoissonGAM,
    PoissonGLM,
    PoissonGLMM,
)
from insbench.components import WorldError
from insbench.config import Knobs, resolve_knobs
from insbench.suite import (
    Rules,
    SuiteDefinition,
    TaskSpec,
    finalize_submission,
    get_suite,
    load_part,
    open_task,
    read_submission,
    verify,
    write_predictions,
)
from insbench.suite._build import truth_table
from insbench.suite._manifest import Manifest, read_manifest
from insbench.suite._scoring import cell_score, rounded, task_score
from insbench.suite._submission import (
    AMOUNT_RANGE,
    FREQUENCY_RANGE,
    HEADER_BYTES,
    TARGETS,
    prediction_problems,
)
from insbench.world import World, build_world

FloatArray = npt.NDArray[np.float64]

ROOT: Final = Path(__file__).resolve().parents[2]
FAMILY_RISK: Final = ROOT / "benchmarks" / "family_risk.py"
"""The tool whose functions are the two family rows (spec §14.3.5)."""
RECIPE: Final = 1
"""Raised with any change of this module that changes a prediction (`run_state`)."""
SCHEMA: Final = 1
"""The schema of the files of this runner in OUT."""
AUTHORS: Final = ("The insbench contributors",)
LICENCE: Final = "CC0-1.0"
INPUT_FILES: Final = ("train_policies.csv.gz", "train_claims.csv.gz", "test_policies.csv.gz")
"""The files of a task that a model sees (spec §14.6.1)."""
NOT_CONVERGED: Final = "did not converge"
"""In the warning of every regression of `insbench.baselines` that stopped early."""
CONFIDENCE: Final = 0.95
"""Level of the half-widths of the page (spec §14.4, Resolution)."""
PACKAGES: Final = ("numpy", "scipy", "pandas", "statsmodels", "patsy", "lightgbm")


# --- the rows ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Family:
    """The worlds the family rows learn from; the defaults are those of ``family_risk.py``."""

    prior_worlds: tuple[int, ...] = tuple(range(100))
    dictionary_worlds: tuple[int, ...] = tuple(range(20, 100))


@dataclass(frozen=True)
class Context:
    """What a model of a row may use: the parts of one task, never a label of its test part."""

    spec: TaskSpec
    train: Dataset
    test: Dataset
    family: Family
    cache: Path
    fitted: dict[str, FloatArray] = field(default_factory=dict)
    """The predictions of the targets fitted so far, for a product."""


Predict = Callable[[Context], FloatArray]


@dataclass(frozen=True)
class Entry:
    """One reference row.

    Attributes
    ----------
    method : str
        The method of ``submission.json``.
    models : mapping
        Target -> the model as text and the function that fits and predicts,
        in the order in which they run.
    scope : str
        Which targets the row leaves out, and why.
    family : bool
        Whether the row uses the generator code and other worlds.
    """

    method: str
    models: Mapping[str, tuple[str, Predict]]
    scope: str
    family: bool = False


def _model(make: Callable[[], Any]) -> tuple[str, Predict]:
    """Return a baseline with its library defaults: the text of the call, and fit and predict."""

    def predict(context: Context) -> FloatArray:
        return np.asarray(make().fit(context.train).predict(context.test), dtype=np.float64)

    return repr(make()), predict


def _null(target: str) -> tuple[str, Predict]:
    text, predict = _model(lambda: Null(target=target))
    return text, predict


def _product(context: Context) -> FloatArray:
    """Return the frequency times the severity predictions of the same row."""
    absent = [name for name in ("frequency", "severity") if name not in context.fitted]
    if absent:
        raise ValueError(f"the product needs the {absent[0]} model, which was refused")
    return context.fitted["frequency"] * context.fitted["severity"]


def _family_prior(context: Context) -> FloatArray:
    """Return the zero-data family prior (FR1) from the cached worlds (spec §14.3.5)."""
    module = family_risk()
    names = vars(module)
    built, names["build_world"] = names["build_world"], WorldCache(context.cache)
    try:
        return np.asarray(
            module.family_prior(
                context.train, context.test, knobs_of(context.spec), context.family.prior_worlds
            ),
            dtype=np.float64,
        )
    finally:
        names["build_world"] = built


def _family_dictionary(context: Context) -> FloatArray:
    """Return the pair-conditional dictionary model (FR2; spec §14.3.3, §14.3.5)."""
    module, knobs = family_risk(), knobs_of(context.spec)
    rows = module.prepare_rows(context.train, context.test)
    # An empty dictionary at a level without interactions: the row is then the ridge additive GLM.
    dictionary = module.cached_dictionary(rows, knobs, context.family.dictionary_worlds)
    module._DICTIONARY_CACHE.clear()  # no other task has these rows
    return np.asarray(
        module.family_dictionary(context.train, context.test, knobs, dictionary), dtype=np.float64
    )


@cache
def entries() -> Mapping[str, Entry]:
    """Return the seven reference rows of D-170 by submission id, in the order of the tables."""
    no_severity = "The severity and the pure premium are not covered: insbench has no"
    return MappingProxyType(
        {
            "baseline-null": Entry(
                "Reference: constant of the training part (Null)",
                {target: _null(target) for target in TARGETS},
                "Every target is covered.",
            ),
            "baseline-glm": Entry(
                "Reference: Poisson GLM and gamma GLM, library defaults",
                {
                    "frequency": _model(PoissonGLM),
                    "severity": _model(GammaGLM),
                    "pure_premium": ("the product of the two predictions", _product),
                },
                "Every target is covered.",
            ),
            "baseline-gam": Entry(
                "Reference: Poisson GAM, library defaults",
                {"frequency": _model(PoissonGAM)},
                f"{no_severity} additive model of the claim amounts.",
            ),
            "baseline-lightgbm": Entry(
                "Reference: LightGBM (Poisson and Tweedie), library defaults",
                {
                    "frequency": _model(LightGBMPoisson),
                    "pure_premium": _model(LightGBMTweedie),
                },
                "The severity is not covered: insbench has no boosted model of the amount of a "
                "claim.",
            ),
            "baseline-glmm": Entry(
                "Reference: Poisson GLMM, library defaults",
                {"frequency": _model(PoissonGLMM)},
                f"{no_severity} mixed model of the claim amounts.",
            ),
            "family-prior": Entry(
                "Reference: zero-data family prior (FR1), uses the generator",
                {"frequency": ("the family prior FR1", _family_prior)},
                "The severity and the pure premium are not covered: FR1 is defined for the claim "
                "frequency only.",
                family=True,
            ),
            "family-dictionary": Entry(
                "Reference: pair-conditional dictionary (FR2), uses the generator",
                {"frequency": ("the dictionary model FR2", _family_dictionary)},
                "The severity and the pure premium are not covered: FR2 is defined for the claim "
                "frequency only.",
                family=True,
            ),
        }
    )


def declarations(name: str) -> dict[str, bool | Sequence[str]]:
    """Return the six declarations of a row (spec §14.8.4).

    Fitting the classes of `insbench.baselines` as published is not a use of
    the generator code. The family rows use it, and learn from the worlds 0-99;
    no row reads a truth value or a card of an open task.
    """
    family = entries()[name].family
    return {
        "uses_generator_code": family,
        "uses_other_worlds": family,
        "uses_open_truth": False,
        "uses_external_data": False,
        "per_task_manual_tuning": False,
        "derived_from": [],
    }


def _span(worlds: Sequence[int]) -> str:
    ordered = sorted(worlds)
    if ordered == list(range(ordered[0], ordered[-1] + 1)) and len(ordered) > 1:
        return f"{ordered[0]}-{ordered[-1]}"
    return ", ".join(map(str, ordered))


def settings_text(name: str, family: Family) -> str:
    """Return the settings of a row in one sentence, from the library and not from a copy."""
    if name == "baseline-lightgbm":
        text = ", ".join(f"{k} {v}" for k, v in LightGBMPoisson().hyperparameters.items())
        return f"Both boosters: {text}."
    if name == "baseline-gam":
        return f"At most {PoissonGAM().n_knots} interior knots per numeric feature."
    if name == "family-prior":
        return (
            "The geometric mean of the true frequencies of the worlds dgp_seed "
            f"{_span(family.prior_worlds)} at the knobs of the cell, balanced on the training "
            "claims."
        )
    if name == "family-dictionary":
        return (
            f"A ridge Poisson model with {family_risk().K_DIR} directions per feature pair learned "
            "from the worlds "
            f"dgp_seed {_span(family.dictionary_worlds)}; the pairs are chosen on the training "
            "claims."
        )
    return "The models have no tuned setting."


def description(
    name: str, family: Family, versions: Mapping[str, str], refused: Sequence[str] = ()
) -> str:
    """Return the ``description`` of ``submission.json``: models, settings, scope, versions."""
    entry = entries()[name]
    models = "; ".join(
        f"{target.replace('_', ' ')}: {text}" for target, (text, _) in entry.models.items()
    )
    used = ["insbench", "numpy", "scipy"]
    if name in ("baseline-glm", "baseline-gam"):
        used.append("statsmodels")
    if name == "baseline-lightgbm":
        used = ["insbench", "numpy", "lightgbm"]
    parts = [
        f"{models[0].upper()}{models[1:]}. Fitted on the training part of each task.",
        settings_text(name, family),
        entry.scope,
        f"Versions: {', '.join(f'{package} {versions[package]}' for package in used)}.",
    ]
    if refused:
        shown = ", ".join(refused[:5]) + (", ..." if len(refused) > 5 else "")
        parts.append(f"The constant of Null where the fit was refused: {shown}.")
    return " ".join(parts)


# --- the family rows: benchmarks/family_risk.py and the cache of worlds -----------------------


@cache
def family_risk() -> ModuleType:
    """Load ``benchmarks/family_risk.py`` (`benchmarks` is not a package; spec §14.3.5)."""
    spec = importlib.util.spec_from_file_location("insbench_family_risk", FAMILY_RISK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {FAMILY_RISK}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def knobs_of(spec: TaskSpec) -> Knobs:
    """Return the resolved knobs of the cell of a task."""
    return resolve_knobs(spec.level, dict(spec.overrides))


class WorldCache:
    """`insbench.world.build_world` for the tuning worlds, with every world kept as a file.

    A world is written as its JSON form (`World.to_dict`), from which
    `World.from_dict` rebuilds the same truth bit for bit. A world that cannot
    be built is kept as its `WorldError`. Any `dgp_seed` outside 0-99 is refused.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def path(self, knobs: Knobs, dgp_seed: int) -> Path:
        """Return the file of a world."""
        text = json.dumps(knobs.to_dict(), sort_keys=True)
        return self.directory / hashlib.sha256(text.encode()).hexdigest()[:16] / f"{dgp_seed}.json"

    def __call__(self, knobs: Knobs, dgp_seed: int) -> World:
        """Return the world, from its file if there is one."""
        family_risk().check_tuning_worlds("the family rows", [dgp_seed])
        path = self.path(knobs, dgp_seed)
        document = read_json(path)
        if document is None:  # missing, or damaged
            try:
                document = {"world": build_world(knobs, dgp_seed).to_dict()}
            except WorldError as error:
                document = {"error": str(error)}
            write_json(path, document)
        if "error" in document:
            raise WorldError(document["error"])
        return World.from_dict(document["world"])


class WorldJob(NamedTuple):
    """One world to build for the family prior."""

    level: int
    dgp_seed: int
    overrides: tuple[tuple[str, Any], ...]
    cache: Path


def build_job(job: WorldJob) -> bool:
    """Build one world into the cache; return whether it exists (False: `WorldError`)."""
    try:
        WorldCache(job.cache)(resolve_knobs(job.level, dict(job.overrides)), job.dgp_seed)
    except WorldError:
        return False
    return True


# --- files of OUT -----------------------------------------------------------------------------


def write_json(path: Path, document: Mapping[str, Any]) -> None:
    """Write a JSON file through a temporary one, creating its directory."""
    write_text(path, json.dumps(document, indent=1, ensure_ascii=True, allow_nan=False) + "\n")


def write_text(path: Path, text: str) -> None:
    """Write a text file through a temporary one, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object, or None if the file is missing or not one."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def sha256_file(path: Path) -> str | None:
    """Return the SHA-256 of a file, or None if it is missing."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def folder_of(out: Path, name: str) -> Path:
    """Return the submission directory of a row."""
    return out / "submissions" / name


def data_key(spec: TaskSpec, manifest: Manifest) -> str:
    """Return a digest of the data of a task that a model sees, from the manifest.

    The seeds or the descriptor of the task, and the exact column digests of its
    three input files. The digests of float columns are left out: their sums can
    differ in the last bits between two builds of the same data.
    """
    columns = [
        [name, column["name"], column["digest"]["sha256"]]
        for name in INPUT_FILES
        for column in manifest.file(f"{spec.task}/{name}")["columns"]
        if column["digest"]["kind"] == "exact"
    ]
    seeds = [spec.dgp_seed, spec.seed, spec.descriptor_sha256]
    return hashlib.sha256(json.dumps([seeds, columns]).encode()).hexdigest()


def record_path(out: Path, name: str, task: str) -> Path:
    """Return the file that says how the predictions of a row for a task were made."""
    return out / "records" / name / f"{task}.json"


def code_digest() -> str:
    """Return a digest of the code that decides the predictions, besides this module.

    Every Python file of insbench and ``benchmarks/family_risk.py``.
    """
    package = Path(insbench.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in [*sorted(package.rglob("*.py")), FAMILY_RISK]:
        name = path.relative_to(package).as_posix() if path != FAMILY_RISK else path.name
        digest.update(f"{name} {sha256_file(path)}\n".encode())
    return digest.hexdigest()


def run_state(suite: str, family: Family) -> dict[str, Any]:
    """Return what every prediction of an output directory has in common (``run.json``)."""
    versions = {"insbench": insbench.__version__, "python": platform.python_version()}
    versions |= {name: importlib.metadata.version(name) for name in PACKAGES}
    return {
        "schema": SCHEMA,
        "suite": suite,
        "recipe": RECIPE,
        "code": code_digest(),
        "versions": versions,
        "platform": f"{platform.system()} {platform.machine()}",
        "family": {
            "prior_worlds": list(family.prior_worlds),
            "dictionary_worlds": list(family.dictionary_worlds),
        },
    }


def bind(out: Path, state: Mapping[str, Any]) -> None:
    """Tie OUT to one suite, one state of the code and one environment.

    Raises
    ------
    ValueError
        If OUT was started with another one: its files must not be mixed.
    """
    path = out / "run.json"
    if not path.exists():
        write_json(path, state)
        return
    found = read_json(path) or {}
    differs = [key for key in state if found.get(key) != state[key]]
    if differs:
        raise ValueError(
            f"{out} was started with another {', '.join(differs)}; use a new directory, so that "
            "its predictions are all of one kind"
        )


def family_of(state: Mapping[str, Any]) -> Family:
    """Return the family worlds of a ``run.json`` or of the line ``run``."""
    return Family(*(tuple(state["family"][key]) for key in ("prior_worlds", "dictionary_worlds")))


def read_run(out: Path) -> dict[str, Any]:
    """Read ``run.json``.

    Raises
    ------
    ValueError
        If there is none.
    """
    state = read_json(out / "run.json")
    if state is None:
        raise ValueError(f"{out} holds no run (no run.json); start with the command fit")
    return state


# --- fit --------------------------------------------------------------------------------------


class FitJob(NamedTuple):
    """The rows to fit on one task."""

    task: str
    entries: tuple[str, ...]
    suite: str
    suite_dir: Path | None
    out: Path
    family: Family
    null_for_refused: bool


def read_parts(spec: TaskSpec, suite_dir: Path | None) -> tuple[Dataset, Dataset]:
    """Return the training part and the test part without its labels.

    From the published files of `suite_dir`, or without it from the public
    interface (open tasks only).
    """
    if suite_dir is not None:
        train, test = (load_part(suite_dir, spec.task, part) for part in ("train", "test"))
    else:
        task = open_task(spec.task, suite=spec.suite)
        train, test = task.split(spec.split_kind, float(spec.test_size))
    return train, replace(test, claim_count=None, claims=None)


def done(out: Path, name: str, task: str, data: str) -> bool:
    """Whether the predictions of a row exist as their record says, for the data `data_key`."""
    record = read_json(record_path(out, name, task))
    if record is None or record.get("schema") != SCHEMA or record.get("data") != data:
        return False
    files = record["files"]
    names = {f"{task}.{target}.npy" for target in entries()[name].models}
    return set(files) == names and all(
        sha256_file(folder_of(out, name) / file) == made["sha256"] for file, made in files.items()
    )


def _in_range(values: FloatArray, target: str) -> tuple[FloatArray, int]:
    """Clip predictions to the range of the format (spec §14.7.1); return them and how many."""
    if not np.isfinite(values).all():
        raise ValueError("the model predicts NaN or infinite values")
    low, high = FREQUENCY_RANGE if target == "frequency" else AMOUNT_RANGE
    clipped = np.clip(values, low, high)
    return clipped, int(np.count_nonzero(clipped != values))


def troubles(record: Mapping[str, Any]) -> list[str]:
    """Return one line per file of a record that is not a plain fit (`trouble`)."""
    found = {file: trouble(how) for file, how in record["files"].items()}
    return [f"{record['entry']}, {file}: {text}" for file, text in found.items() if text]


def trouble(how: Mapping[str, Any]) -> str:
    """Say that a fit was refused, did not converge or was clipped; empty for a plain fit."""
    if how.get("refused"):
        return f"refused, the constant of Null instead: {how['refused']}"
    parts = [] if how.get("converged", True) else [NOT_CONVERGED]
    if how.get("clipped"):
        parts.append(f"{how['clipped']} predictions clipped to the range of the format")
    return "; ".join(parts)


def fit_entry(job: FitJob, name: str, context: Context, load_seconds: float) -> dict[str, Any]:
    """Fit one row on one task, write its prediction files and its record."""
    spec, files = context.spec, {}
    for target, (_, predict) in entries()[name].models.items():
        wall, cpu, refused = time.perf_counter(), time.process_time(), None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                values, clipped = _in_range(predict(context), target)
            except (ValueError, RuntimeError) as error:  # a refused fit, not a fault of the runner
                refused = f"{type(error).__name__}: {error}"
                if not job.null_for_refused:
                    raise RuntimeError(f"{name}, {target}: {refused}") from error
                values, clipped = _in_range(_null(target)[1](context), target)
            else:
                context.fitted[target] = values
        path = write_predictions(
            folder_of(job.out, name),
            spec,
            target,
            policy_id=context.test.policy_id,
            prediction=values,
            suite_dir=job.suite_dir,
        )
        files[path.name] = {
            "sha256": sha256_file(path),
            "seconds": round(time.perf_counter() - wall, 3),
            "cpu_seconds": round(time.process_time() - cpu, 3),
            "clipped": clipped,
            "refused": refused,
            "converged": not any(NOT_CONVERGED in str(w.message) for w in caught),
            "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
        }
    record = {
        "schema": SCHEMA,
        "entry": name,
        "task": spec.task,
        "data": data_key(spec, read_manifest(job.suite, root=job.suite_dir)),
        "source": "open_task" if job.suite_dir is None else "files",
        "load_seconds": round(load_seconds, 3),
        "peak_rss_mb": family_risk().peak_rss_mb(),
        "files": files,
    }
    write_json(record_path(job.out, name, spec.task), record)
    return record


def fit_job(job: FitJob) -> list[dict[str, Any]]:
    """Fit the rows of one job on its task; a row that fails does not stop the others.

    Raises
    ------
    RuntimeError
        Naming the rows that failed, after the others are written.
    """
    spec = get_suite(job.suite).task(job.task)
    start = time.perf_counter()
    train, test = read_parts(spec, job.suite_dir)
    load_seconds = time.perf_counter() - start
    records, failures = [], []
    for name in job.entries:
        context = Context(spec, train, test, job.family, job.out / "cache" / "worlds")
        try:
            records.append(fit_entry(job, name, context, load_seconds))
        except Exception as error:  # also those of the libraries, such as LightGBMError
            text = str(error)
            named = text.startswith(f"{name}, ")
            failures.append(text if named else f"{name}: {type(error).__name__}: {text}")
        del context
        gc.collect()
    if failures:
        raise RuntimeError("; ".join(failures))
    return records


def select_tasks(
    definition: SuiteDefinition, suite_dir: Path | None, labels: Sequence[str] | None
) -> tuple[TaskSpec, ...]:
    """Return the tasks to fit, in definition order.

    `labels`, or by default every task with a folder in `suite_dir`, or every
    open task without one.

    Raises
    ------
    ValueError
        If a label is unknown, a hidden task is asked for without files, or
        nothing is left.
    """
    if labels is not None:
        wanted = {definition.task(label).task for label in labels}
        hidden = [
            spec.task
            for spec in definition.tasks
            if spec.task in wanted and spec.visibility == "hidden"
        ]
        if hidden and suite_dir is None:
            raise ValueError(f"task {hidden[0]} is hidden: it needs the files of --suite-dir")
        return tuple(spec for spec in definition.tasks if spec.task in wanted)
    if suite_dir is None:
        return definition.select(visibility="open")
    found = tuple(s for s in definition.tasks if (suite_dir / s.task / "task.json").is_file())
    if not found:
        raise ValueError(f"{suite_dir} holds no task folder of {definition.suite}")
    return found


def chosen_rows(names: Sequence[str] | None) -> tuple[str, ...]:
    """Return the rows asked for, all by default, in the order of `entries`.

    Raises
    ------
    ValueError
        If a name is not a row.
    """
    unknown = sorted(set(names or ()) - set(entries()))
    if unknown:
        raise ValueError(f"unknown row {unknown[0]!r}; the rows are {', '.join(entries())}")
    return tuple(name for name in entries() if names is None or name in names)


def fit(
    out: Path,
    *,
    suite: str,
    suite_dir: Path | None = None,
    tasks: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
    workers: int = 1,
    null_for_refused: bool = False,
    family: Family | None = None,
) -> list[dict[str, Any]]:
    """Fit the rows that are missing and return their records (command ``fit``).

    Raises
    ------
    ValueError
        If an argument is wrong, OUT belongs to another run, the files of
        `suite_dir` differ from the manifest, or a family world is not a tuning
        world (0-99).
    RuntimeError
        If a job failed; the others are kept, and the same command computes
        only what is missing.
    """
    family = Family() if family is None else family
    module, definition = family_risk(), get_suite(suite)
    chosen = chosen_rows(names)
    for worlds in (family.prior_worlds, family.dictionary_worlds):
        module.check_tuning_worlds("the family rows", worlds)
    specs = select_tasks(definition, suite_dir, tasks)
    manifest = read_manifest(suite, root=suite_dir)
    keys = {spec.task: data_key(spec, manifest) for spec in specs}
    bind(out, run_state(suite, family))
    jobs = []
    for spec in specs:
        missing = tuple(name for name in chosen if not done(out, name, spec.task, keys[spec.task]))
        if missing:
            jobs.append(FitJob(spec.task, missing, suite, suite_dir, out, family, null_for_refused))
    if not jobs:
        return []
    if suite_dir is not None:
        problems = verify(suite_dir, suite=suite, tasks=[job.task for job in jobs], mode="files")
        if problems:
            more = "" if len(problems) == 1 else f" (and {len(problems) - 1} more)"
            raise ValueError(
                f"the files of {suite_dir} are not those of {suite}: {problems[0]}{more}"
            )
    worlds_needed: dict[WorldJob, None] = {}
    for job in jobs:
        if "family-prior" in job.entries:
            spec = definition.task(job.task)
            for w in family.prior_worlds:
                store = WorldCache(out / "cache" / "worlds")
                if not store.path(knobs_of(spec), w).is_file():
                    overrides = tuple(sorted(spec.overrides.items()))
                    worlds_needed[WorldJob(spec.level, w, overrides, store.directory)] = None
    if worlds_needed:
        print(f"building {len(worlds_needed)} worlds of the families", flush=True)
        for _ in module.run_jobs(build_job, list(worlds_needed), workers):
            pass
    records = []
    for job, made in module.run_jobs(fit_job, jobs, workers):
        records.extend(made)
        print(f"{job.task} ok ({', '.join(job.entries)})", flush=True)
        for line in (line for record in made for line in troubles(record)):
            print(f"note: {line}", file=sys.stderr, flush=True)
    return records


def cost_table(out: Path, definition: SuiteDefinition) -> str:
    """Return the run time and memory of every record of OUT, by cell and row, as Markdown.

    Wall and CPU seconds of fit and predict, and the largest peak resident set
    of the process that made the predictions, everything it did before included.
    """
    lines = [
        "| Cell | Entry | Tasks | Wall, s per task | CPU, s per task | Peak RSS so far, MB |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cell in definition.cells:
        labels = [spec.task for spec in definition.select(cell=cell)]
        for name in entries():
            found = [read_json(record_path(out, name, label)) for label in labels]
            records = [record for record in found if record is not None]
            if not records:
                continue
            totals = {
                key: statistics.fmean(
                    sum(file[key] for file in record["files"].values()) for record in records
                )
                for key in ("seconds", "cpu_seconds")
            }
            peaks = [record["peak_rss_mb"] for record in records if record["peak_rss_mb"]]
            peak = f"{max(peaks):.0f}" if peaks else "—"
            lines.append(
                f"| {cell} | {name} | {len(records)} | {totals['seconds']:.1f} | "
                f"{totals['cpu_seconds']:.1f} | {peak} |"
            )
    return "\n".join(lines)


# --- finalize ---------------------------------------------------------------------------------


def _made_files(
    out: Path, name: str, definition: SuiteDefinition, manifest: Manifest
) -> dict[str, dict[str, Any]]:
    """Return the prediction files of a row with their records, checked against each other."""
    made: dict[str, dict[str, Any]] = {}
    for spec in definition.tasks:
        if record_path(out, name, spec.task).exists():
            if not done(out, name, spec.task, data_key(spec, manifest)):
                raise ValueError(
                    f"{name}, {spec.task}: the files are not those of the record, or the data of "
                    "the task have changed; fit again"
                )
            made |= (read_json(record_path(out, name, spec.task)) or {})["files"]
    if not made:
        raise ValueError(f"{name}: no predictions; run fit, or name the rows with --entries")
    present = {path.name for path in folder_of(out, name).glob("*.npy")}
    if present != set(made):
        raise ValueError(f"{name}: the prediction files and the records differ; run fit again")
    return made


def finalize(
    out: Path,
    *,
    names: Sequence[str] | None = None,
    suite_dir: Path | None = None,
    code_url: str | None = None,
) -> list[Path]:
    """Write and validate ``submission.json`` of the rows (command ``finalize``).

    `finalize_submission` accepts the tracks of participants only, so the file
    is first written with track ``open``, then with ``reference``, and
    validated as in the mode ``reference`` of the leaderboard.

    Raises
    ------
    ValueError
        If the manifest has no hidden tasks, files are missing or a row is not
        a valid submission (`SubmissionError`).
    """
    state = read_run(out)
    suite, versions = str(state["suite"]), state["versions"]
    family = family_of(state)
    definition, manifest = get_suite(suite), read_manifest(suite, root=suite_dir)
    if manifest.status == "open-only":
        raise ValueError(
            f"the manifest of {suite} is open-only, and a submission needs a complete hidden cell "
            "(E308): fetch the hidden files and pass --suite-dir"
        )
    chosen = chosen_rows(names)
    # Every row is checked before any submission.json is written.
    checked = {name: _made_files(out, name, definition, manifest) for name in chosen}
    paths = []
    for name, made in checked.items():
        folder = folder_of(out, name)
        for stale in folder.glob(".*.tmp"):  # left behind by a process that was killed
            stale.unlink()
        refused = sorted(file[: -len(".npy")] for file, how in made.items() if how["refused"])
        path = finalize_submission(
            folder,
            suite=suite,
            submission_id=name,
            method=entries()[name].method,
            authors=AUTHORS,
            track="open",
            declarations=declarations(name),
            licence=LICENCE,
            description=description(name, family, versions, refused),
            code_url=code_url,
            suite_dir=suite_dir,
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        document["track"] = "reference"
        write_text(path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        read_submission(folder, manifest, allow_reference=True)
        fitted = {file.partition(".")[0] for file in made}
        absent = {(s.cell, s.visibility): None for s in definition.tasks if s.task not in fitted}
        if absent:
            shown = ", ".join(f"{cell} ({visibility})" for cell, visibility in absent)
            print(f"note: {name} has no predictions for {shown}", file=sys.stderr, flush=True)
        paths.append(path)
    return paths


# --- score ------------------------------------------------------------------------------------


class ScoreJob(NamedTuple):
    """One open task to score."""

    task: str
    suite: str
    suite_dir: Path | None
    out: Path


def _files_of(out: Path, task: str, data: str) -> dict[str, dict[str, str]]:
    """Return the prediction files of a task that are done: row -> target -> SHA-256."""
    found: dict[str, dict[str, str]] = {}
    for name, entry in entries().items():
        if done(out, name, task, data):
            files = (read_json(record_path(out, name, task)) or {})["files"]
            found[name] = {t: files[f"{task}.{t}.npy"]["sha256"] for t in entry.models}
    return found


def score_job(job: ScoreJob) -> dict[str, Any]:
    """Score every prediction of one open task and compute its class ceilings.

    The truth passes the truth gate (D-162) before it is used, and the Score
    is that of the leaderboard (`insbench.suite._scoring.task_score`).
    """
    definition = get_suite(job.suite)
    spec, manifest = definition.task(job.task), read_manifest(job.suite, root=job.suite_dir)
    table = truth_table(spec, manifest)
    power = Rules().pure_premium_power
    data = data_key(spec, manifest)
    files = _files_of(job.out, job.task, data)
    scores: dict[str, dict[str, float]] = {}
    for name, targets in files.items():
        for target in targets:
            file = folder_of(job.out, name) / f"{job.task}.{target}.npy"
            content = file.read_bytes()
            problems = prediction_problems(file.name, content, len(table.policy_id), target)
            if problems:
                raise ValueError(f"{name}: {problems[0].message}")
            values = np.frombuffer(content, dtype="<f4", offset=HEADER_BYTES).astype(np.float64)
            scores.setdefault(name, {})[target] = task_score(values, table, target, power=power)
    task = open_task(job.task, suite=job.suite)
    _, test = task.split(spec.split_kind, float(spec.test_size))
    ceilings = task.ceilings(on=test)
    document = {
        "schema": SCHEMA,
        "task": job.task,
        "data": data,
        "files": files,
        "scores": scores,
        "ceilings": {"linear": ceilings.linear, "additive": ceilings.additive},
    }
    write_json(job.out / "scores" / f"{job.task}.json", document)
    return document


def score(out: Path, *, suite_dir: Path | None = None, workers: int = 1) -> Path:
    """Score the open tasks and write ``open_scores.jsonl`` (command ``score``).

    A task whose prediction files have not changed is not scored again.

    Returns
    -------
    Path
        The file: one line ``run`` (suite, cells, versions), one line
        ``ceilings`` per open task and one line ``score`` per row, open task and
        target, in the order of the definition. `benchmarks/family_risk.py
        mark --rows` reads the lines with target ``frequency``.

    Raises
    ------
    ValueError
        If no open task has a prediction for its present data, or the code or
        the environment is not that of the predictions.
    RuntimeError
        If a task could not be scored.
    """
    state = read_run(out)
    bind(out, run_state(str(state["suite"]), family_of(state)))
    definition = get_suite(str(state["suite"]))
    manifest = read_manifest(definition.suite, root=suite_dir)
    current = {}
    for spec in definition.select(visibility="open"):
        data = data_key(spec, manifest)
        files = _files_of(out, spec.task, data)
        if files:
            current[spec.task] = {"data": data, "files": files}
    if not current:
        raise ValueError(f"{out} holds no prediction of an open task")
    stored = {label: read_json(out / "scores" / f"{label}.json") for label in current}
    jobs = [
        ScoreJob(label, definition.suite, suite_dir, out)
        for label, document in stored.items()
        if document is None or any(document.get(k) != v for k, v in current[label].items())
    ]
    for job, document in family_risk().run_jobs(score_job, jobs, workers):
        stored[job.task] = document
        print(f"{job.task} scored", flush=True)
    cells = []
    for cell in definition.cells:
        members = definition.select(cell=cell)
        hidden = sum(spec.visibility == "hidden" for spec in members)
        cells.append(
            {
                "cell": cell,
                "level": members[0].level,
                "split": members[0].split_kind,
                "overrides": dict(members[0].overrides),
                "open": [spec.task for spec in members if spec.visibility == "open"],
                "n_hidden": hidden,
            }
        )
    kept = ("suite", "code", "versions", "platform", "family")
    lines: list[dict[str, Any]] = [
        {"kind": "run", "schema": SCHEMA, **{key: state[key] for key in kept}}
        | {"n_policies": definition.n_policies, "cells": cells}
    ]
    for label in current:
        document = stored[label] or {}
        lines.append(
            {"kind": "ceilings", "target": "ceilings", "task": label} | document["ceilings"]
        )
        for name in document["scores"]:
            made = (read_json(record_path(out, name, label)) or {"files": {}})["files"]
            for target, value in document["scores"][name].items():
                how = made[f"{label}.{target}.npy"]
                lines.append(
                    {"kind": "score", "row": name, "task": label, "target": target, "score": value}
                    | {key: how[key] for key in ("refused", "converged", "clipped")}
                )
    path = out / "open_scores.jsonl"
    write_text(path, "".join(json.dumps(line, allow_nan=False) + "\n" for line in lines))
    return path


# --- the page ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Results:
    """The content of ``open_scores.jsonl``."""

    run: Mapping[str, Any]
    ceilings: Mapping[str, Mapping[str, float]]
    scores: Mapping[str, Mapping[str, Mapping[str, float]]]
    """Target -> row -> task -> Score."""
    refused: tuple[tuple[str, str, str, str], ...]
    """Row, task, target and message of every refused fit."""
    doubtful: tuple[tuple[str, str, str, str], ...]
    """The same of every fit that did not converge or was clipped (`trouble`)."""
    lines: tuple[Mapping[str, Any], ...]


def read_results(path: Path) -> Results:
    """Read ``open_scores.jsonl``.

    Raises
    ------
    ValueError
        If it is not a file of the command ``score``.
    """
    lines = tuple(family_risk().read_lines(path))
    runs = [line for line in lines if line.get("kind") == "run"]
    if len(runs) != 1 or runs[0].get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a file of the command score")
    scores: dict[str, dict[str, dict[str, float]]] = {target: {} for target in TARGETS}
    refused, doubtful = [], []
    for line in lines:
        if line["kind"] == "score":
            row, task, target = line["row"], line["task"], line["target"]
            scores[target].setdefault(row, {})[task] = float(line["score"])
            if line["refused"] is not None:
                refused.append((row, task, target, line["refused"]))
            elif trouble(line):
                doubtful.append((row, task, target, trouble(line)))
    ceilings = {
        line["task"]: {"linear": line["linear"], "additive": line["additive"]}
        for line in lines
        if line["kind"] == "ceilings"
    }
    return Results(runs[0], ceilings, scores, tuple(refused), tuple(doubtful), lines)


def missing_scores(results: Results) -> list[str]:
    """Return what the page of the whole suite needs and the file lacks."""
    out = []
    for cell in results.run["cells"]:
        for label in cell["open"]:
            if label not in results.ceilings:
                out.append(f"ceilings {label}")
            for name, entry in entries().items():
                for target in entry.models:
                    if label not in results.scores[target].get(name, {}):
                        out.append(f"{name} {label} {target}")
    return out


def _number(value: float, digits: int = 4, *, sign: bool = False) -> str:
    text = f"{rounded(value, digits):{'+' if sign else ''}.{digits}f}"
    return text.replace("-", "\N{MINUS SIGN}")


def _markdown(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def _complete(values: Mapping[str, float] | None, labels: Sequence[str]) -> list[float] | None:
    """Return the values of the open tasks of a cell, or None if one is missing."""
    if not labels or values is None or any(label not in values for label in labels):
        return None
    return [values[label] for label in labels]


def _spread(values: Sequence[float]) -> str:
    """Return mean ± sd over worlds; the mean alone for one world."""
    mean = _number(statistics.fmean(values))
    return f"{mean} ± {_number(statistics.stdev(values))}" if len(values) > 1 else mean


def _cell_mean(values: Sequence[float], labels: Sequence[str]) -> str:
    """Return the published mean ± sd of a cell, and how many worlds were floored."""
    cell = cell_score(values, labels, part="open")
    text = _number(cell.mean) + (f" ± {_number(cell.sd)}" if len(values) > 1 else "")
    return text + (f" ({cell.n_floored}*)" if cell.n_floored else "")


def half_width(sd: float, worlds: int) -> float:
    """Return the 95 % half-width of a mean paired difference over `worlds` worlds (spec §14.4)."""
    quantile = float(special.stdtrit(worlds - 1, 0.5 + CONFIDENCE / 2.0))
    return quantile * sd / math.sqrt(worlds)


def _target_section(results: Results, target: str) -> list[str]:
    """Return the tables of one target: means, paired differences, half-widths, worlds."""
    cells = results.run["cells"]
    names = [name for name in entries() if results.scores[target].get(name)]
    labels = [cell["cell"] for cell in cells]
    title = target.replace("_", " ").capitalize()
    text = [
        f"## {title}",
        "",
        f"Mean ± standard deviation of the {target.replace('_', ' ')} Score ",
    ]
    text[-1] += "over the open worlds of a cell."
    if any(value < 0.0 for name in names for value in results.scores[target][name].values()):
        text[-1] += (
            " A Score below 0 counts as 0 in the mean, as on the leaderboard; (n*) says in how "
            "many worlds that happened."
        )
    text.append("")
    rows = []
    for name in names:
        row = [f"`{name}`"]
        for cell in cells:
            values = _complete(results.scores[target][name], cell["open"])
            row.append("—" if values is None else _cell_mean(values, cell["open"]))
        rows.append(row)
    if target == "frequency":
        for kind in ("linear", "additive"):
            row = [f"*{kind} ceiling*"]
            for cell in cells:
                values = _complete(
                    {task: both[kind] for task, both in results.ceilings.items()}, cell["open"]
                )
                row.append("—" if values is None else _spread(values))
            rows.append(row)
    text += _markdown(["Entry", *labels], rows)

    pairs = list(combinations(names, 2))
    differences: dict[tuple[str, str], list[list[float] | None]] = {}
    for a, b in pairs:
        differences[a, b] = []
        for cell in cells:
            first = _complete(results.scores[target][a], cell["open"])
            second = _complete(results.scores[target][b], cell["open"])
            differences[a, b].append(
                None
                if first is None or second is None
                else [x - y for x, y in zip(first, second, strict=True)]
            )
    if pairs:
        text += [
            f"### Paired differences, {title.lower()}",
            "",
            "Mean ± standard deviation over the open worlds of the difference first minus second "
            "of the task Scores (not floored).",
            "",
        ]
        rows = [
            [f"`{a}` \N{MINUS SIGN} `{b}`"]
            + [
                "—"
                if d is None
                else _number(statistics.fmean(d), sign=True)
                + (f" ± {_number(statistics.stdev(d))}" if len(d) > 1 else "")
                for d in differences[a, b]
            ]
            for a, b in pairs
        ]
        text += _markdown(["Pair", *labels], rows)
    if pairs and any(len(c["open"]) > 1 and c["n_hidden"] > 1 for c in cells):
        text += [
            f"### Resolution, {title.lower()}",
            "",
            "Half-width of the 95 % interval of the mean paired difference over the hidden worlds "
            "of a cell, from the standard deviations above.",
            "",
        ]
        rows = []
        for a, b in pairs:
            row = [f"`{a}` \N{MINUS SIGN} `{b}`"]
            for cell, d in zip(cells, differences[a, b], strict=True):
                usable = d is not None and len(d) > 1 and cell["n_hidden"] > 1
                row.append(
                    _number(half_width(statistics.stdev(d or []), cell["n_hidden"]))
                    if usable
                    else "—"
                )
            rows.append(row)
        text += _markdown(["Pair", *labels], rows)

    text += [f"### Every world, {title.lower()}", ""]
    for cell in cells:
        if not any(set(cell["open"]) & set(results.scores[target][name]) for name in names):
            continue
        rows = []
        for name in names:
            found = results.scores[target][name]
            rows.append(
                [f"`{name}`"] + [_number(found[t]) if t in found else "—" for t in cell["open"]]
            )
        if target == "frequency":
            for kind in ("linear", "additive"):
                rows.append(
                    [f"*{kind} ceiling*"]
                    + [
                        _number(results.ceilings[t][kind]) if t in results.ceilings else "—"
                        for t in cell["open"]
                    ]
                )
        text += _markdown([cell["cell"], *(t.rpartition("-")[2] for t in cell["open"])], rows)
    return text


def _family_section(results: Results) -> list[str]:
    """Return the criterion W4 (rule R-FR2 of D-173) per cell, with ``family_risk.py``."""
    module = family_risk()
    by_cell = module.cell_rows(line for line in results.lines if line["kind"] == "score")
    limit = f"{_number(module.FR2_LIMIT, 2)}"
    text = [
        "## What reading the generator buys (W4)",
        "",
        "FR2 is the mean of max(Score, 0) of `family-dictionary` minus the largest such mean among "
        "the fitted baselines of the cell (`baseline-glm`, `baseline-gam`, `baseline-lightgbm`, "
        "and `baseline-glmm` at levels 3 and 4). The rule R-FR2 holds when FR2 is at most "
        f"{limit}, on {module.OPEN_TASKS} open worlds; where it fails, the cell carries the mark "
        "`family-informative`. The mark also depends on the rule R-FR1, which this page does not "
        "decide.",
        "",
    ]
    rows = []
    for cell in results.run["cells"]:
        label, level = cell["cell"], cell["level"]
        found = by_cell.get(label, {})
        complete = not module.missing_rows(label, level, found)
        mean, reference, fr2 = module.fr2_of_cell(level, found)
        verdict = ("holds" if fr2 <= module.FR2_LIMIT else "fails") if complete else "not judged"
        rows.append(
            [label]
            + ["—" if math.isnan(x) else _number(x) for x in (mean, reference)]
            + ["—" if math.isnan(fr2) else _number(fr2, sign=True), verdict]
        )
    header = ["Cell", "`family-dictionary`", "Best baseline", "FR2", "R-FR2"]
    return [*text, *_markdown(header, rows)]


def page(results: Results) -> str:
    """Return the page of the open Scores as Markdown; the same results give the same text."""
    run = results.run
    suite, versions, cells = run["suite"], run["versions"], run["cells"]
    counts = sorted({len(cell["open"]) for cell in cells})
    worlds = " or ".join(map(str, counts))
    family = family_of(run)
    used = ", ".join(f"{name} {versions[name]}" for name in ("insbench", *PACKAGES))
    text = [
        "<!-- Generated by `python -m leaderboard.baselines.run table`; do not edit. -->",
        "",
        f"# Baseline results on the open tasks of {suite}",
        "",
        f"The Scores of the reference entries of the leaderboard on the open tasks of `{suite}` "
        f"({len(cells)} cells, {worlds} open world{'s' if counts != [1] else ''} each, "
        f"{run['n_policies']:,} policies per task). Score 1 is the oracle, 0 the best constant. "
        "Every entry is fitted on the published training part of a task and predicts its test "
        "part. The Scores of the hidden tasks come from the leaderboard only.",
        "",
        "Baseline Scores are results, not part of the stability contract: they depend on the "
        f"versions of the libraries. These were computed with {used}, Python {versions['python']} "
        f"on {run['platform']}.",
        "",
        "To reproduce it, from a checkout of the repository with the extra `baselines` installed:",
        "",
        "```bash",
        f"python -m leaderboard.baselines.run fit OUT --suite {suite}",
        "python -m leaderboard.baselines.run score OUT",
        "python -m leaderboard.baselines.run table OUT --page PAGE.md",
        "```",
        "",
        "## Entries",
        "",
    ]
    rows = []
    for name, entry in entries().items():
        models = [entry.models[t][0] if t in entry.models else "—" for t in TARGETS]
        cited = [f"`{m}`" if m.endswith(")") else m for m in models]
        told = [key for key, value in declarations(name).items() if value is True]
        rows.append([f"`{name}`", *cited, ", ".join(f"`{key}`" for key in told) or "none"])
    text += _markdown(["Entry", "Frequency", "Severity", "Pure premium", "Declared true"], rows)
    text += [
        "Every model has the library defaults, also for the columns it reads: at levels 3 and 4 "
        "`baseline-glm` and `baseline-gam` fit one coefficient per vehicle model and postcode, "
        "and at levels 0 to 2 `baseline-glmm` is the same model as `baseline-glm`.",
        "",
    ]
    text += [
        f"- `{name}`: {settings_text(name, family)} {e.scope}" for name, e in entries().items()
    ]
    text += ["", "## Cells", ""]
    text += _markdown(
        ["Cell", "Level", "Split", "Overrides", "Open worlds", "Hidden worlds"],
        [
            [
                cell["cell"],
                str(cell["level"]),
                cell["split"].replace("_", " "),
                ", ".join(f"{k}={v}" for k, v in sorted(cell["overrides"].items())) or "none",
                str(len(cell["open"])),
                str(cell["n_hidden"]),
            ]
            for cell in cells
        ],
    )
    if results.refused:
        text += [
            "## Refused fits",
            "",
            "Where a model refused the data, the entry predicts the constant of `Null`:",
            "",
            *(f"- `{row}`, {task}, {target}: {why}" for row, task, target, why in results.refused),
            "",
        ]
    if results.doubtful:
        text += [
            "## Fits to read with care",
            "",
            "These fits did not converge or predicted values outside the range of the submission "
            "format. Their predictions are scored as they are:",
            "",
            *(f"- `{row}`, {task}, {target}: {why}" for row, task, target, why in results.doubtful),
            "",
        ]
    text += _target_section(results, "frequency")
    text += _family_section(results)
    for target in ("severity", "pure_premium"):
        text += _target_section(results, target)
    return "\n".join(text).rstrip("\n") + "\n"


# --- command line -----------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m leaderboard.baselines.run",
        description="Fit, pack and score the reference rows of the leaderboard (D-182).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    steps = {
        "fit": "fit the rows and write their prediction files",
        "finalize": "write and validate submission.json of every row",
        "score": "score the open tasks",
        "table": "write the page of the open Scores",
    }
    made = {name: commands.add_parser(name, help=text) for name, text in steps.items()}
    for command in made.values():
        command.add_argument("out", type=Path, metavar="OUT", help="the output directory")
    for name in ("fit", "finalize", "score"):
        made[name].add_argument(
            "--suite-dir", type=Path, metavar="DIR", help="the fetched or built files of the suite"
        )
    for name in ("fit", "finalize"):
        made[name].add_argument(
            "--entries", nargs="+", choices=tuple(entries()), metavar="ENTRY", help="only these"
        )
    for name in ("fit", "score"):
        made[name].add_argument("--workers", type=int, default=1, help="processes (default 1)")
    made["fit"].add_argument("--suite", default="suite-2027.1")
    made["fit"].add_argument("--tasks", nargs="+", metavar="LABEL", help="only these tasks")
    made["fit"].add_argument(
        "--null-for-refused",
        action="store_true",
        help="where a model refuses the data, predict the constant of Null and say so",
    )
    made["finalize"].add_argument("--code-url", metavar="URL")
    made["table"].add_argument("--page", type=Path, required=True, metavar="FILE")
    made["table"].add_argument(
        "--partial", action="store_true", help="write the page although Scores are missing"
    )
    arguments = parser.parse_args(argv)
    if getattr(arguments, "workers", 1) < 1:
        parser.error("--workers must be at least 1")
    return arguments


def main(argv: Sequence[str] | None = None, *, family: Family | None = None) -> int:
    """Run one command; return 0, 1 (a job failed), 2 (wrong argument or input) or 130 (Ctrl-C).

    `family` is for tests: the command line always uses the worlds of `Family`.
    """
    arguments = parse_args(argv)
    out: Path = arguments.out
    try:
        if arguments.command == "fit":
            fit(
                out,
                suite=arguments.suite,
                suite_dir=arguments.suite_dir,
                tasks=arguments.tasks,
                names=arguments.entries,
                workers=arguments.workers,
                null_for_refused=arguments.null_for_refused,
                family=family,
            )
            print(cost_table(out, get_suite(arguments.suite)))
        elif arguments.command == "finalize":
            for path in finalize(
                out,
                names=arguments.entries,
                suite_dir=arguments.suite_dir,
                code_url=arguments.code_url,
            ):
                print(f"wrote {path}")
        elif arguments.command == "score":
            print(f"wrote {score(out, suite_dir=arguments.suite_dir, workers=arguments.workers)}")
        else:
            results = read_results(out / "open_scores.jsonl")
            missing = missing_scores(results)
            if missing and not arguments.partial:
                shown = "; ".join(missing[:5]) + ("; ..." if len(missing) > 5 else "")
                raise ValueError(f"{len(missing)} results are missing: {shown}")
            write_text(arguments.page, page(results))
            print(f"wrote {arguments.page}")
    except KeyboardInterrupt:
        print("interrupted; the same command goes on where it stopped", file=sys.stderr)
        return 130
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
