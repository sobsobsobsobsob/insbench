"""The workflows of the suite and the leaderboard (spec §14.9.1, §14.9.2, §14.9.7, §14.9.10).

* `RULES`: the static rules of §14.9.1 on the parsed YAML of every workflow and of the
  composite action (D-163, D-164, D-168, D-183). Each rule returns the lines of what breaks it,
  and `BROKEN` holds at least one broken copy per rule, which the rule has to notice.
* The conditions of the jobs, evaluated: `evaluate` is a small reading of GitHub's expressions,
  `play` follows a job graph. Neither has been compared with GitHub itself.
* The shell lines of the steps, run with bash and stand-ins for ``uv``, ``gh`` and ``python``.
* The lock files of ``leaderboard/env/``.

The command lines of the scoring run are compared with those of the rehearsal in
``tests/leaderboard/test_rehearsal.py``. More on ``ci.yml``, ``nightly.yml`` and ``release.yml`` is
in ``tests/test_release_files.py``, on ``pages.yml`` in ``tests/test_docs.py``. An unpacked sdist
carries no ``.github/``, so the module is skipped there.
"""

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "PKG-INFO").is_file():
    pytest.skip("an unpacked sdist carries no .github/ (spec §14.13.6)", allow_module_level=True)

KEY = "INSBENCH_SUITE_KEY"
KEY_STEPS = {
    "leaderboard-score.yml": ("score", "Truth tables"),
    "suite-hidden.yml": ("generate", "Hidden suite"),
}
"""The workflows that name the key, and the one job and step of each that sees it."""
OWN = (*KEY_STEPS, "submission-check.yml", "suite-open.yml")
"""The workflows of this package; the others belong to `test_release_files` and `test_docs`."""
ACTION = "scoring-env"
USES_ACTION = f"./.github/actions/{ACTION}"
ATTEMPT = "${{ github.run_attempt }}"
LEDGER = "leaderboard-data"

MAIN = "github.ref == 'refs/heads/main'"
SWITCH = (
    f"{MAIN} && (vars.LEADERBOARD_ENABLED == 'true' "
    "|| (github.event_name == 'workflow_dispatch' && inputs.mode != 'sweep'))"
)
"""The guard of ``leaderboard-score.yml`` (spec §14.9.1)."""

ON_POSIX = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="runs workflow shell steps with bash",
)


# --- reading the files -----------------------------------------------------------------


@dataclass(frozen=True)
class Files:
    """The text of every workflow and composite action, and what YAML makes of it."""

    texts: Mapping[str, str]
    documents: dict[str, dict[Any, Any]] = field(init=False)

    def __post_init__(self) -> None:
        documents = {name: yaml.safe_load(text) for name, text in self.texts.items()}
        object.__setattr__(self, "documents", documents)

    @property
    def workflows(self) -> dict[str, dict[Any, Any]]:
        return {name: found for name, found in self.documents.items() if name.endswith(".yml")}

    def jobs(self, *names: str) -> Iterator[tuple[str, str, dict[str, Any]]]:
        for name in names or self.workflows:
            for job_id, job in self.documents[name]["jobs"].items():
                yield name, job_id, job

    def steps(self, *names: str) -> Iterator[tuple[str, dict[str, Any]]]:
        """Every step with the place that a problem names; the action counts as a file."""
        for name in names or self.documents:
            document = self.documents[name]
            if name.endswith(".yml"):
                for job_id, job in document["jobs"].items():
                    for step in job["steps"]:
                        yield f"{name}: {job_id}", step
            else:
                for step in document["runs"]["steps"]:
                    yield name, step

    def beside_the_key(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """The steps of the jobs that name a key environment, those of the action included."""
        for name, job_id, job in self.jobs():
            if is_key_environment(environment(job)):
                yield from ((f"{name}: {job_id}", step) for step in job["steps"])
        yield from self.steps(ACTION)


def read_files() -> Files:
    folder = ROOT / ".github"
    texts = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted((folder / "workflows").iterdir())
    }
    for path in sorted((folder / "actions").iterdir()):
        texts[path.name] = (path / "action.yml").read_text(encoding="utf-8")
    return Files(texts)


FILES = read_files()


def triggers(document: dict[Any, Any]) -> dict[str, Any]:
    on = document.get("on", document.get(True))  # YAML 1.1 reads the key on as True
    assert isinstance(on, dict)
    return on


def environment(job: Mapping[str, Any]) -> str | None:
    found = job.get("environment")
    return found["name"] if isinstance(found, dict) else found


def is_key_environment(name: str | None) -> bool:
    """A name with ``suite`` in it, or an expression that may resolve to one."""
    return name is not None and ("suite" in name or "${{" in name)


def bare(expression: object) -> str:
    """Return an expression on one line and without its ``${{ }}``."""
    text = " ".join(str(expression).split())
    return text.removeprefix("${{").removesuffix("}}").strip()


def action_of(step: Mapping[str, Any]) -> str:
    return str(step.get("uses", "")).split("@")[0]


def checkouts(job: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [step for step in job["steps"] if action_of(step) == "actions/checkout"]


def named(name: str, job_id: str, title: str) -> dict[str, Any]:
    found = [s for s in FILES.documents[name]["jobs"][job_id]["steps"] if s.get("name") == title]
    assert len(found) == 1, title
    return dict(found[0])


def strings(value: object, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    """Every text of a document with the keys that lead to it."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from strings(inner, (*path, "on" if key is True else str(key)))
    elif isinstance(value, list):
        for inner in value:
            yield from strings(inner, (*path, "*"))
    elif isinstance(value, str):
        yield path, value


def expressions(text: str) -> list[str]:
    return re.findall(r"\$\{\{(.*?)\}\}", text, re.DOTALL)


# --- the table of §14.9.1 --------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A workflow of the table: what starts it, what each job may do and when it runs."""

    name: str
    triggers: Mapping[str, Any]
    permissions: Mapping[str, str]
    jobs: Mapping[str, Mapping[str, str] | None]
    """Job -> its own permissions; None if it has those of the workflow."""
    environments: Mapping[str, str] = field(default_factory=dict)
    conditions: Mapping[str, str] = field(default_factory=dict)


READ = {"contents": "read"}
WRITE = {"contents": "write", "pull-requests": "write"}

TABLE = {
    "ci.yml": Row(
        "CI",
        {
            "push": {"branches": ["main"]},
            "pull_request": {"paths-ignore": ["leaderboard/submissions/**"]},
            "workflow_dispatch": None,
            "schedule": [{"cron": "37 4 * * 1"}],
        },
        READ,
        dict.fromkeys(
            (
                *("lint", "test", "core-only", "minimum-versions", "golden", "golden-numpy"),
                *("test-os", "docs", "package"),
            )
        ),
        conditions={
            "test-os": "!github.event.repository.private || github.event_name != 'pull_request'"
        },
    ),
    "nightly.yml": Row(
        "Weekly",
        {"schedule": [{"cron": "17 3 * * 1"}], "workflow_dispatch": None},
        READ,
        dict.fromkeys(("slow", "v03", "v04", "prerelease")),
    ),
    "release.yml": Row(
        "Release",
        {
            "push": {"tags": ["v[0-9]+.[0-9]+.[0-9]+"]},
            "workflow_dispatch": {"dry_run": ("boolean", None, True)},
        },
        READ,
        {
            "build": READ,
            "check": READ,
            "publish": {"id-token": "write"},
            "draft-release": {"contents": "write"},
        },
        {"publish": "pypi"},
        dict.fromkeys(
            ("publish", "draft-release"),
            "github.event_name == 'push' && github.ref_type == 'tag'",
        ),
    ),
    "pages.yml": Row(
        "Site",
        {
            "push": {
                "branches": ["main"],
                "paths": [
                    "docs/**",
                    "mkdocs.yml",
                    "insbench/**",
                    "leaderboard/*.py",
                    "leaderboard/amendments/**",
                    "leaderboard/rules/**",
                ],
            },
            "workflow_run": {"workflows": ["Leaderboard scoring"], "types": ["completed"]},
            "workflow_dispatch": None,
        },
        {},
        {
            "build": {"contents": "read", "pages": "read"},
            "deploy": {"pages": "write", "id-token": "write"},
        },
        {"deploy": "github-pages"},
        {
            "deploy": f"needs.build.outputs.skip != 'true' && {MAIN} "
            "&& !github.event.repository.private"
        },
    ),
    "suite-open.yml": Row(
        "Suite (open)",
        {
            "pull_request": {
                "paths": ["insbench/**", "pyproject.toml", ".github/workflows/suite-open.yml"]
            },
            "push": {"branches": ["main"]},
            "schedule": [{"cron": "41 2 * * 1"}],
            "workflow_dispatch": None,
        },
        READ,
        {"reproduce": None},
    ),
    "suite-hidden.yml": Row(
        "Suite (hidden)",
        {
            "workflow_dispatch": {
                "mode": ("choice", ["build", "verify"], "verify"),
                "suite": ("choice", ["suite-2027.1", "suite-practice"], "suite-2027.1"),
            },
            "schedule": [{"cron": "23 4 1 * *"}],
        },
        {},
        {"wheel": READ, "generate": READ, "draft-release": {"contents": "write"}},
        {
            "generate": "${{ inputs.suite == 'suite-practice' && 'suite-practice' "
            "|| (inputs.mode == 'build' && 'suite-2027-1-build' || 'suite-2027-1') }}"
        },
        {"wheel": MAIN, "generate": MAIN, "draft-release": f"{MAIN} && inputs.mode == 'build'"},
    ),
    "submission-check.yml": Row(
        "Submission check",
        {
            "pull_request": {
                "types": ["opened", "synchronize", "reopened", "ready_for_review"],
                "paths": ["leaderboard/submissions/**"],
            }
        },
        READ,
        {"check": None},
        conditions={
            "check": "vars.LEADERBOARD_ENABLED == 'true' "
            "|| github.event.pull_request.head.repo.fork"
        },
    ),
    "leaderboard-score.yml": Row(
        "Leaderboard scoring",
        {
            "workflow_run": {"workflows": ["Submission check"], "types": ["completed"]},
            "schedule": [{"cron": "41 5 * * *"}],
            "workflow_dispatch": {
                "mode": ("choice", ["reference", "rescore", "sweep"], "sweep"),
                "pr": ("string", None, ""),
                "skip": ("string", None, ""),
            },
        },
        {},
        {
            "wheel": READ,
            "validate": {"contents": "read", "pull-requests": "read", "actions": "read"},
            "reserve": WRITE,
            "score": READ,
            "record": WRITE,
        },
        {"score": "${{ vars.LEADERBOARD_ENV }}"},
        {
            "wheel": SWITCH,
            "validate": SWITCH,
            "reserve": f"{SWITCH} && needs.validate.outputs.n_valid != '0'",
            "score": f"{SWITCH} && needs.reserve.outputs.n_reserved != '' "
            "&& needs.reserve.outputs.n_reserved != '0'",
            # Without the switch: what was reserved is recorded even if it is turned off.
            "record": f"always() && {MAIN} && needs.validate.result == 'success' "
            "&& needs.validate.outputs.n_decided != '0'",
        },
    ),
}
"""Spec §14.9.1. A dispatch is given as input -> (type, sorted options, default)."""

TIMEOUTS = {
    "suite-open.yml": {"reproduce": 45},
    "suite-hidden.yml": {"wheel": 10, "generate": 90, "draft-release": 30},
    "submission-check.yml": {"check": 20},
    "leaderboard-score.yml": {
        "wheel": 10, "validate": 20, "reserve": 10, "score": 30, "record": 10
    },
}  # fmt: skip


def started_by(document: dict[Any, Any]) -> dict[str, Any]:
    """The triggers in the form of `TABLE`."""
    found = dict(triggers(document))
    dispatch = found.get("workflow_dispatch")
    if dispatch:
        found["workflow_dispatch"] = {
            name: (
                item["type"],
                sorted(item["options"]) if "options" in item else None,
                item["default"],
            )
            for name, item in dispatch["inputs"].items()
        }
    return found


# --- the rules -------------------------------------------------------------------------


def triggers_of_the_table(files: Files) -> Iterator[str]:
    if set(files.workflows) != set(TABLE):
        yield f"the workflows are {sorted(files.workflows)}"
    for name, row in TABLE.items():
        document = files.documents[name]
        if document["name"] != row.name:
            yield f"{name}: name"
        if started_by(document) != row.triggers:
            yield f"{name}: triggers"
        if "pull_request_target" in triggers(document):
            yield f"{name}: pull_request_target"


def permissions_of_the_table(files: Files) -> Iterator[str]:
    for name, row in TABLE.items():
        document = files.documents[name]
        if document.get("permissions") != row.permissions:
            yield f"{name}: top-level permissions"
        found = {job_id: job.get("permissions") for job_id, job in document["jobs"].items()}
        if found != row.jobs:
            yield f"{name}: jobs and their permissions are {found}"


def environments_of_the_table(files: Files) -> Iterator[str]:
    for name, row in TABLE.items():
        found = {job_id: environment(job) for _, job_id, job in files.jobs(name)}
        if {job_id: value for job_id, value in found.items() if value} != row.environments:
            yield f"{name}: environments"


def guards_of_the_table(files: Files) -> Iterator[str]:
    for name, row in TABLE.items():
        for _, job_id, job in files.jobs(name):
            if bare(job.get("if", "")) != row.conditions.get(job_id, ""):
                yield f"{name}: {job_id}: if: {bare(job.get('if', ''))}"


def key_in_one_step(files: Files) -> Iterator[str]:
    """The key is in the environment of one step, and no workflow reads another secret."""
    for name, document in files.documents.items():
        secret, mentioned = [], []
        for path, text in strings(document):
            place = ".".join(path)
            if any(re.search(r"\bsecrets\b", inner) for inner in expressions(text)):
                secret.append((place, text))
            if KEY in text or path[-1] == KEY:
                mentioned.append(place)
            if path[-1] == "secrets":
                yield f"{name}: {place} hands secrets on"
        if name not in KEY_STEPS:
            if secret or mentioned or KEY in files.texts[name]:
                yield f"{name}: names a secret"
            continue
        job_id, title = KEY_STEPS[name]
        expected = f"jobs.{job_id}.steps.*"
        if secret != [(f"{expected}.env.{KEY}", f"${{{{ secrets.{KEY} }}}}")]:
            yield f"{name}: secrets at {[place for place, _ in secret]}"
        if set(mentioned) != {f"{expected}.env.{KEY}", f"{expected}.run"}:
            yield f"{name}: the key is named at {mentioned}"
        holders = [step.get("name") for _, step in files.steps(name) if KEY in str(step)]
        if holders != [title]:
            yield f"{name}: the steps {holders} name the key"


def key_jobs(files: Files) -> Iterator[str]:
    """A job with a key environment runs on ubuntu-24.04 and installs through the action only."""
    installers = re.compile(
        r"\b(uvx?|pipx?|conda|npm|npx|apt(-get)?|brew|curl|wget|ensurepip)\b|setup\.py"
    )
    found = [
        (name, job_id) for name, job_id, job in files.jobs() if is_key_environment(environment(job))
    ]
    if found != [(name, job_id) for name, (job_id, _) in sorted(KEY_STEPS.items())]:
        yield f"key environments in {found}"
    for name, job_id, job in files.jobs():
        place = f"{name}: {job_id}"
        used = [step for step in job["steps"] if step.get("uses") == USES_ACTION]
        if used and job["runs-on"] != "ubuntu-24.04":
            yield f"{place}: runs on {job['runs-on']}"
        if (name, job_id) not in found:
            continue
        if len(used) != 1:
            yield f"{place}: does not use the scoring environment once"
        for step in job["steps"]:
            remote = action_of(step)
            if remote.startswith("actions/setup-") or "setup-uv" in remote:
                yield f"{place}: {remote}"
            if installers.search(str(step.get("run", ""))):
                yield f"{place}: installs in {step.get('name')}"


def no_cache(files: Files) -> Iterator[str]:
    """A workflow with a key restores nothing that another workflow could have written."""
    for place, step in files.steps(*KEY_STEPS, ACTION):
        given, remote = step.get("with") or {}, action_of(step)
        if remote.startswith("actions/cache") or remote == "actions/setup-python":
            yield f"{place}: {remote}"
        if "cache" in given:
            yield f"{place}: input cache"
        if remote == "astral-sh/setup-uv" and given.get("enable-cache") is not False:
            yield f"{place}: setup-uv may use a cache"


def no_pull_request_code(files: Files) -> Iterator[str]:
    """A workflow with a key checks out its own commit of main and the ledger, nothing else."""
    git = re.compile(r"\bgit\b[^\n|;&]*\s(checkout|switch|fetch|pull|clone|worktree)\b|\bgh\s+pr\b")
    for place, step in files.steps(*KEY_STEPS, ACTION):
        given = step.get("with") or {}
        if action_of(step) == "actions/checkout" and (
            "repository" in given or given.get("ref", LEDGER) != LEDGER
        ):
            yield f"{place}: checks out {given.get('repository', given.get('ref'))}"
        if git.search(str(step.get("run", ""))):
            yield f"{place}: runs git in {step.get('name')}"


def no_text_of_an_event_in_shell(files: Files) -> Iterator[str]:
    """Shell lines get values through variables; ours hold no expression at all."""
    unsafe = re.compile(r"\b(github\.(event|head_ref|base_ref|ref_name|actor)|inputs|vars)\b")
    for place, step in files.steps():
        found = expressions(str(step.get("run", "")))
        own = place.split(":")[0] in (*OWN, ACTION)
        if (own and found) or any(unsafe.search(text) for text in found):
            yield f"{place}: {found}"
        if "github-script" in action_of(step):
            yield f"{place}: {action_of(step)}"


def pinned_actions(files: Files) -> Iterator[str]:
    """Every action is a 40-digit commit with its tag beside it, the same one everywhere."""
    line = re.compile(r"^\s*(?:- )?uses: (\S+)(.*)$", re.MULTILINE)
    known: dict[str, set[str]] = {}
    for name, text in files.texts.items():
        used = [str(step["uses"]) for _, step in files.steps(name) if "uses" in step]
        used += [f"{name}: {job_id} calls a workflow" for _, job_id, job in files.jobs(name)
                 if "uses" in job] if name.endswith(".yml") else []  # fmt: skip
        if [found[1] for found in line.finditer(text)] != used:
            yield f"{name}: a use that the pattern of this rule does not see"
        for found in line.finditer(text):
            pin = re.fullmatch(r"([\w-]+/[\w./-]+)@([0-9a-f]{40})", found[1])
            if pin is None:
                if found[1] != USES_ACTION:
                    yield f"{name}: {found[1]}"
                continue
            known.setdefault(pin[1], set()).add(found[1] + found[2])
            if not re.fullmatch(r" +# v\d+\.\d+\.\d+( \(tag v\d+\))?", found[2]):
                yield f"{name}: {pin[1]} without the name of its release"
    yield from (f"{action}: several pins" for action, pins in known.items() if len(pins) > 1)


def fixed_runners(files: Files) -> Iterator[str]:
    systems = ["ubuntu-24.04", "macos-15", "windows-2025"]
    for name, job_id, job in files.jobs():
        label = job["runs-on"]
        labels = job["strategy"]["matrix"]["os"] if label == "${{ matrix.os }}" else [label]
        if not set(labels) <= set(systems):
            yield f"{name}: {job_id}: {labels}"
        if name in OWN and labels != (systems if name == "suite-open.yml" else systems[:1]):
            yield f"{name}: {job_id}: {labels}"


def timeouts(files: Files) -> Iterator[str]:
    for name, job_id, job in files.jobs():
        given = job.get("timeout-minutes")
        listed = TIMEOUTS.get(name, {job_id: given}).get(job_id)
        if type(given) is not int or not 0 < given <= 360 or given != listed:
            yield f"{name}: {job_id}: timeout {given}"


UPLOADED = {
    "wheel": ["wheel/*.whl"],
    "validate": ["queue"],
    "reserve": ["reserved"],
    "score": ["results"],
    "generate": [
        "dist/*.zip", "dist/manifest.json", "dist/postcodes-2000.csv.gz", "dist/README.txt"
    ],
}  # fmt: skip
"""What each job of a key workflow uploads from ``runner.temp``: never the whole of it, where
the truth tables are and where a checkout may keep its credentials."""


def artifacts(files: Files) -> Iterator[str]:
    """Names carry the attempt, and a job downloads only what a job before it uploads.

    ``release.yml`` keeps the plain name ``dist`` (`test_release_files`).
    """
    for name, document in files.workflows.items():
        if name == "release.yml":
            continue
        uploads: dict[str, set[str]] = {}
        for _, job_id, job in files.jobs(name):
            for step in job["steps"]:
                if "upload" not in action_of(step):
                    continue
                given = step["with"]
                uploads.setdefault(given["name"], set()).add(job_id)
                if not given["name"].endswith(f"-{ATTEMPT}"):
                    yield f"{name}: {job_id}: artifact {given['name']}"
                public = [f"${{{{ runner.temp }}}}/{path}" for path in UPLOADED.get(job_id, ())]
                if name in KEY_STEPS and given["path"].splitlines() != public:
                    yield f"{name}: {job_id}: uploads {given['path']}"
        for _, job_id, job in files.jobs(name):
            steps = list(job["steps"])
            if any(step.get("uses") == USES_ACTION for step in steps):
                steps += files.documents[ACTION]["runs"]["steps"]
            for step in steps:
                if action_of(step) != "actions/download-artifact":
                    continue
                given = step["with"]
                before = ancestors(document["jobs"], job_id)
                if not uploads.get(given.get("name", ""), set()) & before:
                    yield f"{name}: {job_id}: downloads {given.get('name')}"
                if {"run-id", "repository", "github-token", "pattern"} & set(given):
                    yield f"{name}: {job_id}: downloads from another run"


def needed(job: Mapping[str, Any]) -> set[str]:
    """The jobs that a job names itself: only they are in its context ``needs``."""
    found = job.get("needs") or []
    return {found} if isinstance(found, str) else set(found)


def ancestors(jobs: Mapping[str, Any], job_id: str) -> set[str]:
    found = needed(jobs[job_id])
    return found.union(*(ancestors(jobs, name) for name in found))


def credentials(files: Files) -> Iterator[str]:
    """Only the ledger checkouts of the two jobs that push to it keep the token."""
    for name, job_id, job in files.jobs():
        for step in checkouts(job):
            given = step.get("with") or {}
            pushes = (
                name == "leaderboard-score.yml"
                and job_id in ("reserve", "record")
                and given.get("path") == "ledger"
            )
            if given.get("persist-credentials") is not pushes:
                yield f"{name}: {job_id}: credentials of the checkout {given.get('path', '.')}"


def checkout_layout(files: Files) -> Iterator[str]:
    """What each job of a key workflow checks out, and that none has insbench/ at the root."""
    code = {"sparse-checkout": "leaderboard\n.github/actions\n"}
    tools = {"sparse-checkout": "leaderboard"}
    data = {"path": "suite-data", "sparse-checkout": "insbench/suite/data"}
    ledger = {"path": "ledger", "ref": LEDGER}
    layouts = {
        ("leaderboard-score.yml", "wheel"): [{}],
        ("leaderboard-score.yml", "validate"): [code, data, ledger],
        ("leaderboard-score.yml", "reserve"): [tools, ledger],
        ("leaderboard-score.yml", "score"): [code, data, ledger],
        ("leaderboard-score.yml", "record"): [tools, ledger],
        ("suite-hidden.yml", "wheel"): [{}],
        ("suite-hidden.yml", "generate"): [code],
        ("suite-hidden.yml", "draft-release"): [],
    }
    for name, job_id, job in files.jobs(*KEY_STEPS):
        place = f"{name}: {job_id}"
        found = checkouts(job)
        given = [
            {key: value for key, value in step["with"].items() if key != "persist-credentials"}
            for step in found
        ]
        if given != layouts.get((name, job_id)):
            yield f"{place}: checkouts {given}"
        if job["steps"][: len(found)] != found:
            yield f"{place}: a step before a checkout"
        for step in found:
            if step.get("continue-on-error", False) is not ("ref" in step["with"]):
                yield f"{place}: continue-on-error of a checkout"


def ledger_flow(files: Files) -> Iterator[str]:
    """Nothing that was scored or closed is lost with an artifact (§14.9.2)."""
    jobs = files.documents["leaderboard-score.yml"]["jobs"]

    def step(job_id: str, action: str, name: str) -> dict[str, Any]:
        for found in jobs[job_id]["steps"]:
            if action_of(found) == action and found["with"]["name"] == f"{name}-{ATTEMPT}":
                return dict(found)
        return {}

    upload, download = "actions/upload-artifact", "actions/download-artifact"
    for job_id, name in (("reserve", "reserved"), ("score", "results")):
        if bare(step(job_id, upload, name).get("if")) != "always()":
            yield f"{job_id}: {name} is not uploaded after a failure"
    if step("record", download, "queue").get("continue-on-error", False) is not False:
        yield "record: goes on without the queue"
    if step("record", download, "reserved").get("continue-on-error") is not True:
        yield "record: stops when reserve left nothing"
    lost = bare(step("record", download, "results").get("continue-on-error"))
    if lost != "needs.score.result != 'success' && needs.score.outputs.results == ''":
        yield f"record: goes on without the results if {lost}"
    exists = step("score", upload, "results").get("id")
    if jobs["score"].get("outputs") != {
        "results": f"${{{{ steps.{exists}.outputs.artifact-id }}}}"
    }:
        yield "score: does not say whether it uploaded results"
    titles = [found.get("name") for found in jobs["score"]["steps"]]
    ends = [t for t in titles if t in ("Truth tables", "Score", "Delete the truth tables")]
    delete = [s for s in jobs["score"]["steps"] if s.get("name") == "Delete the truth tables"]
    if ends != ["Truth tables", "Score", "Delete the truth tables"] or [
        (bare(s.get("if")), s["run"]) for s in delete
    ] != [("always()", 'rm -rf "$RUNNER_TEMP/truth"')]:
        yield "score: the truth tables are not deleted after the Score"


STEPS = {
    "leaderboard-score.yml": {
        "wheel": ["actions/checkout", "astral-sh/setup-uv", "Build the wheel",
                  "actions/upload-artifact"],
        "validate": [*["actions/checkout"] * 3, "Plan", USES_ACTION, "Validate",
                     "actions/upload-artifact"],
        "reserve": [*["actions/checkout"] * 2, "actions/download-artifact", "Reserve",
                    "actions/upload-artifact"],
        "score": [*["actions/checkout"] * 3, USES_ACTION, *["actions/download-artifact"] * 2,
                  "Truth tables", "Score", "Delete the truth tables", "actions/upload-artifact"],
        "record": [*["actions/checkout"] * 2, *["actions/download-artifact"] * 3, "Record"],
    },
    "suite-hidden.yml": {
        "wheel": ["actions/checkout", "astral-sh/setup-uv", "Build the wheel",
                  "actions/upload-artifact"],
        "generate": ["actions/checkout", USES_ACTION, "Manifest status", "Hidden suite",
                     "The written files against their manifest", "actions/upload-artifact"],
        "draft-release": ["actions/download-artifact", "Draft release"],
    },
    ACTION: {
        "": ["Lock file", "astral-sh/setup-uv", "Dependencies", "actions/download-artifact",
             "insbench from the job wheel", "insbench is not imported from the checkout"],
    },
}  # fmt: skip
"""Every step of the key workflows and of the action, by its name or else its action."""


def no_other_step(files: Files) -> Iterator[str]:
    """Nothing else runs in a key workflow, and no step runs elsewhere, goes on or is told more.

    The artifact ``queue`` holds what participants chose, so a step that reads it into a program
    or into ``GITHUB_ENV``, or a path that Python searches first, would be a way to the key.
    """
    for name in (*KEY_STEPS, ACTION):
        document = files.documents[name]
        jobs = document["jobs"] if name in KEY_STEPS else {"": document["runs"]}
        for job_id, job in jobs.items():
            place = f"{name}: {job_id}"
            titles = [step.get("name") or action_of(step) for step in job["steps"]]
            if titles != STEPS[name].get(job_id):
                yield f"{place}: the steps are {titles}"
            if "continue-on-error" in job:
                yield f"{place}: goes on after a failure"
            for title, step in zip(titles, job["steps"], strict=True):
                transfers = action_of(step) in ("actions/checkout", "actions/download-artifact")
                if "continue-on-error" in step and not transfers:
                    yield f"{place}: {title} goes on after a failure"
                if "working-directory" in step:
                    yield f"{place}: {title} runs in {step['working-directory']}"
                if not set(step.get("env") or {}) <= {KEY, "GH_TOKEN", "LOCK", "WHEEL_SHA256"}:
                    yield f"{place}: {title} gets {sorted(step['env'])}"
        settings = set(document.get("env") or {})
        if not settings <= {"LB_SUITE", "LB_ENV", "LB_MODE", "LB_PR", "LB_SKIP", "SUITE", "MODE"}:
            yield f"{name}: every step gets {sorted(settings)}"


ACTION_OUTPUTS = {
    "actions/upload-artifact": {"artifact-id"},
    "actions/deploy-pages": {"page_url"},
}
"""The outputs of actions that the workflows read (their documentation, from memory)."""


def sweep_outputs() -> dict[str, set[str]]:
    """Command of ``leaderboard.sweep`` -> the outputs that it sets, from its source."""
    source = (ROOT / "leaderboard" / "sweep.py").read_text(encoding="utf-8")
    bodies = re.findall(r"^def _(\w+)_command\b(.*?)(?=^\S)", source, re.MULTILINE | re.DOTALL)
    return {
        name: {
            output
            for call in re.findall(r"\b_outputs\((.*)\)", body)
            for output in re.findall(r"(\w+)=", call)
        }
        for name, body in bodies
    }


def outputs_of(step: Mapping[str, Any]) -> set[str]:
    script = str(step.get("run", ""))
    found = set(re.findall(r'echo "([\w-]+)=[^\n]*>> "\$GITHUB_OUTPUT"', script))
    for command in re.findall(r"-m leaderboard\.sweep (\w+)", script):
        found |= sweep_outputs()[command]
    return found | ACTION_OUTPUTS.get(action_of(step), set())


def references(files: Files) -> Iterator[str]:
    """An expression reads a job that is needed directly, or a step before it, and its outputs.

    GitHub reads anything else as an empty text, without an error: a guard would be false for
    ever, or true for ever.
    """
    asked = re.compile(r"\b(needs|steps)\.([\w-]+)\.(\w+)(?:\.([\w-]+))?")
    for name, document in files.documents.items():
        jobs = document["jobs"] if name.endswith(".yml") else {"": document["runs"]}
        for job_id, job in jobs.items():
            known: dict[str, dict[str, set[str]]] = {
                "needs": {each: set(jobs[each].get("outputs") or ()) for each in needed(job)},
                "steps": {},
            }
            rest = {key: value for key, value in job.items() if key != "steps"}
            for part in (*job["steps"], rest):  # what is outside the steps may read all of them
                for path, text in strings(part):
                    condition = [text] if path[-1] == "if" else []
                    for expression in expressions(text) or condition:
                        for context, which, kind, output in asked.findall(expression):
                            outputs = known[context].get(which)
                            if outputs is None or (kind == "outputs" and output not in outputs):
                                yield f"{name}: {job_id}: {context}.{which}.{kind}.{output}"
                if part is not rest and "id" in part:
                    known["steps"][part["id"]] = outputs_of(part)


def tokens(files: Files) -> Iterator[str]:
    """A step gets the job token only to talk to GitHub, never beside the key or the truth."""
    expected = {
        ("leaderboard-score.yml: validate", "Plan"),
        ("leaderboard-score.yml: validate", "Validate"),
        ("leaderboard-score.yml: reserve", "Reserve"),
        ("leaderboard-score.yml: record", "Record"),
        ("suite-hidden.yml: draft-release", "Draft release"),
    }
    found = set()
    for place, step in files.steps(*OWN, ACTION):
        if re.search(r"github\.token|GITHUB_TOKEN|GH_TOKEN", str(step)):
            found.add((place, step.get("name")))
            if step.get("env") != {"GH_TOKEN": "${{ github.token }}"}:
                yield f"{place}: environment of {step.get('name')}"
    if found != expected:
        yield f"steps with a token: {sorted(found ^ expected, key=str)}"


def nothing_talks_beside_the_key(files: Files) -> Iterator[str]:
    """No test run, trace or dump of variables in a job that names a key environment."""
    talkers = re.compile(
        r"pytest|showlocals|tracebacklimit|capture_locals|cgitb|faulthandler|\bpdb\b|"
        r"xtrace|\bset\s+-\w*x|\bbash\s+-\w*x|\bprintenv\b|(^|[|;&]\s*)env\s*($|[|;>])|"
        r"PYTHONDEVMODE|PYTHONVERBOSE|\s-X\s",
        re.MULTILINE | re.IGNORECASE,
    )
    for place, step in files.beside_the_key():
        lines = [str(step.get("run", "")), *map(str, step.get("env") or {}), str(step.get("shell"))]
        for text in lines:
            if talkers.search(text):
                yield f"{place}: {step.get('name')}: {talkers.search(text)}"
    for name in KEY_STEPS:
        document = files.documents[name]
        if document.get("defaults") != {"run": {"shell": "bash"}}:
            yield f"{name}: another shell"
        for _, job_id, job in files.jobs(name):
            if "env" in job or "defaults" in job or "container" in job or "services" in job:
                yield f"{name}: {job_id}: settings of its own"


CONTEXTS = {
    "env": {"github", "inputs", "vars"},
    "concurrency": {"github", "inputs", "vars"},
    "name": {"github", "needs", "strategy", "matrix", "vars", "inputs"},
    "if": {"github", "needs", "vars", "inputs"},
    "strategy": {"github", "needs", "vars", "inputs"},
    "runs-on": {"github", "needs", "strategy", "matrix", "vars", "inputs"},
    "environment": {"github", "needs", "strategy", "matrix", "vars", "inputs"},
    "outputs": {"github", "needs", "strategy", "matrix", "env", "vars", "steps", "inputs"},
    "steps": {"github", "needs", "strategy", "matrix", "job", "runner", "env", "vars", "secrets",
              "steps", "inputs"},
}  # fmt: skip
"""The contexts that GitHub offers to each key of a workflow and a job (its documentation, from
memory); a file that uses another one there is refused as a whole. Of ``secrets``, only the uses
that this repository allows are listed."""


def contexts(files: Files) -> Iterator[str]:
    """No expression uses a context that is not there, such as ``env`` in the ``if`` of a job."""
    for name in files.workflows:
        for path, text in strings(files.documents[name]):
            key = path[2] if path[0] == "jobs" else path[0]
            if path[2:] == ("environment", "url"):  # known only when the job is done
                key = "steps"
            found = expressions(text)
            if path[-1] == "if" and not found:
                found = [text]
            for expression in found:
                plain = re.sub(r"'[^']*'", "", expression)
                used = set(re.findall(r"(?<![\w.-])([a-z_]+)(?=\.)", plain))
                if not used <= CONTEXTS.get(key, set()):
                    yield f"{name}: {'.'.join(path)}: {sorted(used)}"


def site(files: Files) -> Iterator[str]:
    """``pages.yml`` starts after a scoring run and never sees a key (§14.9.9)."""
    text, document = files.texts["pages.yml"], files.documents["pages.yml"]
    scoring = files.documents["leaderboard-score.yml"]["name"]
    check = files.documents["submission-check.yml"]["name"]
    if triggers(document).get("workflow_run", {}).get("workflows") != [scoring]:
        yield "pages.yml: does not follow the scoring run"
    followed = triggers(files.documents["leaderboard-score.yml"]).get("workflow_run", {})
    if followed.get("workflows") != [check]:
        yield "leaderboard-score.yml: does not follow the check"
    if not re.search(r'^ *# schedule:.*\n *# +- cron: "[^"]+"', text, re.MULTILINE):
        yield "pages.yml: the fallback schedule is gone"
    ledger = [s for s in checkouts(document["jobs"]["build"]) if "ref" in s["with"]]
    # Only the answer that there is no branch leaves the ledger out; a failure stops the job.
    missing = "${{ steps.ledger.outputs.exists != 'false' }}"
    if [(s["with"]["ref"], s.get("if")) for s in ledger] != [(LEDGER, missing)]:
        yield "pages.yml: checkout of the ledger"
    asked = [s for s in document["jobs"]["build"]["steps"] if s.get("id") == "ledger"]
    if any("continue-on-error" in step for step in (*ledger, *asked)):
        yield "pages.yml: a failure would publish an empty table"


RULES: dict[str, Callable[[Files], Iterator[str]]] = {
    rule.__name__: rule
    for rule in (
        triggers_of_the_table, permissions_of_the_table, environments_of_the_table,
        guards_of_the_table, key_in_one_step, key_jobs, no_cache, no_pull_request_code,
        no_text_of_an_event_in_shell, pinned_actions, fixed_runners, timeouts, artifacts,
        credentials, checkout_layout, ledger_flow, no_other_step, references, tokens,
        nothing_talks_beside_the_key, contexts, site,
    )
}  # fmt: skip


@pytest.mark.parametrize("rule", RULES)
def test_the_workflows_follow_the_rule(rule):
    assert list(RULES[rule](FILES)) == []


# --- a broken copy for every rule ------------------------------------------------------

SCORE, HIDDEN = "leaderboard-score.yml", "suite-hidden.yml"
CHECK, OPEN = "submission-check.yml", "suite-open.yml"
SECRET = f"{KEY}: ${{{{ secrets.{KEY} }}}}\n"
TRUTH = "      - name: Truth tables\n"
SCORES = "        run: >-\n          python -W error -m leaderboard.sweep score"
TOKEN = "        env:\n          GH_TOKEN: ${{ github.token }}\n"
RECORD = "        run: >-\n          python3 -m leaderboard.record"


def pin(action: str) -> str:
    """The pin of an action as the workflows write it now: ``@<commit>  # <release>``.

    Read from the files, so that an update by Dependabot does not break the copies below.
    """
    found = {
        match.group(1)
        for text in FILES.texts.values()
        for match in re.finditer(rf"uses: {re.escape(action)}(@[0-9a-f]{{40}}  # \S.*)", text)
    }
    (only,) = found
    return only


CHECKOUT, SETUP_UV = pin("actions/checkout"), pin("astral-sh/setup-uv")
DOWNLOAD = "actions/download-artifact"

BROKEN = [
    # The rule, the file, a text of which the last occurrence is replaced, and the new text.
    ("triggers_of_the_table", CHECK, "  pull_request:", "  pull_request_target:"),
    ("triggers_of_the_table", SCORE, '"41 5 * * *"', '"41 * * * *"'),
    ("triggers_of_the_table", SCORE, "default: sweep", "default: rescore"),
    ("triggers_of_the_table", HIDDEN, "  workflow_dispatch:", "  push:\n  workflow_dispatch:"),
    ("triggers_of_the_table", OPEN, "name: Suite (open)", "name: Suite"),
    ("permissions_of_the_table", SCORE, "permissions: {}", "permissions: write-all"),
    ("permissions_of_the_table", SCORE, "permissions: {}", "permissions: {contents: read}"),
    (
        "permissions_of_the_table",
        SCORE,
        "      contents: read\n    outputs:\n      results",
        "      contents: write\n    outputs:\n      results",
    ),
    ("permissions_of_the_table", CHECK, "contents: read", "contents: read\n  issues: write"),
    (
        "permissions_of_the_table",
        HIDDEN,
        "    permissions:\n      contents: read\n    steps",
        "    steps",
    ),
    ("environments_of_the_table", SCORE, "${{ vars.LEADERBOARD_ENV }}", "suite-2027-1"),
    ("environments_of_the_table", HIDDEN, "'suite-2027-1-build'", "'suite-2027-1'"),
    (
        "environments_of_the_table",
        SCORE,
        "    name: Record\n",
        "    name: Record\n    environment: suite-practice\n",
    ),
    ("guards_of_the_table", SCORE, "&& inputs.mode != 'sweep'))\n", "))\n"),
    ("guards_of_the_table", SCORE, "always() && github.ref == 'refs/heads/main'", "always()"),
    (
        "guards_of_the_table",
        HIDDEN,
        "    needs: wheel\n    if: ${{ github.ref == 'refs/heads/main' }}\n",
        "    needs: wheel\n",
    ),
    ("guards_of_the_table", CHECK, "== 'true'", "!= 'false'"),
    ("key_in_one_step", SCORE, SCORES, f"        env:\n          {SECRET}{SCORES}"),
    ("key_in_one_step", SCORE, "env:\n  LB_SUITE", f"env:\n  {SECRET}  LB_SUITE"),
    ("key_in_one_step", SCORE, "${{ github.token }}", "${{ secrets.GITHUB_TOKEN }}"),
    ("key_in_one_step", HIDDEN, "  MODE: ", "  ALL: ${{ toJSON(secrets) }}\n  MODE: "),
    ("key_in_one_step", HIDDEN, "- name: Hidden suite", "- name: Another step"),
    ("key_in_one_step", CHECK, "env:\n  LB_SUITE", f"env:\n  {SECRET}  LB_SUITE"),
    ("key_in_one_step", ACTION, "        LOCK: ", f"        {KEY}: x\n        LOCK: "),
    (
        "key_jobs",
        HIDDEN,
        "runs-on: ubuntu-24.04\n    timeout-minutes: 90",
        "runs-on: macos-15\n    timeout-minutes: 90",
    ),
    ("key_jobs", SCORE, TRUTH, f"      - run: uv pip install rich\n{TRUTH}"),
    ("key_jobs", SCORE, TRUTH, f"      - uses: astral-sh/setup-uv@{'0' * 40}\n{TRUTH}"),
    ("key_jobs", HIDDEN, "name: Draft release\n    n", "environment: suite-2027-1\n    n"),
    ("key_jobs", HIDDEN, "actions/scoring-env", "actions/other"),
    ("no_cache", SCORE, "          enable-cache: false\n", ""),
    ("no_cache", HIDDEN, "enable-cache: false", "enable-cache: true"),
    ("no_cache", ACTION, "enable-cache: false", "enable-cache: auto"),
    ("no_cache", SCORE, TRUTH, f"      - uses: actions/cache/restore@{'0' * 40}\n{TRUTH}"),
    ("no_cache", SCORE, TRUTH, f"      - uses: actions/setup-python@{'0' * 40}\n{TRUTH}"),
    (
        "no_pull_request_code",
        SCORE,
        "path: suite-data\n",
        "path: suite-data\n          ref: ${{ github.event.workflow_run.head_sha }}\n",
    ),
    (
        "no_pull_request_code",
        HIDDEN,
        "          sparse-checkout: |",
        "          repository: alice/insbench\n          sparse-checkout: |",
    ),
    (
        "no_pull_request_code",
        SCORE,
        TRUTH,
        f'      - run: git -C ledger fetch origin "refs/pull/$LB_PR/head"\n{TRUTH}',
    ),
    ("no_pull_request_code", SCORE, TRUTH, f'      - run: gh pr checkout "$LB_PR"\n{TRUTH}'),
    (
        "no_text_of_an_event_in_shell",
        CHECK,
        "run: python -m",
        "run: echo ${{ github.event.pull_request.title }}; python -m",
    ),
    (
        "no_text_of_an_event_in_shell",
        SCORE,
        "run: python3 -m",
        "run: LB_PR=${{ inputs.pr }} python3 -m",
    ),
    ("no_text_of_an_event_in_shell", ACTION, '-r "$LOCK"', "-r ${{ inputs.suite }}.txt"),
    ("no_text_of_an_event_in_shell", "ci.yml", "ruff check .", "echo ${{ github.head_ref }}"),
    ("pinned_actions", SCORE, CHECKOUT[:41], "@v7"),
    ("pinned_actions", ACTION, SETUP_UV[:41], SETUP_UV[:8]),
    ("pinned_actions", OPEN, CHECKOUT[41:], ""),
    ("pinned_actions", HIDDEN, DOWNLOAD + pin(DOWNLOAD)[:41], f"{DOWNLOAD}@{'0' * 40}"),
    ("fixed_runners", SCORE, "ubuntu-24.04", "ubuntu-latest"),
    ("fixed_runners", CHECK, "ubuntu-24.04", "windows-2025"),
    ("fixed_runners", OPEN, "macos-15, windows-2025]", "macos-15]"),
    ("timeouts", SCORE, "    timeout-minutes: 30\n", ""),
    ("timeouts", CHECK, "timeout-minutes: 20", "timeout-minutes: 200"),
    ("artifacts", SCORE, "name: queue-${{ github.run_attempt }}", "name: queue"),
    ("artifacts", "pages.yml", "  name: github-pages-${{ github.run_attempt }}", "  name: pages"),
    ("artifacts", SCORE, "/results\n          r", "\n          r"),
    ("artifacts", SCORE, "/results\n          r", "/truth\n          r"),
    ("artifacts", HIDDEN, "/dist/*.zip", "/dist"),
    ("artifacts", SCORE, "needs: [validate, reserve, score]", "needs: [validate, reserve]"),
    (
        "artifacts",
        SCORE,
        "name: results-${{ github.run_attempt }}\n",
        "name: results-${{ github.run_attempt }}\n          run-id: 1\n",
    ),
    ("credentials", SCORE, "persist-credentials: true", "persist-credentials: false"),
    ("credentials", SCORE, "persist-credentials: false", "persist-credentials: true"),
    ("credentials", CHECK, "          persist-credentials: false\n", ""),
    (
        "checkout_layout",
        SCORE,
        "            .github/actions\n",
        "            .github/actions\n            insbench\n",
    ),
    (
        "checkout_layout",
        HIDDEN,
        "          sparse-checkout: |\n            leaderboard\n            .github/actions\n",
        "",
    ),
    ("checkout_layout", SCORE, "        continue-on-error: true\n        with:\n          ref",
     "        with:\n          ref"),
    ("ledger_flow", SCORE, "        if: always()\n        with:\n          name: reserved",
     "        with:\n          name: reserved"),
    ("ledger_flow", SCORE, "        if: always()\n        with:\n          name: results",
     "        with:\n          name: results"),
    ("ledger_flow", SCORE, " && needs.score.outputs.results == ''", ""),
    ("ledger_flow", SCORE, "        continue-on-error: true  # there is none", "        # none"),
    ("ledger_flow", SCORE, "steps.results.outputs.artifact-id", "steps.results.outcome"),
    ("ledger_flow", SCORE, "        if: always()\n        run: rm", "        run: rm"),
    ("no_other_step", SCORE, TRUTH, f'      - run: python3 "$RUNNER_TEMP/queue/x"\n{TRUTH}'),
    ("no_other_step", SCORE, TRUTH, f"{TRUTH}        working-directory: suite-data\n"),
    ("no_other_step", SCORE, TRUTH, f"{TRUTH}        continue-on-error: true\n"),
    ("no_other_step", SCORE, SECRET, f"{SECRET}          PYTHONPATH: ledger\n"),
    ("no_other_step", SCORE, "    timeout-minutes: 30\n",
     "    timeout-minutes: 30\n    continue-on-error: true\n"),
    ("no_other_step", HIDDEN, "  MODE: ", "  PYTHONPATH: leaderboard\n  MODE: "),
    ("no_other_step", ACTION, "    - name: Dependencies\n",
     "    - run: echo\n      shell: bash\n    - name: Dependencies\n"),
    ("references", SCORE, "needs: [validate, reserve, score]", "needs: [reserve, score]"),
    ("references", SCORE, "needs: [wheel, validate, reserve]", "needs: [validate, reserve]"),
    ("references", SCORE, "        id: plan\n", "        id: planned\n"),
    ("references", SCORE, "steps.reserve.outputs.n_reserved", "steps.reserve.outputs.reserved"),
    ("references", HIDDEN, "      sha256: ${{", "      digest: ${{"),
    ("references", ACTION, "      id: lock\n", ""),
    ("tokens", SCORE, f"          {SECRET}", f"          {SECRET}{TOKEN[13:]}"),
    ("tokens", SCORE, TOKEN + RECORD, RECORD),
    ("nothing_talks_beside_the_key", SCORE, TRUTH, f"      - run: env | sort\n{TRUTH}"),
    ("nothing_talks_beside_the_key", SCORE, SCORES, SCORES.replace("python", "set -x; python")),
    ("nothing_talks_beside_the_key", HIDDEN, "python -m insbench suite verify --suite",
     "python -m pytest --showlocals tests/suite; python -m insbench suite verify --suite"),
    ("nothing_talks_beside_the_key", ACTION, "        LOCK: ",
     "        PYTHONFAULTHANDLER: 1\n        LOCK: "),
    ("contexts", OPEN, "github.event_name == 'pull_request' &&", "env.EVENT == 'pull_request' &&"),
    ("contexts", HIDDEN, "&& inputs.mode == 'build' }}\n    runs-on",
     "&& env.MODE == 'build' }}\n    runs-on"),
    ("contexts", SCORE, "environment: ${{ vars.LEADERBOARD_ENV }}",
     "environment: ${{ env.LB_ENV }}"),
    ("site", "pages.yml", '["Leaderboard scoring"]', '["Leaderboard"]'),
    ("site", CHECK, "name: Submission check\n", "name: Check\n"),
    ("site", "pages.yml", '  #   - cron: "11 6 * * *"', "  #"),
    ("site", "pages.yml", "        if: ${{ steps.ledger.outputs.exists != 'false' }}\n", ""),
    ("site", "pages.yml", "        id: ledger\n",
     "        id: ledger\n        continue-on-error: true\n"),
    ("site", "pages.yml", "exists != 'false' }}\n",
     "exists != 'false' }}\n        continue-on-error: true\n"),
]  # fmt: skip


@pytest.mark.parametrize(("rule", "name", "old", "new"), BROKEN)
def test_a_broken_copy_is_noticed(rule, name, old, new):
    text = FILES.texts[name]
    assert old in text, "the broken copy has to be made anew"
    head, _, tail = text.rpartition(old)
    copy = Files({**FILES.texts, name: head + new + tail})
    assert copy.documents[name] != FILES.documents[name] or name + old in OF_TEXT_ONLY
    assert list(RULES[rule](copy))


OF_TEXT_ONLY = {OPEN + CHECKOUT[41:], 'pages.yml  #   - cron: "11 6 * * *"'}
"""The broken copies that only change a comment."""


def test_every_rule_has_a_broken_copy():
    assert {rule for rule, *_ in BROKEN} == set(RULES)


# --- the conditions, evaluated ---------------------------------------------------------

TOKENS = re.compile(r"\s*('(?:[^']|'')*'|&&|\|\||[!=]=|[!(),]|[A-Za-z_][\w.-]*|\d+)")


def evaluate(expression: str, scope: Mapping[str, Any], status: str = "success") -> Any:
    """Evaluate an expression of GitHub Actions as its documentation describes it.

    ``scope`` holds the contexts; a name that is missing is null. ``&&`` and ``||`` return one
    of their sides, texts are compared without case, and values of two types as numbers.
    """
    text = bare(expression)
    words = TOKENS.findall(text)
    assert "".join(words) == re.sub(r"\s+(?=(?:[^']*'[^']*')*[^']*$)", "", text), text

    def take(*expected: str) -> str | None:
        return words.pop(0) if words and (not expected or words[0] in expected) else None

    def either() -> Any:
        left = both()
        while take("||"):
            right = both()
            left = left if left not in FALSY else right
        return left

    def both() -> Any:
        left = compared()
        while take("&&"):
            right = compared()
            left = right if left not in FALSY else left
        return left

    def compared() -> Any:
        left = plain()
        sign = take("==", "!=")
        return left if sign is None else same(left, plain()) is (sign == "==")

    def plain() -> Any:
        word = take()
        assert word is not None, text
        if word == "!":
            return plain() in FALSY
        if word == "(":
            found = either()
            assert take(")"), text
            return found
        if word.startswith("'"):
            return word[1:-1].replace("''", "'")
        if take("("):
            assert take(")"), text
            return {"always": True, "success": status == "success"}[word]
        if word in ("true", "false"):
            return word == "true"
        found = scope
        for name in word.split("."):
            found = found.get(name) if isinstance(found, Mapping) else None
        return found

    result = either()
    assert not words, text
    return result


FALSY = (None, False, 0, "")


def same(left: Any, right: Any) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.lower() == right.lower()

    def number(value: Any) -> float:
        try:
            return float(value or 0)
        except ValueError:
            return math.nan

    return number(left) == number(right)


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("inputs.mode || 'sweep'", "sweep"),
        ("${{ inputs.pr }}", None),
        ("vars.A == 'true' && 'x' || 'y'", "x"),
        ("vars.B == 'true' && 'x' || 'y'", "y"),
        ("!(vars.A == 'TRUE') || inputs.mode != 'sweep'", True),
        ("needs.gone.outputs.n != ''", False),  # null and '' are both the number 0
        ("needs.gone.outputs.n != '0'", False),
        ("needs.done.outputs.n != '0'", True),
        ("always() && needs.done.result == 'success'", True),
    ],
)
def test_the_reading_of_expressions(expression, value):
    needs = {"done": {"result": "success", "outputs": {"n": "2"}}}
    assert evaluate(expression, {"vars": {"A": "true"}, "inputs": {}, "needs": needs}) == value


Results = Mapping[str, tuple[str, Mapping[str, str]]]


def play(name: str, scope: Mapping[str, Any], done: Results | None = None) -> dict[str, Any]:
    """Return the context ``needs`` after a run: job -> result and outputs.

    ``done`` holds what a job gives if it runs; the default is success without an output.
    """
    jobs, needs = FILES.documents[name]["jobs"], {}
    for job_id, job in jobs.items():  # the files list the jobs in the order of their needs
        good = all(needs[name]["result"] == "success" for name in ancestors(jobs, job_id))
        direct = {name: needs[name] for name in needed(job)}
        condition = bare(job.get("if", "success()"))
        if "always()" not in condition:
            condition = f"success() && ({condition})"
        status = "success" if good else "failure"
        runs = evaluate(condition, {**scope, "needs": direct}, status) not in FALSY
        result, outputs = (done or {}).get(job_id, ("success", {})) if runs else ("skipped", {})
        needs[job_id] = {"result": result, "outputs": dict(outputs)}
    return needs


def ran(needs: Mapping[str, Any]) -> list[str]:
    return [job_id for job_id, job in needs.items() if job["result"] != "skipped"]


def event(name: str, *, on: str = "true", ref: str = "refs/heads/main", **inputs: str) -> dict:
    return {
        "github": {"event_name": name, "ref": ref},
        "vars": {"LEADERBOARD_ENABLED": on} if on else {},
        "inputs": inputs,
    }


VALID = {"validate": ("success", {"n_valid": "2", "n_decided": "3"})}
RESERVED = {**VALID, "reserve": ("success", {"n_reserved": "2"})}
EVERY = ["wheel", "validate", "reserve", "score", "record"]


@pytest.mark.parametrize(
    ("scope", "runs"),
    [
        (event("workflow_run"), True),
        (event("schedule"), True),
        (event("workflow_dispatch", mode="sweep"), True),
        (event("workflow_run", on=""), False),
        (event("schedule", on="false"), False),
        (event("workflow_dispatch", on="", mode="sweep"), False),
        (event("workflow_dispatch", on="", mode="reference"), True),
        (event("workflow_dispatch", on="false", mode="rescore"), True),
        (event("workflow_dispatch", ref="refs/heads/alice", mode="rescore"), False),
        (event("schedule", ref="refs/heads/alice"), False),
    ],
)
def test_the_switch_of_the_scoring_run(scope, runs):
    assert ran(play(SCORE, scope, RESERVED)) == (EVERY if runs else [])


@pytest.mark.parametrize(
    ("done", "jobs"),
    [
        ({"validate": ("success", {"n_valid": "0", "n_decided": "0"})}, EVERY[:2]),
        ({"validate": ("success", {"n_valid": "0", "n_decided": "3"})}, [*EVERY[:2], "record"]),
        ({"validate": ("failure", {"n_valid": "0", "n_decided": "3"})}, EVERY[:2]),
        ({**VALID, "reserve": ("success", {"n_reserved": "0"})}, [*EVERY[:3], "record"]),
        ({**VALID, "reserve": ("failure", {})}, [*EVERY[:3], "record"]),
        ({**VALID, "reserve": ("failure", {"n_reserved": "2"})}, [*EVERY[:3], "record"]),
        ({**RESERVED, "score": ("failure", {})}, EVERY),
        ({**RESERVED, "score": ("cancelled", {})}, EVERY),
        ({"wheel": ("failure", {})}, EVERY[:1]),
    ],
)
def test_which_jobs_of_the_scoring_run_follow(done, jobs):
    assert ran(play(SCORE, event("schedule"), done)) == jobs


def test_a_switch_turned_off_during_the_run_leaves_nothing_reserved():
    needs = play(SCORE, event("schedule"), RESERVED)
    record = FILES.documents[SCORE]["jobs"]["record"]["if"]
    score = FILES.documents[SCORE]["jobs"]["score"]["if"]
    scope = {**event("schedule", on="false"), "needs": needs}
    assert evaluate(score, scope) in FALSY
    assert evaluate(record, scope) is True


@pytest.mark.parametrize(
    ("result", "outputs", "goes_on"),
    [
        ("success", {"results": "123"}, False),
        ("success", {}, False),  # exit 0 means that every reservation was scored
        ("failure", {"results": "123"}, False),  # one E900 among others that were scored
        ("cancelled", {"results": "123"}, False),
        ("failure", {}, True),  # the truth step failed: nothing exists, record writes void
        ("skipped", {}, True),
    ],
)
def test_lost_results_never_void_a_scored_submission(result, outputs, goes_on):
    steps = FILES.documents[SCORE]["jobs"]["record"]["steps"]
    (download,) = [s for s in steps if s.get("with", {}).get("name", "").startswith("results-")]
    needs = {"score": {"result": result, "outputs": outputs}}
    assert evaluate(download["continue-on-error"], {"needs": needs}) is goes_on


@pytest.mark.parametrize(
    ("scope", "variables"),
    [
        (event("schedule"), ("sweep", None, "")),
        (event("workflow_dispatch", mode="sweep", pr="", skip="a-b"), ("sweep", "", "")),
        (event("workflow_dispatch", mode="reference", pr="7", skip=""), ("reference", "7", "")),
        (event("workflow_dispatch", mode="rescore", pr="", skip="a b"), ("rescore", "", "a b")),
    ],
)
def test_the_inputs_of_the_scoring_run(scope, variables):
    env = FILES.documents[SCORE]["env"]
    assert set(env) == {"LB_SUITE", "LB_ENV", "LB_MODE", "LB_PR", "LB_SKIP"}
    assert env["LB_SUITE"] == "${{ vars.LEADERBOARD_SUITE }}"
    assert env["LB_ENV"] == "${{ vars.LEADERBOARD_ENV }}"
    found = tuple(evaluate(env[name], scope) for name in ("LB_MODE", "LB_PR", "LB_SKIP"))
    assert found == variables


def test_one_scoring_run_at_a_time():
    for name, group in ((SCORE, "leaderboard-score"), (HIDDEN, "suite-hidden")):
        expected = {"group": group, "cancel-in-progress": False}
        assert FILES.documents[name]["concurrency"] == expected
    number = "submission-check-${{ github.event.pull_request.number }}"
    assert FILES.documents[CHECK]["concurrency"] == {"group": number, "cancel-in-progress": True}


@pytest.mark.parametrize(
    ("event_name", "inputs", "name", "jobs"),
    [
        ("schedule", {}, "suite-2027-1", 2),
        ("workflow_dispatch", {"mode": "verify", "suite": "suite-2027.1"}, "suite-2027-1", 2),
        ("workflow_dispatch", {"mode": "build", "suite": "suite-2027.1"}, "suite-2027-1-build", 3),
        ("workflow_dispatch", {"mode": "build", "suite": "suite-practice"}, "suite-practice", 3),
        ("workflow_dispatch", {"mode": "verify", "suite": "suite-practice"}, "suite-practice", 2),
    ],
)
def test_the_environment_of_the_hidden_suite(event_name, inputs, name, jobs):
    scope = event(event_name, **inputs)
    document = FILES.documents[HIDDEN]
    assert evaluate(environment(document["jobs"]["generate"]), scope) == name
    assert len(ran(play(HIDDEN, scope))) == jobs
    assert evaluate(document["env"]["SUITE"], scope) == inputs.get("suite", "suite-2027.1")
    assert evaluate(document["env"]["MODE"], scope) == inputs.get("mode", "verify")
    assert ran(play(HIDDEN, event(event_name, ref="refs/heads/alice", **inputs))) == []


def test_the_open_suite_runs_at_both_ends_on_three_systems():
    job = FILES.documents[OPEN]["jobs"]["reproduce"]
    assert job["strategy"]["fail-fast"] is False
    assert job["strategy"]["matrix"] == {
        "os": ["ubuntu-24.04", "macos-15", "windows-2025"],
        "python": ["3.11", "3.14"],
        "exclude": [  # no macOS on a pull request (D-246)
            {"os": "${{ github.event_name == 'pull_request' && 'macos-15' || 'none' }}"}
        ],
        "include": [
            {"python": "3.11", "resolution": "lowest-direct"},
            {"python": "3.14", "resolution": "highest"},
        ],
    }


# --- the steps, run with bash ----------------------------------------------------------


@dataclass(frozen=True)
class Shell:
    """A workspace in which a step runs, with stand-ins that note their arguments."""

    root: Path

    def tool(self, name: str, script: str = "") -> None:
        folder = self.root / "bin"
        folder.mkdir(exist_ok=True)
        note = f'printf "%s\\n" "{name} $*" >> "$CALLS"\n'
        path = folder / name
        path.write_text(f"#!/usr/bin/env bash\n{note}{script}\n", encoding="utf-8")
        path.chmod(0o755)

    def run(self, step: Mapping[str, Any], **variables: str) -> subprocess.CompletedProcess[str]:
        for name in ("work", "temp"):
            (self.root / name).mkdir(exist_ok=True)
        environment = {
            "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.root),
            "CALLS": str(self.root / "calls"),
            "RUNNER_TEMP": str(self.root / "temp"),
            "GITHUB_WORKSPACE": str(self.root / "work"),
            "GITHUB_OUTPUT": str(self.root / "outputs"),
            "GITHUB_STEP_SUMMARY": str(self.root / "summary"),
            **variables,
        }
        for name in ("calls", "outputs", "summary"):
            (self.root / name).write_text("", encoding="utf-8")
        script = self.root / "step.sh"
        script.write_text(step["run"], encoding="utf-8")
        return subprocess.run(  # as the runner calls it for `shell: bash`
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
            cwd=self.root / "work",
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    @property
    def calls(self) -> list[str]:
        return (self.root / "calls").read_text(encoding="utf-8").splitlines()

    @property
    def outputs(self) -> dict[str, str]:
        lines = (self.root / "outputs").read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines)


@pytest.fixture
def shell(tmp_path: Path) -> Shell:
    found = Shell(tmp_path)
    if sys.platform == "darwin":  # its sha256sum has other options than that of the runner
        found.tool("sha256sum", 'exec shasum -a 256 "$@"')
    return found


def action_step(title: str) -> dict[str, Any]:
    (found,) = [s for s in FILES.documents[ACTION]["runs"]["steps"] if s.get("name") == title]
    assert found["shell"] == "bash"
    return dict(found)


@ON_POSIX
@pytest.mark.parametrize("name", [SCORE, HIDDEN])
def test_the_wheel_is_built_and_its_digest_handed_on(shell, name):
    step = named(name, "wheel", "Build the wheel")
    shell.tool("uv", 'mkdir -p "$4"; printf wheel > "$4/insbench-1.0.0-py3-none-any.whl"')
    done = shell.run(step)
    assert done.returncode == 0, done.stderr
    assert shell.calls[0] == (
        f"uv build --wheel --out-dir {shell.root}/temp/wheel "
        "--build-constraints leaderboard/env/build.txt --require-hashes"
    )
    assert shell.outputs == {"sha256": hashlib.sha256(b"wheel").hexdigest()}
    shell.tool("uv", 'touch "$4/a.whl" "$4/b.whl"')
    assert shell.run(step).returncode != 0
    assert shell.outputs == {}


def test_both_key_workflows_build_the_wheel_in_the_same_way():
    score, hidden = (FILES.documents[name]["jobs"]["wheel"] for name in (SCORE, HIDDEN))
    assert score["steps"] == hidden["steps"]
    assert score["outputs"] == hidden["outputs"] == {"sha256": "${{ steps.wheel.outputs.sha256 }}"}


UV = ("0.12.23", "9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6")
"""Version of uv beside the key and SHA-256 of its archive for Linux x86-64 (D-240)."""


def test_the_tools_beside_the_key_have_one_version():
    found = {
        (step["with"].get("version"), step["with"].get("checksum"))
        for _, step in FILES.steps(*KEY_STEPS, ACTION)
        if action_of(step) == "astral-sh/setup-uv"
    }
    assert found == {UV}


@ON_POSIX
@pytest.mark.parametrize(
    ("text", "outputs"),
    [
        ("# python: 3.12.15\n# runner: x\nnumpy==2.5.3\n", {"python": "3.12.15", "pins": "false"}),
        ("# python: 3.12.15\ninsbench==1.0.0 \\\n", {"python": "3.12.15", "pins": "true"}),
        ("numpy==2.5.3\n", None),
        (None, None),
    ],
)
def test_the_action_reads_the_lock_file(shell, text, outputs):
    step = action_step("Lock file")
    lock = shell.root / "work" / "lock.txt"
    lock.parent.mkdir()
    if text is not None:
        lock.write_text(text, encoding="utf-8")
    done = shell.run(step, LOCK="lock.txt")
    assert (done.returncode == 0) is (outputs is not None)
    assert shell.outputs == (outputs or {})


@ON_POSIX
@pytest.mark.parametrize(
    ("wheels", "digest", "installed"),
    [
        (["a.whl"], hashlib.sha256(b"a.whl").hexdigest(), True),
        (["a.whl"], hashlib.sha256(b"b.whl").hexdigest(), False),
        (["a.whl"], "", False),
        (["a.whl", "b.whl"], hashlib.sha256(b"a.whl").hexdigest(), False),
        ([], hashlib.sha256(b"a.whl").hexdigest(), False),
    ],
)
def test_only_the_wheel_of_the_run_is_installed(shell, wheels, digest, installed):
    folder = shell.root / "temp" / "wheel"
    folder.mkdir(parents=True)
    for name in wheels:
        (folder / name).write_text(name, encoding="utf-8")
    shell.tool("uv")
    done = shell.run(action_step("insbench from the job wheel"), WHEEL_SHA256=digest)
    assert (done.returncode == 0) is installed
    calls = [call for call in shell.calls if call.startswith("uv ")]
    assert calls == ([f"uv pip install --no-deps {folder}/a.whl"] if installed else [])


@ON_POSIX
@pytest.mark.parametrize(("place", "status"), [("work", 1), ("installed", 0)])
def test_insbench_must_not_come_from_the_checkout(shell, place, status):
    package = shell.root / place / "insbench"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    shell.tool("python", f'exec "{sys.executable}" "$@"')
    path = str(shell.root / "installed")
    step = action_step("insbench is not imported from the checkout")
    assert shell.run(step, PYTHONPATH=path).returncode == status


def test_the_steps_of_the_action():
    steps = FILES.documents[ACTION]["runs"]["steps"]
    lock = "leaderboard/env/${{ inputs.suite }}.txt"
    wheel = [step for step in steps if step.get("if")]
    assert [bare(step["if"]) for step in wheel] == ["steps.lock.outputs.pins == 'false'"] * 2
    assert [step["env"]["LOCK"] for step in steps if "LOCK" in step.get("env", {})] == [lock] * 2
    assert action_step("Dependencies")["run"] == 'uv pip install --require-hashes -r "$LOCK"'
    (python,) = [step["with"] for step in steps if action_of(step) == "astral-sh/setup-uv"]
    assert python["python-version"] == "${{ steps.lock.outputs.python }}"
    for name, job_id, suite in (
        (SCORE, "validate", "LB_SUITE"),
        (SCORE, "score", "LB_SUITE"),
        (HIDDEN, "generate", "SUITE"),
    ):
        job = FILES.documents[name]["jobs"][job_id]
        assert "wheel" in ancestors(FILES.documents[name]["jobs"], job_id)
        (step,) = [step for step in job["steps"] if step.get("uses") == USES_ACTION]
        assert step["with"] == {
            "suite": f"${{{{ env.{suite} }}}}",
            "wheel-sha256": "${{ needs.wheel.outputs.sha256 }}",
        }


@ON_POSIX
@pytest.mark.parametrize(
    ("mode", "status", "ready"),
    [
        ("verify", "complete", "true"),
        ("verify", "open-only", "false"),
        ("verify", "retired", "false"),
        ("verify", None, "false"),
        ("build", "open-only", "true"),
    ],
)
def test_the_manifest_status_decides_on_the_verification(shell, mode, status, ready):
    rows = [{"suite": "suite-practice", "manifest": "complete"}]
    rows += [{"suite": "suite-2027.1", "manifest": status}] if status else []
    # The stand-in answers for insbench and hands every other call to Python.
    answer = f'if [ "$2" = insbench ]; then echo {shlex.quote(json.dumps(rows))}; exit; fi\n'
    shell.tool("python", f'{answer}exec "{sys.executable}" "$@"')
    step = named(HIDDEN, "generate", "Manifest status")
    done = shell.run(step, MODE=mode, SUITE="suite-2027.1")
    assert done.returncode == 0, done.stderr
    assert shell.outputs == {"ready": ready}
    line = "" if ready == "true" else "manifest not complete\n"
    assert done.stdout == line
    assert (shell.root / "summary").read_text(encoding="utf-8") == line
    shell.tool("python", "exit 1")
    assert (shell.run(step, MODE=mode, SUITE="suite-2027.1").returncode == 0) is (mode == "build")


def test_the_manifest_status_reads_what_the_command_prints(capsys):
    from insbench.cli import main

    assert main(["suite", "list", "--json"]) == 0
    rows = {row["suite"]: row["manifest"] for row in json.loads(capsys.readouterr().out)}
    assert rows["suite-practice"] == "complete"


@ON_POSIX
@pytest.mark.parametrize("mode", ["build", "verify"])
def test_the_commands_of_the_hidden_suite_are_accepted(shell, mode):
    """The arguments of both modes are those of the parser of ``insbench suite``."""
    shell.tool("python")
    variables = {
        "MODE": mode,
        "SUITE": "suite-2027.1",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "alice/insbench",
    }
    job = FILES.documents[HIDDEN]["jobs"]["generate"]
    assert bare(named(HIDDEN, "generate", "Hidden suite")["if"]) == (
        "steps.manifest.outputs.ready == 'true'"
    )
    assert shell.run(named(HIDDEN, "generate", "Hidden suite"), **variables).returncode == 0
    (call,) = shell.calls
    out = f"{shell.root}/temp/dist"
    expected = {
        "build": "python -m insbench suite build --suite suite-2027.1 --all --archives "
        f"--out {out} --lock leaderboard/env/suite-2027.1.txt --commit {'a' * 40} "
        "--base-url https://github.com/alice/insbench/releases/download/suite-2027.1/ "
        f"--key-env {KEY} --quiet",
        "verify": "python -m insbench suite verify --suite suite-2027.1 --hidden --regenerate "
        f"--key-env {KEY} --quiet",
    }
    assert call == expected[mode]
    assert parsed(call)["key_env"] == KEY
    after = [step for step in job["steps"] if bare(step.get("if", "")) == "inputs.mode == 'build'"]
    assert [action_of(step) for step in after] == ["", "actions/upload-artifact"]
    assert after[0] is not None
    assert "env" not in after[0]
    assert shell.run(after[0], **variables).returncode == 0
    (call,) = shell.calls
    assert call == (
        f"python -m insbench suite verify {out} --suite suite-2027.1 --all --files "
        f"--manifest {out}/manifest.json"
    )
    parsed(call)


def parsed(call: str) -> dict[str, Any]:
    """Return the arguments of a call of ``python -m insbench suite``; it must be valid."""
    import argparse

    from insbench.suite import _cli

    words = shlex.split(call)
    assert words[:4] == ["python", "-m", "insbench", "suite"]
    parser = argparse.ArgumentParser()
    _cli.register(parser.add_subparsers())
    assert _cli.key_refusal(words[3:]) is None
    return vars(parser.parse_args(words[3:]))


@ON_POSIX
def test_the_draft_release_holds_the_assets_and_nothing_else(shell):
    dist = shell.root / "work" / "dist"
    dist.mkdir(parents=True)
    for name in ("s-L0-open.zip", "s-L0-hidden.zip", "manifest.json", "other.txt"):
        (dist / name).touch()
    shell.tool("gh")
    step = named(HIDDEN, "draft-release", "Draft release")
    variables = {"SUITE": "suite-practice", "GITHUB_REPOSITORY": "alice/insbench"}
    assert shell.run(step, GITHUB_SHA="a" * 40, **variables).returncode == 0
    assert shell.calls == [
        "gh release create suite-practice --repo alice/insbench --draft "
        f"--target {'a' * 40} --title suite-practice --notes suite-practice "
        "dist/s-L0-hidden.zip dist/s-L0-open.zip dist/manifest.json "
        "dist/postcodes-2000.csv.gz dist/README.txt"
    ]


@ON_POSIX
@pytest.mark.parametrize("event_name", ["pull_request", "push", "schedule", "workflow_dispatch"])
def test_a_pull_request_reproduces_one_open_task_per_cell(shell, event_name):
    shell.tool("python")
    step = named(OPEN, "reproduce", "suite-2027.1, open tasks")
    assert shell.run(step, GITHUB_EVENT_NAME=event_name).returncode == 0
    (call,) = shell.calls
    tasks = "L0-O01 L1-O01 L2-O01 L3-O01 L4-O01 L4T-O01"
    assert (
        call
        == "python -m insbench suite verify --suite suite-2027.1 --regenerate --open"
        + (f" --tasks {tasks}" if event_name == "pull_request" else " ").rstrip()
    )
    assert parsed(call)["tasks"] == (tasks.split() if event_name == "pull_request" else None)


@ON_POSIX
def test_the_open_suite_installs_the_checkout_and_verifies_the_practice_suite(shell):
    shell.tool("uv")
    shell.tool("python")
    assert shell.run(named(OPEN, "reproduce", "Install"), RESOLUTION="highest").returncode == 0
    assert shell.calls == ["uv pip install --resolution highest -e ."]
    assert shell.run(named(OPEN, "reproduce", "suite-practice, every task")).returncode == 0
    (call,) = shell.calls
    assert call == (
        "python -m insbench suite verify --suite suite-practice --regenerate --all "
        "--key-file leaderboard/practice.key"
    )
    assert (ROOT / parsed(call)["key_file"]).is_file()


@pytest.mark.parametrize(
    ("on", "fork", "runs"),
    [
        ("true", False, True),
        ("false", False, False),
        ("", False, False),
        ("", True, True),  # a fork gets no repository variables
        ("true", True, True),
    ],
)
def test_the_submission_check_runs_for_a_fork_without_the_switch(on, fork, runs):
    scope = event("pull_request", on=on)
    scope["github"]["event"] = {"pull_request": {"head": {"repo": {"fork": fork}}}}
    assert ran(play(CHECK, scope)) == (["check"] if runs else [])


@ON_POSIX
@pytest.mark.parametrize(
    ("answer", "status", "outputs"),
    [
        ("echo true", 0, {"exists": "true"}),
        ("echo false", 0, {"exists": "false"}),
        ('echo \'{"status":"502"}\'; exit 1', 1, {}),
    ],
)
def test_a_failed_look_at_the_ledger_stops_the_site(shell, answer, status, outputs):
    shell.tool("gh", answer)
    step = named("pages.yml", "build", "Ledger branch")
    done = shell.run(step, REPOSITORY="owner/repo")
    assert (done.returncode, shell.outputs) == (status, outputs)
    (call,) = shell.calls
    assert call.startswith("gh api repos/owner/repo/git/matching-refs/heads/leaderboard-data ")


def pull_request(work: Path, files: Mapping[str, str]) -> None:
    """Make HEAD the commit that adds `files`, as the merge commit of a pull request does."""
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(ROOT / "leaderboard" / "env", work / "leaderboard" / "env")
    who = ["-c", "user.name=a", "-c", "user.email=a@example.org", "-c", "commit.gpgsign=false"]
    for command in (["init", "--quiet"], ["add", "."], [*who, "commit", "--quiet", "-m", "base"]):
        subprocess.run(["git", *command], cwd=work, check=True)
    for name, text in files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text, encoding="utf-8")
    for command in (["add", "."], [*who, "commit", "--quiet", "--allow-empty", "-m", "entry"]):
        subprocess.run(["git", *command], cwd=work, check=True)


ENTRY = "leaderboard/submissions/alice-gam/submission.json"
SCORED_NOW = "suite-2027.1"
"""The fallback of the check: the suite that the leaderboard scores (runbook step 25, D-247)."""


@ON_POSIX
@pytest.mark.parametrize(
    ("variable", "files", "suite"),
    [
        ("suite-practice", {}, "suite-practice"),
        ("suite-2027.1", {ENTRY: '{"suite": "suite-practice"}'}, "suite-2027.1"),
        ("", {ENTRY: '{"suite": "suite-practice"}'}, "suite-practice"),
        ("", {ENTRY: '{"suite": "suite-2027.1"}'}, "suite-2027.1"),
        # Anything else is checked against the suite of the leaderboard.
        ("", {}, SCORED_NOW),
        ("", {"leaderboard/notes.json": '{"suite": "suite-practice"}'}, SCORED_NOW),
        ("", {ENTRY: '{"suite": "build"}'}, SCORED_NOW),
        ("", {ENTRY: '{"suite": "../env/suite-2027.1"}'}, SCORED_NOW),
        ("", {ENTRY: '{"suite": "suite-2027.1\\nx=y"}'}, SCORED_NOW),
        ("", {ENTRY: '{"suite": ["suite-2027.1"]}'}, SCORED_NOW),
        ("", {ENTRY: '["suite"]'}, SCORED_NOW),
        ("", {ENTRY: "{"}, SCORED_NOW),
    ],
)
def test_the_submission_check_finds_the_suite_and_its_python(shell, variable, files, suite):
    pull_request(shell.root / "work", files)
    done = shell.run(named(CHECK, "check", "Suite and lock file"), LB_SUITE=variable)
    assert done.returncode == 0, done.stderr
    assert shell.outputs["suite"] == suite
    assert re.fullmatch(r"3\.12\.\d+", shell.outputs["python"])
    assert set(shell.outputs) == {"suite", "python"}


@ON_POSIX
def test_the_submission_check_needs_the_lock_file_of_the_switch(shell):
    pull_request(shell.root / "work", {})
    step = named(CHECK, "check", "Suite and lock file")
    assert shell.run(step, LB_SUITE="suite-2099.1").returncode != 0


def test_the_steps_of_the_submission_check():
    steps = FILES.documents[CHECK]["jobs"]["check"]["steps"]
    assert checkouts({"steps": steps})[0]["with"]["fetch-depth"] == 2
    (python,) = [step["with"] for step in steps if action_of(step) == "astral-sh/setup-uv"]
    assert python["python-version"] == "${{ steps.lock.outputs.python }}"
    assert python["activate-environment"] is True
    assert python["enable-cache"] is False
    assert [step["run"] for step in steps if "run" in step][1:] == [
        'uv pip install --require-hashes -r "leaderboard/env/$LB_SUITE.txt"',
        'python -m leaderboard.sweep check-pr --summary "$GITHUB_STEP_SUMMARY"',
    ]
    assert FILES.documents[CHECK]["env"] == {"LB_SUITE": "${{ vars.LEADERBOARD_SUITE }}"}
    suites = [step.get("env") for step in steps if "run" in step]
    assert suites == [None, *[{"LB_SUITE": "${{ steps.lock.outputs.suite }}"}] * 2]


# --- the lock files --------------------------------------------------------------------

BUILD = ROOT / "leaderboard" / "env" / "build.txt"
"""The build back end of the wheel; the other files are named after a suite."""
LOCKS = sorted(set(BUILD.parent.glob("*.txt")) - {BUILD})


def pins(path: Path) -> dict[str, tuple[str, int]]:
    """Return package -> version and number of hashes; every line has to be understood."""
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert lines.pop(0) == "--only-binary :all:"  # no build back end beside the key
    found = {}
    for block in re.split(r"\n(?! )", "\n".join(lines)):
        head, *hashes = block.replace(" \\\n", "\n").split("\n")
        name, _, version = head.partition("==")
        assert re.fullmatch(r"[a-z][a-z0-9-]*", name), head
        assert re.fullmatch(r"\d[\w.]*", version), head
        assert hashes
        for line in hashes:
            assert re.fullmatch(r"    --hash=sha256:[0-9a-f]{64}", line), line
        assert len(set(hashes)) == len(hashes)
        found[name] = (version, len(hashes))
    return found


def test_there_is_a_lock_file_for_every_suite_run_in_actions():
    inputs = triggers(FILES.documents[HIDDEN])["workflow_dispatch"]["inputs"]
    assert [path.stem for path in LOCKS] == sorted(inputs["suite"]["options"])


@pytest.mark.parametrize("path", LOCKS, ids=lambda path: path.stem)
def test_the_lock_file_pins_every_dependency_by_hash(path):
    from packaging.requirements import Requirement

    from insbench._numpy import VERIFIED_NUMPY

    header = path.read_text(encoding="utf-8").splitlines()[:2]
    assert re.fullmatch(r"# python: 3\.12\.\d+", header[0])
    assert header[1] == "# runner: ubuntu-24.04"
    found = pins(path)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    needed = [Requirement(text) for text in project["dependencies"]]
    for requirement in needed:
        assert found[requirement.name][0] in requirement.specifier
    # pandas needs the other two; the installer refuses the file if one is missing.
    assert set(found) - {"insbench"} == {r.name for r in needed} | {"python-dateutil", "six"}
    assert tuple(map(int, found["numpy"][0].split(".")[:2])) in VERIFIED_NUMPY


def test_the_build_back_end_is_pinned_by_hash():
    from packaging.requirements import Requirement

    found = pins(BUILD)
    build = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["build-system"]
    for requirement in map(Requirement, build["requires"]):
        assert found[requirement.name][0] in requirement.specifier
    # What hatchling needs; `uv build --require-hashes` stops if one is missing.
    needed = {"hatchling", "packaging", "pathspec", "pluggy", "tomlkit", "trove-classifiers"}
    assert set(found) == needed


def test_the_practice_suite_is_scored_with_the_numpy_that_built_it():
    path = ROOT / "insbench" / "suite" / "data" / "suite-practice" / "manifest.json"
    generator = json.loads(path.read_text(encoding="utf-8"))["generator"]
    lock = ROOT / "leaderboard" / "env" / "suite-practice.txt"
    assert pins(lock)["numpy"][0] == generator["numpy_version"]


def test_the_public_practice_key_is_the_only_key_in_sight():
    practice = (ROOT / "leaderboard" / "practice.key").read_text(encoding="ascii")
    assert practice == bytes(range(32)).hex()
    for name, text in FILES.texts.items():
        rest = text.replace(f'checksum: "{UV[1]}"', "")
        assert not re.search(r"\b[0-9a-f]{64}\b", rest), name
