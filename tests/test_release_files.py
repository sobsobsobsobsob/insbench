"""Release engineering: workflows, release checks, community files (spec §14.13; D-164, D-181).

* The rules of ``ci.yml``, ``nightly.yml`` and ``release.yml`` that ``tests/test_hygiene.py``
  does not cover: fixed runner labels, a timeout on every job, the triggers, the condition
  of ``test-os``, the ``golden-numpy`` matrix, the required check names of the runbook, the
  weekly jobs, the tag pattern and the ``publish`` job. The shell logic of the release guard
  and of the source checks runs here with bash (not on Windows).
* ``tools/release_check.py``: S1-S7, S9 and S10 on the tree; ``source --tag`` and
  ``manifest-commit`` (the rule X..X+1 of D-164) on temporary git repositories; ``dist`` on
  minimal wheels and sdists written here (the real build is checked by the job ``package``).
* The community files (version, licence, citation, no personal data) and the owner runbook
  ``docs/release.md`` (its step numbers are cited by the specification).

An unpacked sdist carries no ``.github/`` (check D5), so the module is skipped there.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

import insbench

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "PKG-INFO").is_file():
    pytest.skip("an unpacked sdist carries no .github/ (spec §14.13.6)", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("release_check", ROOT / "tools/release_check.py")
assert _spec is not None
assert _spec.loader is not None
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

FIXED_LABELS = {"ubuntu-24.04", "macos-15", "windows-2025"}
"""The runner labels of spec §14.13.1; never a ``-latest`` label."""
REQUIRED_JOBS = ("lint", "test", "core-only", "minimum-versions", "golden", "docs", "package")
"""The jobs of ``ci.yml`` whose check names the ruleset ``main`` requires (§14.13.2)."""
TEST_OS_CONDITION = "${{ !github.event.repository.private || github.event_name != 'pull_request' }}"
TAG_CONDITION = "github.event_name == 'push' && github.ref_type == 'tag'"
WEEKLY = {
    "slow": ("python -m pytest --runslow", 120),
    "v03": ("python -m pytest --runslow --runv03 --rundrift -m v03_acceptance", 300),
    "v04": ("python -m pytest --runslow --runv04 -m v04_acceptance", 120),
    "prerelease": ("python -m pytest --runslow --ignore=tests/test_acceptance.py", 120),
}
"""Command and timeout of each job of the weekly workflow (spec §14.13.3)."""
RUN_URL = "https://github.com/owner/repo/actions/runs/123456789"
ON_POSIX = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="runs workflow shell steps with bash",
)
NEEDS_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def load_workflow(name: str) -> dict[Any, Any]:
    document = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


CI = load_workflow("ci.yml")
NIGHTLY = load_workflow("nightly.yml")
RELEASE = load_workflow("release.yml")
WORKFLOWS = {"ci.yml": CI, "nightly.yml": NIGHTLY, "release.yml": RELEASE}


def triggers(document: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML reads the key `on` as the boolean True (YAML 1.1).
    on = document.get("on", document.get(True))
    assert isinstance(on, dict)
    return on


def steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return list(job.get("steps") or [])


def runs(job: dict[str, Any]) -> list[str]:
    return [str(step["run"]).strip() for step in steps(job) if "run" in step]


def uses(job: dict[str, Any], action: str) -> list[dict[str, Any]]:
    return [step for step in steps(job) if str(step.get("uses", "")).startswith(action + "@")]


def step_named(job: dict[str, Any], name: str) -> dict[str, Any]:
    found = [step for step in steps(job) if step.get("name") == name]
    assert len(found) == 1, name
    return found[0]


NO_MACOS_ON_PULL_REQUESTS = "${{ github.event_name == 'pull_request' && 'macos-15' || 'none' }}"
"""The only expression in an ``exclude`` of a matrix (D-246)."""


def expand(job: dict[str, Any], event: str = "push") -> list[dict[str, Any]]:
    """Return the matrix combinations of a job, with GitHub's rules for its lists.

    ``exclude`` comes before ``include``; `event` is the event that starts the workflow.
    """
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    base = {key: values for key, values in matrix.items() if key not in ("include", "exclude")}
    combinations: list[dict[str, Any]] = [{}]
    for key, values in base.items():
        combinations = [{**c, key: value} for c in combinations for value in values]
    for entry in matrix.get("exclude", []):
        assert entry == {"os": NO_MACOS_ON_PULL_REQUESTS}
        left_out = "macos-15" if event == "pull_request" else "none"
        combinations = [c for c in combinations if c["os"] != left_out]
    for extra in matrix.get("include", []):
        matched = [
            c for c in combinations if all(c.get(k) == v for k, v in extra.items() if k in base)
        ]
        for combination in matched:
            combination.update({k: v for k, v in extra.items() if k not in base})
        if not matched:
            combinations.append(dict(extra))
    return combinations


def fill_matrix(template: str, cell: dict[str, Any]) -> str:
    """Return ``template`` with every ``${{ matrix.<key> }}`` replaced by its value in ``cell``."""
    return re.sub(r"\$\{\{\s*matrix\.(\w+)\s*\}\}", lambda m: str(cell[m.group(1)]), template)


def check_names(job: dict[str, Any]) -> list[str]:
    """Return the check name of every cell of a job: its name with the matrix filled in."""
    return [fill_matrix(job["name"], cell) for cell in expand(job)]


def macos_jobs(event: str) -> list[str]:
    """Return the names of the macOS jobs that `event` starts in all workflows."""
    files = sorted(path.name for path in (ROOT / ".github" / "workflows").glob("*.yml"))
    return [
        fill_matrix(str(job.get("name", "")), cell)
        for workflow in map(load_workflow, files)
        if event in triggers(workflow)
        for job in workflow["jobs"].values()
        for cell in expand(job, event)
        if fill_matrix(str(job["runs-on"]), cell).startswith("macos")
    ]


def runs_on(job: dict[str, Any]) -> set[str]:
    label = str(job["runs-on"])
    if label == "${{ matrix.os }}":
        return {str(cell["os"]) for cell in expand(job)}
    return {label}


# --- rules for every workflow ----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_fixed_runner_labels_only(name):
    document = WORKFLOWS[name]
    assert "-latest" not in (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    for job in document["jobs"].values():
        assert runs_on(job) <= FIXED_LABELS


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_every_job_has_a_timeout(name):
    for job_id, job in WORKFLOWS[name]["jobs"].items():
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int), job_id
        assert 0 < timeout <= 360, job_id


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_checkouts_keep_no_credentials_and_python_comes_from_setup_uv(name):
    for job in WORKFLOWS[name]["jobs"].values():
        for step in uses(job, "actions/checkout"):
            assert step["with"]["persist-credentials"] is False
        for step in uses(job, "astral-sh/setup-uv"):
            assert step["with"]["python-version"]
            assert step["with"]["activate-environment"] is True
        assert uses(job, "actions/setup-python") == []
        assert uses(job, "actions/cache") == []


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_actions_name_their_release(name):
    # A SHA is changed only by a commit that names the new release (§14.13.1).
    text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    pins = re.findall(r"uses: ([\w./-]+)@([0-9a-f]+)(.*)", text)
    assert pins
    for action, sha, comment in pins:
        assert len(sha) == 40, action
        assert re.fullmatch(r"\s+# v\d+\.\d+\.\d+( \(tag v\d+\))?", comment), action


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_uvx_names_an_exact_version(name):
    for job in WORKFLOWS[name]["jobs"].values():
        for command in runs(job):
            for call in re.findall(r"uvx [^\n]*", command):
                assert re.match(r"uvx --from [\w-]+==\d+\.\d+\.\d+ ", call), call


def test_ci_and_weekly_environment():
    for document in (CI, NIGHTLY):
        assert document["env"] == {"HYPOTHESIS_PROFILE": "ci", "FORCE_COLOR": "1"}
        assert document["permissions"] == {"contents": "read"}


# --- ci.yml ----------------------------------------------------------------------------


def test_ci_triggers_and_concurrency():
    assert CI["name"] == "CI"
    assert triggers(CI) == {
        "push": {"branches": ["main"]},
        "pull_request": {"paths-ignore": ["leaderboard/submissions/**"]},
        "workflow_dispatch": None,
        "schedule": [{"cron": "37 4 * * 1"}],
    }
    assert CI["concurrency"] == {
        "group": "${{ github.workflow }}-${{ github.ref }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    assert set(CI["jobs"]) == {
        "lint", "test", "core-only", "minimum-versions", "golden", "golden-numpy", "test-os",
        "docs", "package",
    }  # fmt: skip


def test_test_os_is_the_only_conditional_job():
    # D-185: while private, test-os skips pull requests; every other job always runs, so the
    # golden snapshots of all three systems are checked on every pull request (invariant 1).
    conditions = {job_id: job.get("if") for job_id, job in CI["jobs"].items() if "if" in job}
    assert conditions == {"test-os": TEST_OS_CONDITION}
    assert runs_on(CI["jobs"]["test-os"]) == {"macos-15", "windows-2025"}
    cells = {
        (c["os"], c["python"], c["resolution"], c["extras"]) for c in expand(CI["jobs"]["test-os"])
    }
    assert cells == {
        (os_, "3.11", "lowest-direct", "dev,baselines") for os_ in ("macos-15", "windows-2025")
    } | {(os_, "3.14", "highest", "dev,baselines,parquet") for os_ in ("macos-15", "windows-2025")}


def test_a_pull_request_starts_four_of_the_nine_macos_jobs():
    # The free plan of GitHub runs five macOS jobs at a time, and one that waits too long for a
    # runner is cancelled (D-246). Every required check stays on pull requests; main, the
    # weekly runs and a start by hand have all nine.
    ends = ("Python 3.11, lowest-direct", "Python 3.14, highest")
    kept = [f"{job} (macos-15, {end})" for job in ("Golden", "Test") for end in ends]
    moved = [f"Golden (macos-15, numpy {minor})" for minor in ("2.2", "2.3", "2.4")]
    moved += [f"Reproduce (macos-15, {end})" for end in ends]
    assert sorted(macos_jobs("pull_request")) == sorted(kept)
    for event in ("push", "schedule", "workflow_dispatch"):
        assert sorted(macos_jobs(event)) == sorted(kept + moved)
    assert {name for name in runbook_required_checks() if "macos" in name} <= set(kept)
    for job in CI["jobs"].values():  # the other systems lose nothing
        everywhere, here = (
            [cell for cell in expand(job, event) if cell.get("os") != "macos-15"]
            for event in ("push", "pull_request")
        )
        assert everywhere == here


def test_golden_covers_three_systems_at_both_ends():
    golden = CI["jobs"]["golden"]
    cells = {(c["os"], c["python"], c["resolution"]) for c in expand(golden)}
    assert cells == {
        (os_, python, resolution)
        for os_ in FIXED_LABELS
        for python, resolution in (("3.11", "lowest-direct"), ("3.14", "highest"))
    }
    assert runs(golden)[-1] == (
        "python -m pytest tests/golden tests/test_rng.py tests/test_frozen.py "
        "tests/test_reproducibility.py"
    )
    assert 'uv pip install --resolution ${{ matrix.resolution }} -e ".[dev]"' in runs(golden)


def test_golden_numpy_matrix_is_the_middle_of_verified_numpy():
    verified = tool.read_verified_numpy(ROOT)
    assert verified is not None, "VERIFIED_NUMPY in insbench/_numpy.py"
    job = CI["jobs"]["golden-numpy"]
    assert job["strategy"]["matrix"]["numpy"] == [f"{a}.{b}" for a, b in verified[1:-1]]
    # A release is verified only if it passed on the three systems of the stability contract.
    assert job["strategy"]["matrix"]["os"] == CI["jobs"]["golden"]["strategy"]["matrix"]["os"]
    assert job["runs-on"] == "${{ matrix.os }}"
    assert runs(job)[-1] == "python -m pytest tests/golden tests/test_rng.py tests/test_frozen.py"


def test_required_check_names_equal_the_jobs_and_the_runbook():
    names = [name for job_id in REQUIRED_JOBS for name in check_names(CI["jobs"][job_id])]
    assert len(names) == len(set(names)) == 15
    assert "Test (Linux, Python 3.11)" in names
    assert "Golden (macos-15, Python 3.14, highest)" in names
    assert names == runbook_required_checks()
    every = [name for job in CI["jobs"].values() for name in check_names(job)]
    assert len(every) == len(set(every)), "check names are unique"


def test_docs_job():
    docs = CI["jobs"]["docs"]
    assert docs["name"] == "Documentation site"
    assert 'uv pip install -e ".[docs]"' in runs(docs)
    site = step_named(docs, "Leaderboard page from an empty results directory")
    assert "if" not in site  # a missing file has to fail, not to publish the placeholder page
    assert re.search(
        r"python -m leaderboard\.build_site --results \S+ --amendments leaderboard/amendments "
        r"--rules leaderboard/rules --suite suite-2027\.1 --out docs/leaderboard",
        site["run"],
    )
    assert runs(docs)[-1] == "mkdocs build --strict"


def smoke_test(job: dict[str, Any]) -> str:
    return str(step_named(job, "Smoke test of the wheel in a clean environment")["run"])


BUILD = "uv build --build-constraints leaderboard/env/build.txt --require-hashes"
"""The wheel of a release runs beside the key of a suite later, so its back end is pinned."""


def test_package_job():
    package = CI["jobs"]["package"]
    assert package["name"] == "Package"
    assert uses(package, "actions/checkout")[0]["with"]["fetch-depth"] == 0
    commands = runs(package)
    assert commands[:4] == [
        BUILD,
        "uvx --from twine==7.0.0 twine check --strict dist/*",
        "python tools/release_check.py dist dist",
        "python tools/release_check.py source --dry-run",
    ]
    assert_smoke_test(smoke_test(package))


def assert_smoke_test(script: str) -> None:
    lines = script.splitlines()
    assert lines[0] == 'uv venv "$RUNNER_TEMP/wheel-env"'
    assert lines[1] == 'uv pip install --python "$RUNNER_TEMP/wheel-env" dist/*.whl'
    # Outside the checkout, or `import insbench` would find the source tree.
    assert lines[2] == 'cd "$RUNNER_TEMP"'
    assert "len(insbench.make_task(0, n_policies=1000).data)" in lines[3]
    assert "'wheel-env' in pathlib.Path(insbench.__file__).parts" in lines[4]
    assert lines[5] == '"$RUNNER_TEMP/wheel-env/bin/insbench" --version'


# --- nightly.yml -----------------------------------------------------------------------


def test_weekly_triggers_and_jobs():
    assert NIGHTLY["name"] == "Weekly"
    assert triggers(NIGHTLY) == {"schedule": [{"cron": "17 3 * * 1"}], "workflow_dispatch": None}
    assert set(NIGHTLY["jobs"]) == set(WEEKLY)  # no d071 job (D-179)
    for job_id, (command, timeout) in WEEKLY.items():
        job = NIGHTLY["jobs"][job_id]
        assert job["runs-on"] == "ubuntu-24.04"
        assert job["timeout-minutes"] == timeout
        assert uses(job, "astral-sh/setup-uv")[0]["with"]["python-version"] == "3.14"
        install = runs(job)[0]
        extras = '-e ".[dev,baselines,parquet]"'
        prerelease = "--prerelease allow " if job_id == "prerelease" else ""
        assert install == f"uv pip install {prerelease}{extras}"
        assert any(command in run for run in runs(job)), job_id
    assert NIGHTLY["jobs"]["prerelease"]["continue-on-error"] is True
    assert [j for j, job in NIGHTLY["jobs"].items() if "continue-on-error" in job] == ["prerelease"]


# --- release.yml -----------------------------------------------------------------------


def run_bash(
    script: str, tmp_path: Path, env: dict[str, str], fake_python: str
) -> subprocess.CompletedProcess[str]:
    """Run a workflow ``run:`` script with bash -e, with a fake ``python`` first on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    python = bin_dir / "python"
    python.write_text("#!/usr/bin/env bash\n" + fake_python, encoding="utf-8")
    python.chmod(0o755)
    summary = tmp_path / "summary.md"
    full = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_STEP_SUMMARY": str(summary),
        **env,
    }
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        env=full,
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_triggers():
    assert RELEASE["name"] == "Release"
    on = triggers(RELEASE)
    assert set(on) == {"push", "workflow_dispatch"}
    assert on["push"] == {"tags": ["v[0-9]+.[0-9]+.[0-9]+"]}
    assert on["workflow_dispatch"] == {
        "inputs": {
            "dry_run": {
                "description": "build and check only; publishing happens only from a pushed tag",
                "type": "boolean",
                "required": True,
                "default": True,
            }
        }
    }
    assert RELEASE["permissions"] == {"contents": "read"}
    assert RELEASE["concurrency"] == {"group": "release", "cancel-in-progress": False}


def permission_blocks(document: dict[Any, Any]) -> Iterator[tuple[str, dict[str, str]]]:
    yield "top", document["permissions"]
    for job_id, job in document["jobs"].items():
        if "permissions" in job:
            yield job_id, job["permissions"]


def test_release_permissions_and_jobs():
    jobs = RELEASE["jobs"]
    assert set(jobs) == {"build", "check", "publish", "draft-release"}
    blocks = dict(permission_blocks(RELEASE))
    assert [where for where, b in blocks.items() if b.get("id-token") == "write"] == ["publish"]
    assert [where for where, b in blocks.items() if b.get("contents") == "write"] == [
        "draft-release"
    ]
    assert blocks["publish"] == {"id-token": "write"}
    assert blocks["draft-release"] == {"contents": "write"}
    assert blocks["build"] == blocks["check"] == {"contents": "read"}
    publish = jobs["publish"]
    assert publish["needs"] == ["build", "check"]
    assert publish["if"] == TAG_CONDITION
    assert publish["environment"] == {"name": "pypi", "url": "https://pypi.org/p/insbench"}
    assert [s["uses"].split("@")[0] for s in steps(publish)] == [
        "actions/download-artifact",
        "pypa/gh-action-pypi-publish",
    ]
    assert steps(publish)[0]["with"] == {"name": "dist", "path": "dist"}
    assert "with" not in steps(publish)[1]  # trusted publishing: no password, no token
    draft = jobs["draft-release"]
    assert draft["needs"] == "publish"
    assert draft["if"] == TAG_CONDITION
    assert [job_id for job_id, job in jobs.items() if "environment" in job] == ["publish"]
    for job in jobs.values():
        for step in uses(job, "astral-sh/setup-uv"):
            assert step["with"]["enable-cache"] is False  # artifacts are published


def test_release_build_steps():
    build = RELEASE["jobs"]["build"]
    assert steps(build)[0]["name"] == "Publishing only from a pushed tag"
    assert uses(build, "actions/checkout")[0]["with"]["fetch-depth"] == 0
    # Nothing that is not pinned by hash runs before the files are uploaded, uv included.
    # It is the uv that runs beside the key (tests/test_workflows.py states the checksum).
    action = yaml.safe_load(read(".github/actions/scoring-env/action.yml"))["runs"]
    for job in (build, RELEASE["jobs"]["check"]):
        (mine,), (beside_the_key,) = (
            uses(job, "astral-sh/setup-uv"),
            uses(action, "astral-sh/setup-uv"),
        )
        for name in ("version", "checksum"):
            assert mine["with"][name] == beside_the_key["with"][name]
    assert runs(build)[2:] == [BUILD, "python tools/release_check.py dist dist"]
    upload = uses(build, "actions/upload-artifact")
    assert upload[0]["with"]["name"] == "dist"
    assert upload[0]["with"]["retention-days"] == 7
    assert steps(build)[-1] is upload[0]


def test_release_check_steps():
    check = RELEASE["jobs"]["check"]
    assert check["needs"] == "build"
    assert "if" not in check
    assert uses(check, "actions/download-artifact")[0]["with"] == {"name": "dist", "path": "dist"}
    assert not uses(check, "actions/upload-artifact")
    assert runs(check)[0] == "uvx --from twine==7.0.0 twine check --strict dist/*"
    assert_smoke_test(smoke_test(check))


def test_draft_release_steps():
    draft = RELEASE["jobs"]["draft-release"]
    notes = step_named(draft, "Release notes from CHANGELOG.md")["run"]
    expected = 'python tools/release_check.py notes "$GITHUB_REF_NAME" > "$RUNNER_TEMP/notes.md"'
    assert notes == expected
    create = step_named(draft, "Draft release")
    assert create["env"] == {"GH_TOKEN": "${{ github.token }}"}
    command = " ".join(create["run"].split())
    assert command.startswith('gh release create "$GITHUB_REF_NAME"')
    for part in ("--draft", "--verify-tag", '--notes-file "$RUNNER_TEMP/notes.md"', "dist/*"):
        assert part in command


@ON_POSIX
@pytest.mark.parametrize(
    ("event", "dry_run", "status"),
    [
        ("workflow_dispatch", "true", 0),
        ("workflow_dispatch", "false", 1),
        ("workflow_dispatch", "", 1),
        ("push", "", 0),
    ],
)
def test_release_guard_refuses_a_publishing_dispatch(tmp_path, event, dry_run, status):
    guard = steps(RELEASE["jobs"]["build"])[0]
    assert guard["env"] == {"DRY_RUN": "${{ inputs.dry_run }}"}
    env = {"GITHUB_EVENT_NAME": event, "DRY_RUN": dry_run}
    done = run_bash(guard["run"], tmp_path, env, "exit 0\n")
    assert done.returncode == status
    message = "release.yml publishes only from a pushed tag vX.Y.Z; run it with dry_run=true"
    assert (message in done.stdout) == (status == 1)


@ON_POSIX
@pytest.mark.parametrize(
    ("event", "arguments"),
    [
        ("push", "tools/release_check.py source --tag v1.2.3"),
        ("workflow_dispatch", "tools/release_check.py source --dry-run"),
    ],
)
def test_release_source_checks_by_event(tmp_path, event, arguments):
    script = step_named(RELEASE["jobs"]["build"], "Source checks")["run"]
    env = {"GITHUB_EVENT_NAME": event, "GITHUB_REF_NAME": "v1.2.3"}
    done = run_bash(script, tmp_path, env, f'echo "$@" > "{tmp_path}/args"\n')
    assert done.returncode == 0
    assert (tmp_path / "args").read_text().split() == arguments.split()


# --- tools/release_check.py on the tree ------------------------------------------------


@pytest.mark.parametrize("check", ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S9", "S10"])
def test_source_check_holds_on_the_tree(check):
    assert tool.SOURCE_CHECKS[check](ROOT, tool.read_version(ROOT)) == []


def test_version_is_read_from_the_file():
    assert tool.read_version(ROOT) == insbench.__version__


def test_hash_constants_are_set_together_with_their_files():
    for constant in (tool.PRE_1_0_HISTORY_SHA256, tool.PUBLIC_API_1_0_0_SHA256):
        assert constant is None or re.fullmatch(r"[0-9a-f]{64}", constant)
    api = ROOT / "tests" / "api" / "public_api_1.0.0.json"
    if api.is_file():
        assert tool.text_sha256(api.read_bytes()) == tool.PUBLIC_API_1_0_0_SHA256
    else:
        assert tool.PUBLIC_API_1_0_0_SHA256 is None


def test_text_hash_ignores_windows_line_ends():
    assert tool.text_sha256(b"a\r\nb\r\n") == tool.text_sha256("a\nb\n")


def test_invalid_arguments_exit_2(tmp_path):
    for argv in (
        [],
        ["source"],
        ["source", "--dry-run", "--tag", "v1.0.0"],
        ["manifest-commit", "--suite", "../etc"],
        ["manifest-commit"],
        ["publish"],
    ):
        with pytest.raises(SystemExit) as stop:
            tool.main(argv, root=ROOT)
        assert stop.value.code == 2, argv
    assert tool.main(["source", "--dry-run"], root=tmp_path) == 2  # not a repository root


# --- temporary trees and repositories --------------------------------------------------

HISTORY_BODY = "#### Added\n\n- Everything of versions 0.1.0.dev0 to 0.4.0.dev0."


def changelog(version: str, *, dated: bool = True, history: bool = True) -> str:
    text = "# Changelog\n\nPreamble.\n\n## [Unreleased]\n\n"
    if dated and tool.is_final(version):
        text += f"## [{version}] - 2027-01-15\n\nFirst release.\n\n### Summary\n\n- Levels 0-4.\n\n"
    if history:
        text += f"## Development history before 1.0 (never released)\n\n{HISTORY_BODY}\n"
    return text


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def source_tree(version: str, **changelog_options: bool) -> dict[str, str]:
    """Return a tree on which S1-S10 hold for ``version``."""
    status = tool.STABLE if tool.is_final(version) else tool.BETA
    classifiers = f'["{status}", "Typing :: Typed"]'
    return {
        "pyproject.toml": f'[project]\nname = "insbench"\nclassifiers = {classifiers}\n',
        "insbench/__init__.py": f'"""Fake."""\n\n__version__ = "{version}"\n',
        "insbench/_numpy.py": "VERIFIED_NUMPY: Final = ((2, 1), (2, 2))\n",
        "CITATION.cff": f"cff-version: 1.2.0\nversion: {version}\nlicense: MIT\n",
        "CHANGELOG.md": changelog(version, **changelog_options),
        "docs/stability.md": "# Stability\n\nVerified numpy releases: 2.1, 2.2.\n",
        "tests/golden/frozen_major_1.json": '{"major": 1}\n',
        "tests/api/public_api.json": "{}\n",
        "tests/api/public_api_1.0.0.json": '{"version": "1.0.0"}\n',
    }


@pytest.fixture
def constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the hash constants of the tool to those of the fake trees."""
    monkeypatch.setattr(tool, "PRE_1_0_HISTORY_SHA256", tool.text_sha256(HISTORY_BODY))
    monkeypatch.setattr(tool, "PUBLIC_API_1_0_0_SHA256", tool.text_sha256('{"version": "1.0.0"}\n'))


@pytest.fixture
def git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    """Run git in a temporary repository with an empty configuration; return stdout."""
    config = tmp_path / "gitconfig"
    config.write_text(
        "[init]\n\tdefaultBranch = main\n[commit]\n\tgpgsign = false\n", encoding="utf-8"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")

    def run(repo: Path, *args: str) -> str:
        done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    return run


def commit(git: Callable[..., str], repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def record_template() -> str:
    text = (ROOT / "docs" / "release-records" / "README.md").read_text(encoding="utf-8")
    match = re.search(r"```markdown\n(.*?)```", text, re.DOTALL)
    assert match is not None
    return match.group(1)


def fill_record(version: str, tagged: str, *, drop: str | None = None) -> str:
    """Return the template of docs/release-records/README.md, filled in."""
    lines = []
    for line in record_template().splitlines():
        if drop is not None and line.startswith(f"| {drop} |"):
            continue
        line = line.replace("<version>", version).replace("<run URL>", RUN_URL, 1)
        line = line.replace("<run URL>", f"{RUN_URL}1")
        line = line.replace("<YYYY-MM-DD>", "2027-01-15").replace(
            "<result per world set>", "pass in both"
        )
        if line.startswith("- Tagged commit:"):
            line = line.replace("<40 hex>", tagged)
        lines.append(line.replace("<40 hex>", "0" * 40))
    return "\n".join(lines) + "\n"


def test_record_template_has_the_seven_gates():
    template = record_template()
    gates = re.findall(r"^\| (G\d) \|", template, re.MULTILINE)
    assert gates == list(tool.GATES)
    assert tool.record_problems(fill_record("1.0.0", "a" * 40), "a" * 40) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.replace("| green |", "| red |", 1), "gate G1: result 'red'"),
        (
            lambda r: r.replace(f"| {RUN_URL} | green |", "| none | green |", 1),
            "gate G1: no run URL",
        ),
        (lambda r: r.replace(f"{RUN_URL}; {RUN_URL}1", RUN_URL), "gate G5: one run URL"),
        (
            lambda r: r.replace(f"{RUN_URL}; {RUN_URL}1", f"{RUN_URL}; {RUN_URL}"),
            "gate G5: one run URL",
        ),
        (lambda r: r.replace("run and reported", "pending"), "gate G7"),
        (
            lambda r: r.replace("- Tagged commit: " + "a" * 40, "- Tagged commit: " + "b" * 40),
            "tagged commit",
        ),
    ],
)
def test_record_problems(change, message):
    problems = tool.record_problems(change(fill_record("1.0.0", "a" * 40)), "a" * 40)
    assert [p.check for p in problems] == ["T3"]
    assert message in problems[0].text


def test_g4_may_be_green_except_the_d071_criterion():
    record = fill_record("1.0.0", "a" * 40)
    g4 = next(line for line in record.splitlines() if line.startswith("| G4 |"))
    changed = record.replace(
        g4, g4.replace("| green |", "| green except the D-071 criterion (G7) |")
    )
    assert tool.record_problems(changed, "a" * 40) == []


def release_repo(
    tmp_path: Path,
    git: Callable[..., str],
    *,
    version: str = "1.0.0",
    files: dict[str, str] | None = None,
    drop_gate: str | None = None,
    later: dict[str, str] | None = None,
) -> Path:
    """Return a repository whose HEAD is the tagged commit and whose origin/main adds the record."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(repo, files if files is not None else source_tree(version))
    tagged = commit(git, repo, "X+1")
    git(repo, "checkout", "-q", "-b", "record")
    write(
        repo, {f"docs/release-records/{version}.md": fill_record(version, tagged, drop=drop_gate)}
    )
    write(repo, later or {})
    record = commit(git, repo, "release record")
    git(repo, "update-ref", "refs/remotes/origin/main", record)
    git(repo, "checkout", "-q", "--detach", tagged)
    return repo


def run_tool(
    argv: list[str], root: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[int, list[str]]:
    status = tool.main(argv, root=root)
    err = capsys.readouterr().err
    return status, [
        line.split(":")[1].strip() for line in err.splitlines() if line.startswith("release_check:")
    ]


@NEEDS_GIT
def test_source_tag_accepts_a_release(tmp_path, git, constants, capsys):
    repo = release_repo(tmp_path, git)
    assert run_tool(["source", "--tag", "v1.0.0"], repo, capsys) == (0, [])


@NEEDS_GIT
@pytest.mark.parametrize(
    ("status", "practice", "expected"),
    [("open-only", False, (1, ["T5"])), ("open-only", True, (0, [])), ("retired", False, (0, []))],
)
def test_source_tag_needs_a_complete_suite(
    tmp_path, git, constants, capsys, status, practice, expected
):
    # The release merge X has an open-only manifest; the tag belongs on X+1 (D-164).
    data = "insbench/suite/data/suite-test"
    files = source_tree("1.0.0") | {
        f"{data}/definition.json": json.dumps(COMMITTED | {"practice": practice}),
        f"{data}/manifest.json": json.dumps({"status": status, "key_commitment": "ab" * 32}),
    }
    repo = release_repo(tmp_path, git, files=files)
    assert run_tool(["source", "--tag", "v1.0.0"], repo, capsys) == expected


@NEEDS_GIT
@pytest.mark.parametrize(
    ("case", "failed"),
    [
        ("wrong tag", "T1"),
        ("dev version", "T1"),
        ("no changelog section", "S4"),
        ("no gate row", "T3"),
        ("another file after the tagged commit", "T4"),
        ("not on main", "T2"),
    ],
)
def test_source_tag_refuses(tmp_path, git, constants, capsys, case, failed):
    tag = "v1.0.0"
    if case == "wrong tag":
        repo, tag = release_repo(tmp_path, git), "v1.0.1"
    elif case == "dev version":
        repo, tag = release_repo(tmp_path, git, version="1.0.0.dev0"), "v1.0.0.dev0"
    elif case == "no changelog section":
        files = source_tree("1.0.0")
        files["CHANGELOG.md"] = changelog("1.0.0", dated=False)
        repo = release_repo(tmp_path, git, files=files)
    elif case == "no gate row":
        repo = release_repo(tmp_path, git, drop_gate="G5")
    elif case == "another file after the tagged commit":
        repo = release_repo(
            tmp_path, git, later={"insbench/__init__.py": '__version__ = "1.0.0"\n# x\n'}
        )
    else:
        repo = release_repo(tmp_path, git)
        git(repo, "checkout", "-q", "--orphan", "elsewhere")
        git(repo, "commit", "-q", "-m", "unrelated")
    status, checks = run_tool(["source", "--tag", tag], repo, capsys)
    assert status == 1
    assert failed in checks


@NEEDS_GIT
def test_source_dry_run_on_a_pre_release_tree(tmp_path, git, constants, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    write(repo, source_tree("1.0.0rc1"))
    assert run_tool(["source", "--dry-run"], repo, capsys) == (0, [])
    write(repo, {"CITATION.cff": "cff-version: 1.2.0\nversion: 1.0.0rc2\n"})
    assert run_tool(["source", "--dry-run"], repo, capsys) == (1, ["S2"])


def test_source_checks_refuse_inconsistent_trees(tmp_path, constants):
    write(tmp_path, source_tree("1.0.0"))
    assert tool.source_problems(tmp_path) == []
    pending = "Verified numpy releases: 2.1, 2.2 (macOS arm64 only, CI pending).\n"
    # A malformed version that CITATION.cff and the classifier agree with: only S1 fails.
    malformed = {
        "insbench/__init__.py": '__version__ = "1.0"\n',
        "CITATION.cff": "cff-version: 1.2.0\nversion: 1.0\n",
        "pyproject.toml": f'[project]\nclassifiers = ["{tool.BETA}"]\n',
    }
    cases: list[tuple[dict[str, str], str]] = [
        (malformed, "S1"),
        ({"pyproject.toml": f'[project]\nclassifiers = ["{tool.BETA}"]\n'}, "S3"),
        ({"CHANGELOG.md": changelog("1.0.0").replace("- Everything", "- Nearly everything")}, "S4"),
        ({"CHANGELOG.md": changelog("1.0.0").replace("2027-01-15", "2027-02-30")}, "S4"),
        ({"CHANGELOG.md": changelog("1.0.0", history=False)}, "S4"),
        ({"tests/golden/frozen_major_1.json": '{"major": 2}\n'}, "S5"),
        ({"tests/api/public_api_1.0.0.json": "{}\n"}, "S6"),
        ({"docs/stability.md": pending}, "S7"),
        ({"docs/stability.md": "Verified numpy releases: 2.1.\n"}, "S7"),
        # Wrapped as in the real README, so that the phrase spans two lines.
        ({"README.md": "# insbench\n\ninsbench is not on\nPyPI yet.\n"}, "S10"),
        ({"README.md": "# insbench\n\nSee [the spec](docs/spec.md).\n"}, "S10"),
        ({"docs/suite.md": "The hidden tasks do not exist yet.\n"}, "S10"),
    ]
    for files, check in cases:
        write(tmp_path, source_tree("1.0.0"))
        write(tmp_path, files)
        assert {p.check for p in tool.source_problems(tmp_path)} == {check}, files


COMMITTED = {"practice": False, "key_commitment": "ab" * 32}


@pytest.mark.parametrize(
    ("version", "definition", "manifest_key", "problem"),
    [
        ("1.0.0", COMMITTED, "ab" * 32, None),
        ("1.0.0", COMMITTED | {"key_commitment": None}, None, "has no key_commitment"),
        ("1.0.0", COMMITTED, None, "of the manifest differs"),
        ("1.0.0", COMMITTED | {"key_commitment": None, "practice": True}, None, None),
        ("1.0.0rc1", COMMITTED | {"key_commitment": None}, None, None),
    ],
)
def test_a_final_version_needs_the_key_commitment(
    tmp_path, version, definition, manifest_key, problem
):
    manifest_ = {"status": "open-only", "key_commitment": manifest_key}
    data = "insbench/suite/data/suite-test"
    write(tmp_path, source_tree(version))
    write(tmp_path, {f"{data}/definition.json": json.dumps(definition)})
    write(tmp_path, {f"{data}/manifest.json": json.dumps(manifest_)})
    found = tool.check_s9(tmp_path, version)
    assert [problem in text for text in found] == ([] if problem is None else [True])


def test_the_status_texts_are_checked_only_at_a_final_version(tmp_path, constants):
    good = "# insbench\n\n[Site](https://example.org/) and [below](#use).\n\n## Use\n"
    stale = "**Status: pre-alpha.** [Spec](docs/spec.md)\n"
    write(tmp_path, source_tree("1.0.0") | {"README.md": good})
    assert tool.source_problems(tmp_path) == []
    write(tmp_path, source_tree("1.0.0rc1") | {"README.md": stale})
    assert tool.source_problems(tmp_path) == []


def test_unset_history_hash_reports_the_hash_found(tmp_path):
    write(tmp_path, source_tree("1.0.0.dev0"))
    [problem] = tool.check_s4(tmp_path, "1.0.0.dev0")
    assert tool.text_sha256(HISTORY_BODY) in problem


# --- manifest-commit: the rule X..X+1 (D-164) ------------------------------------------

SUITE = "suite-test"
MANIFEST = f"insbench/suite/data/{SUITE}/manifest.json"


def manifest(
    status: str,
    generator: str | None,
    *,
    open_rows: int = 160000,
    key: str = "ab",
    scale: float = 1.0,
) -> str:
    """Return a manifest; only one with a generator knows the bytes of its files (§14.6.4)."""
    fields = ("abssum", "max", "min", "sum", "sumsq", "wsum")
    digest = {"kind": "float", "n": open_rows, "nan_sha256": "ef" * 32}
    file = {
        "path": "L0-O01/train.csv.gz",
        "rows": open_rows,
        "bytes": None if generator is None else 7,
        "sha256": None if generator is None else "cd" * 32,
        "columns": [{"name": "x", "digest": digest | dict.fromkeys(fields, 0.1 * scale)}],
    }
    tasks = [{"task": "L0-O01", "visibility": "open", "files": [file]}]
    if status == "complete":
        tasks.append({"task": "L0-H01", "visibility": "hidden", "files": []})
    document = {
        "schema": "insbench.suite.manifest/1",
        "suite": SUITE,
        "status": status,
        "key_commitment": key * 32,
        "generator": None if generator is None else {"commit": generator},
        "tasks": tasks,
    }
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def suite_repo(
    tmp_path: Path, git: Callable[..., str], *, merge: bool = False, **change: Any
) -> Path:
    """Return a repository at X+1 (or later): X open-only, X+1 the complete manifest."""
    repo = tmp_path / "suite-repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write(
        repo,
        {
            "pyproject.toml": "[project]\n",
            "CHANGELOG.md": "# Changelog\n",
            MANIFEST: manifest(change.get("x_status", "open-only"), None),
        },
    )
    builder = commit(git, repo, "X: Release 1.0.0")
    complete = manifest(
        "complete",
        builder,
        open_rows=change.get("open_rows", 160000),
        key=change.get("key", "ab"),
        scale=change.get("scale", 1.0),
    )
    if merge:
        git(repo, "checkout", "-q", "-b", "manifest")
    write(repo, {MANIFEST: complete, "CHANGELOG.md": "# Changelog\n\n- manifest\n"})
    write(repo, change.get("extra", {}))
    commit(git, repo, "X+1: suite manifest")
    if merge:
        git(repo, "checkout", "-q", "main")
        git(repo, "merge", "-q", "--no-ff", "-m", "Merge manifest", "manifest")
    write(repo, change.get("later", {"docs/release-records/1.0.0.md": "record\n"}))
    commit(git, repo, "X+2: release record")
    return repo


@NEEDS_GIT
@pytest.mark.parametrize("merge", [False, True])
def test_manifest_commit_accepts_x_plus_1(tmp_path, git, capsys, merge):
    repo = suite_repo(tmp_path, git, merge=merge)
    assert run_tool(["manifest-commit", "--suite", SUITE], repo, capsys) == (0, [])
    assert tool.check_s8(repo, None) == []


@NEEDS_GIT
def test_manifest_commit_allows_the_last_bits_of_another_platform(tmp_path, git, capsys):
    repo = suite_repo(tmp_path, git, scale=1 + 1e-13)
    assert run_tool(["manifest-commit", "--suite", SUITE], repo, capsys) == (0, [])


@NEEDS_GIT
@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"scale": 1 + 1e-9}, ["M3"]),
        ({"extra": {"insbench/config.py": "x = 1\n"}}, ["M1"]),
        ({"x_status": "complete"}, ["M2"]),
        ({"open_rows": 159999}, ["M3"]),
        ({"key": "cd"}, ["M4"]),
        ({"later": {MANIFEST: manifest("complete", "0" * 40)}}, ["M1"]),
    ],
)
def test_manifest_commit_refuses(tmp_path, git, capsys, change, failed):
    repo = suite_repo(tmp_path, git, **change)
    assert run_tool(["manifest-commit", "--suite", SUITE], repo, capsys) == (1, failed)
    assert tool.check_s8(repo, None)


@NEEDS_GIT
@pytest.mark.parametrize(
    ("definition", "checked"),
    [
        ('{"practice": true}', False),
        ('{"practice": false}', True),
        ('{"practice": "true"}', True),
        ("{}", True),
        (None, True),
    ],
)
def test_s8_leaves_out_practice_suites_only(tmp_path, git, definition, checked):
    repo = suite_repo(tmp_path, git, x_status="complete")  # breaks M2
    if definition is not None:
        write(repo, {f"insbench/suite/data/{SUITE}/definition.json": definition})
    assert bool(tool.check_s8(repo, None)) is checked


@NEEDS_GIT
def test_manifest_commit_refuses_a_changed_manifest_after_x_plus_1(tmp_path, git, capsys):
    repo = suite_repo(tmp_path, git)
    document = json.loads((repo / MANIFEST).read_text(encoding="utf-8"))
    document["retired"] = None
    write(repo, {MANIFEST: json.dumps(document)})
    commit(git, repo, "a later change")
    assert run_tool(["manifest-commit", "--suite", SUITE], repo, capsys) == (1, ["M4"])


@NEEDS_GIT
def test_manifest_commit_needs_an_open_only_manifest_at_x(tmp_path, git, capsys):
    repo = suite_repo(tmp_path, git)
    builder = json.loads((repo / MANIFEST).read_text(encoding="utf-8"))["generator"]["commit"]
    git(repo, "checkout", "-q", "--detach", builder)
    assert run_tool(["manifest-commit", "--suite", SUITE], repo, capsys) == (1, ["M1"])


# --- dist: minimal distributions -------------------------------------------------------

VERSION = "1.0.0"
INFO = f"insbench-{VERSION}.dist-info"
METADATA = (
    f"Metadata-Version: 2.4\nName: insbench\nVersion: {VERSION}\nLicense-Expression: MIT\n"
    "Requires-Dist: numpy<3,>=2.1\nRequires-Dist: pandas>=2.2.3\n"
    "Requires-Dist: lightgbm>=4.5.0; extra == 'baselines'\n\nDescription.\n"
)


def good_wheel() -> dict[str, str]:
    return {
        "insbench/__init__.py": "",
        "insbench/py.typed": "",
        f"insbench/suite/data/{SUITE}/definition.json": "{}",
        f"insbench/suite/data/{SUITE}/manifest.json": "{}",
        f"{INFO}/METADATA": METADATA,
        f"{INFO}/WHEEL": "Wheel-Version: 1.0\n",
        f"{INFO}/RECORD": "",
        f"{INFO}/licenses/LICENSE": "MIT",
        f"{INFO}/licenses/DATA_LICENSE": "CC0",
    }


def good_sdist() -> dict[str, str]:
    files = {
        "PKG-INFO": METADATA,
        "pyproject.toml": "",
        ".gitignore": "",
        "LICENSE": "MIT",
        "DATA_LICENSE": "CC0",
        "README.md": "",
        "insbench/__init__.py": "",
        "tests/test_x.py": "",
        "tools/frozen_manifest.py": "",
        "docs/spec.md": "",
    }
    return {f"insbench-{VERSION}/{name}": text for name, text in files.items()}


def write_dist(directory: Path, wheel: dict[str, str], sdist: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".gitignore").write_text("*", encoding="utf-8")  # as uv build writes it
    with zipfile.ZipFile(directory / f"insbench-{VERSION}-py3-none-any.whl", "w") as archive:
        for name, text in wheel.items():
            archive.writestr(name, text)
    source = directory / "files"
    with tarfile.open(directory / f"insbench-{VERSION}.tar.gz", "w:gz") as archive:
        for name, text in sdist.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            archive.add(path, arcname=name)
    shutil.rmtree(source)


@pytest.fixture
def dist_root(tmp_path: Path) -> Path:
    """Return a source tree for the dist checks: version 1.0.0, one suite directory."""
    root = tmp_path / "root"
    include = '["insbench", "tests", "tools", "docs", "README.md", "LICENSE", "DATA_LICENSE"]'
    write(
        root,
        {
            "pyproject.toml": f"[tool.hatch.build.targets.sdist]\ninclude = {include}\n",
            "insbench/__init__.py": f'__version__ = "{VERSION}"\n',
            f"insbench/suite/data/{SUITE}/definition.json": "{}",
            f"insbench/suite/data/{SUITE}/manifest.json": "{}",
        },
    )
    return root


def test_dist_accepts_a_good_pair(tmp_path, dist_root, capsys):
    write_dist(tmp_path / "dist", good_wheel(), good_sdist())
    assert run_tool(["dist", str(tmp_path / "dist")], dist_root, capsys) == (0, [])


def drop(name: str) -> Callable[[dict[str, str]], None]:
    return lambda files: files.pop(name) and None


def add(name: str, text: str = "") -> Callable[[dict[str, str]], None]:
    return lambda files: files.update({name: text})


SDIST = f"insbench-{VERSION}/"
DIST_CASES: dict[
    str,
    tuple[str, Callable[[dict[str, str]], None] | None, Callable[[dict[str, str]], None] | None],
] = {
    "a file outside the package in the wheel": ("D2", add("conftest.py"), None),
    "no py.typed": ("D2", drop("insbench/py.typed"), None),
    "no suite manifest in the wheel": (
        "D2",
        drop(f"insbench/suite/data/{SUITE}/manifest.json"),
        None,
    ),
    "wrong version in the metadata": (
        "D3",
        add(f"{INFO}/METADATA", METADATA.replace("Version: 1.0.0", "Version: 1.0.1")),
        None,
    ),
    "wrong numpy bound": (
        "D3",
        add(f"{INFO}/METADATA", METADATA.replace("numpy<3,>=2.1", "numpy>=2.0")),
        None,
    ),
    "no DATA_LICENSE in the wheel": ("D4", drop(f"{INFO}/licenses/DATA_LICENSE"), None),
    "no LICENSE in the sdist": ("D4", None, drop(SDIST + "LICENSE")),
    "a top-level entry outside the include list": ("D5", None, add(SDIST + "AGENTS.md")),
    "the paper": ("D5", None, add(SDIST + "docs/paper/paper.md")),
    "the leaderboard": ("D5", None, add(SDIST + "leaderboard/practice.key")),
    "the workflows": ("D5", None, add(SDIST + ".github/workflows/ci.yml")),
    "a truth table": ("D5", None, add(SDIST + "tests/L2-H01.truth.npz")),
    "an env file": ("D5", None, add(SDIST + "tests/.env")),
    "a member outside the prefix": ("D5", None, add("other/setup.py")),
}


@pytest.mark.parametrize("case", sorted(DIST_CASES))
def test_dist_refuses(tmp_path, dist_root, capsys, case):
    failed, change_wheel, change_sdist = DIST_CASES[case]
    wheel, sdist = good_wheel(), good_sdist()
    if change_wheel is not None:
        change_wheel(wheel)
    if change_sdist is not None:
        change_sdist(sdist)
    write_dist(tmp_path / "dist", wheel, sdist)
    status, checks = run_tool(["dist", str(tmp_path / "dist")], dist_root, capsys)
    assert status == 1
    assert checks == [failed]


def test_dist_refuses_extra_and_missing_files(tmp_path, dist_root, capsys):
    write_dist(tmp_path / "dist", good_wheel(), good_sdist())
    (tmp_path / "dist" / "insbench-0.9.0-py3-none-any.whl").write_bytes(b"")
    assert run_tool(["dist", str(tmp_path / "dist")], dist_root, capsys) == (1, ["D1"])
    (tmp_path / "dist" / f"insbench-{VERSION}.tar.gz").unlink()
    (tmp_path / "dist" / "insbench-0.9.0-py3-none-any.whl").unlink()
    assert run_tool(["dist", str(tmp_path / "dist")], dist_root, capsys) == (1, ["D1"])
    assert run_tool(["dist", str(tmp_path / "missing")], dist_root, capsys) == (1, ["D1"])


# --- notes -----------------------------------------------------------------------------


def test_notes_print_the_changelog_section(tmp_path, capsys):
    write(tmp_path, source_tree("1.0.0"))
    assert tool.main(["notes", "v1.0.0"], root=tmp_path) == 0
    assert capsys.readouterr().out == "First release.\n\n### Summary\n\n- Levels 0-4.\n"
    assert run_tool(["notes", "v1.0.1"], tmp_path, capsys) == (1, ["N1"])


def test_script_runs_from_the_repository_root(tmp_path):
    write(tmp_path, source_tree("1.0.0"))
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "release_check.py"), "notes", "v2.0.0"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    assert done.stderr == "release_check: N1: CHANGELOG.md has no section '## [2.0.0] - <date>'\n"


# --- community files -------------------------------------------------------------------

COMMUNITY = [
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/CODEOWNERS",
    ".github/dependabot.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/bug.yml",
    ".github/ISSUE_TEMPLATE/reproducibility.yml",
    ".github/ISSUE_TEMPLATE/leaderboard.yml",
    ".github/ISSUE_TEMPLATE/contact.yml",
    "docs/release.md",
    "docs/release-records/README.md",
]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
OWNER_HANDLE = "sobsobsobsobsob"
"""The repository owner's GitHub handle, public in the repository URL; CODEOWNERS names it."""


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_community_files_exist():
    assert [name for name in COMMUNITY if not (ROOT / name).is_file()] == []


def test_citation_agrees_with_the_package():
    citation = yaml.safe_load(read("CITATION.cff"))
    project = PYPROJECT["project"]
    assert citation["cff-version"] == "1.2.0"
    assert citation["type"] == "software"
    assert citation["version"] == insbench.__version__
    assert citation["license"] == project["license"] == "MIT"
    assert citation["authors"] == project["authors"] == [{"name": "The insbench contributors"}]
    assert citation["repository-code"] == project["urls"]["Source"]
    assert citation["title"].startswith("insbench")


@pytest.mark.parametrize("name", COMMUNITY)
def test_no_personal_data(name):
    text = read(name)
    assert re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) == []
    handles = set(re.findall(r"(?<![\w/.@-])@([A-Za-z0-9-]+)", text))
    assert handles <= ({OWNER_HANDLE} if name == ".github/CODEOWNERS" else set())


def test_codeowners():
    rules = [
        line.split()
        for line in read(".github/CODEOWNERS").splitlines()
        if line and not line.startswith("#")
    ]
    assert rules == [
        ["*", f"@{OWNER_HANDLE}"],
        ["/.github/", f"@{OWNER_HANDLE}"],
        ["/insbench/suite/", f"@{OWNER_HANDLE}"],
        ["/leaderboard/", f"@{OWNER_HANDLE}"],
        ["/leaderboard/submissions/"],  # no code owner: submissions are never merged
    ]


def test_security_policy_and_code_of_conduct_use_private_reporting():
    security = read("SECURITY.md")
    assert "**Security** tab" in security
    assert "**Report a vulnerability**" in security
    assert "Do not open a public issue or pull request that demonstrates a leak" in security
    assert "Report a vulnerability" in read("CODE_OF_CONDUCT.md")


def test_dependabot_updates_the_pinned_actions_only():
    config = yaml.safe_load(read(".github/dependabot.yml"))
    assert config["version"] == 2
    (update,) = config["updates"]
    assert update["package-ecosystem"] == "github-actions"
    # One action has one pin everywhere, so an update has to reach both places at once.
    assert update["directories"] == ["/", "/.github/actions/*"]
    assert [group["group-by"] for group in update["groups"].values()] == ["dependency-name"]


def test_issue_forms():
    config = yaml.safe_load(read(".github/ISSUE_TEMPLATE/config.yml"))
    assert config["blank_issues_enabled"] is False
    labels = set()
    for name in ("bug", "reproducibility", "leaderboard", "contact"):
        form = yaml.safe_load(read(f".github/ISSUE_TEMPLATE/{name}.yml"))
        assert form["name"]
        assert form["description"]
        ids = [item["id"] for item in form["body"] if "id" in item]
        assert len(ids) == len(set(ids))
        labels |= set(form.get("labels", ()))
    assert labels == {"bug", "reproducibility", "leaderboard-dispute"}
    # The labels that GitHub does not create by default are created in runbook step 13.
    step_13 = runbook_steps()[13]
    assert "gh label create leaderboard-dispute" in step_13
    assert "gh label create reproducibility" in step_13


def test_pull_request_template_and_contributing():
    template = read(".github/PULL_REQUEST_TEMPLATE.md")
    for part in (
        "CHANGELOG.md",
        "python -m tests.test_public_api --write",
        "invariant 8",
        "docs/decisions.md",
    ):
        assert part in template
    contributing = read("CONTRIBUTING.md")
    for part in ("SECURITY.md", "CODE_OF_CONDUCT.md", "docs/release.md", "tools/release_check.py"):
        assert part in contributing


def test_sdist_leaves_out_the_paper():
    sdist = PYPROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]
    assert "docs/paper" in sdist["exclude"]
    assert {"PKG-INFO", "pyproject.toml"}.isdisjoint(sdist["include"])
    # without the slash a name matches in every directory, and leaderboard/README.md ships
    assert all(entry.startswith("/") for entry in sdist["include"])


# --- the owner runbook -----------------------------------------------------------------


def runbook_steps() -> dict[int, str]:
    """Return the text of each step of docs/release.md, keyed by its number."""
    found: dict[int, str] = {}
    number = None
    for line in read("docs/release.md").splitlines():
        match = re.match(r"### Step (\d+)\. ", line)
        if match:
            number = int(match.group(1))
            assert number not in found
            found[number] = line + "\n"
        elif line.startswith("## "):
            number = None
        elif number is not None:
            found[number] += line + "\n"
    return found


def runbook_required_checks() -> list[str]:
    match = re.search(r"```text\n(.*?)\n\s*```", runbook_steps()[9], re.DOTALL)
    assert match is not None
    return [line.strip() for line in match.group(1).splitlines()]


def test_runbook_keeps_the_step_numbers():
    steps_ = runbook_steps()
    assert list(steps_) == list(range(1, 27))
    void = [
        n for n, text in steps_.items() if "(void: answered on 2026-12-17)" in text.splitlines()[0]
    ]
    assert void == [5, 6, 16]


def test_runbook_cites_only_existing_steps():
    # A range is written with a hyphen or an en dash (U+2013).
    cited = re.findall(r"runbook steps? (\d+)(?:[-\u2013](\d+))?", read("docs/spec.md"))
    assert cited
    for first, last in cited:
        assert 1 <= int(first) <= int(last or first) <= 26
        if not last:
            assert int(first) not in (5, 6, 16)


def test_runbook_steps_of_the_release():
    steps_ = runbook_steps()
    assert "Defaults taken without your answer" not in steps_[7]
    assert "-f sample_streams" not in steps_[19]
    assert "suite-hidden.yml --ref main -f mode=build -f suite=suite-2027.1" in steps_[19]
    # D-164: the tag goes on X+1, the commit that the release record names, not on the
    # head of main (the record itself, X+2).
    assert "sed -n 's/^- Tagged commit: //p'" in steps_[23]
    assert 'git tag -s v1.0.0 -m "insbench 1.0.0" "$X1"' in steps_[23]
    assert "suite keygen --out ~/suite-2027.1.key --suite suite-2027.1" in steps_[17]
    assert "tag `v*` only" in steps_[12]
