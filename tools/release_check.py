"""Release checks of insbench (spec §14.13.6; D-164, D-181).

The script reads files and runs read-only ``git`` commands (``rev-parse``,
``merge-base --is-ancestor``, ``rev-list``, ``show``, ``diff``). It imports no
insbench module: versions are read from the files with regular expressions,
so it runs before the package is installed. Run it from the repository root::

    python tools/release_check.py source --dry-run              # S1-S10
    python tools/release_check.py source --tag vX.Y.Z           # S1-S10 and T1-T5
    python tools/release_check.py dist DIR                      # D1-D5: the built wheel and sdist
    python tools/release_check.py manifest-commit --suite SUITE # M1-M4: the rule X..X+1 of D-164
    python tools/release_check.py notes vX.Y.Z                  # N1: the CHANGELOG section

Exit status 0 when every check holds, 1 when one fails (one line per failed
check on stderr, ``release_check: <id>: <text>``), 2 for invalid arguments.

Readings of the specification (decision entries of package REL):

* Hashes of text files (``PRE_1_0_HISTORY_SHA256``,
  ``PUBLIC_API_1_0_0_SHA256``) are taken with LF line ends, so that a Windows
  checkout gives the same value.
* ``PRE_1_0_HISTORY_SHA256`` is ``None`` until the commit that moves the
  history of 0.1-0.4 into its own section of ``CHANGELOG.md``; while it is
  ``None``, S4 fails and prints the hash of the section as found.
* D1 ignores the ``.gitignore`` that ``uv build`` writes into its output
  directory; D5 accepts the ``.gitignore`` that hatchling adds to every sdist,
  and ``tools/``, which the sdist ships for ``tests/test_frozen.py`` (D-188).
"""

import argparse
import ast
import datetime
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Final, NamedTuple

PRE_1_0_HISTORY_SHA256: Final[str | None] = (
    "1b7f4f9d2d4607782ba411b02354d972a86e98746494c4d39fdcd3405f8a360f"
)
"""SHA-256 of the body of ``## Development history before 1.0`` in ``CHANGELOG.md`` (S4).

Set in the commit that moves the history of versions 0.1.0.dev0 to 0.4.0.dev0
into that section; afterwards the section is never edited (invariant 8).
"""
PUBLIC_API_1_0_0_SHA256: Final[str | None] = (
    "94c627bb0b8ba34dd124b784d3e98716729d4bab1142bd493c6322475d78c668"
)
"""SHA-256 of ``tests/api/public_api_1.0.0.json`` (S6); set by the release pull request."""

VERSION_PATTERN: Final = re.compile(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?")
"""The shape of ``insbench.__version__`` (spec §14.11.1)."""
FINAL_PATTERN: Final = re.compile(r"\d+\.\d+\.\d+")
"""A final version: no ``a``, ``b``, ``rc`` or ``.dev`` part."""
VERSION_LINE: Final = re.compile(r"""^__version__\s*=\s*["']([^"']*)["']\s*$""", re.MULTILINE)
CITATION_VERSION: Final = re.compile(
    r"""^version:\s*["']?([^"'\s#]*)["']?\s*(#.*)?$""", re.MULTILINE
)
BETA: Final = "Development Status :: 4 - Beta"
STABLE: Final = "Development Status :: 5 - Production/Stable"
UNRELEASED: Final = "## [Unreleased]"
HISTORY: Final = "## Development history before 1.0"
DATED_SECTION: Final = re.compile(r"^## \[([^\]]+)\] - (\S+)\s*$")
STABILITY_LINE: Final = re.compile(
    r"^\s*(?:[-*]\s+)?Verified numpy releases:\s*(?P<pairs>[^(\n]*?)"
    r"(?:\s*\((?P<label>[^)\n]*)\))?\.?\s*$",
    re.MULTILINE,
)
GATES: Final = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
"""The gate rows of a release record (spec §14.13.8)."""
RUN_URL: Final = re.compile(r"https://github\.com/[^/]+/[^/]+/actions/runs/\d+")
TAGGED_COMMIT: Final = re.compile(r"^- Tagged commit: ([0-9a-f]{40})\s*$", re.MULTILINE)
GATE_ROW: Final = re.compile(r"^\|\s*(G\d)\s*\|(.*)\|\s*$")
G4_RESULTS: Final = ("green", "green except the D-071 criterion (G7)")
RECORDS: Final = "docs/release-records"
SUITE_DATA: Final = "insbench/suite/data"
DIGEST_RTOL: Final = 1e-10  # float tolerance of a column digest (spec §14.6.3)
SUITE_NAME: Final = re.compile(r"suite-[A-Za-z0-9.-]+")
SDIST_ALWAYS: Final = ("PKG-INFO", "pyproject.toml", ".gitignore")
"""Top-level sdist entries besides the ``include`` list: written by hatchling itself."""
SDIST_FORBIDDEN: Final = ("docs/paper/", "leaderboard/", ".github/", "site/", "dist/")
"""Path prefixes that never enter the sdist (D5)."""
SDIST_FORBIDDEN_NAMES: Final = ("*.key", "*.truth.npz", ".env")
DIST_IGNORED: Final = (".gitignore",)
"""Files of the output directory that are not distributions (``uv build`` writes one)."""
NUMPY_SPECIFIERS: Final = frozenset({">=2.1", "<3"})
"""The numpy requirement of every release of major 1 (D-176)."""


class Problem(NamedTuple):
    """A failed check: its id and one line of text."""

    check: str
    text: str


class GitResult(NamedTuple):
    """Exit status and output of a git command."""

    status: int
    out: str
    err: str


# --- helpers ---------------------------------------------------------------------------


def git(root: Path, *args: str) -> GitResult:
    """Run a read-only git command in ``root``; status 127 when git is missing."""
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as error:
        return GitResult(127, "", str(error))
    return GitResult(done.returncode, done.stdout, done.stderr.strip())


def text_sha256(data: bytes | str) -> str:
    """Return the SHA-256 of a text with LF line ends (equal on a Windows checkout)."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def read_text(path: Path) -> str | None:
    """Return the text of a file (universal newlines), or ``None`` when it is missing."""
    return path.read_text(encoding="utf-8") if path.is_file() else None


def read_version(root: Path) -> str | None:
    """Return ``__version__`` as written in ``insbench/__init__.py``."""
    text = read_text(root / "insbench" / "__init__.py")
    match = VERSION_LINE.search(text or "")
    return match.group(1) if match else None


def is_final(version: str) -> bool:
    """Return whether a version has no pre-release or development part."""
    return FINAL_PATTERN.fullmatch(version) is not None


def read_pyproject(root: Path) -> dict[str, Any]:
    """Return the parsed ``pyproject.toml``."""
    with (root / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def headings(text: str) -> list[tuple[int, str]]:
    """Return index and text of every level-2 heading (``## ``) of a Markdown text."""
    return [
        (number, line.rstrip())
        for number, line in enumerate(text.splitlines())
        if line.startswith("## ")
    ]


def section_body(text: str, start: int) -> str:
    """Return the lines after heading line ``start`` up to the next level-2 heading."""
    lines = text.splitlines()
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start + 1 : end]).strip()


def history_body(text: str) -> str | None:
    """Return the body of ``## Development history before 1.0``, or ``None``."""
    for number, line in headings(text):
        if line == HISTORY or line.startswith(HISTORY + " "):
            return section_body(text, number)
    return None


def dated_sections(text: str) -> list[tuple[int, str, str]]:
    """Return index, version and date of every heading ``## [<version>] - <date>``."""
    found = []
    for number, line in headings(text):
        match = DATED_SECTION.match(line)
        if match:
            found.append((number, match.group(1), match.group(2)))
    return found


def valid_date(text: str) -> bool:
    """Return whether a text is a valid date ``YYYY-MM-DD``."""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) is None:
        return False
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def read_verified_numpy(root: Path) -> tuple[tuple[int, int], ...] | None:
    """Return ``VERIFIED_NUMPY`` as written in ``insbench/_numpy.py`` (parsed, not imported)."""
    text = read_text(root / "insbench" / "_numpy.py")
    if text is None:
        return None
    for node in ast.parse(text).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and [type(t) for t in node.targets] == [ast.Name]:
            target = node.targets[0]
            assert isinstance(target, ast.Name)
            name, value = target.id, node.value
        else:
            continue
        if name != "VERIFIED_NUMPY" or value is None:
            continue
        try:
            pairs = ast.literal_eval(value)
        except ValueError:
            return None
        if isinstance(pairs, tuple) and all(
            isinstance(p, tuple) and len(p) == 2 and all(type(v) is int for v in p) for p in pairs
        ):
            return tuple((p[0], p[1]) for p in pairs)
        return None
    return None


def stability_line(root: Path) -> tuple[list[tuple[int, int]], str | None] | None:
    """Return the pairs and the label of ``Verified numpy releases: ...`` in the docs."""
    match = STABILITY_LINE.search(read_text(root / "docs" / "stability.md") or "")
    if match is None:
        return None
    pairs = [(int(a), int(b)) for a, b in re.findall(r"(\d+)\.(\d+)", match.group("pairs"))]
    return pairs, match.group("label")


def format_pairs(pairs: Sequence[tuple[int, int]]) -> str:
    """Return pairs written ``2.1, 2.2``."""
    return ", ".join(f"{major}.{minor}" for major, minor in pairs)


def suite_directories(root: Path) -> list[Path]:
    """Return the suite directories of the source tree (``insbench/suite/data/*/``)."""
    data = root / SUITE_DATA
    return sorted(path for path in data.iterdir() if path.is_dir()) if data.is_dir() else []


# --- source: S1-S10 ---------------------------------------------------------------------


def check_s1(root: Path, version: str | None) -> list[str]:
    """Check that ``__version__`` has the shape of spec §14.11.1."""
    if version is None:
        return ["no line __version__ = '...' in insbench/__init__.py"]
    if VERSION_PATTERN.fullmatch(version) is None:
        return [f"__version__ {version!r} does not match {VERSION_PATTERN.pattern}"]
    return []


def check_s2(root: Path, version: str | None) -> list[str]:
    """Check that ``CITATION.cff`` names the version."""
    text = read_text(root / "CITATION.cff")
    if text is None:
        return ["CITATION.cff is missing"]
    found = CITATION_VERSION.findall(text)
    if len(found) != 1:
        return [f"CITATION.cff has {len(found)} lines 'version: ...', expected one"]
    if found[0][0] != version:
        return [f"CITATION.cff has version {found[0][0]!r}, __version__ is {version!r}"]
    return []


def check_s3(root: Path, version: str | None) -> list[str]:
    """Check that the development-status classifier matches the version."""
    if version is None:
        return ["no version"]
    classifiers = read_pyproject(root).get("project", {}).get("classifiers", [])
    status = [c for c in classifiers if str(c).startswith("Development Status ::")]
    expected = STABLE if is_final(version) else BETA
    if status != [expected]:
        return [f"classifiers {status} for version {version}, expected [{expected!r}]"]
    return []


def check_s4(root: Path, version: str | None) -> list[str]:
    """Check the first sections of ``CHANGELOG.md`` and its frozen history of 0.1-0.4."""
    text = read_text(root / "CHANGELOG.md")
    if text is None:
        return ["CHANGELOG.md is missing"]
    problems = []
    found = headings(text)
    if version is not None and not is_final(version):
        if not found or found[0][1] != UNRELEASED:
            first = found[0][1] if found else "none"
            problems.append(f"the first '## ' heading is {first!r}, expected {UNRELEASED!r}")
    elif version is not None:
        unreleased = [number for number, line in found if line == UNRELEASED]
        dated = dated_sections(text)
        if not unreleased:
            problems.append(f"no heading {UNRELEASED!r}")
        if not dated:
            problems.append(f"no section '## [{version}] - YYYY-MM-DD'")
        else:
            number, first_version, date = dated[0]
            if first_version != version:
                problems.append(f"the first dated section is {first_version}, expected {version}")
            if not valid_date(date):
                problems.append(f"the date {date!r} of section [{first_version}] is not valid")
            if unreleased and unreleased[0] > number:
                problems.append(f"{UNRELEASED!r} does not precede the section [{first_version}]")
    body = history_body(text)
    if body is None:
        problems.append(f"no section {HISTORY!r}")
    else:
        digest = text_sha256(body)
        if PRE_1_0_HISTORY_SHA256 is None:
            problems.append(
                f"PRE_1_0_HISTORY_SHA256 is not set; the history section hashes to {digest}"
            )
        elif digest != PRE_1_0_HISTORY_SHA256:
            problems.append(
                f"the history section hashes to {digest}, expected {PRE_1_0_HISTORY_SHA256} "
                "(the pre-1.0 record is not edited)"
            )
    return problems


def check_s5(root: Path, version: str | None) -> list[str]:
    """Check that the frozen manifest of the major version and the API snapshot exist."""
    problems = []
    path = root / "tests" / "golden" / f"frozen_major_{(version or '1').split('.')[0]}.json"
    manifest = read_text(path)
    if manifest is None:
        problems.append(f"{path.relative_to(root).as_posix()} is missing")
    elif version is not None and json.loads(manifest).get("major") != int(version.split(".")[0]):
        problems.append(f"{path.name} records another major than {version}")
    if not (root / "tests" / "api" / "public_api.json").is_file():
        problems.append("tests/api/public_api.json is missing")
    return problems


def check_s6(root: Path, version: str | None) -> list[str]:
    """Check that a final 1.x version carries the API snapshot of 1.0.0 and its hash."""
    if version is None or not is_final(version) or version.split(".")[0] != "1":
        return []
    path = root / "tests" / "api" / "public_api_1.0.0.json"
    if not path.is_file():
        return ["tests/api/public_api_1.0.0.json is missing"]
    if PUBLIC_API_1_0_0_SHA256 is None:
        return ["PUBLIC_API_1_0_0_SHA256 is not set"]
    digest = text_sha256(path.read_bytes())
    if digest != PUBLIC_API_1_0_0_SHA256:
        return [f"public_api_1.0.0.json hashes to {digest}, expected {PUBLIC_API_1_0_0_SHA256}"]
    return []


def check_s7(root: Path, version: str | None) -> list[str]:
    """Check that ``VERIFIED_NUMPY`` equals the line of ``docs/stability.md``."""
    pairs = read_verified_numpy(root)
    if pairs is None:
        return ["no literal VERIFIED_NUMPY in insbench/_numpy.py"]
    line = stability_line(root)
    if line is None:
        return ["no line 'Verified numpy releases: ...' in docs/stability.md"]
    documented, label = line
    problems = []
    if list(pairs) != documented:
        problems.append(
            f"VERIFIED_NUMPY is {format_pairs(pairs)}, docs/stability.md says "
            f"{format_pairs(documented)}"
        )
    if version is not None and is_final(version) and label and "CI pending" in label:
        problems.append(f"docs/stability.md still labels the list ({label}) at a final version")
    return problems


def real_suites(root: Path) -> list[tuple[Path, dict[str, Any], dict[str, Any]]]:
    """Return directory, definition and manifest of every suite that is not a practice suite.

    A practice suite is built at every version, so its manifest names no builder
    commit (spec §14.4). Only ``"practice": true`` in its ``definition.json`` says
    so; a missing definition does not. A missing file counts as ``{}``.
    """
    found = []
    for directory in suite_directories(root):
        definition, manifest = (
            json.loads(read_text(directory / name) or "{}")
            for name in ("definition.json", "manifest.json")
        )
        if definition.get("practice") is not True:
            found.append((directory, definition, manifest))
    return found


def check_s8(root: Path, version: str | None) -> list[str]:
    """Check M1-M4 for every suite, practice suites excepted, whose manifest is complete."""
    problems = []
    for directory, _, manifest in real_suites(root):
        if manifest.get("status") != "complete":
            continue
        problems += [
            f"{directory.name}: {p.check}: {p.text}"
            for p in manifest_problems(root, directory.name)
        ]
    return problems


def check_s9(root: Path, version: str | None) -> list[str]:
    """Check that at a final version every suite has its key commitment, in both files.

    Without it the hidden build refuses every key, after the release merge (D-164).
    """
    if version is None or not is_final(version):
        return []
    problems = []
    for directory, definition, manifest in real_suites(root):
        commitment = definition.get("key_commitment")
        if commitment is None:
            problems.append(f"{directory.name}: the definition has no key_commitment")
        elif manifest.get("key_commitment") != commitment:
            problems.append(f"{directory.name}: key_commitment of the manifest differs")
    return problems


STALE: Final = re.compile(
    r"pre-alpha|is in development|not on PyPI|repository is private|development version"
    r"|nothing is released|not released yet|not exist yet|no published files",
    re.IGNORECASE,
)
"""Phrases of the time before the first release (S10)."""
STALE_PAGES: Final = (
    "README.md",
    "docs/index.md",
    "docs/suite.md",
    "docs/api/cli.md",
    "docs/leaderboard/submit.md",
    "docs/results/index.md",
)
RELATIVE_LINK: Final = re.compile(r"\]\((?!https?://|#)([^)\s]+)")


def check_s10(root: Path, version: str | None) -> list[str]:
    """Check that the pages a final version ships do not describe the time before it."""
    if version is None or not is_final(version):
        return []
    problems = []
    for name in STALE_PAGES:
        text = " ".join((read_text(root / name) or "").split())
        found = sorted({match.group().lower() for match in STALE.finditer(text)})
        if found:
            problems.append(f"{name} still says {found}")
    links = sorted(set(RELATIVE_LINK.findall(read_text(root / "README.md") or "")))
    if links:
        problems.append(f"README.md has relative links, which are dead on PyPI: {links}")
    return problems


SOURCE_CHECKS: Final[dict[str, Callable[[Path, str | None], list[str]]]] = {
    "S1": check_s1,
    "S2": check_s2,
    "S3": check_s3,
    "S4": check_s4,
    "S5": check_s5,
    "S6": check_s6,
    "S7": check_s7,
    "S8": check_s8,
    "S9": check_s9,
    "S10": check_s10,
}


def source_problems(root: Path) -> list[Problem]:
    """S1-S10 on the tree at ``root``."""
    version = read_version(root)
    return [
        Problem(check, text)
        for check, function in SOURCE_CHECKS.items()
        for text in function(root, version)
    ]


# --- source --tag: T1-T5 ---------------------------------------------------------------


def record_problems(record: str, commit: str) -> list[Problem]:
    """T3 on the text of a release record: the tagged commit and the seven gate rows."""
    problems = []
    tagged = TAGGED_COMMIT.findall(record)
    if tagged != [commit]:
        problems.append(
            f"the record names {tagged or 'no'} tagged commit, the checkout is {commit}"
        )
    rows: dict[str, list[list[str]]] = {}
    for line in record.splitlines():
        match = GATE_ROW.match(line.strip())
        if match:
            rows.setdefault(match.group(1), []).append(
                [cell.strip() for cell in match.group(2).split("|")]
            )
    for gate in GATES:
        found = rows.get(gate, [])
        if len(found) != 1:
            problems.append(f"{len(found)} rows for gate {gate}, expected one")
            continue
        cells = found[0]
        if len(cells) != 3:
            problems.append(f"gate {gate}: {len(cells) + 1} cells, expected 4")
            continue
        _, runs, result = cells
        links = set(RUN_URL.findall(runs))
        if not links:
            problems.append(f"gate {gate}: no run URL")
        elif gate == "G5" and len(links) < 2:
            problems.append("gate G5: one run URL, expected those of both suite workflows")
        if gate == "G7":
            if not result.startswith("run and reported"):
                problems.append(f"gate G7: result {result!r} does not begin 'run and reported'")
        elif gate == "G4":
            if result not in G4_RESULTS:
                problems.append(f"gate G4: result {result!r}, expected one of {list(G4_RESULTS)}")
        elif result != "green":
            problems.append(f"gate {gate}: result {result!r}, expected 'green'")
    return [Problem("T3", text) for text in problems]


def tag_problems(root: Path, tag: str) -> list[Problem]:
    """T1-T5 for a tag of the checked-out commit."""
    version = read_version(root) or ""
    problems = []
    if tag != f"v{version}":
        problems.append(Problem("T1", f"the tag {tag} is not 'v' + __version__ ({version})"))
    if not is_final(version):
        problems.append(Problem("T1", f"the version {version} is not final"))
    ancestor = git(root, "merge-base", "--is-ancestor", "HEAD", "origin/main")
    if ancestor.status != 0:
        reason = "is not an ancestor of origin/main" if ancestor.status == 1 else ancestor.err
        problems.append(Problem("T2", f"the checked-out commit {reason}"))
    path = f"{RECORDS}/{version}.md"
    head = git(root, "rev-parse", "HEAD")
    record = git(root, "show", f"origin/main:{path}")
    if record.status != 0:
        problems.append(Problem("T3", f"no {path} on origin/main"))
    else:
        problems += record_problems(record.out, head.out.strip())
    diff = git(root, "diff", "--name-only", "HEAD", "origin/main")
    if diff.status != 0:
        problems.append(Problem("T4", f"git diff failed: {diff.err}"))
    else:
        extra = sorted(set(diff.out.splitlines()) - {path, ""})
        if extra:
            problems.append(Problem("T4", f"origin/main changes {extra} after the tagged commit"))
    for directory, _, manifest in real_suites(root):
        state = manifest.get("status")
        if state not in ("complete", "retired"):
            problems.append(
                Problem("T5", f"the manifest of {directory.name} is {state}, not complete")
            )
    return problems


# --- manifest-commit: M1-M4 ------------------------------------------------------------


def manifest_at(root: Path, revision: str, suite: str) -> Any:
    """Return the parsed manifest of ``suite`` at ``revision``, or ``None``."""
    shown = git(root, "show", f"{revision}:{SUITE_DATA}/{suite}/manifest.json")
    if shown.status != 0:
        return None
    try:
        return json.loads(shown.out)
    except json.JSONDecodeError:
        return None


def open_entries(manifest: Any) -> list[Any]:
    """Return the task entries of the open tasks of a manifest."""
    tasks = manifest.get("tasks") if isinstance(manifest, dict) else None
    return [t for t in tasks or [] if isinstance(t, dict) and t.get("visibility") == "open"]


def same_content(a: Any, b: Any) -> bool:
    """Whether two manifest values describe the same data (spec §14.6.3).

    JSON equality with two exceptions: the size and the SHA-256 of a file are left out, because
    the manifest of X may hold none and compressed bytes depend on the zlib of the builder; and
    float digests agree within `DIGEST_RTOL`, because their sums may differ in the last bits.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        ignored = {"bytes", "sha256"} if "path" in a else set()
        if set(a) != set(b):
            return False
        if a.get("kind") == "float" == b.get("kind"):
            return same_float_digest(a, b)
        return all(same_content(a[key], b[key]) for key in set(a) - ignored)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same_content, a, b))
    return type(a) is type(b) and bool(a == b)


def same_float_digest(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two float digests are equal by the rule of spec §14.6.3."""

    def close(name: str, scale: float | None = None) -> bool:
        x, y = a[name], b[name]
        if x is None or y is None:
            return x is y
        bound = max(abs(x), abs(y)) if scale is None else scale
        return bool(abs(x - y) <= DIGEST_RTOL * bound)

    total = max(abs(a["abssum"]), abs(b["abssum"]))
    return (
        (a["n"], a["nan_sha256"]) == (b["n"], b["nan_sha256"])
        and all(close(name) for name in ("min", "max", "sumsq"))
        and all(close(name, total) for name in ("sum", "wsum"))
    )


def manifest_problems(root: Path, suite: str) -> list[Problem]:
    """M1-M4: the commit after the builder commit X changes only the manifest and CHANGELOG."""
    path = f"{SUITE_DATA}/{suite}/manifest.json"
    head = manifest_at(root, "HEAD", suite)
    if head is None:
        return [Problem("M1", f"no readable {path} at HEAD")]
    generator = head.get("generator") if isinstance(head, dict) else None
    builder = generator.get("commit") if isinstance(generator, dict) else None
    if not isinstance(builder, str) or re.fullmatch(r"[0-9a-f]{40}", builder) is None:
        return [Problem("M1", "the manifest at HEAD records no builder commit (generator.commit)")]
    if git(root, "merge-base", "--is-ancestor", builder, "HEAD").status != 0:
        return [Problem("M1", f"the builder commit {builder} is not an ancestor of HEAD")]
    after = git(root, "rev-list", "--first-parent", "--reverse", f"{builder}..HEAD").out.split()
    if not after:
        return [Problem("M1", f"no commit after the builder commit {builder}")]
    following = after[0]
    problems = []
    diff = git(root, "diff", "--name-only", builder, following)
    extra = sorted(set(diff.out.splitlines()) - {path, "CHANGELOG.md", ""})
    if diff.status != 0 or extra:
        problems.append(
            Problem("M1", f"{builder[:12]}..{following[:12]} changes {extra or diff.err}")
        )
    at_builder = manifest_at(root, builder, suite)
    at_following = manifest_at(root, following, suite)
    status_b = at_builder.get("status") if isinstance(at_builder, dict) else None
    status_e = at_following.get("status") if isinstance(at_following, dict) else None
    if status_b != "open-only" or status_e != "complete":
        problems.append(
            Problem(
                "M2",
                f"status {status_b!r} at X and {status_e!r} at X+1, expected "
                "'open-only' and 'complete'",
            )
        )
    if not same_content(open_entries(at_builder), open_entries(at_following)):
        problems.append(Problem("M3", "the open tasks at X+1 have other data than those at X"))
    key_b = at_builder.get("key_commitment") if isinstance(at_builder, dict) else None
    key_e = at_following.get("key_commitment") if isinstance(at_following, dict) else None
    if key_b != key_e:
        problems.append(Problem("M4", "key_commitment at X+1 differs from that at X"))
    if head != at_following:
        problems.append(Problem("M4", "the manifest at HEAD differs from that at X+1"))
    return problems


# --- dist: D1-D5 -----------------------------------------------------------------------


def metadata_problems(text: str, version: str, where: str) -> list[str]:
    """D3 on a core-metadata file: the version and the numpy requirement."""
    header = text.split("\n\n", 1)[0]
    fields = [line.split(":", 1) for line in header.splitlines() if ":" in line]
    values: dict[str, list[str]] = {}
    for key, value in fields:
        values.setdefault(key.strip().lower(), []).append(value.strip())
    problems = []
    if values.get("version") != [version]:
        problems.append(f"{where}: Version {values.get('version')}, expected {version}")
    numpy = []
    for requirement in values.get("requires-dist", []):
        bare = requirement.split(";", 1)[0].strip()
        match = re.match(r"numpy(?![A-Za-z0-9._-])\s*\(?([^)]*)\)?$", bare)
        if match and ";" not in requirement:
            numpy.append(frozenset(s.strip() for s in match.group(1).split(",") if s.strip()))
    if numpy != [NUMPY_SPECIFIERS]:
        problems.append(
            f"{where}: Requires-Dist numpy {[sorted(s) for s in numpy]}, expected >=2.1,<3"
        )
    return problems


def sdist_include(root: Path) -> list[str]:
    """Return the ``include`` list of ``[tool.hatch.build.targets.sdist]``, normalised."""
    sdist = read_pyproject(root).get("tool", {}).get("hatch", {}).get("build", {})
    entries = sdist.get("targets", {}).get("sdist", {}).get("include", [])
    return [str(entry).strip("/") for entry in entries]


def dist_problems(root: Path, directory: Path) -> list[Problem]:
    """D1-D5 on the distributions in ``directory``."""
    version = read_version(root) or ""
    wheel_name = f"insbench-{version}-py3-none-any.whl"
    sdist_name = f"insbench-{version}.tar.gz"
    if not directory.is_dir():
        return [Problem("D1", f"{directory} is not a directory")]
    names = sorted(p.name for p in directory.iterdir() if p.name not in DIST_IGNORED)
    problems = []
    if names != sorted([wheel_name, sdist_name]):
        problems.append(
            Problem("D1", f"{directory} holds {names}, expected {wheel_name} and {sdist_name}")
        )
    wheel, sdist = directory / wheel_name, directory / sdist_name
    if wheel.is_file():
        problems += wheel_problems(root, wheel, version)
    if sdist.is_file():
        problems += sdist_problems(root, sdist, version)
    return problems


def wheel_problems(root: Path, wheel: Path, version: str) -> list[Problem]:
    """D2-D4 on the wheel."""
    info = f"insbench-{version}.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if not name.endswith("/")]
        metadata = (
            archive.read(f"{info}/METADATA").decode("utf-8")
            if f"{info}/METADATA" in members
            else None
        )
    problems = []
    stray = [m for m in members if not m.startswith(("insbench/", f"{info}/"))]
    if stray:
        problems.append(
            Problem("D2", f"the wheel holds files outside insbench/ and {info}/: {stray[:5]}")
        )
    required = ["insbench/py.typed"]
    for suite in suite_directories(root):
        required += [
            f"{SUITE_DATA}/{suite.name}/definition.json",
            f"{SUITE_DATA}/{suite.name}/manifest.json",
        ]
    missing = [name for name in required if name not in members]
    if missing:
        problems.append(Problem("D2", f"the wheel lacks {missing}"))
    if metadata is None:
        problems.append(Problem("D3", f"the wheel has no {info}/METADATA"))
    else:
        problems += [Problem("D3", text) for text in metadata_problems(metadata, version, "wheel")]
    licences = {PurePosixPath(m).name for m in members if m.startswith(f"{info}/")}
    if not {"LICENSE", "DATA_LICENSE"} <= licences:
        problems.append(Problem("D4", "the wheel lacks LICENSE or DATA_LICENSE in its dist-info"))
    return problems


def sdist_problems(root: Path, sdist: Path, version: str) -> list[Problem]:
    """D3-D5 on the sdist."""
    prefix = f"insbench-{version}"
    with tarfile.open(sdist, "r:gz") as archive:
        members = [m for m in archive.getmembers() if not m.isdir()]
        names = [m.name for m in members]
        info = next((m for m in members if m.name == f"{prefix}/PKG-INFO"), None)
        handle = archive.extractfile(info) if info is not None else None
        pkg_info = handle.read().decode("utf-8") if handle is not None else None
    problems = []
    if pkg_info is None:
        problems.append(Problem("D3", "the sdist has no PKG-INFO"))
    else:
        problems += [Problem("D3", text) for text in metadata_problems(pkg_info, version, "sdist")]
    relative = [name.removeprefix(f"{prefix}/") for name in names]
    if not {"LICENSE", "DATA_LICENSE"} <= set(relative):
        problems.append(Problem("D4", "the sdist lacks LICENSE or DATA_LICENSE at its top level"))
    allowed = set(SDIST_ALWAYS) | set(sdist_include(root))
    outside = [name for name in names if not name.startswith(f"{prefix}/")]
    if outside:
        problems.append(Problem("D5", f"sdist members outside {prefix}/: {outside[:5]}"))
    tops = sorted({path.split("/", 1)[0] for path in relative} - allowed)
    if tops:
        problems.append(Problem("D5", f"top-level entries not in the include list: {tops}"))
    forbidden = [path for path in relative if path.startswith(SDIST_FORBIDDEN)]
    if forbidden:
        problems.append(Problem("D5", f"the sdist holds {forbidden[:5]}"))
    secret = [
        path
        for path in relative
        if any(fnmatch.fnmatchcase(PurePosixPath(path).name, p) for p in SDIST_FORBIDDEN_NAMES)
    ]
    if secret:
        problems.append(Problem("D5", f"the sdist holds key, truth or env files: {secret[:5]}"))
    return problems


# --- notes: N1 -------------------------------------------------------------------------


def release_notes(root: Path, tag: str) -> str | None:
    """Return the body of the section ``## [<version>] - <date>`` of ``CHANGELOG.md``."""
    text = read_text(root / "CHANGELOG.md") or ""
    version = tag.removeprefix("v")
    for number, found, _ in dated_sections(text):
        if found == version:
            return section_body(text, number)
    return None


# --- command line ----------------------------------------------------------------------


def suite_name(value: str) -> str:
    """Argument type of ``--suite``: a suite name, never a path."""
    if SUITE_NAME.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(f"invalid suite name {value!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    top = argparse.ArgumentParser(
        prog="release_check",
        description="Release checks of insbench (spec §14.13.6); run from the repository root.",
    )
    modes = top.add_subparsers(dest="mode", required=True)
    source = modes.add_parser("source", help="S1-S10, and T1-T5 with --tag")
    choice = source.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dry-run", action="store_true", help="the consistency checks only")
    choice.add_argument("--tag", metavar="vX.Y.Z", help="the tag pushed for the checked-out commit")
    dist = modes.add_parser("dist", help="D1-D5 on the built wheel and sdist")
    dist.add_argument("directory", metavar="DIR", type=Path)
    manifest = modes.add_parser("manifest-commit", help="M1-M4: the rule X..X+1 of D-164")
    manifest.add_argument("--suite", required=True, type=suite_name)
    notes = modes.add_parser("notes", help="print the CHANGELOG section of a version (N1)")
    notes.add_argument("tag", metavar="vX.Y.Z")
    return top


def report(problems: Sequence[Problem], done: str) -> int:
    """Print one line per failed check on stderr; return the exit status."""
    lines: dict[str, list[str]] = {}
    for problem in problems:
        lines.setdefault(problem.check, []).append(problem.text)
    for check, texts in lines.items():
        print(f"release_check: {check}: {'; '.join(texts)}", file=sys.stderr)
    if not problems:
        print(f"release_check: {done}")
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None, *, root: Path | None = None) -> int:
    """Run one mode on the repository at ``root`` (the current directory by default)."""
    arguments = build_parser().parse_args(argv)
    root = Path.cwd() if root is None else root
    if not (root / "pyproject.toml").is_file():
        print(
            f"release_check: no pyproject.toml in {root}; run from the repository root",
            file=sys.stderr,
        )
        return 2
    if arguments.mode == "source":
        problems = source_problems(root)
        if arguments.tag is not None:
            problems += tag_problems(root, arguments.tag)
            return report(problems, f"every check holds (S1-S10, T1-T5) for {arguments.tag}")
        return report(problems, "every check holds (S1-S10)")
    if arguments.mode == "dist":
        return report(dist_problems(root, arguments.directory), "every check holds (D1-D5)")
    if arguments.mode == "manifest-commit":
        return report(manifest_problems(root, arguments.suite), "every check holds (M1-M4)")
    body = release_notes(root, arguments.tag)
    if body is None:
        version = arguments.tag.removeprefix("v")
        return report([Problem("N1", f"CHANGELOG.md has no section '## [{version}] - <date>'")], "")
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
