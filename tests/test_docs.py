"""Tests of the documentation site and its pages (D-177, D-180; spec section 14.12).

* The site builds with ``mkdocs build --strict`` (skipped when the extra ``docs`` is not
  installed): no broken link, anchor or reference, no page outside the navigation except the
  generated pages listed under ``not_in_nav`` of ``mkdocs.yml``.
* The API reference has one ``:::`` directive for every name of ``insbench.__all__`` and
  ``insbench.baselines.__all__``, and one for every name of ``insbench.suite.__all__`` and every
  type that its signatures name.
* ``.github/workflows/pages.yml`` has the triggers, permissions, guard and steps of spec
  sections 14.9.1 and 14.9.9 (the general workflow rules are in ``tests/test_hygiene.py``).
* The fenced ``pycon`` blocks of the pages run and print what they show. They are collected
  with ``doctest.DocTestParser`` (``--doctest-glob`` does not read fenced blocks); the blocks of
  one page share one session. A block that needs an optional dependency is preceded by the
  line ``<!-- requires: module [module ...] -->``; when one is missing, that block and every
  later block of the page are skipped.
* Before 1.0.0 every link of the README points to a file of the repository (and to an existing
  heading), never to the web. From the release pull request on, the README is the page of the
  project on PyPI, where a relative link is dead: every link is then an address of the site or
  of a file on ``main``, checked against the files of the tree (D-180).
* Every stable public object has an Examples section in its docstring; a property counts when
  the example of its class reads it (D-180). ``NOT_COVERED`` lists the members outside the
  stable contract, the only exceptions.
* Public docstrings do not point into internal modules (D-175), without exception. Doctest
  lines may import them.
* ``docs/limitations.md`` carries the disposition of every row of spec section 14.12 whose
  status is frozen, deferred to 1.x or post-1.0, and every Status cell of
  ``docs/calibration.md`` holds one of the three values of spec section 14.12.6. The page also
  says what hidden seeds do not hide, with the FR1 numbers of spec section 14.3.7 (D-217).
"""

import doctest
import functools
import importlib.util
import inspect
import itertools
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
import yaml

import insbench
import insbench.baselines
import insbench.suite

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
README = ROOT / "README.md"
LIMITATIONS = DOCS / "limitations.md"
CALIBRATION = DOCS / "calibration.md"
PAGES_WORKFLOW = ROOT / ".github" / "workflows" / "pages.yml"

SITE_MODULES = ("mkdocs", "material", "mkdocstrings", "mkdocstrings_handlers.python")
"""Modules of the extra ``docs`` that the site build needs."""
NOT_PAGES = ("PROJECT_OVERVIEW.md", "paper")
"""Entries of ``docs/`` that are not pages of the site (``exclude_docs`` of ``mkdocs.yml``)."""


NOT_IN_SDIST = pytest.mark.skipif(
    (ROOT / "PKG-INFO").is_file(),
    reason="an unpacked sdist carries neither mkdocs.yml nor .github/ (spec §14.13.6)",
)


def _missing_modules(names: tuple[str, ...]) -> list[str]:
    """Return the names of the modules that cannot be imported."""
    missing = []
    for name in names:
        try:
            found = importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            missing.append(name)
    return missing


# --- the site --------------------------------------------------------------------------------


@NOT_IN_SDIST
def test_site_builds_in_strict_mode(tmp_path: Path) -> None:
    missing = _missing_modules(SITE_MODULES)
    if missing:
        pytest.skip(
            f"the documentation tools are not installed ({', '.join(missing)}); "
            'install them with: pip install -e ".[docs]"'
        )
    site = tmp_path / "site"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mkdocs",
            "build",
            "--strict",
            "--config-file",
            str(ROOT / "mkdocs.yml"),
            "--site-dir",
            str(site),
        ],
        cwd=ROOT,
        env=dict(os.environ, NO_MKDOCS_2_WARNING="1"),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (site / "index.html").is_file()
    reference = (site / "api" / "baselines" / "index.html").read_text(encoding="utf-8")
    # Inherited members of the public classes are rendered (mkdocstrings inherited_members).
    assert 'id="insbench.baselines.PoissonGLM.fit"' in reference
    # The page for missing addresses is served at any depth: its links start with the path of the
    # site on GitHub Pages, which mkdocs takes from site_url.
    assert 'href="/insbench/assets/stylesheets/' in (site / "404.html").read_text(encoding="utf-8")


# --- the API reference -----------------------------------------------------------------------


DIRECTIVE = re.compile(r"^:::[ \t]+(?P<identifier>\S+)", re.MULTILINE)


def test_reference_covers_the_stable_api() -> None:
    for module, page in ((insbench, "insbench.md"), (insbench.baselines, "baselines.md")):
        text = (DOCS / "api" / page).read_text(encoding="utf-8")
        identifiers = [
            identifier
            for identifier in DIRECTIVE.findall(_blank_code(text, inline=False))
            if identifier != module.__name__  # the module docstring itself
        ]
        prefix = f"{module.__name__}."
        assert all(identifier.startswith(prefix) for identifier in identifiers), identifiers
        names = [identifier.removeprefix(prefix) for identifier in identifiers]
        assert len(names) == len(set(names)), f"docs/api/{page}: a name is documented twice"
        public = {name for name in module.__all__ if not name.startswith("__")}
        assert set(names) == public, (
            f"docs/api/{page}: missing {sorted(public - set(names))}, "
            f"not public {sorted(set(names) - public)}"
        )


SUITE_TYPES = (
    "CellScore",
    "Manifest",
    "Problem",
    "Rules",
    "Submission",
    "SubmissionError",
    "SuiteMismatch",
    "TruthSource",
    "TruthTable",
)
"""The types in the signatures of ``insbench.suite``, not in its ``__all__`` (spec 14.10.4)."""


def test_reference_covers_the_provisional_namespace() -> None:
    text = (DOCS / "api" / "suite.md").read_text(encoding="utf-8")
    names = DIRECTIVE.findall(_blank_code(text, inline=False))
    assert all(hasattr(insbench.suite, name) for name in SUITE_TYPES)
    assert sorted(names) == sorted(
        f"insbench.suite.{name}" for name in (*insbench.suite.__all__, *SUITE_TYPES)
    )


# --- the workflow of the site ----------------------------------------------------------------


PAGES_PATHS = [
    "docs/**",
    "mkdocs.yml",
    "insbench/**",
    "leaderboard/*.py",
    "leaderboard/amendments/**",
    "leaderboard/rules/**",
]
"""The push paths of ``pages.yml`` (D-169, spec section 14.9.1)."""


@NOT_IN_SDIST
def test_pages_workflow_matches_the_specification() -> None:
    text = PAGES_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads the key on as True
    assert workflow["name"] == "Site"
    assert set(triggers) == {"push", "workflow_run", "workflow_dispatch"}
    assert triggers["push"] == {"branches": ["main"], "paths": PAGES_PATHS}
    assert triggers["workflow_run"] == {
        "workflows": ["Leaderboard scoring"],
        "types": ["completed"],
    }
    # The fallback schedule is written but commented out (spec section 14.9.9).
    assert re.search(r'^ *# schedule:.*\n *# +- cron: "11 6 \* \* \*"', text, re.MULTILINE)
    assert workflow["permissions"] == {}
    assert workflow["concurrency"] == {"group": "pages", "cancel-in-progress": False}
    assert set(workflow["jobs"]) == {"build", "deploy"}
    build, deploy = workflow["jobs"]["build"], workflow["jobs"]["deploy"]
    assert build["runs-on"] == deploy["runs-on"] == "ubuntu-24.04"
    assert build["permissions"] == {"contents": "read", "pages": "read"}
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    assert "environment" not in build
    assert deploy["environment"]["name"] == "github-pages"
    assert deploy["needs"] == "build"
    for clause in (
        "github.ref == 'refs/heads/main'",
        "!github.event.repository.private",
        "needs.build.outputs.skip != 'true'",
    ):
        assert clause in deploy["if"]
    # No secret and no key environment: the deploying workflow never sees a key (D-169).
    assert "secrets." not in text
    assert "INSBENCH_SUITE_KEY" not in text
    assert build["env"]["LB_SUITE"] == "${{ vars.LEADERBOARD_SUITE || 'suite-2027.1' }}"
    checkouts = [
        step for step in build["steps"] if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert [step.get("with", {}).get("ref") for step in checkouts] == [None, "leaderboard-data"]
    # Only the answer "no such branch" leaves the ledger out; a failure stops the job.
    assert "continue-on-error" not in checkouts[1]
    assert checkouts[1]["if"] == "${{ steps.ledger.outputs.exists != 'false' }}"
    (branch,) = [step for step in build["steps"] if step.get("id") == "ledger"]
    assert build["steps"].index(branch) < build["steps"].index(checkouts[1])
    assert "continue-on-error" not in branch
    assert "git/matching-refs/heads/leaderboard-data" in branch["run"]
    assert "||" not in branch["run"]
    assert checkouts[1]["with"]["path"] == "ledger"
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)
    runs = "\n".join(step.get("run", "") for step in build["steps"])
    for command in (
        "python -m leaderboard.build_site",
        '--results "ledger/leaderboard/results/$LB_SUITE"',
        "--amendments leaderboard/amendments",
        "--rules leaderboard/rules",
        '--suite "$LB_SUITE"',
        "--out docs/leaderboard",
        '--ledger-commit "$(git -C ledger rev-parse --verify -q HEAD 2>/dev/null)"',
        "mkdocs build --strict",
    ):
        assert command in runs, command
    uploads = [
        step
        for step in build["steps"]
        if step.get("uses", "").startswith("actions/upload-pages-artifact@")
    ]
    assert len(uploads) == 1
    assert uploads[0]["with"]["name"].endswith("-${{ github.run_attempt }}")
    assert deploy["steps"][-1]["with"]["artifact_name"] == uploads[0]["with"]["name"]


# --- Markdown helpers ------------------------------------------------------------------------


FENCE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>```+|~~~+)[ \t]*(?P<info>[^\s`]*)")


def _closes(line: str, fence: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(fence) and stripped.strip(fence[0]) == ""


def _blank_code(text: str, *, inline: bool) -> str:
    """Return ``text`` with fenced code blocks (and inline code spans if asked) blanked out."""
    kept = []
    fence: str | None = None
    for line in text.split("\n"):
        if fence is not None:
            if _closes(line, fence):
                fence = None
            kept.append("")
            continue
        opening = FENCE.match(line)
        if opening is not None:
            fence = opening["fence"]
            kept.append("")
            continue
        kept.append(re.sub(r"`[^`]*`", "``", line) if inline else line)
    return "\n".join(kept)


# --- runnable examples on the pages ----------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """One fenced ``pycon`` block of a page."""

    line: int
    """Line number of the first line inside the fence (1-based)."""
    source: str
    requires: tuple[str, ...]


REQUIRES = re.compile(r"^\s*<!--\s*requires:\s*(?P<modules>[\w. ]+?)\s*-->\s*$")


def _blocks(path: Path) -> list[Block]:
    """Return the fenced ``pycon`` blocks of a Markdown file, in order."""
    lines = path.read_text(encoding="utf-8").split("\n")
    blocks = []
    index = 0
    while index < len(lines):
        opening = FENCE.match(lines[index])
        if opening is None:
            index += 1
            continue
        end = index + 1
        while end < len(lines) and not _closes(lines[end], opening["fence"]):
            end += 1
        if opening["info"] == "pycon":
            body = [line.removeprefix(opening["indent"]) for line in lines[index + 1 : end]]
            previous = next((line for line in reversed(lines[:index]) if line.strip()), "")
            requires = REQUIRES.match(previous)
            blocks.append(
                Block(
                    line=index + 2,
                    source="\n".join(body) + "\n",
                    requires=tuple(requires["modules"].split()) if requires else (),
                )
            )
        index = end + 1
    return blocks


def _pages() -> list[Path]:
    return [
        path
        for path in sorted(DOCS.rglob("*.md"))
        if path.relative_to(DOCS).parts[0] not in NOT_PAGES
    ]


PAGES_WITH_EXAMPLES = [path for path in _pages() if _blocks(path)]


def test_pages_with_examples_are_found() -> None:
    names = {path.relative_to(DOCS).as_posix() for path in PAGES_WITH_EXAMPLES}
    assert {"index.md", "quickstart.md"} <= names


def test_block_parser(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text(
        "Text\n\n```pycon\n>>> 1 + 1\n2\n```\n\n<!-- requires: json csv -->\n"
        '```pycon\n>>> print("x")\nx\n```\n\n!!! note\n    ```pycon\n    >>> 3\n    3\n'
        "    ```\n\n```python\nx = 1\n```\n",
        encoding="utf-8",
    )
    blocks = _blocks(page)
    assert [block.source for block in blocks] == [
        ">>> 1 + 1\n2\n",
        '>>> print("x")\nx\n',
        ">>> 3\n3\n",
    ]
    assert [block.line for block in blocks] == [4, 10, 16]
    assert [block.requires for block in blocks] == [(), ("json", "csv"), ()]


@pytest.mark.parametrize(
    "page", PAGES_WITH_EXAMPLES, ids=[p.relative_to(DOCS).as_posix() for p in PAGES_WITH_EXAMPLES]
)
def test_examples_on_the_page_run(page: Path) -> None:
    parser = doctest.DocTestParser()
    runner = doctest.DocTestRunner(
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE, verbose=False
    )
    session: dict[str, object] = {"__name__": "__main__"}
    report: list[str] = []
    name = page.relative_to(ROOT).as_posix()
    for number, block in enumerate(_blocks(page), start=1):
        missing = _missing_modules(block.requires)
        if missing:
            assert runner.failures == 0, "".join(report)
            pytest.skip(
                f"{name}: blocks 1-{number - 1} pass; block {number} (line {block.line}) and "
                f"the later blocks need {', '.join(missing)}"
            )
        # doctest counts lines from 0 and reports test.lineno + example.lineno + 1.
        test = parser.get_doctest(
            block.source, session, f"{name}:{block.line}", name, block.line - 1
        )
        assert test.examples, f"{name}:{block.line}: a pycon block without an example"
        runner.run(test, out=report.append, clear_globs=False)
        session.update(test.globs)  # DocTest copies its globals: carry the session forward
    assert runner.failures == 0, "".join(report)


# --- the notebook ----------------------------------------------------------------------------


NOTEBOOK = ROOT / "notebooks" / "glm_gam_gbm_levels_0_2.ipynb"


def test_notebook_runs(capsys: pytest.CaptureFixture[str]) -> None:
    """Every code cell runs, on portfolios of 10,000 policies instead of 100,000.

    The outputs stored in the file are those of the full size: run it again with Jupyter when
    a printed value changes.
    """
    missing = _missing_modules(("statsmodels", "patsy", "lightgbm"))
    if missing:
        pytest.skip(f"not installed: {', '.join(missing)}")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    assert sum("n_policies=100_000" in source for source in code) == 1
    namespace: dict[str, object] = {"__name__": "__main__"}
    options = [
        item
        for name in ("display.width", "display.precision")
        for item in (name, pd.get_option(name))
    ]
    with pd.option_context(*options):  # the notebook sets both
        for number, source in enumerate(code, start=1):
            small = source.replace("n_policies=100_000", "n_policies=10_000")
            exec(compile(small, f"{NOTEBOOK.name}, code cell {number}", "exec"), namespace)
    assert f"insbench {insbench.__version__}" in capsys.readouterr().out


# --- links of the README -------------------------------------------------------------------


INLINE_LINK = re.compile(
    r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?(?P<target>[^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)"
)
REFERENCE_LINK = re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?(?P<target>[^\s>]+)>?", re.MULTILINE)
AUTOLINK = re.compile(r"<(?P<target>[a-z][a-z0-9+.-]*:[^>\s]+)>", re.IGNORECASE)
HTML_LINK = re.compile(
    r"<(?:a|img)\b[^>]*?\b(?:href|src)\s*=\s*[\"'](?P<target>[^\"']+)[\"']", re.IGNORECASE
)
BARE_URL = re.compile(r"(?<![\w/@.-])(?P<target>(?:https?://|www\.)[^\s<>`]*[^\s<>`.,:;!?*_~)'\"])")
"""A URL in running text, which GitHub renders as a link (GFM autolinks extension)."""
HEADING = re.compile(r"^(?P<marks>#{1,6})[ \t]+(?P<text>.+?)(?:[ \t]+#+)?[ \t]*$")
SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def _github_slug(heading: str) -> str:
    """Return GitHub's anchor of a heading text (before de-duplication)."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link keeps its text
    text = re.sub(r"<[^>]+>", "", text)  # inline HTML
    text = text.replace("`", "").replace("*", "").strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    """Return the heading anchors of a Markdown file, with GitHub's suffixes for repeats."""
    anchors = set()
    counts: dict[str, int] = {}
    for line in _blank_code(path.read_text(encoding="utf-8"), inline=False).split("\n"):
        heading = HEADING.match(line)
        if heading is None:
            continue
        slug = _github_slug(heading["text"])
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def _link_targets(path: Path) -> list[str]:
    text = _blank_code(path.read_text(encoding="utf-8"), inline=True)
    patterns = (INLINE_LINK, REFERENCE_LINK, AUTOLINK, HTML_LINK)
    targets = [match["target"] for pattern in patterns for match in pattern.finditer(text)]
    for pattern in patterns:  # what remains is running text, where a bare URL is a link too
        text = pattern.sub(" ", text)
    return targets + [match["target"] for match in BARE_URL.finditer(text)]


def _link_problems(path: Path, root: Path) -> list[str]:
    """Describe every link of ``path`` that does not resolve to a file (and heading) in ``root``."""
    problems = []
    for target in _link_targets(path):
        if SCHEME.match(target) or target.startswith(("//", "www.")):
            problems.append(f"{target}: points outside the repository")
            continue
        file_part, _, anchor = target.partition("#")
        linked = (path.parent / file_part).resolve() if file_part else path.resolve()
        if not linked.is_relative_to(root.resolve()):
            problems.append(f"{target}: outside the repository")
        elif not linked.exists():
            problems.append(f"{target}: no such file")
        elif anchor and linked.suffix == ".md" and anchor not in _anchors(linked):
            problems.append(f"{target}: no heading with this anchor in {linked.name}")
    return problems


PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
REPOSITORY = PYPROJECT["project"]["urls"]["Source"]
"""``https://github.com/<owner>/<repository>``."""
SITE = "https://{}.github.io/{}/".format(*REPOSITORY.removeprefix("https://github.com/").split("/"))
"""The address of the documentation site on GitHub Pages (``pages.yml``)."""


def _release_link_problems(path: Path, root: Path) -> list[str]:
    """Describe every link of ``path`` that is dead on PyPI or leads to no page or file of ``root``.

    An address of the site stands for its page (``SITE + "api/cli/"`` is ``docs/api/cli.md``,
    ``SITE + "api/"`` is ``docs/api/index.md``), an address below ``REPOSITORY/blob/main/`` for
    that file. No address is opened.
    """
    problems = []
    for target in _link_targets(path):
        address, _, anchor = target.partition("#")
        if not address:
            linked = path
        elif address.startswith(SITE):
            page = address.removeprefix(SITE)
            if page and not page.endswith("/"):
                problems.append(f"{target}: the address of a page ends with a slash")
                continue
            linked = root / "docs" / page / "index.md"
            if not linked.is_file():
                linked = root / "docs" / f"{page.rstrip('/')}.md"
            if page.split("/")[0] in {name.removesuffix(".md") for name in NOT_PAGES}:
                problems.append(f"{target}: not a page of the site")
                continue
        elif address.startswith(f"{REPOSITORY}/blob/main/"):
            linked = root / address.removeprefix(f"{REPOSITORY}/blob/main/")
        else:
            problems.append(f"{target}: neither the site nor a file on main")
            continue
        if not linked.is_file():
            problems.append(f"{target}: no such file")
        elif anchor and linked.suffix == ".md" and anchor not in _anchors(linked):
            problems.append(f"{target}: no heading with this anchor in {linked.name}")
    return problems


def test_readme_links_lead_somewhere() -> None:
    assert _link_targets(README), "no link found in the README: is the parser broken?"
    before = re.match(r"1\.0\.0(\.dev|a|b|rc)", insbench.__version__) is not None
    problems = (_link_problems if before else _release_link_problems)(README, ROOT)
    assert not problems, "\n".join(problems)


def test_release_link_check_finds_each_kind_of_dead_link(tmp_path: Path) -> None:
    (tmp_path / "docs" / "api").mkdir(parents=True)
    (tmp_path / "docs" / "index.md").write_text("# Home\n", encoding="utf-8")
    (tmp_path / "docs" / "api" / "index.md").write_text("# API\n", encoding="utf-8")
    (tmp_path / "docs" / "api" / "cli.md").write_text("# Line\n\n## Build\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    probe = tmp_path / "probe.md"
    files = f"{REPOSITORY}/blob/main"
    good = [SITE, *(f"{SITE}api/{page}" for page in ("", "#api", "cli/", "cli/#build"))]
    good += [f"{files}/LICENSE", "#title"]
    bad = {
        "docs/api/cli.md": "neither the site nor a file on main",
        "https://example.org/": "neither the site nor a file on main",
        f"{SITE}api/cli": "the address of a page ends with a slash",
        f"{SITE}suite/": "no such file",
        f"{SITE}api/cli/#nope": "no heading with this anchor in cli.md",
        f"{SITE}PROJECT_OVERVIEW/": "not a page of the site",
        f"{files}/NOTICE": "no such file",
        "#nothing": "no heading with this anchor in probe.md",
    }
    links = "\n".join(f"[x]({target})" for target in [*good, *bad])
    probe.write_text(f"# Title\n\n{links}\n", encoding="utf-8")
    assert _release_link_problems(probe, tmp_path) == [f"{t}: {why}" for t, why in bad.items()]


def test_link_check_finds_each_kind_of_broken_link(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "other.md").write_text("# Other\n\n## Deprecation\n", encoding="utf-8")
    (tmp_path / "outside.md").write_text("# Outside\n", encoding="utf-8")
    probe = root / "probe.md"
    probe.write_text(
        "# Title\n\n## Title\n\n"
        "[a](https://example.org) [b](#title-1) [c](#nothing) [d](other.md)\n"
        "[e](other.md#deprecation) [f](other.md#nope) [g](missing.md) [h](../outside.md)\n"
        "[i][ref] <https://example.org/x> `[j](https://example.org)`\n\n"
        "```text\n[k](https://example.org)\n```\n\n[ref]: other.md#other\n\n"
        '<a href="https://example.org/a">l</a> <img src="other.md"> <a href="nope.md">m</a>\n'
        "See https://example.org/bare. Or www.example.org, or `https://example.org/code`.\n",
        encoding="utf-8",
    )
    assert _link_problems(probe, root) == [
        "https://example.org: points outside the repository",
        "#nothing: no heading with this anchor in probe.md",
        "other.md#nope: no heading with this anchor in other.md",
        "missing.md: no such file",
        "../outside.md: outside the repository",
        "https://example.org/x: points outside the repository",
        "https://example.org/a: points outside the repository",
        "nope.md: no such file",
        "https://example.org/bare: points outside the repository",
        "www.example.org: points outside the repository",
    ]


def test_github_slugs() -> None:
    assert _github_slug("What a release may change") == "what-a-release-may-change"
    assert _github_slug("`insbench suite` (provisional)") == "insbench-suite-provisional"
    assert _github_slug("Licence, publicity, conduct") == "licence-publicity-conduct"
    assert _github_slug("v0.4: data defects and level 4") == "v04-data-defects-and-level-4"
    assert _github_slug("[Rules](rules.md) 2027.1-r1") == "rules-20271-r1"


# --- examples in the docstrings of the stable public objects --------------------------------


NOT_COVERED = frozenset(
    {
        # Members whose verdict in spec section 14.10.3 is "not covered" or "removed".
        "insbench.baselines.LightGBMPoisson.booster",
        "insbench.baselines.LightGBMTweedie.booster",
        "insbench.baselines.PoissonGLMM.n_outer",
        "insbench.baselines.PoissonGLMM.spatial",
    }
)

PROPERTY = property | functools.cached_property

EXAMPLES_SECTION = re.compile(
    r"^Examples\n-{3,}\n(?P<body>.*?)(?=^\S[^\n]*\n-{3,}\n|\Z)", re.DOTALL | re.MULTILINE
)


def _own_docstring(raw: object) -> str:
    """Return the docstring an object defines itself, never one inherited from a base class."""
    if isinstance(raw, staticmethod | classmethod):
        raw = raw.__func__
    return inspect.cleandoc(getattr(raw, "__doc__", None) or "")


def _examples(docstring: str) -> str:
    """Return the Examples section of a numpy-style docstring, or ``""``."""
    match = EXAMPLES_SECTION.search(docstring)
    return match["body"] if match is not None else ""


def _members(cls: type) -> Iterator[tuple[str, object]]:
    """Yield the public methods and properties of a class from insbench, in MRO order."""
    seen: set[str] = set()
    for klass in cls.__mro__:
        if not klass.__module__.startswith("insbench"):
            continue
        for name, raw in vars(klass).items():
            if name.startswith("_") or name in seen:
                continue
            if isinstance(raw, PROPERTY | staticmethod | classmethod) or inspect.isfunction(raw):
                seen.add(name)
                yield name, raw


def _documented() -> Iterator[tuple[str, object, object | None]]:
    """Yield (public path, object, class) for every stable public object and member."""
    for module in (insbench, insbench.baselines):
        for name in module.__all__:
            if name.startswith("__"):
                continue
            value = getattr(module, name)
            path = f"{module.__name__}.{name}"
            yield path, value, None
            if inspect.isclass(value):
                for member, raw in _members(value):
                    yield f"{path}.{member}", raw, value


def _with_example() -> dict[str, bool]:
    """Map every stable public path to whether its documentation has an example."""
    result = {}
    for path, raw, owner in _documented():
        own = ">>>" in _examples(_own_docstring(raw))
        read_by_class = (
            owner is not None
            and isinstance(raw, PROPERTY)
            and re.search(
                rf"\.{re.escape(path.rpartition('.')[2])}\b", _examples(_own_docstring(owner))
            )
            is not None
        )
        result[path] = own or read_by_class
    return result


def test_examples_section_parser() -> None:
    docstring = "Summary.\n\nExamples\n--------\n>>> task.level\n0\n\nNotes\n-----\n>>> no\n"
    assert _examples(docstring).strip() == ">>> task.level\n0"
    assert _examples("Summary.\n\nNotes\n-----\n>>> x\n") == ""


def test_every_stable_public_object_has_an_example() -> None:
    missing = sorted(
        path
        for path, has_example in _with_example().items()
        if not has_example and path not in NOT_COVERED
    )
    assert not missing, (
        "stable public objects without an Examples section (add one; a property also counts "
        "when the example of its class reads it):\n" + "\n".join(missing)
    )


def test_exceptions_to_the_example_rule_exist() -> None:
    unknown = sorted(NOT_COVERED - _with_example().keys())
    assert not unknown, "no such public object; remove from NOT_COVERED:\n" + "\n".join(unknown)


# --- references from public docstrings into internal modules ------------------------------


DOTTED = re.compile(r"\binsbench(?:\.[A-Za-z_]\w*)+")
SOURCE_PATH = re.compile(r"\binsbench/[\w/]+")


def _internal_modules(docstring: str) -> set[str]:
    """Return the internal modules a docstring names outside its doctest lines."""
    prose = "\n".join(
        line for line in docstring.split("\n") if not line.lstrip().startswith((">>>", "..."))
    )
    public = set(insbench.__all__) | {"baselines", "suite"}
    public_baselines = set(insbench.baselines.__all__)
    found = set()
    names = [dotted.split(".") for dotted in DOTTED.findall(prose)]
    names += [path.removesuffix(".py").split("/") for path in SOURCE_PATH.findall(prose)]
    for parts in names:
        if len(parts) < 2:
            continue
        if parts[1] not in public:
            found.add(f"insbench.{parts[1]}")
        elif parts[1] == "baselines" and len(parts) > 2 and parts[2] not in public_baselines:
            found.add(f"insbench.baselines.{parts[2]}")
    return found


def test_internal_reference_parser() -> None:
    text = (
        "See insbench.metrics.evaluate, insbench.Task.split, insbench.baselines.PoissonGLM, "
        "insbench.baselines._highcard, insbench.suite.load_part, insbench.evaluate and\n"
        "insbench/world.py.\n>>> from insbench.card import Card\n"
    )
    assert _internal_modules(text) == {
        "insbench.metrics",
        "insbench.baselines._highcard",
        "insbench.world",
    }


def test_public_docstrings_do_not_point_into_internal_modules() -> None:
    found = []
    for path, raw, _ in _documented():
        modules = _internal_modules(_own_docstring(raw))
        if modules:
            found.append(f"{path}: {', '.join(sorted(modules))}")
    assert not found, (
        "public docstrings that point into internal modules (D-175; name the public object "
        "instead):\n" + "\n".join(found)
    )


# --- the limitations page --------------------------------------------------------------------


FROZEN_ROWS = frozenset(
    {1, 2, 9, 10, 14, 15, 17, 19, 20, 21, 22, 23, 27, 31, 32, 35, 36, 37, 38, 40, 45, 48, 49}
    | {57, 59, 60, 61, 62, 64}
)
"""Rows of spec section 14.12.2 frozen by default (O6, D-177): 29."""
DEFERRED_ROWS = frozenset(
    {3, 6, 11, 12, 16, 18, 24, 25, 26, 28, 41, 42, 43, 46, 47, 50, 52, 53, 54, 55, 56, 58}
    | {65, 66, 68}
)
"""Rows of spec section 14.12.2 deferred to 1.x, additive: 25."""
POST_1_0_ROWS = frozenset({51})
"""Rows of spec section 14.12.2 on the post-1.0 track: 1."""
OUTSIDE_SECTION_11 = frozenset({"D-117", "D-147", "D-049", "D-055"})
"""Items of spec section 14.12.3 frozen by default or deferred to 1.x."""

LIMITATION_SENTENCES: tuple[tuple[int | str, str], ...] = (
    (1, "Every constant of the generator without a source has the status `frozen, no source`"),
    (2, "at level 2 a corner of the feature box reaches 65.1 claims a year"),
    (3, "no computed ceiling separates pairwise from three-way structure"),
    (6, "`evaluate` rejects λ = 0 and zero exposure"),
    (9, "is raised to it, not rejected"),
    (10, "with `n_noise_features` 200 the sampling of the noise columns alone needs about 1.9 GB"),
    (11, "`PoissonGAM` warns in about a third of worlds that the estimate may not exist"),
    (12, "Python 3.15 enters CI when numpy, scipy and pandas publish wheels for it"),
    (14, "`target_sev` = 2 000 is a unit, not a calibrated mean claim"),
    (15, "Frequency and severity relativities share five of six directions"),
    (16, "Class ceilings exist for the frequency only"),
    (17, "The range of `tail_alpha` stays (1, 20]"),
    (18, "overfits below about 100 000 policies"),
    (19, "The constants of D-091"),
    (20, "centred within its brand with policy weights"),
    (21, "no interaction term involves a vehicle model or a postcode"),
    (22, "The hc effects of the frequency and the severity are independent draws"),
    (23, "L3.1 certifies learnability only"),
    (24, "a public diagnostic of the hc structure"),
    (25, "the size of its Wald test there is not measured"),
    (26, "gives a λ also to a vehicle model under another brand or a postcode outside"),
    (27, "The periodised Matérn field is not adopted"),
    (28, "`n_postcodes` is at most 5000 because `PoissonGLMM` costs about p³"),
    (31, "The screen threshold 0.02 and the confirmation at 4 sd of the paired difference"),
    (32, "κ = −0.12 (D-107, D-125) is a stress setting"),  # noqa: RUF001
    (35, "encodes the hc features as integer codes in category order"),
    (36, "ξ = ζ = 1 are stress settings, not realistic trends"),
    (37, "Under concept drift s holds exactly on R at τ = 0 and τ = T"),
    (38, "stays unimodal under concept drift empirically, not by construction"),
    (40, "A year has 365 days and a leap day is a label"),
    (41, "Concept drift acts on the frequency only"),
    (42, "The out-of-time split is by start date (underwriting cohort)"),
    (43, "No baseline uses the date"),
    (45, "use insbench's sparse Newton engine, the others statsmodels"),
    (46, "`PoissonGLMM` uses a Leroux prior"),
    (47, "no severity baseline models them"),
    (48, "An amount is inflated at the exact claim time within its day"),
    (49, "is chosen among the levels with training claims"),
    (50, "mid-term cancellation and feature-dependent inception are not modelled in 1.0"),
    (51, "renewals belong to a later experience-rating track"),
    (52, "The class ceilings use the clean features and the clean exposure"),
    (53, "Defects affect the policy records only"),
    (54, "Labels are always valid categories with their published dtypes"),
    (55, "gross keying typos could come only with a knob of their own"),
    (56, "The recorded exposure is never below the clean exposure"),
    (57, "`full_term` has no source"),
    (58, "Missing values never depend on λ, the claims or the frailty"),
    (59, "The constants of D-132, every level-4 value"),
    (60, "the realised MAR and MNAR shares move away from `missing_rate`"),
    (61, "MAR given the clean anchors"),
    (62, "is the least realistic source of missing values and is kept"),
    (64, "A copy has the id 10⁹ + `policy_id` and no claims"),
    (65, "The baselines always impute missing values"),
    (66, "a `Task.defects` computed that way may be added in a minor release"),
    (68, "compares the claim draw with the period truth, not the calibration of β₀"),
    ("D-117", "can return a fit marked converged with an absurd Score"),
    ("D-147", "It gets an all-ones indicator, collinear with the intercept"),
    ("D-055", "They are not paired across `dependence_strength`"),
    ("D-049", "The golden level-2 files of the test suite are 1.26 MB each"),
)


def test_limitations_page_has_every_sentence() -> None:
    rows = [row for row, _ in LIMITATION_SENTENCES]
    assert len(rows) == len(set(rows))
    assert set(rows) == FROZEN_ROWS | DEFERRED_ROWS | POST_1_0_ROWS | OUTSIDE_SECTION_11
    assert (len(FROZEN_ROWS), len(DEFERRED_ROWS), len(POST_1_0_ROWS)) == (29, 25, 1)
    page = " ".join(LIMITATIONS.read_text(encoding="utf-8").split())
    missing = [f"{row}: {phrase}" for row, phrase in LIMITATION_SENTENCES if phrase not in page]
    assert not missing, "docs/limitations.md lacks the disposition of:\n" + "\n".join(missing)
    unnamed = [
        row
        for row in sorted(FROZEN_ROWS | DEFERRED_ROWS | POST_1_0_ROWS)
        if f"(row {row})" not in page
    ]
    assert not unnamed, f"rows of spec section 14.12.2 not named on the page: {unnamed}"


FORMULA = re.compile(r"\$[^$\n]+\$")


def test_commands_to_copy_have_no_comment_behind_them() -> None:
    """The interactive zsh of macOS passes ``#`` and what follows to the program (D-243)."""
    pages = [ROOT / "README.md", *(ROOT / "docs" / "leaderboard").glob("*.md")]
    pages += (ROOT / "docs" / "api").glob("*.md")
    pages += (ROOT / "docs" / f"{name}.md" for name in ("index", "quickstart", "release", "suite"))
    blocks = re.compile(r"^ *```bash\n(.*?)^ *```", re.MULTILINE | re.DOTALL)
    lines = [
        (page.name, line)
        for page in pages
        for block in blocks.findall(page.read_text(encoding="utf-8"))
        for line in block.splitlines()
    ]
    assert ("README.md", "pip install insbench") in lines
    assert [item for item in lines if re.search(r"\S\s+#", item[1])] == []


def test_pages_for_users_have_no_tex() -> None:
    # The site loads no MathJax: a formula would show as its source. The reference record may.
    record = {"spec.md", "decisions.md", "calibration.md", "release.md", "PROJECT_OVERVIEW.md"}
    pages = [
        path
        for path in sorted(DOCS.rglob("*.md"))
        if path.relative_to(DOCS).parts[0] not in {*record, "paper", "release-records"}
    ]
    assert len(pages) >= 14
    found = {
        str(path.relative_to(DOCS)): match.group()
        for path in pages
        for match in [FORMULA.search(_blank_code(path.read_text(encoding="utf-8"), inline=True))]
        if match
    }
    assert found == {}


def _table_rows(text: str, header: str) -> list[list[str]]:
    """Return the cells of the first table of `text` whose header line starts with `header`."""
    lines = text[text.index(header) :].splitlines()[2:]
    rows = itertools.takewhile(lambda line: line.startswith("|"), lines)
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in rows]


def test_limitations_page_states_the_family_risk() -> None:
    # D-217: hidden seeds hide the world and not the family. The FR1 table is that of the
    # registered run W3 (D-228) and the FR2 table that of the tuning tasks (D-229), spec §14.3.7.
    text = LIMITATIONS.read_text(encoding="utf-8")
    assert "Hidden seeds hide the world, not the family." in text
    assert "A wider family was tried and not adopted." in text
    page = _table_rows(text, "| Level | FR1 |")
    spec = (DOCS / "spec.md").read_text(encoding="utf-8")
    results = spec[spec.index("#### 14.3.7 ") : spec.index("#### 14.3.8 ")]
    confirmed = results[results.index("**W3** (the registered run") :]
    source = _table_rows(confirmed, r"| Level | Worlds | $N_\text{w}$ | FR1 |")
    assert [row[1:3] for row in source] == [["10000\N{EN DASH}10999", "1000"]] * 5
    assert [row[:4] for row in page] == [[row[0], row[3], row[6], row[7]] for row in source]
    assert [row[4] for row in page] == [row[8].split()[0] for row in source]
    assert [row[4] for row in page] == ["fails", "fails", "holds", "holds", "fails"]
    page = _table_rows(text, "| Level | Model with the pair effects of other worlds |")
    source = _table_rows(results, r"| Level | Tasks | Mean $\max(S_\text{dict}, 0)$ |")
    assert page == [
        [row[0], row[2], row[3].split()[0], row[4], row[5], row[6].split()[0]] for row in source
    ]
    assert [row[5] for row in page] == ["holds", "holds", "fails", "fails", "holds"]


# --- calibration statuses --------------------------------------------------------------------


STATUS = re.compile(r"(?P<status>sourced|frozen, no source|not calibrated)(?:$|; | \()")
POINTER = "as in the tables above and the v0.3 section"


def _status_cells() -> list[tuple[int, str]]:
    """Return (line number, cell) for every Status cell of ``docs/calibration.md``."""
    cells = []
    column: int | None = None
    width = 0
    for number, line in enumerate(CALIBRATION.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.startswith("|"):
            column = None
            continue
        values = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if "Status" in values:
            column, width = values.index("Status"), len(values)
        elif column is not None and not line.startswith("| ---"):
            assert len(values) == width, f"docs/calibration.md:{number}: {len(values)} cells"
            cells.append((number, values[column]))
    return cells


def test_calibration_statuses_are_those_of_the_freeze() -> None:
    cells = _status_cells()
    pointers = [cell for _, cell in cells if cell.startswith(POINTER)]
    statuses = [(number, STATUS.match(cell), cell) for number, cell in cells]
    bad = [
        f"docs/calibration.md:{number}: {cell}"
        for number, match, cell in statuses
        if match is None and not cell.startswith(POINTER)
    ]
    assert not bad, "Status cells outside the values of spec section 14.12.6:\n" + "\n".join(bad)
    counts = {"sourced": 0, "frozen, no source": 0, "not calibrated": 0}
    for _, match, _ in statuses:
        if match is not None:
            counts[match["status"]] += 1
    # Spec section 14.12.6: 2, 74 and 3 rows at the freeze, and one pointer row (D-217: no
    # constant of the wide family enters).
    assert counts["sourced"] == 2
    assert counts["not calibrated"] == 3
    assert counts["frozen, no source"] == 74
    assert len(pointers) == 1
