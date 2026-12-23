"""Every access of the leaderboard to GitHub, behind one protocol (spec §14.9.8, D-168).

`Forge` lists what the bot does with pull requests: read them, read the bytes of
their head commits, comment, close, reopen. `GitHubForge` does it over the REST
interface and git, `LocalForge` in a directory; the rest of the leaderboard
does not know which one it has.

Head commits are read as data. `fetch_tree` fetches one commit into a fresh
bare repository without blobs of 200 kB or more, and names, sizes and contents
come from ``ls-tree`` and ``cat-file``. Nothing is checked out, so no hook,
filter, submodule or link of a participant is ever materialised. Git runs with
a fixed argument list, without a shell, with hooks disabled and with an
environment that holds none of the configuration of the user or the runner
(`run_git`).

A failure is a `ForgeError`. When it says nothing about the pull request at
hand, because GitHub cannot be reached, refuses the token or limits the rate,
it is a `ForgeUnavailableError`: nobody may be rejected for that.

The job token has a budget of requests that all pull requests share. What one
pull request can cost is therefore bounded: the pages of its files, the
listings of its check runs and the bytes of its head commit.

Standard library only. No message holds the token or a text of GitHub.
"""

import base64
import contextlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final, NoReturn, Protocol

from leaderboard.ledger import parse_time, time_text

if sys.platform != "win32":
    import resource

__all__ = [
    "BLOB_LIMIT",
    "FETCH_LIMIT",
    "GHOST",
    "MAX_CHANGED_FILES",
    "ChangedFile",
    "CheckRun",
    "Forge",
    "ForgeError",
    "ForgeUnavailableError",
    "GitHubForge",
    "LocalForge",
    "PullRequest",
    "TreeEntry",
    "run_git",
]

BLOB_LIMIT: Final = 200 * 1024
"""Blobs of at least this many bytes are never transferred (``--filter=blob:limit=200k``)."""

MAX_CHANGED_FILES: Final = 3000
"""GitHub lists at most this many changed files of a pull request."""

FETCH_LIMIT: Final = 128 * 1024 * 1024
"""The largest pack that the fetch of a head commit may write, in bytes (prov.).

A complete submission of ``suite-2027.1`` has 58 MB; the rest is for the files of ``main``
below `BLOB_LIMIT`, which come with every head commit."""

_ATTEMPTS: Final = 3
"""Attempts of a read; a write is never repeated."""
_TIMEOUT: Final = 30.0
_GIT_TIMEOUT: Final = 300.0
_MAX_ANSWER: Final = 64 * 1024 * 1024
_MAX_PAGES: Final = 100
_MAX_LISTING: Final = 1024 * 1024
"""The longest listing of a submission directory, in bytes; 361 files need about 50 kB."""

_REPOSITORY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+")
_COMMIT: Final = re.compile(r"[0-9a-f]{40}")
_DIRECTORY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*")
_NEXT: Final = re.compile(r'<([^<>]+)>\s*;\s*rel="next"')
_PER_PAGE: Final = 100
_RUN_REQUESTS: Final = 200
"""The most requests for the check runs of all pull requests together (prov.)."""

GHOST: Final = ("ghost", 10137)
"""The account that GitHub shows in place of a deleted one: the author is unknown."""


class ForgeError(Exception):
    """A pull request, a commit or an account cannot be read or changed.

    Parameters
    ----------
    message : str
        What failed, without a text of GitHub.
    status : int, optional
        The HTTP status of the answer, if there was one.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ForgeUnavailableError(ForgeError):
    """GitHub does not answer, refuses the token or limits the rate.

    It says nothing about the pull request at hand, so a sweep stops there and
    leaves the rest of the queue to the next one.
    """


# --- what the bot sees -----------------------------------------------------------------


@dataclass(frozen=True)
class PullRequest:
    """A pull request against ``main``."""

    number: int
    state: str
    """``"open"`` or ``"closed"``."""
    draft: bool
    head_sha: str
    """40 lower-case hexadecimal digits."""
    head_repo: str | None
    """``owner/name``; None when the fork is gone."""
    user_login: str
    user_id: int
    author_association: str
    labels: frozenset[str]
    created_at: datetime
    """Aware, in UTC."""
    n_files: int | None = field(default=None, compare=False)
    """The number of changed files; None in a list of GitHub, which does not tell it."""


@dataclass(frozen=True)
class ChangedFile:
    """One file that a pull request changes."""

    path: str
    status: str
    """added, removed, modified, renamed, copied, changed or unchanged."""


@dataclass(frozen=True)
class CheckRun:
    """One run of ``submission-check.yml`` for a head commit."""

    run_id: int
    head_sha: str
    head_repo: str | None
    actor_login: str
    status: str
    conclusion: str | None
    created_at: datetime
    """When GitHub made the run, aware, in UTC: its head commit had been pushed by then."""


@dataclass(frozen=True)
class TreeEntry:
    """One entry of a directory of a head commit."""

    mode: str
    """``"100644"``, ``"100755"``, ``"120000"``, ``"160000"`` or ``"040000"``."""
    kind: str
    """``"blob"``, ``"tree"`` or ``"commit"``."""
    object_id: str
    name: str
    """The name inside the directory, decoded with ``errors="surrogateescape"``."""


class Forge(Protocol):
    """What the leaderboard needs of the platform that hosts the pull requests."""

    def open_pull_requests(self) -> Iterator[PullRequest]:
        """Yield the open pull requests against ``main``, the oldest first."""
        ...

    def pull_request(self, number: int) -> PullRequest:
        """Read one pull request."""
        ...

    def changed_files(self, number: int, limit: int = MAX_CHANGED_FILES) -> list[ChangedFile]:
        """List the first files that a pull request changes now, at most `limit`."""
        ...

    def check_runs(self, pulls: Sequence[PullRequest]) -> dict[int, list[CheckRun]]:
        """Return the runs of ``submission-check.yml`` for the head of each pull request.

        Its number -> the runs of the event ``pull_request`` for its head
        commit, whoever started them, the newest first. A pull request whose
        runs could not be read is missing; those that come first in `pulls`
        are looked up first.
        """
        ...

    def job_started(self, run: CheckRun) -> bool:
        """Return whether a job of a run ever started on a runner."""
        ...

    def account_created(self, login: str) -> datetime | None:
        """Return when an account was created, or None if that cannot be read."""
        ...

    def branch_head(self, name: str) -> str | None:
        """Return the head commit of a branch, or None if it does not exist."""
        ...

    def fetch_tree(self, head_sha: str, directory: str) -> list[TreeEntry]:
        """Fetch a commit and list a directory of it, not recursively.

        The entries can be read until the next call.
        """
        ...

    def blob_size(self, entry: TreeEntry) -> int | None:
        """Return the size of a file; None if it was not transferred (`BLOB_LIMIT`)."""
        ...

    def read_blob(self, entry: TreeEntry, limit: int) -> bytes:
        """Return the content of a file of at most `limit` bytes."""
        ...

    def comment(self, number: int, body: str) -> None:
        """Post a comment."""
        ...

    def close(self, number: int) -> PullRequest:
        """Close a pull request without merging it."""
        ...

    def reopen(self, number: int) -> PullRequest:
        """Reopen a closed pull request."""
        ...


# --- git -------------------------------------------------------------------------------

_KEPT: Final = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR")
"""The variables of the caller that git sees; the last four matter on Windows and macOS only."""

_OPTIONS: Final = (
    f"core.hooksPath={os.devnull}",
    "core.fsmonitor=false",
    "gc.auto=0",
    "maintenance.auto=false",
    "credential.helper=",
    "protocol.version=2",
    "fetch.fsckObjects=true",
)


def _file_limit(size: int | None) -> Callable[[], None] | None:
    """Return what a new process calls first, so that it writes no file above a size."""
    if sys.platform != "win32" and size is not None:
        hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
        lowest = size if hard == resource.RLIM_INFINITY else min(size, hard)
        return lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (lowest, lowest))
    return None


def run_git(
    directory: Path,
    *arguments: str,
    environment: Mapping[str, str] | None = None,
    timeout: float = _GIT_TIMEOUT,
    max_file: int | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run one git command in a directory: no shell, no hooks, a clean environment.

    Neither the configuration nor any variable of the caller reaches git, but
    the few of its search path and temporary directory. No protocol is allowed
    unless `environment` names it, so a missing object is never fetched behind
    the back of the caller.

    Parameters
    ----------
    directory : Path
        Where git runs.
    *arguments : str
        The command and its arguments.
    environment : Mapping[str, str], optional
        Variables to add.
    timeout : float, default 300
        Seconds after which git is stopped.
    max_file : int, optional
        The size in bytes of the largest file that git may write; it fails at
        a larger one. Not on Windows, where no head commit is fetched.

    Returns
    -------
    subprocess.CompletedProcess
        Status, output and errors, as bytes. The caller never prints them.

    Raises
    ------
    ForgeError
        If git is missing or runs out of time.
    """
    variables = {name: os.environ[name] for name in _KEPT if name in os.environ}
    variables |= {
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_ALLOW_PROTOCOL": "",
        **(environment or {}),
    }
    options = [part for option in _OPTIONS for part in ("-c", option)]
    try:
        return subprocess.run(
            ["git", "-C", os.fspath(directory), *options, *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=variables,
            timeout=timeout,
            check=False,
            preexec_fn=_file_limit(max_file),
        )
    except (OSError, subprocess.TimeoutExpired):
        raise ForgeError(f"git {arguments[0]} did not run to its end") from None


class _Objects:
    """The head commit that was fetched last, in a bare repository of its own."""

    def __init__(
        self,
        url: str,
        workdir: Path,
        *,
        settings: Iterable[tuple[str, str]] = (),
        served: str = "",
        attempts: int = 1,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._url = url
        self._workdir = Path(workdir)
        self._attempts = attempts
        self._pause = pause
        self._folder: Path | None = None
        self._served = served
        # Settings go through the environment: an argument is visible to every process.
        listed = list(settings)
        self._network = {
            "GIT_ALLOW_PROTOCOL": urllib.parse.urlsplit(url).scheme,
            "GIT_CONFIG_COUNT": str(len(listed)),
        }
        for number, (name, value) in enumerate(listed):
            self._network[f"GIT_CONFIG_KEY_{number}"] = name
            self._network[f"GIT_CONFIG_VALUE_{number}"] = value

    def _reach(self, folder: Path, *arguments: str) -> bytes | None:
        """Run a command that talks to the remote; return its output, None if it failed."""
        environment = dict(self._network)
        if self._served:  # what a server allows, for a remote that is a local directory
            config = folder / "served.config"
            config.write_text(self._served, encoding="ascii")
            environment["GIT_CONFIG_GLOBAL"] = os.fspath(config)
        try:
            done = run_git(folder, *arguments, environment=environment, max_file=FETCH_LIMIT)
        except ForgeError:
            return None
        return done.stdout if done.returncode == 0 else None

    def reference(self, name: str) -> str | None:
        """Return the commit of a reference of the base repository; None if there is none."""
        with tempfile.TemporaryDirectory() as folder:
            listed = self._reach(Path(folder), "ls-remote", "--quiet", self._url, name)
        if listed is None:
            raise ForgeUnavailableError("the base repository does not answer")
        for line in listed.decode("utf-8", "replace").splitlines():
            commit, _, found = line.partition("\t")
            if found == name and _COMMIT.fullmatch(commit):
                return commit
        return None

    def _new_repository(self) -> Path:
        """Make an empty bare repository; a failure is that of the runner, not of a commit."""
        self._workdir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self._workdir).free < 2 * FETCH_LIMIT:
            raise ForgeUnavailableError("the disk of this runner is full")
        folder = Path(tempfile.mkdtemp(prefix="fetch-", suffix=".git", dir=self._workdir))
        with contextlib.suppress(ForgeError):
            if run_git(folder, "init", "--quiet", "--bare", "--template=").returncode == 0:
                return folder
        shutil.rmtree(folder, ignore_errors=True)
        raise ForgeUnavailableError("git init failed on this runner")

    def _fetch(self, head_sha: str) -> Path:
        if _COMMIT.fullmatch(head_sha) is None:
            raise ForgeError("a head commit must have 40 lower-case hexadecimal digits")
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = None
        command = (
            "fetch",
            "--quiet",
            "--depth=1",
            "--no-tags",
            "--no-recurse-submodules",
            "--no-write-fetch-head",
            "--filter=blob:limit=200k",
            self._url,
            head_sha,
        )
        for attempt in range(1, self._attempts + 1):
            folder = self._new_repository()
            if self._reach(folder, *command) is not None:
                self._folder = folder
                return folder
            shutil.rmtree(folder, ignore_errors=True)
            if attempt < self._attempts:
                self._pause(2.0**attempt)
        # The exit status is the same for a commit that fails fsck or is too large and for a
        # broken line: `reference` raises for the line.
        self.reference("refs/heads/main")
        raise ForgeError("the head commit cannot be fetched")

    def tree(self, head_sha: str, directory: str) -> list[TreeEntry]:
        if _DIRECTORY.fullmatch(directory) is None:
            raise ForgeError("not a plain path of a directory")
        folder = self._fetch(head_sha)
        done = run_git(folder, "ls-tree", "-z", head_sha, f"{directory}/")
        if done.returncode != 0 or len(done.stdout) > _MAX_LISTING:
            raise ForgeError("git ls-tree failed, or lists too much")
        prefix = f"{directory}/".encode("ascii")
        entries = []
        for line in done.stdout.split(b"\0"):
            if not line:
                continue
            head, _, path = line.partition(b"\t")
            fields = head.decode("ascii").split(" ")
            if len(fields) != 3 or not path.startswith(prefix):
                raise ForgeError("the directory of the head commit is not a directory")
            name = path[len(prefix) :].decode("utf-8", "surrogateescape")
            entries.append(TreeEntry(fields[0], fields[1], fields[2], name))
        return entries

    def size(self, entry: TreeEntry) -> int | None:
        if entry.kind != "blob":
            raise ForgeError("only a file has a size")
        if self._folder is None:
            raise ForgeError("no commit was fetched")
        done = run_git(self._folder, "cat-file", "-s", entry.object_id)
        return int(done.stdout) if done.returncode == 0 else None

    def content(self, entry: TreeEntry, limit: int) -> bytes:
        size = self.size(entry)
        if size is None or size > limit or self._folder is None:
            raise ForgeError("the file is larger than the limit")
        done = run_git(self._folder, "cat-file", "blob", entry.object_id)
        if done.returncode != 0 or len(done.stdout) != size:
            raise ForgeError("git cat-file failed")
        return done.stdout


# --- GitHub ----------------------------------------------------------------------------


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib would send the token on to the new address."""

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


@contextlib.contextmanager
def _expecting(what: str) -> Iterator[None]:
    """Turn an answer of an unexpected form into a `ForgeError`."""
    try:
        yield
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ForgeError(f"{what}: GitHub answered in an unexpected form") from None


def _typed(value: object, kind: type) -> Any:
    if type(value) is not kind:
        raise TypeError("another type")
    return value


def _account(value: Any) -> tuple[str, int]:
    if value is None:
        return GHOST
    return _typed(value["login"], str), _typed(value["id"], int)


def _full_name(value: Any) -> str | None:
    return None if value is None else _typed(value["full_name"], str)


def _commit(value: object) -> str:
    if not isinstance(value, str) or _COMMIT.fullmatch(value) is None:
        raise ValueError("not a commit")
    return value


def _pull(document: Any) -> PullRequest:
    with _expecting("a pull request"):
        login, user_id = _account(document["user"])
        n_files = document.get("changed_files")
        return PullRequest(
            number=_typed(document["number"], int),
            state=_typed(document["state"], str),
            draft=_typed(document["draft"], bool),
            head_sha=_commit(document["head"]["sha"]),
            head_repo=_full_name(document["head"]["repo"]),
            user_login=login,
            user_id=user_id,
            author_association=_typed(document["author_association"], str),
            labels=frozenset(_typed(label["name"], str) for label in document["labels"]),
            created_at=parse_time(document["created_at"]),
            n_files=None if n_files is None else _typed(n_files, int),
        )


def _check_run(document: Any) -> CheckRun:
    return CheckRun(
        run_id=_typed(document["id"], int),
        head_sha=_commit(document["head_sha"]),
        head_repo=_full_name(document["head_repository"]),
        actor_login=_account(document["actor"])[0],
        status=_typed(document["status"], str),
        conclusion=document["conclusion"],
        created_at=parse_time(document["created_at"]),
    )


def _runs_of(pulls: Iterable[PullRequest], runs: Iterable[CheckRun]) -> dict[int, list[CheckRun]]:
    """Return the runs for the head commit of each pull request, the newest first."""
    by_head: dict[str, list[CheckRun]] = {}
    for run in sorted(runs, key=lambda run: -run.run_id):
        by_head.setdefault(run.head_sha, []).append(run)
    return {pull.number: by_head.get(pull.head_sha, []) for pull in pulls}


class GitHubForge:
    """The pull requests of a repository on GitHub.

    Reads are tried up to three times. A pull request that GitHub cannot serve
    raises `ForgeError`; a refused token, a rate limit and a server that does
    not answer other questions either raise `ForgeUnavailableError`.

    Parameters
    ----------
    repository : str
        ``owner/name``, the base of the pull requests.
    token : str
        The job token. It goes to `api` and, for the fetch, to `git`, never to
        another host and never into an argument of a process. ``""`` reads
        public data without one.
    workdir : Path
        Where the bare repositories are made.
    api : str, default "https://api.github.com"
        The address of the REST interface.
    git : str, default "https://github.com"
        The address of the repositories.
    keep : int, default 0
        How many requests of the hour to leave to the jobs that follow: a read
        raises `ForgeUnavailableError` when GitHub says that fewer are left.
    """

    def __init__(
        self,
        repository: str,
        token: str,
        *,
        workdir: Path,
        api: str = "https://api.github.com",
        git: str = "https://github.com",
        keep: int = 0,
    ) -> None:
        if _REPOSITORY.fullmatch(repository) is None:
            raise ValueError("a repository must have the form owner/name")
        if not api.startswith("https://"):
            raise ValueError("the REST interface must have an https address")
        self.repository = repository
        self._api = api.rstrip("/")
        self._base = f"{self._api}/repos/{repository}"
        self._token = token
        self._keep = keep
        self._left: int | None = None
        self._opener: Any = urllib.request.build_opener(_NoRedirects())
        settings = [("http.followRedirects", "false")]
        if token and git.startswith("https://"):
            basic = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
            settings.append((f"http.{git}/.extraHeader", f"Authorization: Basic {basic}"))
        self._objects = _Objects(
            f"{git}/{repository}.git",
            workdir,
            settings=settings,
            attempts=_ATTEMPTS,
            pause=lambda seconds: self._pause(seconds),
        )

    def __repr__(self) -> str:
        return f"GitHubForge({self.repository!r})"

    def _pause(self, seconds: float) -> None:
        time.sleep(seconds)

    # REST

    def _once(self, method: str, url: str, body: object) -> tuple[Any, str | None]:
        """Send one request; return the parsed answer and the address of the next page."""
        data = None if body is None else json.dumps(body).encode("ascii")
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Accept", "application/vnd.github+json")
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
        request.add_header("User-Agent", "insbench-leaderboard")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if self._token:
            request.add_unredirected_header("Authorization", f"Bearer {self._token}")
        with self._opener.open(request, timeout=_TIMEOUT) as response:
            content = response.read(_MAX_ANSWER + 1)
            link = _NEXT.search(response.headers.get("Link") or "")
            left = response.headers.get("X-RateLimit-Remaining") or ""
            self._left = int(left) if left.isdecimal() else None
        if len(content) > _MAX_ANSWER:
            raise ForgeError("GitHub answered with too many bytes")
        return json.loads(content), link[1] if link else None

    def _call(
        self, method: str, url: str, what: str, body: object = None
    ) -> tuple[Any, str | None]:
        """Send a request; repeat a read that got no answer or a server error."""
        if method == "GET" and self._left is not None and self._left < self._keep:
            raise ForgeUnavailableError(f"{what}: this step has used its share of the requests")
        attempts = _ATTEMPTS if method == "GET" else 1
        status: int | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._once(method, url, body)
            except urllib.error.HTTPError as error:
                status = error.code
                error.close()
                if status < 500:
                    break
            except (OSError, http.client.HTTPException):
                status = None
            except ValueError:
                raise ForgeError(f"{what}: GitHub did not answer with JSON") from None
            if attempt < attempts:
                self._pause(2.0**attempt)
        self._refuse(what, status)

    def _refuse(self, what: str, status: int | None) -> NoReturn:
        """Raise the error of a request that failed with a status, or without any answer."""
        if status is None or status in (401, 403, 429) or (status >= 500 and not self._answers()):
            raise ForgeUnavailableError(f"{what}: GitHub is not available", status)
        raise ForgeError(f"{what}: HTTP status {status}", status)

    def _answers(self) -> bool:
        """Return whether GitHub serves the repository itself, so that one answer alone failed."""
        try:
            self._once("GET", self._base, None)
        except urllib.error.HTTPError as error:
            error.close()
            return False
        except (OSError, http.client.HTTPException, ValueError, ForgeError):
            return False
        return True

    def _pages(self, path: str, what: str) -> Iterator[Any]:
        url: str | None = f"{self._base}{path}"
        for _ in range(_MAX_PAGES):
            if url is None:
                return
            if not url.startswith(f"{self._api}/"):
                raise ForgeError(f"{what}: the next page is on another host")
            document, url = self._call("GET", url, what)
            yield document
        if url is not None:
            raise ForgeError(f"{what}: more than {_MAX_PAGES} pages")

    def open_pull_requests(self) -> Iterator[PullRequest]:
        """Yield the open pull requests against ``main``, the oldest first."""
        query = "state=open&base=main&sort=created&direction=asc&per_page=100"
        for page in self._pages(f"/pulls?{query}", "the open pull requests"):
            with _expecting("the open pull requests"):
                listed = _typed(page, list)
            yield from map(_pull, listed)

    def pull_request(self, number: int) -> PullRequest:
        """Read one pull request."""
        return _pull(self._call("GET", f"{self._base}/pulls/{number:d}", f"pull {number}")[0])

    def changed_files(self, number: int, limit: int = MAX_CHANGED_FILES) -> list[ChangedFile]:
        """List the first files that a pull request changes now, at most `limit`."""
        what = f"the files of pull {number}"
        limit = min(limit, MAX_CHANGED_FILES)
        files: list[ChangedFile] = []
        for page in self._pages(f"/pulls/{number:d}/files?per_page=100", what):
            with _expecting(what):
                files += [
                    ChangedFile(_typed(item["filename"], str), _typed(item["status"], str))
                    for item in _typed(page, list)
                ]
            if len(files) >= limit:
                break
        return files[:limit]

    def check_runs(self, pulls: Sequence[PullRequest]) -> dict[int, list[CheckRun]]:
        """Return the runs of ``submission-check.yml`` for the head of each pull request.

        One listing of all runs of the workflow if it has no more pages than
        there are pull requests, else one listing per head commit. The first
        way may use half of the requests at most: an account that makes new
        runs while the pages are read makes it useless, and the other way must
        then still reach the pull requests that come first. Anyone can make
        runs for a public commit, so when those do not fit on a page the runs
        of the author are asked for alone.
        """
        what = "the check runs"
        address = f"{self._base}/actions/workflows/submission-check.yml/runs"
        heads = {pull.head_sha for pull in pulls}
        runs: dict[int, CheckRun] = {}
        seen: set[int] = set()
        left = _RUN_REQUESTS

        def read(**query: object) -> tuple[int, int]:
            """Keep the runs of a page; return how many it has and how many there are."""
            nonlocal left
            left -= 1
            url = f"{address}?{urllib.parse.urlencode({**query, 'per_page': _PER_PAGE})}"
            try:
                document = self._call("GET", url, what)[0]
            except ForgeError as error:
                if error.status == 404:  # the workflow is unknown: true of every pull request
                    reason = f"{what}: no workflow submission-check.yml"
                    raise ForgeUnavailableError(reason) from None
                raise
            with _expecting(what):
                listed = _typed(document["workflow_runs"], list)
                for item in listed:
                    seen.add(_typed(item["id"], int))
                    if item["event"] == "pull_request" and item["head_sha"] in heads:
                        runs[item["id"]] = _check_run(item)
                return len(listed), _typed(document["total_count"], int)

        def read_all() -> bool:
            """Read every run of the workflow if that is the cheaper way; tell if it was done."""
            # Without a filter: GitHub gives at most 1000 results for a filtered listing.
            total = read()[1]
            pages = -(-total // _PER_PAGE)
            if pages > min(len(pulls), _RUN_REQUESTS // 2):
                return False
            for page in range(2, pages + 1):
                read(page=page)
            return len(seen) >= total  # a run that was made meanwhile moves the others

        def read_one(pull: PullRequest) -> bool:
            query = {"head_sha": pull.head_sha, "event": "pull_request"}
            size, total = read(**query)
            if size < total:
                if left <= 0:
                    return False
                read(**query, actor=pull.user_login)
            return True

        if len(pulls) > 1:
            try:
                if read_all():
                    return _runs_of(pulls, runs.values())
            except ForgeUnavailableError:
                raise
            except ForgeError as error:
                print(f"{error}: the runs are looked up one head commit at a time")
        known = []
        for pull in pulls:
            if left <= 0:
                break
            try:
                if read_one(pull):
                    known.append(pull)
            except ForgeUnavailableError:
                raise
            except ForgeError as error:
                print(f"{pull.number}: {error}")
        return _runs_of(known, runs.values())

    def job_started(self, run: CheckRun) -> bool:
        """Return whether a job of a run ever started on a runner."""
        what = "the jobs of a check run"
        url = f"{self._base}/actions/runs/{run.run_id:d}/jobs?per_page=100"
        document = self._call("GET", url, what)[0]
        with _expecting(what):
            return any(job["started_at"] and job["runner_name"] for job in document["jobs"])

    def account_created(self, login: str) -> datetime | None:
        """Return when an account was created, or None if that cannot be read."""
        url = f"{self._api}/users/{urllib.parse.quote(login, safe='')}"
        try:
            document = self._call("GET", url, "an account")[0]
            with _expecting("an account"):
                return parse_time(document["created_at"])
        except ForgeUnavailableError:
            raise
        except ForgeError:
            return None

    def branch_head(self, name: str) -> str | None:
        """Return the head commit of a branch, or None if it does not exist.

        Without an answer of the REST interface git is asked: a run whose
        requests are used up must still write down what it decided.
        """
        what = f"the branch {name}"
        url = f"{self._base}/git/ref/heads/{urllib.parse.quote(name)}"
        try:
            document = self._call("GET", url, what)[0]
        except ForgeUnavailableError:
            return self._objects.reference(f"refs/heads/{name}")
        except ForgeError as error:
            if error.status == 404:
                return None
            raise
        with _expecting(what):
            return _commit(document["object"]["sha"])

    def comment(self, number: int, body: str) -> None:
        """Post a comment."""
        url = f"{self._base}/issues/{number:d}/comments"
        self._call("POST", url, f"the comment on pull {number}", {"body": body})

    def _set_state(self, number: int, state: str) -> PullRequest:
        url = f"{self._base}/pulls/{number:d}"
        return _pull(self._call("PATCH", url, f"the state of pull {number}", {"state": state})[0])

    def close(self, number: int) -> PullRequest:
        """Close a pull request without merging it."""
        return self._set_state(number, "closed")

    def reopen(self, number: int) -> PullRequest:
        """Reopen a closed pull request."""
        return self._set_state(number, "open")

    # git

    def fetch_tree(self, head_sha: str, directory: str) -> list[TreeEntry]:
        """Fetch a commit from the base repository and list a directory of it."""
        return self._objects.tree(head_sha, directory)

    def blob_size(self, entry: TreeEntry) -> int | None:
        """Return the size of a file; None if it was not transferred (`BLOB_LIMIT`)."""
        return self._objects.size(entry)

    def read_blob(self, entry: TreeEntry, limit: int) -> bytes:
        """Return the content of a file of at most `limit` bytes."""
        return self._objects.content(entry, limit)


# --- a directory in place of GitHub ----------------------------------------------------

_SERVED: Final = "[uploadpack]\n\tallowFilter = true\n\tallowAnySHA1InWant = true\n"
"""What github.com allows and a local repository refuses by default."""


class LocalForge:
    """The pull requests of a directory: the offline form of `GitHubForge`.

    ``root/base.git`` is a bare repository whose ``refs/heads/main`` stands
    for ``main`` and whose ``refs/pull/<n>/head`` are the head commits;
    ``root/pulls/<n>.json`` holds the fields of `PullRequest` and the changed
    files, ``root/runs/<run_id>.json`` a `CheckRun` and ``job_started``,
    ``root/accounts.json`` login -> creation time, and
    ``root/comments/<n>.jsonl`` one JSON string per comment. Same semantics as
    `GitHubForge`, the filter of 200 kB included.

    Parameters
    ----------
    root : Path
        The directory.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        base = (self.root / "base.git").resolve()
        self._objects = _Objects(base.as_uri(), self.root / "fetched", served=_SERVED)

    # what stands for the people

    def register(self, pull: PullRequest, files: Collection[ChangedFile]) -> None:
        """Write a pull request with its changed files, a new one or in place of an old one."""
        document = {
            **asdict(pull),
            "labels": sorted(pull.labels),
            "created_at": time_text(pull.created_at),
            "changed_files": [asdict(file) for file in files],
        }
        self._write(f"pulls/{pull.number:d}.json", document)

    def register_run(self, run: CheckRun, *, job_started: bool = True) -> None:
        """Write a run of the submission check and whether a job of it started."""
        document = {**asdict(run), "created_at": time_text(run.created_at)}
        self._write(f"runs/{run.run_id:d}.json", {**document, "job_started": job_started})

    def register_account(self, login: str, created_at: datetime) -> None:
        """Write the creation time of an account."""
        accounts = self._read("accounts.json") if (self.root / "accounts.json").exists() else {}
        self._write("accounts.json", {**accounts, login: time_text(created_at)})

    def comments(self, number: int) -> list[str]:
        """Return the comments on a pull request, the oldest first."""
        path = self.root / "comments" / f"{number:d}.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]

    def _write(self, name: str, document: object) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="ascii")

    def _read(self, name: str) -> Any:
        try:
            return json.loads((self.root / name).read_text(encoding="ascii"))
        except (OSError, ValueError):
            raise ForgeError(f"{name} cannot be read") from None

    def _numbers(self, directory: str) -> list[int]:
        return sorted(int(path.stem) for path in (self.root / directory).glob("*.json"))

    # the protocol

    def open_pull_requests(self) -> Iterator[PullRequest]:
        """Yield the open pull requests against ``main``, the oldest first."""
        pulls = [self.pull_request(number) for number in self._numbers("pulls")]
        opened = [pull for pull in pulls if pull.state == "open"]
        yield from sorted(opened, key=lambda pull: (pull.created_at, pull.number))

    def pull_request(self, number: int) -> PullRequest:
        """Read one pull request."""
        document = self._read(f"pulls/{number:d}.json")
        with _expecting(f"pull {number}"):
            files = document.pop("changed_files")
            return PullRequest(
                **{
                    **document,
                    "n_files": len(files),
                    "labels": frozenset(document["labels"]),
                    "created_at": parse_time(document["created_at"]),
                }
            )

    def changed_files(self, number: int, limit: int = MAX_CHANGED_FILES) -> list[ChangedFile]:
        """List the first files that a pull request changes now, at most `limit`."""
        document = self._read(f"pulls/{number:d}.json")
        with _expecting(f"pull {number}"):
            files = [ChangedFile(**item) for item in document["changed_files"]]
        return files[: min(limit, MAX_CHANGED_FILES)]

    def check_runs(self, pulls: Sequence[PullRequest]) -> dict[int, list[CheckRun]]:
        """Return the runs of ``submission-check.yml`` for the head of each pull request."""
        runs = []
        with _expecting("the check runs"):
            for number in self._numbers("runs"):
                document = self._read(f"runs/{number:d}.json")
                del document["job_started"]
                document["created_at"] = parse_time(document["created_at"])
                runs.append(CheckRun(**document))
        return _runs_of(pulls, runs)

    def job_started(self, run: CheckRun) -> bool:
        """Return whether a job of a run ever started on a runner."""
        with _expecting("the jobs of a check run"):
            return bool(_typed(self._read(f"runs/{run.run_id:d}.json")["job_started"], bool))

    def account_created(self, login: str) -> datetime | None:
        """Return when an account was created, or None if that cannot be read."""
        try:
            return parse_time(self._read("accounts.json")[login])
        except (ForgeError, KeyError, ValueError):
            return None

    def branch_head(self, name: str) -> str | None:
        """Return the head commit of a branch, or None if it does not exist."""
        reference = f"refs/heads/{name}"
        done = run_git(self.root / "base.git", "rev-parse", "--verify", "--quiet", reference)
        return done.stdout.decode("ascii").strip() if done.returncode == 0 else None

    def comment(self, number: int, body: str) -> None:
        """Post a comment."""
        self.pull_request(number)
        path = self.root / "comments" / f"{number:d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="ascii") as handle:
            handle.write(json.dumps(body) + "\n")

    def _set_state(self, number: int, state: str) -> PullRequest:
        document = self._read(f"pulls/{number:d}.json")
        self._write(f"pulls/{number:d}.json", {**document, "state": state})
        return self.pull_request(number)

    def close(self, number: int) -> PullRequest:
        """Close a pull request without merging it."""
        return self._set_state(number, "closed")

    def reopen(self, number: int) -> PullRequest:
        """Reopen a closed pull request."""
        return self._set_state(number, "open")

    def fetch_tree(self, head_sha: str, directory: str) -> list[TreeEntry]:
        """Fetch a commit from ``base.git`` and list a directory of it."""
        return self._objects.tree(head_sha, directory)

    def blob_size(self, entry: TreeEntry) -> int | None:
        """Return the size of a file; None if it was not transferred (`BLOB_LIMIT`)."""
        return self._objects.size(entry)

    def read_blob(self, entry: TreeEntry, limit: int) -> bytes:
        """Return the content of a file of at most `limit` bytes."""
        return self._objects.content(entry, limit)
