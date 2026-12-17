"""The command line of spec §10.9: ``insbench generate``, ``insbench levels``."""

import csv
import errno
import os
import re
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import insbench
from insbench import Card, Dataset, Task, list_levels, make_task
from insbench.cli import main
from insbench.geography import postcode_table

PANDAS_BEFORE_3_1 = tuple(int(part) for part in pd.__version__.split(".")[:2]) < (3, 1)

cli = sys.modules["insbench.cli"]

FILES = ["card.json", "claims.csv", "policies.csv", "truth.csv"]
V03_KNOBS = [
    "n_vehicle_models",
    "vehicle_model_weight",
    "n_postcodes",
    "spatial_range",
    "postcode_weight",
    "covariate_drift",
    "concept_drift",
    "inflation",
]
V04_KNOBS = [
    "missing_rate",
    "missing_mechanism",
    "error_rate",
    "duplicate_rate",
    "exposure_error_rate",
]
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # argparse colours its help on Python 3.14


def run(capsys, *argv):
    """Run the command line in-process; return the status, stdout and stderr."""
    status = main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def assert_one_line_error(err, *fragments):
    assert err.endswith("\n")
    assert err.count("\n") == 1, err
    assert "Traceback" not in err
    assert err.startswith("insbench")
    for fragment in fragments:
        assert fragment in err


def listing(directory):
    return sorted(path.name for path in Path(directory).iterdir())


def snapshot(directory):
    return {path.name: path.read_bytes() for path in sorted(Path(directory).iterdir())}


def read_csv(path, **options):
    # pandas 3.1 made the correctly rounding parser the default and deprecated the option.
    if PANDAS_BEFORE_3_1:
        return pd.read_csv(path, float_precision="round_trip", **options)
    return pd.read_csv(path, **options)


def assert_same_table(read, expected):
    """CSV round trip: same columns and rows, floats bit for bit, categories as labels.

    Dates are ISO text ``YYYY-MM-DD`` in CSV (spec §12.9), read back as strings.
    """
    assert list(read.columns) == list(expected.columns)
    assert len(read) == len(expected)
    for name in expected.columns:
        want, got = expected[name], read[name]
        if isinstance(want.dtype, pd.CategoricalDtype):
            assert got.astype(str).tolist() == want.astype(str).tolist(), name
        elif want.dtype.kind == "M":
            assert got.tolist() == [str(day) for day in want.to_numpy().astype("datetime64[D]")]
        elif want.dtype.kind == "f":
            assert got.dtype == np.float64, name
            bits = got.to_numpy().view(np.int64)
            np.testing.assert_array_equal(bits, want.to_numpy().view(np.int64), err_msg=name)
        else:
            assert got.dtype == want.dtype, name
            np.testing.assert_array_equal(got.to_numpy(), want.to_numpy(), err_msg=name)


ALL_OPTIONS = {"level": 2, "n_policies": 1_500, "dgp_seed": 5, "seed": 6}
ALL_OVERRIDES = {
    "severity_family": "lognormal",
    "tail_prob": 0.05,
    "tail_alpha": 2.2,
    "freq_sev_dependence": 0.5,
    "n_noise_features": 3,
}


def all_options_argv(out, file_format="csv"):
    return [
        "generate",
        "--out",
        out,
        "--level",
        "2",
        "--n-policies",
        "1500",
        "--dgp-seed",
        "5",
        "--seed",
        "6",
        "--set",
        "severity_family=lognormal",
        "tail_prob=0.05",
        "--set",
        "tail_alpha=2.2",
        "--set",
        "freq_sev_dependence=0.5",
        "n_noise_features=3",
        "--format",
        file_format,
    ]


@pytest.fixture(scope="module")
def all_options_task():
    return make_task(ALL_OPTIONS["level"], **_task_kwargs())


def _task_kwargs():
    return {
        "n_policies": ALL_OPTIONS["n_policies"],
        "dgp_seed": ALL_OPTIONS["dgp_seed"],
        "seed": ALL_OPTIONS["seed"],
        "overrides": ALL_OVERRIDES,
    }


# --- generate: files ---------------------------------------------------------------


def test_csv_round_trip_of_every_option(tmp_path, capsys, all_options_task):
    task = all_options_task
    out = tmp_path / "data"
    status, stdout, err = run(capsys, *all_options_argv(out))
    assert (status, err) == (0, "")
    assert stdout == (
        f"wrote policies.csv, claims.csv, truth.csv, card.json to {out} "
        f"(1,500 policies, {len(task.data.claims):,} claims)\n"
    )
    assert listing(out) == FILES
    assert len(task.data.claims) > 0
    assert_same_table(read_csv(out / "policies.csv"), task.data.to_frame())
    assert_same_table(read_csv(out / "claims.csv"), task.data.claims)
    assert_same_table(read_csv(out / "truth.csv"), task.truth(task.data))
    card = Card.from_json((out / "card.json").read_text(encoding="utf-8"))
    assert card == task.card()
    assert card.knobs["severity_family"] == "lognormal"
    assert card.knobs["n_noise_features"] == 3
    assert (card.level, card.dgp_seed, card.seed, card.n_policies) == (2, 5, 6, 1500)


def test_csv_files_are_plain_and_floats_are_shortest_round_trip_text(
    tmp_path, capsys, all_options_task
):
    task = all_options_task
    run(capsys, *all_options_argv(tmp_path))
    for name in FILES:
        raw = (tmp_path / name).read_bytes()
        assert b"\r" not in raw
        assert raw.endswith(b"\n")
        assert raw.isascii()
    card_bytes = (tmp_path / "card.json").read_bytes()
    assert card_bytes == (task.card().to_json() + "\n").encode("ascii")
    # independent of the pandas parser: every float is repr() of the number
    with open(tmp_path / "truth.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    truth = task.truth(task.data)
    assert rows[0] == list(truth.columns)
    for column in ("lambda_true", "mu_true", "pp_true"):
        position = rows[0].index(column)
        text = [row[position] for row in rows[1:]]
        assert text == [repr(float(value)) for value in truth[column]]
    header = (tmp_path / "policies.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(task.data.to_frame().columns)  # no index column


def test_parquet_round_trip(tmp_path, capsys, all_options_task):
    pytest.importorskip("pyarrow")
    task = all_options_task
    status, stdout, err = run(capsys, *all_options_argv(tmp_path, "parquet"))
    assert (status, err) == (0, "")
    assert "policies.parquet, claims.parquet, truth.parquet, card.json" in stdout
    assert listing(tmp_path) == ["card.json", "claims.parquet", "policies.parquet", "truth.parquet"]
    assert_same_parquet(pd.read_parquet(tmp_path / "policies.parquet"), task.data.to_frame())
    assert_same_parquet(pd.read_parquet(tmp_path / "claims.parquet"), task.data.claims)
    assert_same_parquet(pd.read_parquet(tmp_path / "truth.parquet"), task.truth(task.data))
    assert Card.from_json((tmp_path / "card.json").read_bytes()) == task.card()


def assert_same_parquet(read, expected):
    """Parquet keeps every dtype; a date column may come back in another datetime64 unit."""
    dates = [name for name in expected.columns if expected[name].dtype.kind == "M"]
    for name in dates:
        assert read[name].dtype.kind == "M", name
        np.testing.assert_array_equal(
            read[name].to_numpy().astype("datetime64[s]"), expected[name].to_numpy(), err_msg=name
        )
    pd.testing.assert_frame_equal(
        read.drop(columns=dates), expected.drop(columns=dates), check_exact=True
    )


def rebuild(policies, claims, features):
    """The Dataset a user rebuilds from the files (spec §12.9)."""
    return Dataset(
        policy_id=policies["policy_id"].to_numpy(),
        X=policies[features],
        exposure=policies["exposure"].to_numpy(),
        claim_count=policies["claim_count"].to_numpy(),
        claims=claims,
        start_date=policies["start_date"],
    )


def test_csv_dates_are_iso_text_at_the_end_of_both_tables(tmp_path, capsys, all_options_task):
    task = all_options_task
    run(capsys, *all_options_argv(tmp_path))
    iso = re.compile(r"\d{4}-\d{2}-\d{2}")
    for name, column, values in (
        ("policies.csv", "start_date", task.data.start_date),
        ("claims.csv", "claim_date", task.data.claims["claim_date"].to_numpy()),
    ):
        with open(tmp_path / name, newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
        assert rows[0][-1] == column
        text = [row[-1] for row in rows[1:]]
        assert all(iso.fullmatch(value) for value in text), name
        assert text == [str(day) for day in values.astype("datetime64[D]")]
        assert min(text) >= "2021-01-01"
        assert max(text) <= ("2025-12-31" if column == "start_date" else "2026-12-30")


def test_dataset_rebuilt_from_csv_has_the_task_dates(tmp_path, capsys, all_options_task):
    task = all_options_task
    run(capsys, *all_options_argv(tmp_path))
    policies = read_csv(tmp_path / "policies.csv", parse_dates=["start_date"])
    claims = read_csv(tmp_path / "claims.csv", parse_dates=["claim_date"])
    assert policies["start_date"].dtype.kind == "M"
    rebuilt = rebuild(policies, claims, list(task.data.X.columns))
    data = task.data
    assert data.claims is not None
    assert rebuilt.start_date is not None
    assert np.array_equal(rebuilt.start_date, data.start_date)
    assert rebuilt.claims is not None
    assert rebuilt.claims["claim_date"].equals(data.claims["claim_date"])
    # The identity check of the task compares the dates too (D-037).
    report = task.evaluate(task.truth(data)["lambda_true"], on=rebuilt)
    assert report.score == 1.0


def test_dataset_rebuilt_from_parquet_has_the_task_dates(tmp_path, capsys, all_options_task):
    pytest.importorskip("pyarrow")
    task = all_options_task
    run(capsys, *all_options_argv(tmp_path, "parquet"))
    policies = pd.read_parquet(tmp_path / "policies.parquet")
    claims = pd.read_parquet(tmp_path / "claims.parquet")
    rebuilt = rebuild(policies, claims, list(task.data.X.columns))
    assert rebuilt == task.data


def test_defaults(tmp_path, capsys, monkeypatch):
    calls = []
    real = cli.make_task

    def spy(level, **kwargs):
        calls.append((level, kwargs))
        return real(level, **{**kwargs, "n_policies": 300})  # keep the test fast

    monkeypatch.setattr(cli, "make_task", spy)
    status, _, err = run(capsys, "generate", "--out", tmp_path)
    assert (status, err) == (0, "")
    assert calls == [(0, {"n_policies": 100_000, "dgp_seed": 0, "seed": 0, "overrides": {}})]
    assert listing(tmp_path) == FILES
    task = make_task(0, n_policies=300)
    assert_same_table(read_csv(tmp_path / "policies.csv"), task.data.to_frame())


def test_parser_defaults():
    args = cli._build_parser().parse_args(["generate", "--out", "d"])
    assert args.command == "generate"
    assert (args.out, args.level, args.n_policies, args.dgp_seed, args.seed) == (
        "d",
        0,
        100_000,
        0,
        0,
    )
    assert (args.overrides, args.file_format, args.overwrite) == ([], "csv", False)


def test_empty_claims_table(tmp_path, capsys):
    # with frailty off and a tiny frequency, one policy has no claim
    argv = ["generate", "--out", tmp_path, "--n-policies", 1, "--set", "target_freq=1e-6"]
    status, stdout, _ = run(capsys, *argv)
    assert status == 0
    assert stdout.endswith(" (1 policy, 0 claims)\n")
    assert (tmp_path / "claims.csv").read_text(encoding="utf-8") == (
        "policy_id,claim_id,amount,claim_date\n"
    )


def test_one_claim_is_singular(tmp_path, capsys):
    # seed 25 is the first seed from 0 at which the one policy of dgp_seed 0 has a claim
    assert make_task(0, n_policies=1, seed=25).data.claim_count.sum() == 1
    status, stdout, _ = run(capsys, "generate", "--out", tmp_path, "--n-policies", 1, "--seed", 25)
    assert status == 0
    assert stdout.endswith(" (1 policy, 1 claim)\n")


@pytest.mark.parametrize(
    ("n", "text"),
    [(0, "0 claims"), (1, "1 claim"), (2, "2 claims"), (1_000, "1,000 claims")],
)
def test_count_is_singular_only_for_one(n, text):
    assert cli._count(n, "claim", "claims") == text


def test_creates_missing_directories(tmp_path, capsys):
    out = tmp_path / "a" / "b" / "c"
    status, _, _ = run(capsys, "generate", "--out", out, "--n-policies", 50)
    assert status == 0
    assert listing(out) == FILES


def test_dot_dot_after_a_missing_directory(tmp_path, capsys):
    # On POSIX "missing/.." exists only once "missing" is created, so it must not be
    # taken for a directory of the run; Windows resolves ".." before it looks.
    out = tmp_path / "missing" / ".." / "data"
    status, stdout, err = run(capsys, "generate", "--out", out, "--n-policies", 50)
    assert (status, err) == (0, "")
    assert stdout.startswith(f"wrote policies.csv, claims.csv, truth.csv, card.json to {out} ")
    assert listing(tmp_path / "data") == FILES
    # POSIX also creates "missing", as mkdir -p does
    assert set(listing(tmp_path)) <= {"data", "missing"}


def test_dot_dot_after_a_missing_directory_is_checked_before_generating(
    tmp_path, capsys, monkeypatch
):
    run(capsys, "generate", "--out", tmp_path / "data", "--n-policies", 50)
    before = snapshot(tmp_path / "data")

    def never(level, **kwargs):
        raise AssertionError("make_task called although the output is refused")

    monkeypatch.setattr(cli, "make_task", never)
    out = tmp_path / "missing" / ".." / "data"
    status, stdout, err = run(capsys, "generate", "--out", out, "--n-policies", 50)
    assert (status, stdout) == (1, "")
    assert_one_line_error(err, "already holds", "pass --overwrite to replace them")
    assert listing(tmp_path) == ["data"]
    assert snapshot(tmp_path / "data") == before


def test_dot_dot_after_a_missing_directory_with_overwrite(tmp_path, capsys):
    run(capsys, "generate", "--out", tmp_path / "data", "--n-policies", 50)
    out = tmp_path / "missing" / ".." / "data"
    argv = ["generate", "--out", out, "--n-policies", 60, "--overwrite"]
    status, _, err = run(capsys, *argv)
    assert (status, err) == (0, "")
    task = make_task(0, n_policies=60)
    assert_same_table(read_csv(tmp_path / "data" / "policies.csv"), task.data.to_frame())


def missing_anchor(monkeypatch):
    """Make every path look absent, as under a drive or share that does not exist.

    The fake allows a generous budget of calls and then fails, so a walk up the
    parents that never ends fails the test instead of hanging it, on every OS.
    """
    calls = []

    def lexists(path):
        calls.append(path)
        if len(calls) > 1_000:
            raise AssertionError("the walk up the parents does not end")
        return False

    monkeypatch.setattr(cli.os.path, "lexists", lexists)
    return calls


def test_out_on_a_missing_drive_is_status_1(tmp_path, capsys, monkeypatch):
    out = tmp_path / "data"
    calls = missing_anchor(monkeypatch)
    status, stdout, err = run(capsys, "generate", "--out", out, "--n-policies", 50)
    assert (status, stdout) == (1, "")
    assert_one_line_error(err, f"cannot create --out {out}: {out.anchor} does not exist")
    # one look per component of the path, from the target up to the anchor
    assert len(calls) == len(out.parts)
    monkeypatch.undo()
    assert listing(tmp_path) == []


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            FileNotFoundError(errno.ENOENT, "No such file or directory"),
            "the current directory does not exist",
        ),
        (
            PermissionError(errno.EACCES, "Permission denied"),
            "the current directory cannot be read: Permission denied",
        ),
    ],
)
def test_relative_out_without_a_working_directory_is_status_1(
    tmp_path, capsys, monkeypatch, error, reason
):
    # os.getcwd() fails when the working directory was deleted
    def never(level, **kwargs):
        raise AssertionError("make_task called although the output is refused")

    def getcwd():
        raise error

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "make_task", never)
    with monkeypatch.context() as patch:
        patch.setattr(os, "getcwd", getcwd)
        status, stdout, err = run(capsys, "generate", "--out", "data", "--n-policies", 50)
    assert (status, stdout) == (1, "")
    assert_one_line_error(err, f"insbench generate: error: cannot create --out data: {reason}")
    assert listing(tmp_path) == []


def test_make_directories_stops_at_a_missing_anchor(tmp_path, monkeypatch):
    out = tmp_path / "a" / "b"
    missing_anchor(monkeypatch)
    with pytest.raises(FileNotFoundError) as raised:
        cli._make_directories(out)
    assert raised.value.filename == out.anchor
    monkeypatch.undo()
    assert listing(tmp_path) == []


def test_make_directories_does_not_claim_an_existing_directory(tmp_path):
    out = tmp_path / "new" / ".." / "data"
    created = cli._make_directories(out)
    if (tmp_path / "new").exists():  # POSIX: "new/.." already exists when it is reached
        assert created == [out.parent.parent, out]
    else:  # Windows: "new/../data" is "data"
        assert created == [out]
    assert (tmp_path / "data").is_dir()
    cli._remove_directories(created)
    assert listing(tmp_path) == []


# --- generate: --set ---------------------------------------------------------------


def test_set_values_are_json_or_strings():
    parsed = cli._parse_overrides(
        [
            "tail_prob=0.05",
            "n_noise_features=3",
            "weights=[0.3,0.3,0.4]",
            "severity_family=lognormal",
            'quoted="0.5"',
            "empty=",
            "text=a=b",
            "flag=true",
            "nothing=null",
        ],
        "insbench generate",
    )
    assert parsed == {
        "tail_prob": 0.05,
        "n_noise_features": 3,
        "weights": [0.3, 0.3, 0.4],
        "severity_family": "lognormal",
        "quoted": "0.5",
        "empty": "",
        "text": "a=b",
        "flag": True,
        "nothing": None,
    }
    assert type(parsed["n_noise_features"]) is int


def test_set_list_value_reaches_the_knobs(tmp_path, capsys):
    status, _, err = run(
        capsys,
        "generate",
        "--out",
        tmp_path,
        "--level",
        2,
        "--n-policies",
        200,
        "--set",
        "weights=[0.5,0.5,0]",
        "n_interactions=0",
    )
    assert (status, err) == (0, "")
    card = Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert card.knobs["weights"] == [0.5, 0.5, 0.0]
    assert card.knobs["n_interactions"] == 0


def test_drift_knobs_reach_the_task(tmp_path, capsys):
    # Spec §12.11: --set takes the drift knobs of v0.3. The files are those of the task with
    # these overrides: amounts with the price index, the period truth, and the timeline block
    # of the card.
    overrides = {"covariate_drift": 1.0, "concept_drift": 0.5, "inflation": 0.1}
    status, _, err = run(
        capsys,
        "generate",
        "--out",
        tmp_path,
        "--level",
        1,
        "--n-policies",
        800,
        "--dgp-seed",
        3,
        "--seed",
        4,
        "--set",
        "covariate_drift=1",
        "concept_drift=0.5",
        "inflation=0.1",
    )
    assert (status, err) == (0, "")
    task = make_task(1, n_policies=800, dgp_seed=3, seed=4, overrides=overrides)
    card = Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert card == task.card()
    assert {name: card.knobs[name] for name in overrides} == overrides
    assert card.world["timeline"]["concept_drift"] is not None
    assert card.world["timeline"]["inflation"]["rate"] == 0.1
    assert_same_table(read_csv(tmp_path / "policies.csv"), task.data.to_frame())
    assert_same_table(read_csv(tmp_path / "claims.csv"), task.data.claims)
    assert_same_table(read_csv(tmp_path / "truth.csv"), task.truth(task.data))
    # The drift changed the data: the truth differs from that of the preset.
    plain = make_task(1, n_policies=800, dgp_seed=3, seed=4)
    assert not task.truth(task.data).equals(plain.truth(plain.data))


@pytest.mark.parametrize(
    ("items", "fragments"),
    [
        (["tail_prob"], ["--set expects KEY=VALUE", "'tail_prob'"]),
        (["=0.1"], ["--set expects KEY=VALUE", "'=0.1'"]),
        (["tail_prob=0.1", "tail_prob=0.2"], ["'tail_prob' more than once"]),
        (["frailty_vr=0.2"], ["unknown knob", "'frailty_vr'", "did you mean 'frailty_var'"]),
        (["tail_prob=0.7"], ["tail_prob", "0.7"]),  # ValueError: out of range
        (["tail_prob=NaN"], ["tail_prob", "nan"]),
        (["severity_family=lognorm"], ["did you mean 'lognormal'"]),
        (["severity_family=1"], ["severity_family must be a str"]),  # TypeError
        (["n_noise_features=true"], ["n_noise_features must be an integer"]),
        (['weights={"lin":1}'], ["weights must be a sequence"]),
        (["missing_rate=0.7"], ["missing_rate must be in [0, 0.5]", "0.7"]),
        (["missing_mechanism=mnar"], ["did you mean 'MNAR'"]),
    ],
)
def test_invalid_set_is_a_usage_error(tmp_path, capsys, items, fragments):
    out = tmp_path / "out"
    status, stdout, err = run(capsys, "generate", "--out", out, "--set", *items)
    assert status == 2
    assert stdout == ""
    assert_one_line_error(err, "insbench generate: error:", *fragments)
    assert not out.exists()


@pytest.mark.parametrize(
    ("argv", "fragments"),
    [
        ([], ["the following arguments are required: COMMAND"]),
        (["generat"], ["invalid choice", "'generat'"]),
        (["generate"], ["the following arguments are required: --out"]),
        (["generate", "--out", ""], ["--out must not be empty"]),
        (["generate", "--out", "x", "--level", "two"], ["--level", "invalid int value"]),
        (["generate", "--out", "x", "--level", "7"], ["level must be an int from 0 to 4"]),
        (["generate", "--out", "x", "--level", "4"], ["level 4", "arrives in insbench 0.4"]),
        (["generate", "--out", "x", "--n-policies", "0"], ["n_policies must be"]),
        (["generate", "--out", "x", "--n-policies", "1e3"], ["invalid int value"]),
        (["generate", "--out", "x", "--dgp-seed", "-1"], ["dgp_seed must be in"]),
        (["generate", "--out", "x", "--seed", str(2**128)], ["seed must be in"]),
        (["generate", "--out", "x", "--format", "xlsx"], ["--format", "invalid choice"]),
        (["generate", "--out", "x", "--set"], ["--set", "expected at least one argument"]),
        (["generate", "--out", "x", "--overwr"], ["unrecognized arguments: --overwr"]),
        (["levels", "--all"], ["unrecognized arguments: --all"]),
    ],
)
def test_argument_errors_exit_with_status_2(tmp_path, capsys, monkeypatch, argv, fragments):
    monkeypatch.chdir(tmp_path)
    status, stdout, err = run(capsys, *argv)
    assert status == 2
    assert stdout == ""
    assert_one_line_error(err, *fragments)
    assert listing(tmp_path) == []


def test_errors_of_make_task_are_usage_errors(tmp_path, capsys, monkeypatch):
    def failing(level, **kwargs):
        raise ValueError("a knob combination\nthat only make_task rejects")

    monkeypatch.setattr(cli, "make_task", failing)
    status, _, err = run(capsys, "generate", "--out", tmp_path / "out")
    assert status == 2
    assert_one_line_error(err, "a knob combination that only make_task rejects")
    assert not (tmp_path / "out").exists()


def test_memory_error_is_status_1(tmp_path, capsys, monkeypatch):
    def failing(level, **kwargs):
        raise MemoryError

    monkeypatch.setattr(cli, "make_task", failing)
    status, _, err = run(capsys, "generate", "--out", tmp_path / "out", "--n-policies", 10**9)
    assert status == 1
    assert_one_line_error(err, "not enough memory for 1,000,000,000 policies")
    assert listing(tmp_path) == []


def run_out_of_memory(monkeypatch, step):
    """Raise MemoryError in one step of generate after make_task."""

    def failing(*args, **kwargs):
        raise MemoryError

    if step == "tables":
        monkeypatch.setattr(Dataset, "to_frame", failing)
    elif step == "card":
        monkeypatch.setattr(Task, "card", failing)
    else:
        fail_when_writing(monkeypatch, "truth.csv", MemoryError())


@pytest.mark.parametrize("step", ["tables", "card", "writing"])
def test_memory_error_after_make_task_is_status_1(tmp_path, capsys, monkeypatch, step):
    run_out_of_memory(monkeypatch, step)
    out = tmp_path / "new" / "out"
    status, stdout, err = run(capsys, "generate", "--out", out, "--n-policies", 100)
    assert (status, stdout) == (1, "")
    assert_one_line_error(err, "not enough memory for 100 policies")
    assert listing(tmp_path) == []  # the directories created by the run are removed


@pytest.mark.parametrize("step", ["tables", "card", "writing"])
def test_memory_error_keeps_the_old_files(tmp_path, capsys, monkeypatch, step):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    before = snapshot(tmp_path)
    run_out_of_memory(monkeypatch, step)
    argv = ["generate", "--out", tmp_path, "--n-policies", 100, "--seed", 9, "--overwrite"]
    status, _, err = run(capsys, *argv)
    assert status == 1
    assert_one_line_error(err, "not enough memory for 100 policies")
    assert snapshot(tmp_path) == before


def test_other_errors_are_not_swallowed(tmp_path, capsys, monkeypatch):
    # a programming error keeps its traceback, and DIR is still left as it was
    def failing(*args, **kwargs):
        raise RuntimeError("a bug")

    monkeypatch.setattr(Task, "card", failing)
    with pytest.raises(RuntimeError, match="a bug"):
        main(["generate", "--out", str(tmp_path / "out"), "--n-policies", "100"])
    assert listing(tmp_path) == []


# --- generate: parquet without pyarrow -----------------------------------------------


def test_parquet_without_pyarrow_names_the_extra(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    out = tmp_path / "out"
    status, stdout, err = run(capsys, "generate", "--out", out, "--format", "parquet")
    assert status == 1
    assert stdout == ""
    assert_one_line_error(err, "--format parquet needs pyarrow", "pip install 'insbench[parquet]'")
    assert not out.exists()


def test_parquet_engine_failure_names_the_extra(tmp_path, capsys, monkeypatch):
    def too_old(self, *args, **kwargs):
        raise ImportError("pandas requires a newer version of pyarrow")

    monkeypatch.setattr(cli, "_require_pyarrow", lambda prog: None)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", too_old)
    out = tmp_path / "out"
    status, _, err = run(
        capsys, "generate", "--out", out, "--n-policies", 50, "--format", "parquet"
    )
    assert status == 1
    assert_one_line_error(err, "newer version of pyarrow", "insbench[parquet]")
    assert not out.exists()


# --- generate: existing files ------------------------------------------------------


def test_existing_files_are_not_overwritten(tmp_path, capsys):
    assert run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)[0] == 0
    before = snapshot(tmp_path)
    status, stdout, err = run(
        capsys, "generate", "--out", tmp_path, "--n-policies", 100, "--seed", 1
    )
    assert status == 1
    assert stdout == ""
    assert_one_line_error(
        err, "policies.csv, claims.csv, truth.csv, card.json", "pass --overwrite to replace them"
    )
    assert snapshot(tmp_path) == before


def test_one_existing_file_blocks_the_whole_set(tmp_path, capsys):
    (tmp_path / "card.json").write_text("mine", encoding="utf-8")
    status, _, err = run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    assert status == 1
    assert_one_line_error(err, "already holds card.json; pass --overwrite to replace it")
    assert snapshot(tmp_path) == {"card.json": b"mine"}


def test_other_files_do_not_conflict(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    status, _, err = run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    assert (status, err) == (0, "")  # no tables of the other format, no warning
    assert listing(tmp_path) == sorted([*FILES, "notes.txt"])


def test_tables_of_the_other_format_do_not_conflict_but_warn(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    (tmp_path / "policies.parquet").write_text("keep", encoding="utf-8")
    status, stdout, err = run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    assert status == 0
    assert stdout.startswith("wrote ")
    assert_one_line_error(
        err,
        "insbench generate: warning:",
        f"{tmp_path} also holds policies.parquet, which the new card.json does not describe",
    )
    assert listing(tmp_path) == sorted([*FILES, "notes.txt", "policies.parquet"])
    assert (tmp_path / "policies.parquet").read_text(encoding="utf-8") == "keep"


def test_a_run_without_overwrite_warns_about_tables_it_does_not_describe(
    tmp_path, capsys, monkeypatch
):
    def to_parquet(self, path, *args, **kwargs):  # pyarrow is optional; the bytes do not matter
        Path(path).write_bytes(b"PAR1")

    monkeypatch.setattr(cli, "_require_pyarrow", lambda prog: None)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", to_parquet)
    argv = ["generate", "--out", tmp_path, "--n-policies", 100, "--format", "parquet"]
    status, _, err = run(capsys, *argv)
    assert (status, err) == (0, "")
    # once card.json is deleted, a CSV run needs no --overwrite and keeps the Parquet tables
    (tmp_path / "card.json").unlink()
    status, stdout, err = run(capsys, "generate", "--out", tmp_path, "--n-policies", 120)
    assert status == 0
    assert stdout.startswith("wrote policies.csv, claims.csv, truth.csv, card.json to ")
    assert_one_line_error(
        err,
        "insbench generate: warning:",
        f"{tmp_path} also holds policies.parquet, claims.parquet, truth.parquet",
        "the new card.json does not describe",
    )
    assert len(listing(tmp_path)) == 7
    assert Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8")).n_policies == 120


def test_overwrite_warns_about_tables_of_the_other_format(tmp_path, capsys):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    for name in ("policies.parquet", "truth.parquet"):  # left by an earlier Parquet run
        (tmp_path / name).write_text("keep", encoding="utf-8")
    argv = ["generate", "--out", tmp_path, "--n-policies", 120, "--overwrite"]
    status, stdout, err = run(capsys, *argv)
    assert status == 0
    assert stdout.startswith("wrote ")
    assert_one_line_error(
        err,
        "insbench generate: warning:",
        f"{tmp_path} also holds policies.parquet, truth.parquet",
        "the new card.json does not describe",
    )
    assert listing(tmp_path) == sorted([*FILES, "policies.parquet", "truth.parquet"])
    assert (tmp_path / "truth.parquet").read_text(encoding="utf-8") == "keep"
    card = Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert card.n_policies == 120


def test_overwrite_warns_about_csv_tables_in_a_parquet_run(tmp_path, capsys, monkeypatch):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)

    def to_parquet(self, path, *args, **kwargs):  # pyarrow is optional; the bytes do not matter
        Path(path).write_bytes(b"PAR1")

    monkeypatch.setattr(cli, "_require_pyarrow", lambda prog: None)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", to_parquet)
    argv = ["generate", "--out", tmp_path, "--n-policies", 100, "--format", "parquet"]
    status, _, err = run(capsys, *argv, "--overwrite")
    assert status == 0
    assert_one_line_error(err, "warning:", "also holds policies.csv, claims.csv, truth.csv")
    assert len(listing(tmp_path)) == 7


# --- generate: postcodes ------------------------------------------------------------

# The smallest geometry (spec §12.5): the postcode table of a weight-0 count is cheap.
POSTCODE_ARGV = ["--n-policies", 300, "--set", "n_postcodes=200"]


def test_postcodes_file_is_written_when_n_postcodes_is_positive(tmp_path, capsys):
    # Spec §12.11: postcodes.<ext> = postcode_table(n_postcodes), whatever postcode_weight is.
    status, stdout, err = run(capsys, "generate", "--out", tmp_path, *POSTCODE_ARGV)
    assert (status, err) == (0, "")
    assert stdout.startswith(
        f"wrote policies.csv, claims.csv, truth.csv, card.json, postcodes.csv to {tmp_path} "
    )
    assert listing(tmp_path) == sorted([*FILES, "postcodes.csv"])
    expected = postcode_table(200)
    read = read_csv(tmp_path / "postcodes.csv")
    assert_same_table(read, expected)
    assert list(read.columns) == ["postcode", "region", "x", "y", "col", "row"]
    policies = read_csv(tmp_path / "policies.csv")
    assert set(policies["postcode"]) <= set(read["postcode"])
    card = Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert (card.knobs["n_postcodes"], card.knobs["postcode_weight"]) == (200, 0.0)


def test_postcodes_file_blocks_and_is_replaced_like_the_others(tmp_path, capsys):
    (tmp_path / "postcodes.csv").write_text("mine", encoding="utf-8")
    status, _, err = run(capsys, "generate", "--out", tmp_path, *POSTCODE_ARGV)
    assert status == 1
    assert_one_line_error(err, "already holds postcodes.csv; pass --overwrite to replace it")
    assert snapshot(tmp_path) == {"postcodes.csv": b"mine"}
    status, _, err = run(capsys, "generate", "--out", tmp_path, *POSTCODE_ARGV, "--overwrite")
    assert (status, err) == (0, "")
    assert_same_table(read_csv(tmp_path / "postcodes.csv"), postcode_table(200))


def test_a_failed_run_with_postcodes_leaves_nothing(tmp_path, capsys, monkeypatch):
    def fail(self, path, *args, **kwargs):
        if Path(path).name.startswith(".postcodes."):
            raise OSError(errno.ENOSPC, "No space left on device")
        return original(self, path, *args, **kwargs)

    original = pd.DataFrame.to_csv
    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    out = tmp_path / "out"
    status, _, err = run(capsys, "generate", "--out", out, *POSTCODE_ARGV)
    assert status == 1
    assert_one_line_error(err, "cannot write", "postcodes.csv", "No space left on device")
    assert not out.exists()


def test_a_stale_postcodes_file_is_kept_with_a_warning(tmp_path, capsys):
    # Spec §12.11: after a run with n_postcodes 0 the warning names a postcodes.<ext> left in
    # DIR, which the new card does not describe; it is never deleted.
    assert run(capsys, "generate", "--out", tmp_path, *POSTCODE_ARGV)[0] == 0
    before = (tmp_path / "postcodes.csv").read_bytes()
    status, stdout, err = run(
        capsys, "generate", "--out", tmp_path, "--n-policies", 120, "--overwrite"
    )
    assert status == 0
    assert stdout.startswith("wrote policies.csv, claims.csv, truth.csv, card.json to ")
    assert_one_line_error(
        err,
        "insbench generate: warning:",
        f"{tmp_path} also holds postcodes.csv, which the new card.json does not describe",
    )
    assert (tmp_path / "postcodes.csv").read_bytes() == before
    assert listing(tmp_path) == sorted([*FILES, "postcodes.csv"])


def test_postcodes_of_the_other_format_are_named_in_the_warning(tmp_path, capsys):
    (tmp_path / "postcodes.parquet").write_text("keep", encoding="utf-8")
    status, _, err = run(capsys, "generate", "--out", tmp_path, *POSTCODE_ARGV)
    assert status == 0
    assert_one_line_error(
        err,
        "insbench generate: warning:",
        f"{tmp_path} also holds postcodes.parquet, which the new card.json does not describe",
    )
    assert (tmp_path / "postcodes.parquet").read_text(encoding="utf-8") == "keep"


def test_parquet_postcodes_keep_their_dtypes(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    argv = ["generate", "--out", tmp_path, *POSTCODE_ARGV, "--format", "parquet"]
    status, stdout, err = run(capsys, *argv)
    assert (status, err) == (0, "")
    assert "card.json, postcodes.parquet to " in stdout
    read = pd.read_parquet(tmp_path / "postcodes.parquet")
    pd.testing.assert_frame_equal(read, postcode_table(200), check_exact=True)
    policies = pd.read_parquet(tmp_path / "policies.parquet")
    assert list(policies["postcode"].cat.categories) == list(read["postcode"].cat.categories)


def test_overwrite_replaces_the_files(tmp_path, capsys):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    (tmp_path / "card.json").write_text("old", encoding="utf-8")
    argv = ["generate", "--out", tmp_path, "--n-policies", 120, "--seed", 3, "--overwrite"]
    status, _, err = run(capsys, *argv)
    assert (status, err) == (0, "")
    assert listing(tmp_path) == FILES
    task = make_task(0, n_policies=120, seed=3)
    assert_same_table(read_csv(tmp_path / "policies.csv"), task.data.to_frame())
    assert Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8")) == task.card()


def test_a_directory_in_place_of_a_file_is_refused_even_with_overwrite(tmp_path, capsys):
    (tmp_path / "claims.csv").mkdir()
    status, _, err = run(capsys, "generate", "--out", tmp_path, "--overwrite")
    assert status == 1
    assert_one_line_error(err, "claims.csv is a directory")
    assert listing(tmp_path) == ["claims.csv"]


def test_out_must_be_a_directory(tmp_path, capsys):
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    status, _, err = run(capsys, "generate", "--out", file)
    assert status == 1
    assert_one_line_error(err, "exists and is not a directory")
    status, _, err = run(capsys, "generate", "--out", file / "sub")
    assert status == 1
    assert_one_line_error(err, "cannot create --out", "is not a directory")
    assert listing(tmp_path) == ["file"]


# --- generate: no partial output on failure ----------------------------------------


def fail_when_writing(monkeypatch, name, error):
    """Make pandas fail while it writes the temporary file of `name`."""
    real = pd.DataFrame.to_csv

    def to_csv(self, path=None, *args, **kwargs):
        if path is not None and Path(path).name.startswith(f".{name}."):
            raise error
        return real(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)


def test_a_write_error_leaves_nothing(tmp_path, capsys, monkeypatch):
    fail_when_writing(monkeypatch, "claims.csv", OSError(28, "No space left on device"))
    out = tmp_path / "new" / "out"
    status, stdout, err = run(capsys, "generate", "--out", out, "--n-policies", 100)
    assert status == 1
    assert stdout == ""
    assert_one_line_error(err, "cannot write", "claims.csv: No space left on device")
    assert ".tmp" not in err
    assert listing(tmp_path) == []  # the directories created by the run are removed


def test_a_write_error_keeps_the_old_files(tmp_path, capsys, monkeypatch):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    before = snapshot(tmp_path)
    fail_when_writing(monkeypatch, "truth.csv", OSError(28, "No space left on device"))
    argv = ["generate", "--out", tmp_path, "--n-policies", 100, "--seed", 9, "--overwrite"]
    assert run(capsys, *argv)[0] == 1
    assert snapshot(tmp_path) == before


def test_interrupt_leaves_nothing(tmp_path, capsys, monkeypatch):
    fail_when_writing(monkeypatch, "truth.csv", KeyboardInterrupt())
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    status, _, err = run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    assert status == 130
    assert err == "insbench: interrupted\n"
    assert listing(tmp_path) == ["notes.txt"]


def test_a_failed_rename_restores_the_old_files(tmp_path, capsys, monkeypatch):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    before = snapshot(tmp_path)
    real = os.replace
    renames = []

    def replace(source, destination):
        renames.append(Path(destination).name)
        # the four old files are moved aside, then the new ones go into place;
        # the third of these fails, as a file locked by another program would
        if len(renames) == 7:
            raise PermissionError(13, "Permission denied", str(source))
        return real(source, destination)

    monkeypatch.setattr(cli.os, "replace", replace)
    argv = ["generate", "--out", tmp_path, "--n-policies", 100, "--seed", 9, "--overwrite"]
    status, _, err = run(capsys, *argv)
    assert status == 1
    assert_one_line_error(err, "truth.csv: Permission denied")
    assert ".tmp" not in err
    assert snapshot(tmp_path) == before


def test_a_locked_old_file_changes_nothing(tmp_path, capsys, monkeypatch):
    run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    before = snapshot(tmp_path)
    real = os.replace

    def replace(source, destination):
        if Path(source).name == "claims.csv":
            raise PermissionError(13, "Permission denied", str(source))
        return real(source, destination)

    monkeypatch.setattr(cli.os, "replace", replace)
    argv = ["generate", "--out", tmp_path, "--n-policies", 100, "--seed", 9, "--overwrite"]
    assert run(capsys, *argv)[0] == 1
    assert snapshot(tmp_path) == before


def test_a_failed_mkdir_removes_the_directories_it_created(tmp_path, capsys, monkeypatch):
    real = Path.mkdir

    def mkdir(self, *args, **kwargs):
        if self.name == "deepest":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    out = tmp_path / "new" / "deepest"
    status, _, err = run(capsys, "generate", "--out", out, "--n-policies", 50)
    assert status == 1
    assert_one_line_error(err, "deepest: Permission denied")
    assert listing(tmp_path) == []


def test_a_file_that_appears_during_the_run_is_kept(tmp_path, capsys, monkeypatch):
    real = pd.DataFrame.to_csv

    def to_csv(self, path=None, *args, **kwargs):
        if path is not None and Path(path).name.startswith(".truth.csv."):
            (tmp_path / "card.json").write_text("someone else's", encoding="utf-8")
        return real(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)
    status, _, err = run(capsys, "generate", "--out", tmp_path, "--n-policies", 100)
    assert status == 1
    assert_one_line_error(err, "card.json", "appeared during the run")
    assert snapshot(tmp_path) == {"card.json": b"someone else's"}


# --- levels, --version, --help, entry points -----------------------------------------


def parse_levels(stdout):
    """Read the output of ``insbench levels`` back into one dict per level."""
    blocks = []
    for block in stdout.removesuffix("\n").split("\n\n"):
        header, *lines = block.split("\n")
        level, _, name = header.removeprefix("level ").partition(": ")
        fields = {"level": level, "name": name}
        for line in lines:
            if line.startswith(" " * 8):  # a long value wrapped onto the next line
                fields[list(fields)[-1]] += " " + line.strip()
            else:
                assert line.startswith(" " * 4), line
                assert line[4] != " ", line
                column, _, value = line.strip().partition(": ")
                fields[column] = value
        blocks.append(fields)
    return blocks


def test_levels_prints_every_value_of_list_levels(capsys):
    status, stdout, err = run(capsys, "levels")
    assert (status, err) == (0, "")
    assert max(len(line) for line in stdout.splitlines()) <= 88
    assert stdout.startswith("level 0: glm\n    since: ")
    levels = list_levels()
    blocks = parse_levels(stdout)
    assert len(blocks) == len(levels)
    for fields, row in zip(blocks, levels.to_dict("records"), strict=True):
        assert list(fields) == list(levels.columns)  # every column, in order
        for column, value in row.items():
            missing = (
                value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value))
            )
            expected = "-" if missing else " ".join(str(value).split())
            assert fields[column] == expected, (row["level"], column)
    unavailable = [fields for fields in blocks if fields["available"] == "False"]
    assert [fields["since"] for fields in unavailable] == ["0.4"]  # level 4 has no knobs yet
    assert all(fields["target_freq"] == "-" for fields in unavailable)
    # Spec §12.11: level 3 is available and every level prints the eight v0.3 knob lines.
    assert blocks[3]["available"] == "True"
    assert (blocks[3]["n_vehicle_models"], blocks[3]["vehicle_model_weight"]) == ("400", "0.15")
    assert (blocks[3]["n_postcodes"], blocks[3]["spatial_range"]) == ("2000", "0.15")
    assert (blocks[3]["postcode_weight"], blocks[3]["inflation"]) == ("0.15", "0.0")
    assert all(list(fields)[-13:-5] == V03_KNOBS for fields in blocks)
    # Spec §13.1: every level prints the five v0.4 knob lines after inflation.
    assert all(list(fields)[-5:] == V04_KNOBS for fields in blocks)
    assert [fields["missing_mechanism"] for fields in blocks] == ["MCAR"] * 4 + ["-"]
    assert [fields["exposure_error_rate"] for fields in blocks] == ["0.0"] * 4 + ["-"]
    assert "level 3: geography\n" in stdout


def test_version(capsys):
    status, stdout, err = run(capsys, "--version")
    assert (status, err) == (0, "")
    assert ANSI.sub("", stdout) == f"insbench {insbench.__version__}\n"


@pytest.mark.parametrize("argv", [["--help"], ["generate", "--help"], ["levels", "--help"]])
def test_help(capsys, argv):
    status, stdout, err = run(capsys, *argv)
    assert (status, err) == (0, "")
    assert ANSI.sub("", stdout).startswith("usage: insbench")


def test_generate_help_names_every_option(capsys):
    stdout = ANSI.sub("", run(capsys, "generate", "--help")[1])
    for option in (
        "--out",
        "--level",
        "--n-policies",
        "--dgp-seed",
        "--seed",
        "--set",
        "--format",
        "--overwrite",
    ):
        assert option in stdout
    assert "insbench[parquet]" in stdout
    assert (
        "Tables of the other format in DIR, and a postcodes.<ext> of an earlier run when the "
        "task has no postcodes, are left in place, with a warning, since the new card.json "
        "does not describe them."
    ) in " ".join(stdout.split())
    assert "DIR/postcodes.<ext> (postcode_table) when the knob n_postcodes is positive" in (
        " ".join(stdout.split())
    )


def test_levels_help_names_every_column(capsys):
    stdout = " ".join(ANSI.sub("", run(capsys, "levels", "--help")[1]).split())
    assert "Print every column of list_levels()" in stdout
    assert "since, available, structure, description and the preset knobs" in stdout


def test_main_reads_sys_argv(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["insbench", "--version"])
    assert main() == 0
    assert insbench.__version__ in capsys.readouterr().out


def test_console_script_is_declared():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.exists():  # pragma: no cover - tests run outside the source tree
        pytest.skip("no pyproject.toml next to the tests")
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert project["scripts"] == {"insbench": "insbench.cli:main"}
    assert any(spec.startswith("pyarrow") for spec in project["optional-dependencies"]["parquet"])


def test_main_module_exits_with_the_status(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["insbench", "generate"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(Path(insbench.__file__).with_name("__main__.py")), run_name="__main__")
    assert stop.value.code == 2
    assert_one_line_error(capsys.readouterr().err, "required: --out")


def test_python_dash_m_is_the_same_program(tmp_path):
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, "-m", "insbench", "generate", "--out", str(out), "--set", "tail_prob=2"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert_one_line_error(result.stderr, "insbench generate: error: tail_prob")
    assert not out.exists()
