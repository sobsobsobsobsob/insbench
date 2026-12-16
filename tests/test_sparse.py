"""Tests of the sparse penalised Poisson engine, insbench.baselines._sparse (spec §12.10).

The data come from the portfolio sampler and named random streams with fixed
seeds, so every number below is deterministic. The engine is checked against
the v0.2 statsmodels path (`_regression.fit_poisson`, read only) on designs
both can fit, and against a plain dense Newton solver for penalised fits.
Tolerances are numerical, not statistical: both sides converge quadratically
to the same optimum, so they agree to rounding (about 1e-11 measured), far
inside the bounds below.
"""

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy import sparse

from insbench import ceilings
from insbench.baselines import _regression, _sparse
from insbench.baselines._sparse import (
    OneHotBlock,
    SparseFit,
    fit_problem,
    fit_sparse_poisson,
    hessian_inverse,
    linear_predictor,
    prepare_problem,
)
from insbench.portfolio import DESIGN_COLUMNS, linear_design, sample_exposure, sample_features
from insbench.rng import sample_stream, world_stream

try:
    import statsmodels  # noqa: F401

    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

needs_statsmodels = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")

N_LEVELS = 30
"""Levels of the extra categorical of the realistic design (level 0 is its reference)."""


# --- data -----------------------------------------------------------------------------


class Data:
    """A dense block, the codes of one categorical, counts and exposures."""

    def __init__(
        self, dense: np.ndarray, codes: np.ndarray, counts: np.ndarray, exposure: np.ndarray
    ) -> None:
        self.dense, self.codes, self.counts, self.exposure = dense, codes, counts, exposure

    def subset(self, keep: np.ndarray) -> "Data":
        return Data(self.dense[keep], self.codes[keep], self.counts[keep], self.exposure[keep])


def realistic(seed: int, n: int = 20_000) -> Data:
    """The 39 columns of the linear design and a 30-level categorical, log-linear truth."""
    X = sample_features(  # noqa: N806
        lambda name: sample_stream(seed, "features", name), n, dependence_strength=1.0
    )
    exposure = sample_exposure(
        lambda name: sample_stream(seed, "exposure", name), n, full_year_share=0.25
    )
    dense, _ = linear_design(X)
    codes = sample_stream(seed, "split", "codes").integers(0, N_LEVELS, n)
    coef = np.zeros(dense.shape[1])
    coef[0] = -1.5
    coef[1:7] = [-0.01, -0.004, 0.9, -0.03, 0.06, 0.08]
    effects = world_stream(seed, "lin", "effects").normal(0.0, 0.3, N_LEVELS)
    rate = np.exp(dense @ coef + effects[codes])
    counts = sample_stream(seed, "claims").poisson(exposure * rate).astype(np.float64)
    return Data(dense, codes, counts, exposure)


def group_block(references: tuple[int, ...] = (0,), penalised: bool = False) -> OneHotBlock:
    labels = tuple(f"g{level:02d}" for level in range(N_LEVELS))
    return OneHotBlock("group", labels, references, penalised)


def one_hot(codes: np.ndarray, n_levels: int, references: tuple[int, ...]) -> np.ndarray:
    """The dense one-hot columns of the levels that are not references."""
    levels = [level for level in range(n_levels) if level not in references]
    return np.asarray(codes[:, None] == np.asarray(levels)[None, :], dtype=np.float64)


def sparse_fit(data: Data, block: OneHotBlock | None = None, **kwargs: Any) -> SparseFit:
    block = group_block() if block is None else block
    return fit_sparse_poisson(
        data.dense,
        [data.codes],
        data.counts,
        data.exposure,
        dense_names=DESIGN_COLUMNS[: data.dense.shape[1]],
        blocks=[block],
        model="M",
        **kwargs,
    )


def without_claims_in(data: Data, levels: list[int]) -> Data:
    """The same policies, without the claims of the given levels."""
    counts = np.where(np.isin(data.codes, levels), 0.0, data.counts)
    return Data(data.dense, data.codes, counts, data.exposure)


def recorded(call: Callable[[], Any]) -> tuple[Any, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, caught


@pytest.fixture(scope="module")
def data() -> Data:
    return realistic(seed=3)


@pytest.fixture(scope="module")
def fitted(data: Data) -> SparseFit:
    return sparse_fit(data)


def tiny(counts: list[float], codes: list[int]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """An intercept-only dense block, the codes of one block and the counts."""
    return np.ones((len(codes), 1)), [np.array(codes)], np.array(counts)


# --- agreement with the statsmodels path ----------------------------------------------


@needs_statsmodels
def test_agrees_with_the_statsmodels_glm(data: Data, fitted: SparseFit) -> None:
    references = (0,)
    full = np.hstack([data.dense, one_hot(data.codes, N_LEVELS, references)])
    reference = _regression.fit_poisson(full, data.counts, data.exposure, model="M")
    assert fitted.converged
    assert reference.converged
    # Spec §12.10: within 1e-8 relative to max(1, |.|); measured about 5e-12.
    scale = np.maximum(1.0, np.abs(reference.params))
    assert np.all(np.abs(fitted.params - reference.params) <= 1e-8 * scale)
    eta = linear_predictor(data.dense, [data.codes], fitted.params, [group_block()])
    np.testing.assert_allclose(eta, full @ reference.params, rtol=0.0, atol=1e-8)
    mean = data.exposure * np.exp(eta)
    np.testing.assert_allclose(mean, data.exposure * np.exp(full @ reference.params), rtol=1e-8)
    # The covariance is statsmodels' cov_type="HC0" (fit_poisson asks for it); measured
    # differences about 3e-13 on entries up to 0.1.
    assert fitted.covariance is not None
    np.testing.assert_allclose(fitted.covariance, reference.covariance, rtol=0.0, atol=1e-8)


@needs_statsmodels
def test_d045_drops_the_same_columns_as_the_statsmodels_path(data: Data) -> None:
    missing = without_claims_in(data, [4, 17])
    full = np.hstack([missing.dense, one_hot(missing.codes, N_LEVELS, (0,))])
    with pytest.warns(RuntimeWarning, match="have no claims"):
        reference = _regression.fit_poisson(full, missing.counts, missing.exposure, model="M")
    with pytest.warns(RuntimeWarning, match="have no claims"):
        fit = sparse_fit(missing)
    scale = np.maximum(1.0, np.abs(reference.params))
    assert np.all(np.abs(fit.params - reference.params) <= 1e-8 * scale)
    assert fit.covariance is not None
    np.testing.assert_array_equal(np.isnan(fit.covariance), np.isnan(reference.covariance))
    finite = ~np.isnan(reference.covariance)
    np.testing.assert_allclose(fit.covariance[finite], reference.covariance[finite], atol=1e-8)


# --- step 2: D-045 in one pass ----------------------------------------------------------


def test_levels_without_claims_are_dropped_with_one_warning(data: Data) -> None:
    missing = without_claims_in(data, [4, 17])
    in_levels = np.isin(missing.codes, [4, 17])
    fit, caught = recorded(lambda: sparse_fit(missing))
    # Exactly one warning: the number of columns, their names and the policies left out.
    assert [str(record.message) for record in caught] == [
        "M: the training policies of 2 columns have no claims (['group[g04]', "
        "'group[g17]']), so their coefficients have no maximum-likelihood estimate; they are "
        f"set to 0 (their covariance is NaN) and those {int(in_levels.sum()):,} policies are "
        "left out of the fit"
    ]
    assert caught[0].category is RuntimeWarning
    assert fit.converged
    position = [len(DESIGN_COLUMNS) + 3, len(DESIGN_COLUMNS) + 16]  # g04, g17 (g00: reference)
    assert (fit.params[position] == 0.0).all()
    assert fit.covariance is not None
    assert np.isnan(fit.covariance[position]).all()
    assert np.isnan(fit.covariance[:, position]).all()
    others = np.setdiff1d(np.arange(fit.params.size), position)
    assert np.isfinite(fit.covariance[np.ix_(others, others)]).all()
    # The policies of these levels are left out: the fit is that of the other policies,
    # computed from the very same matrix, bit for bit.
    reduced = sparse_fit(missing.subset(~in_levels))
    np.testing.assert_array_equal(fit.params, reduced.params)
    np.testing.assert_array_equal(fit.covariance, reduced.covariance)
    # Their policies are predicted like those of the reference level.
    block = group_block()
    rows = missing.dense[in_levels]
    np.testing.assert_array_equal(
        linear_predictor(rows, [missing.codes[in_levels]], fit.params, [block]),
        linear_predictor(rows, [np.zeros(len(rows), dtype=np.int64)], fit.params, [block]),
    )


def test_the_d045_problem_records_the_left_out_policies_and_columns(data: Data) -> None:
    missing = without_claims_in(data, [4])
    with pytest.warns(RuntimeWarning, match="have no claims"):
        problem = prepare_problem(
            missing.dense,
            [missing.codes],
            missing.counts,
            missing.exposure,
            dense_names=DESIGN_COLUMNS,
            blocks=[group_block()],
            model="M",
        )
    np.testing.assert_array_equal(problem.kept, missing.codes != 4)
    assert problem.n_fit == int((missing.codes != 4).sum())
    assert problem.n_policies == len(missing.codes)
    assert problem.columns[int(np.flatnonzero(problem.without_claims)[0])] == "group[g04]"
    assert not problem.empty.any()
    assert not problem.dependent.any()
    assert problem.fitted.size == problem.without_claims.size - 1


def test_the_warning_lists_the_first_ten_columns_in_design_order() -> None:
    # Levels 1-12 have no claims; level 0 (the reference) has every claim.
    codes = np.repeat(np.arange(13), 4)
    counts = np.where(codes == 0, 1.0, 0.0)
    labels = tuple(f"L{level}" for level in range(13))
    block = OneHotBlock("c", labels, references=(0,))
    _, caught = recorded(
        lambda: fit_sparse_poisson(
            np.ones((52, 1)),
            [codes],
            counts,
            np.ones(52),
            dense_names=("intercept",),
            blocks=[block],
            model="M",
        )
    )
    assert len(caught) == 1
    names = [f"c[L{level}]" for level in range(1, 11)]
    assert str(caught[0].message).startswith(
        f"M: the training policies of 12 columns have no claims ({names} and 2 more), "
    )
    assert "those 48 policies are left out" in str(caught[0].message)


def test_a_non_negative_dense_column_without_claims_is_dropped_too() -> None:
    dense = np.column_stack([np.ones(8), [0.0, 0.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0]])
    counts = np.array([1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0])
    with pytest.warns(RuntimeWarning, match=r"\['x'\]\), so their coefficients"):
        fit = fit_sparse_poisson(
            dense, [], counts, np.ones(8), dense_names=("intercept", "x"), model="M"
        )
    assert fit.params[1] == 0.0
    np.testing.assert_allclose(np.exp(fit.params[0]), 5.0 / 6.0, rtol=1e-12)


def test_columns_without_kept_policies_are_dropped_silently() -> None:
    # Level 3 has no policy; the signed dense column is non-zero only on the policies of
    # level 2, which have no claims and are left out: both are dropped without a warning
    # of their own (the one warning names level 2 only).
    codes = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    dense = np.column_stack([np.ones(8), [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0]])
    counts = np.array([1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    block = OneHotBlock("c", ("a", "b", "c", "d"), references=(0,))
    fit, caught = recorded(
        lambda: fit_sparse_poisson(
            dense,
            [codes],
            counts,
            np.ones(8),
            dense_names=("intercept", "x"),
            blocks=[block],
            model="M",
        )
    )
    assert len(caught) == 1
    assert "(['c[c]'])" in str(caught[0].message)
    np.testing.assert_array_equal(fit.params[[1, 3, 4]], 0.0)
    assert fit.covariance is not None
    assert np.isnan(fit.covariance[[1, 3, 4]]).all()
    np.testing.assert_allclose(np.exp(fit.params[[0, 2]]), [2.0 / 3.0, 1.5], rtol=1e-12)


def test_penalised_columns_are_never_dropped() -> None:
    dense, codes, counts = tiny([1.0, 0.0, 2.0, 1.0, 0.0, 0.0], [0, 0, 1, 1, 2, 2])
    block = OneHotBlock("c", ("a", "b", "c"), penalised=True)
    fit, caught = recorded(
        lambda: fit_sparse_poisson(
            dense,
            codes,
            counts,
            np.ones(6),
            dense_names=("intercept",),
            blocks=[block],
            model="M",
            penalties=[np.eye(3)],
        )
    )
    assert caught == []
    assert fit.covariance is None
    # Level c has no claims: its penalised effect is finite and below the others.
    assert np.isfinite(fit.params).all()
    assert fit.params[3] < min(fit.params[1], fit.params[2])
    # Unpenalised columns are still dropped; the warning mentions no covariance then.
    dense = np.column_stack([dense, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]])
    with pytest.warns(RuntimeWarning, match=r"\['x'\]\), so") as caught:
        fit_sparse_poisson(
            dense,
            codes,
            counts,
            np.ones(6),
            dense_names=("intercept", "x"),
            blocks=[block],
            model="M",
            penalties=[np.eye(3)],
        )
    assert str(caught[0].message).endswith(
        "they are set to 0 and those 2 policies are left out of the fit"
    )


# --- steps 1 and 4: refusals ------------------------------------------------------------


def test_no_claims_are_refused() -> None:
    with pytest.raises(ValueError, match=r"^M\.fit needs at least one claim"):
        fit_sparse_poisson(
            np.ones((4, 1)), [], np.zeros(4), np.ones(4), dense_names=("i",), model="M"
        )


def test_no_more_policies_than_columns_is_refused() -> None:
    # Five policies and five unpenalised columns (the intercept and four levels).
    dense, codes, counts = tiny([1.0, 1.0, 2.0, 1.0, 1.0], [0, 1, 2, 3, 4])
    block = OneHotBlock("c", tuple("abcde"), references=(0,))
    with pytest.raises(
        ValueError,
        match=r"^M\.fit needs more training policies than estimable coefficients, "
        r"but it has 5 policies for 5 coefficients",
    ):
        fit_sparse_poisson(
            dense, codes, counts, np.ones(5), dense_names=("i",), blocks=[block], model="M"
        )
    # One more policy is enough.
    dense, codes, counts = tiny([1.0, 1.0, 2.0, 1.0, 1.0, 0.0], [0, 1, 2, 3, 4, 0])
    fit = fit_sparse_poisson(
        dense, codes, counts, np.ones(6), dense_names=("i",), blocks=[block], model="M"
    )
    assert fit.converged


def test_the_refusal_counts_after_d045_and_comes_without_its_warning() -> None:
    dense, codes, counts = tiny([1.0, 0.0, 0.0, 2.0, 1.0], [0, 1, 1, 2, 3])
    block = OneHotBlock("c", tuple("abcd"), references=(0,))
    # Under filterwarnings = error a warning issued first would be raised instead.
    with pytest.raises(
        ValueError,
        match=r"has 3 policies \(after leaving out the 2 policies of design columns without "
        r"claims\) for 3 coefficients",
    ):
        fit_sparse_poisson(
            dense, codes, counts, np.ones(5), dense_names=("i",), blocks=[block], model="M"
        )


def test_penalised_columns_do_not_count_for_the_refusal() -> None:
    dense, codes, counts = tiny([1.0, 1.0, 2.0], [0, 1, 2])
    block = OneHotBlock("c", tuple("abc"), penalised=True)
    fit = fit_sparse_poisson(
        dense,
        codes,
        counts,
        np.ones(3),
        dense_names=("i",),
        blocks=[block],
        model="M",
        penalties=[np.eye(3)],
    )
    assert fit.converged


# --- step 5: rank -----------------------------------------------------------------------


def test_a_duplicate_column_gets_zero_and_nan_rows_only(data: Data, fitted: SparseFit) -> None:
    # A copy of bonus_malus (column 3): the pivoted Cholesky keeps one of the two and the
    # other is dependent, with coefficient 0 and NaN in its row and column only. Which one
    # is kept is decided by rounding and by the LAPACK's choice among equal pivots.
    copy = len(DESIGN_COLUMNS)
    dense = np.column_stack([data.dense, data.dense[:, 3]])
    names = (*DESIGN_COLUMNS, "copy")
    problem = prepare_problem(
        dense,
        [data.codes],
        data.counts,
        data.exposure,
        dense_names=names,
        blocks=[group_block()],
        model="M",
    )
    dependent = np.flatnonzero(problem.dependent).tolist()
    assert dependent in ([3], [copy])
    fit = fit_problem(problem)
    assert fit.params[dependent[0]] == 0.0
    assert fit.covariance is not None
    assert np.isnan(fit.covariance[dependent[0]]).all()
    assert np.isnan(fit.covariance[:, dependent[0]]).all()
    # The pair together is the column of the fit without the copy; every other coefficient
    # and the covariance of the kept columns are those of that fit, to rounding (the
    # columns are the same, possibly in another position; measured about 1e-12).
    merged = np.delete(fit.params, copy)
    merged[3] += fit.params[copy]
    np.testing.assert_allclose(merged, fitted.params, rtol=1e-9, atol=1e-12)
    # Position in this fit of each column of the fit without the copy.
    position = np.delete(np.arange(fit.params.size), copy)
    position[3] = copy if dependent == [3] else 3
    assert fitted.covariance is not None
    np.testing.assert_allclose(
        fit.covariance[np.ix_(position, position)], fitted.covariance, rtol=1e-8, atol=1e-14
    )


# --- step 7: Newton's method --------------------------------------------------------------


def test_non_convergence_warns(data: Data) -> None:
    with pytest.warns(RuntimeWarning, match=r"^M did not converge in 1 Newton iterations"):
        fit = sparse_fit(data, max_iterations=1)
    assert fit.converged is False
    assert fit.n_iter == 1


def test_a_fit_without_any_gaining_step_warns(data: Data, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _sparse, "_solve", lambda hessian, gradient: np.full(gradient.shape, np.nan)
    )
    with pytest.warns(RuntimeWarning, match="no step size increased the log-likelihood"):
        fit = sparse_fit(data)
    assert fit.converged is False
    assert fit.n_iter == 1
    # The coefficients are those of the start.
    start = np.zeros_like(fit.params)
    start[0] = np.log(data.counts.sum() / data.exposure.sum())
    np.testing.assert_allclose(fit.params, start, rtol=1e-15)


@pytest.mark.parametrize("limit", [1, 100])
def test_quiet_fits_do_not_warn(limit: int) -> None:
    # Separated (the reference level has no claims), and stopped after one iteration or
    # converged on the vanishing gain.
    dense, codes, counts = tiny([0.0, 0.0, 1.0, 2.0, 1.0, 1.0], [0, 0, 1, 1, 2, 2])
    block = OneHotBlock("c", tuple("abc"), references=(0,))
    problem = prepare_problem(
        dense, codes, counts, np.ones(6), dense_names=("i",), blocks=[block], model="M"
    )
    fit, caught = recorded(lambda: fit_problem(problem, warn=False, max_iterations=limit))
    assert caught == []
    assert fit.converged is (limit == 100)
    message = "did not converge" if limit == 1 else "the maximum-likelihood estimate may not exist"
    with pytest.warns(RuntimeWarning, match=message):
        fit_problem(problem, max_iterations=limit)


def test_newton_counts_its_iterations_and_reports_the_objective(
    data: Data, fitted: SparseFit
) -> None:
    assert fitted.converged
    assert 2 <= fitted.n_iter <= 10
    eta = linear_predictor(data.dense, [data.codes], fitted.params, [group_block()])
    objective = np.sum(data.counts * eta - data.exposure * np.exp(eta))
    np.testing.assert_allclose(fitted.log_likelihood, objective, rtol=1e-12)


def test_a_warm_start_at_the_estimate_converges_at_once(data: Data, fitted: SparseFit) -> None:
    problem = prepare_problem(
        data.dense,
        [data.codes],
        data.counts,
        data.exposure,
        dense_names=DESIGN_COLUMNS,
        blocks=[group_block()],
        model="M",
    )
    again = fit_problem(problem, start=fitted.params)
    assert again.converged
    assert again.n_iter == 1
    # The first step changes no linear predictor by 1e-10 or more (the stop rule), and so
    # the coefficients by about that much over the spread of their columns.
    block = [group_block()]
    eta = linear_predictor(data.dense, [data.codes], again.params, block)
    before = linear_predictor(data.dense, [data.codes], fitted.params, block)
    assert np.max(np.abs(eta - before)) < 1e-10
    np.testing.assert_allclose(again.params, fitted.params, rtol=1e-9, atol=1e-11)


def test_the_fit_is_deterministic(data: Data, fitted: SparseFit) -> None:
    again = sparse_fit(data)
    np.testing.assert_array_equal(again.params, fitted.params)
    assert again.covariance is not None
    assert fitted.covariance is not None
    np.testing.assert_array_equal(again.covariance, fitted.covariance)
    assert again.n_iter == fitted.n_iter


def test_the_newton_solve_falls_back_to_the_pivoted_cholesky() -> None:
    # Columns 0 and 1 are equal: Cholesky fails, dpstrf keeps column 2 and one of the
    # two (which one depends on the LAPACK's choice among equal pivots).
    hessian = np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    step = _sparse._solve(hessian, np.array([2.0, 2.0, 3.0]))
    assert sorted(step[:2].round(12).tolist()) == [0.0, 1.0]
    np.testing.assert_allclose(step[2], 3.0, rtol=1e-15)
    np.testing.assert_allclose(hessian @ step, [2.0, 2.0, 3.0], rtol=1e-15)
    # A zero diagonal is left out first; a matrix that is not finite gives NaN.
    zero = np.diag([1.0, 0.0])
    np.testing.assert_array_equal(_sparse._solve(zero, np.array([2.0, 5.0])), [2.0, 0.0])
    np.testing.assert_array_equal(_sparse._solve(np.zeros((1, 1)), np.ones(1)), [0.0])
    assert np.isnan(_sparse._solve(np.full((2, 2), np.inf), np.ones(2))).all()
    assert _sparse._inverse(hessian) is None
    assert _sparse._inverse(zero) is None
    assert _sparse._inverse(np.full((1, 1), np.inf)) is None


def test_the_covariance_is_nan_when_the_hessian_cannot_be_inverted(
    data: Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_sparse, "_inverse", lambda matrix: None)
    fit = sparse_fit(data)
    assert fit.covariance is not None
    assert np.isnan(fit.covariance).all()
    assert np.isfinite(fit.params).all()


# --- step 8: separation -------------------------------------------------------------------


@needs_statsmodels
def test_separation_warns_like_the_statsmodels_path() -> None:
    # The reference level a has policies but no claims: lowering the intercept and raising
    # the other levels by the same amount lowers only level a, so no estimate exists.
    codes = np.repeat([0, 1, 2], [40, 30, 30])
    counts = np.zeros(100)
    counts[40:70:3] = 1.0
    counts[70:100:2] = 1.0
    block = OneHotBlock("c", tuple("abc"), references=(0,))
    dense = np.ones((100, 1))
    with pytest.warns(RuntimeWarning, match="maximum-likelihood estimate may not exist") as ours:
        fit = fit_sparse_poisson(
            dense, [codes], counts, np.ones(100), dense_names=("i",), blocks=[block], model="M"
        )
    full = np.hstack([dense, one_hot(codes, 3, (0,))])
    with pytest.warns(RuntimeWarning, match="maximum-likelihood estimate may not exist") as theirs:
        reference = _regression.fit_poisson(full, counts, np.ones(100), model="M")
    assert [str(w.message) for w in ours] == [str(w.message) for w in theirs]
    assert str(ours[0].message).startswith("M: the maximum-likelihood estimate may not exist; 40 ")
    # Both flag exactly the policies of level a.
    threshold = _regression.MIN_RATE_RATIO * counts.sum() / 100.0
    ours_low = np.exp(linear_predictor(dense, [codes], fit.params, [block])) < threshold
    theirs_low = np.exp(full @ reference.params) < threshold
    np.testing.assert_array_equal(ours_low, codes == 0)
    np.testing.assert_array_equal(theirs_low, codes == 0)
    # The engine stops on the vanishing gain and reports convergence.
    assert fit.converged


# --- penalised fits -----------------------------------------------------------------------


def dense_newton(
    design: np.ndarray,
    counts: np.ndarray,
    exposure: np.ndarray,
    penalty: np.ndarray,
) -> np.ndarray:
    """Maximise the penalised log-likelihood by plain dense Newton steps with halving."""

    def objective(theta: np.ndarray) -> float:
        eta = design @ theta
        return float(np.sum(counts * eta - exposure * np.exp(eta)) - theta @ penalty @ theta / 2)

    theta = np.zeros(design.shape[1])
    theta[0] = np.log(counts.sum() / exposure.sum())
    for _ in range(100):
        mu = exposure * np.exp(design @ theta)
        hessian = design.T @ (mu[:, None] * design) + penalty
        step = np.linalg.solve(hessian, design.T @ (counts - mu) - penalty @ theta)
        size = 1.0
        while objective(theta + size * step) < objective(theta) and size > 1e-6:
            size /= 2.0
        theta = theta + size * step
        if np.max(np.abs(step)) < 1e-14:
            break
    return theta


def chain_penalty(n_levels: int, smooth: float, ridge: float) -> np.ndarray:
    """``smooth * L + ridge * I``, with ``L`` the Laplacian of a chain of the levels."""
    laplacian = np.diag(np.r_[1.0, np.full(n_levels - 2, 2.0), 1.0])
    laplacian -= np.eye(n_levels, k=1) + np.eye(n_levels, k=-1)
    return smooth * laplacian + ridge * np.eye(n_levels)


@pytest.fixture(scope="module")
def penalised_data() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """400 policies: an intercept and two numeric columns, then two categoricals.

    The first categorical (5 levels, reference 0) is unpenalised; the second (8
    levels, no reference) is penalised, and its level 7 has no policy.
    """
    n = 400
    stream = sample_stream(5, "split", "penalised")
    numeric = stream.normal(size=(n, 2))
    first = stream.integers(0, 5, n)
    second = stream.integers(0, 7, n)
    exposure = stream.uniform(0.2, 1.0, n)
    eta = -1.0 + 0.3 * numeric[:, 0] + 0.2 * (first == 2) + 0.4 * np.sin(second)
    counts = stream.poisson(exposure * np.exp(eta)).astype(np.float64)
    return np.column_stack([np.ones(n), numeric]), [first, second], counts, exposure


PENALISED_BLOCKS = (
    OneHotBlock("first", tuple("abcde"), references=(0,)),
    OneHotBlock("second", tuple("ABCDEFGH"), penalised=True),
)


@pytest.mark.parametrize("as_sparse", [False, True], ids=["dense", "sparse"])
def test_a_penalised_fit_matches_a_dense_newton_solution(
    penalised_data: tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray],
    as_sparse: bool,
) -> None:
    dense, codes, counts, exposure = penalised_data
    penalty = chain_penalty(8, smooth=3.0, ridge=0.5)
    problem = prepare_problem(
        dense,
        codes,
        counts,
        exposure,
        dense_names=("intercept", "x1", "x2"),
        blocks=PENALISED_BLOCKS,
        model="M",
    )
    given = sparse.csr_array(penalty) if as_sparse else penalty
    fit = fit_problem(problem, [None, given])
    assert fit.converged
    assert fit.covariance is None
    design = np.hstack([dense, one_hot(codes[0], 5, (0,)), one_hot(codes[1], 8, ())])
    full_penalty = np.zeros((design.shape[1], design.shape[1]))
    full_penalty[-8:, -8:] = penalty
    expected = dense_newton(design, counts, exposure, full_penalty)
    # Both solve the same strictly concave problem to rounding (measured about 1e-15).
    np.testing.assert_allclose(fit.params, expected, rtol=1e-10, atol=1e-10)
    # The level without policies sits at its stationary point: (P b)_7 = 0.
    b = fit.params[problem.block_columns(1)]
    assert abs(penalty[7] @ b) < 1e-12
    # The inverse of the penalised Hessian at the estimate, over the fitted columns.
    mu = exposure * np.exp(design @ fit.params)
    hessian = design.T @ (mu[:, None] * design) + full_penalty
    inverse = hessian_inverse(problem, fit, [None, given])
    np.testing.assert_allclose(inverse, np.linalg.inv(hessian), rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(inverse, inverse.T)
    assert problem.fitted_block(1) == slice(7, 15)


def test_inner_fits_warm_start_from_each_other(
    penalised_data: tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray],
) -> None:
    dense, codes, counts, exposure = penalised_data
    problem = prepare_problem(
        dense,
        codes,
        counts,
        exposure,
        dense_names=("intercept", "x1", "x2"),
        blocks=PENALISED_BLOCKS,
        model="M",
    )
    first = fit_problem(problem, [None, 2.0 * np.eye(8)], warn=False)
    cold = fit_problem(problem, [None, 2.5 * np.eye(8)], warn=False)
    warm = fit_problem(problem, [None, 2.5 * np.eye(8)], start=first.params, warn=False)
    assert warm.converged
    assert warm.n_iter < cold.n_iter
    np.testing.assert_allclose(warm.params, cold.params, rtol=1e-10, atol=1e-12)


def test_hessian_inverse_refuses_a_hessian_that_is_not_positive_definite(
    data: Data, fitted: SparseFit, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = prepare_problem(
        data.dense,
        [data.codes],
        data.counts,
        data.exposure,
        dense_names=DESIGN_COLUMNS,
        blocks=[group_block()],
        model="M",
    )
    # Without penalty, the inverse is the bread of the HC0 sandwich.
    inverse = hessian_inverse(problem, fitted)
    assert inverse.shape == (problem.fitted.size,) * 2
    monkeypatch.setattr(_sparse, "_inverse", lambda matrix: None)
    with pytest.raises(RuntimeError, match="not positive definite"):
        hessian_inverse(problem, fitted)


# --- the weighted Gram matrices: Hessian, bread and meat --------------------------------
#
# `_weighted_gram` assembles X' diag(w) X block by block. Each entry is a sum of the same
# n products w_i X_ij X_ik as in the sparse product of the CSR design that the engine
# used before (`ceilings._gram`, kept as the reference) or a dense product; only the order
# of summation differs. Any order lies within gamma_{n+1} sum_i |w_i X_ij X_ik| of the
# exact sum, with gamma_m = m u / (1 - m u) and u = 2**-53 (Higham 2002, §3.1; two
# roundings per product), and sum_i |w_i X_ij X_ik| <= sqrt(G_jj G_kk) by Cauchy-Schwarz.
# Two assemblies therefore differ by at most 2 gamma_{n+1} sqrt(G_jj G_kk) (plus one
# rounding of the reference's symmetrisation): 6.7e-13 for n = 3 000, under the bound
# 1e-12 used below. Entries without any product are exactly 0 on both sides.

GRAM_BOUND = 1e-12
"""Bound on ``|difference| / sqrt(G_jj G_kk)`` of two assemblies of a Gram matrix, n <= 3 000."""


def reference_gram(problem: _sparse.SparseProblem, weight: np.ndarray) -> np.ndarray:
    """The weighted Gram matrix as the engine assembled it before: the sparse product."""
    return np.asarray(ceilings._gram(problem.design, problem.transposed, weight))


def assert_gram_close(actual: np.ndarray, expected: np.ndarray) -> None:
    scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
    assert actual.shape == expected.shape
    assert np.all(np.abs(actual - expected) <= GRAM_BOUND * scale)


def gram_data(
    seed: int, n: int = 3_000
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray, tuple[OneHotBlock, ...]]:
    """A design with every kind of column the engine leaves out of the fit.

    Dense: the intercept, three normal columns of different scales, an indicator, a
    copy of the first normal column (one of the pair is dependent), a non-negative column
    on the policies of level 5 of the first block, which have no claims (D-045: dropped,
    its policies left out), and a negative column on those policies only (zero on every
    kept policy: dropped by step 3). Blocks: unpenalised with reference 0, level 5
    without claims and level 11 without policies; penalised, level 8 without policies;
    unpenalised without reference, whose levels 0 and 1 make up the indicator (one of
    the columns involved is dependent).
    """
    stream = sample_stream(seed, "split", "gram")
    normal = stream.normal(size=(n, 3)) * [1.0, 10.0, 0.01]
    indicator = (stream.random(n) < 0.2).astype(np.float64)
    first = stream.integers(0, 11, n)
    second = stream.integers(0, 8, n)
    third = np.where(indicator == 1.0, stream.integers(0, 2, n), 2)
    on_five = (first == 5) * stream.uniform(0.5, 2.0, n)
    dense = np.column_stack([np.ones(n), normal, indicator, normal[:, 0], on_five, -on_five])
    exposure = stream.uniform(0.1, 1.0, n)
    eta = -1.0 + 0.3 * normal[:, 0] + 0.2 * indicator + 0.3 * np.cos(first + second)
    counts = stream.poisson(exposure * np.exp(eta)).astype(np.float64)
    counts[first == 5] = 0.0
    blocks = (
        OneHotBlock("first", tuple(f"f{level}" for level in range(12)), references=(0,)),
        OneHotBlock("second", tuple(f"s{level}" for level in range(9)), penalised=True),
        OneHotBlock("third", ("t0", "t1", "t2")),
    )
    return dense, [first, second, third], counts, exposure, blocks


def gram_problem(seed: int) -> tuple[_sparse.SparseProblem, np.ndarray]:
    """The problem of `gram_data` and a full design of its columns, dense, in design order."""
    dense, codes, counts, exposure, blocks = gram_data(seed)
    names = ("intercept", "x1", "x2", "x3", "indicator", "copy", "on_five", "negative")
    with pytest.warns(RuntimeWarning, match="have no claims"):
        problem = prepare_problem(
            dense, codes, counts, exposure, dense_names=names, blocks=blocks, model="M"
        )
    full = np.hstack(
        [
            dense,
            *(
                one_hot(level, block.n_levels, block.references)
                for level, block in zip(codes, blocks, strict=True)
            ),
        ]
    )
    return problem, full


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_block_gram_matrix_is_that_of_the_sparse_product(seed: int) -> None:
    problem, full = gram_problem(seed)
    # Every kind of column is there: dropped by D-045, empty, dependent, references.
    assert problem.without_claims.sum() == 2  # on_five and first[f5]
    assert problem.empty.sum() == 2  # negative and first[f11]
    # One of x1 and copy; two of intercept, indicator, t0, t1 and t2 (intercept = t0 + t1 +
    # t2 and indicator = t0 + t1).
    assert problem.dependent.sum() == 3
    assert 0 < problem.n_fit < problem.n_policies
    stream = sample_stream(seed, "split", "weights")
    for weight in (
        problem.exposure * np.exp(stream.normal(-1.0, 1.0, problem.n_fit)),  # a mean
        (problem.counts - 0.5 * problem.exposure) ** 2,  # as in the HC0 meat
    ):
        gram = _sparse._weighted_gram(problem, weight)
        np.testing.assert_array_equal(gram, gram.T)  # exactly symmetric
        assert_gram_close(gram, reference_gram(problem, weight))
        # The same matrix from a dense design built from the data, not from the CSR form:
        # the kept policies and the fitted columns are those of the problem.
        design = full[problem.kept][:, problem.fitted]
        assert_gram_close(gram, design.T @ (weight[:, None] * design))
    # The level without policies of the penalised block is fitted, with a zero column.
    empty = problem.fitted_block(1).stop - 1
    assert not gram[empty].any()
    # The block structure is read once per problem.
    assert problem._layout is problem._layout


def test_the_hessian_is_that_of_the_sparse_product() -> None:
    problem, _ = gram_problem(3)
    mu = problem.exposure * np.exp(sample_stream(3, "split", "mu").normal(-1.0, 0.5, problem.n_fit))
    for penalty in (chain_penalty(9, smooth=3.0, ridge=0.5), sparse.csr_array(np.eye(9))):
        terms = _sparse._penalties(problem, [None, penalty, None])
        hessian = _sparse._hessian(problem, terms, mu)
        expected = reference_gram(problem, mu)
        rows = problem.fitted_block(1)
        expected[rows, rows] += sparse.csr_array(penalty).toarray()
        np.testing.assert_array_equal(hessian, hessian.T)
        assert_gram_close(hessian, expected)


def test_a_design_without_blocks_or_without_dense_columns_in_the_fit() -> None:
    # Dense columns only: F' W F alone.
    dense, codes, counts, exposure, _ = gram_data(4, n=500)
    problem = prepare_problem(
        dense[:, :4], [], counts, exposure, dense_names=("i", "a", "b", "c"), model="M"
    )
    weight = problem.exposure
    assert_gram_close(_sparse._weighted_gram(problem, weight), reference_gram(problem, weight))
    # The intercept spanned by a full one-hot block: dpstrf may leave out the intercept,
    # and with it every dense column; the Gram matrix is then that of the blocks.
    block = OneHotBlock("b", tuple("abcdefgh"))
    problem = prepare_problem(
        np.ones((500, 1)),
        [codes[1]],
        counts,
        exposure,
        dense_names=("i",),
        blocks=[block],
        model="M",
    )
    assert_gram_close(
        _sparse._weighted_gram(problem, problem.exposure),
        reference_gram(problem, problem.exposure),
    )
    if problem.fitted[0] == 0:  # LAPACK kept the intercept: leave it out by hand
        problem = dataclasses.replace(
            problem,
            fitted=problem.fitted[1:],
            design=sparse.csr_array(problem.design[:, 1:]),
            transposed=sparse.csr_array(problem.transposed[1:]),
        )
    assert problem._layout.dense.shape == (500, 0)
    assert_gram_close(
        _sparse._weighted_gram(problem, problem.exposure),
        reference_gram(problem, problem.exposure),
    )


# Fits with the block Gram matrices against fits with the sparse product. Newton's method
# converges to the root of the same gradient (computed identically); the Hessian only
# sets the path, so the estimates agree to rounding when both take the same number of
# steps (asserted). To first order, a perturbation delta of the unit-diagonal Gram
# matrices (bread and meat) moves the inverse Hessian and the HC0 covariance by at most
# about 3 kappa delta relative to sqrt(C_jj C_kk), kappa the condition number of the
# unit-diagonal Hessian. Here kappa is at most 3.5e3 (flat fit; 170 and 1.4e3 for the
# penalised ones) and the realised delta at most 4e-17 (measured, as in the Gram tests
# above), so about 4e-13 at most: the bound 1e-10 (asked for by the change that brought
# the block assembly) holds with a wide margin. Measured: params within 1.1e-14 relative
# to max(1, |.|) (as in the equivalence tests of spec §12.10), covariances and inverse
# Hessians within 1.7e-13 of sqrt(C_jj C_kk).

FIT_BOUND = 1e-10
"""Bound on differences of fits, relative to ``max(1, |params|)`` and ``sqrt(C_jj C_kk)``."""


def assert_fits_agree(fit: SparseFit, reference: SparseFit) -> None:
    assert fit.n_iter == reference.n_iter
    assert fit.converged == reference.converged
    scale = np.maximum(1.0, np.abs(reference.params))
    assert np.all(np.abs(fit.params - reference.params) <= FIT_BOUND * scale)
    np.testing.assert_array_equal(fit.params == 0.0, reference.params == 0.0)
    assert abs(fit.log_likelihood - reference.log_likelihood) <= FIT_BOUND * abs(
        reference.log_likelihood
    )
    if reference.covariance is None:
        assert fit.covariance is None
        return
    assert fit.covariance is not None
    assert_scaled_close(fit.covariance, reference.covariance)


def assert_scaled_close(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = ~np.isnan(expected)
    scale = np.sqrt(np.abs(np.outer(np.diag(expected), np.diag(expected))))
    assert np.all(np.abs(actual - expected)[finite] <= FIT_BOUND * scale[finite])


def test_flat_fits_are_those_of_the_sparse_product(
    data: Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two levels without claims (dropped, their policies left out) and a dependent copy.
    missing = without_claims_in(data, [4, 17])
    dense = np.column_stack([missing.dense, missing.dense[:, 3]])

    def fit() -> SparseFit:
        return fit_sparse_poisson(
            dense,
            [missing.codes],
            missing.counts,
            missing.exposure,
            dense_names=(*DESIGN_COLUMNS, "copy"),
            blocks=[group_block()],
            model="M",
        )

    ours, _ = recorded(fit)
    monkeypatch.setattr(_sparse, "_weighted_gram", reference_gram)
    reference, _ = recorded(fit)
    assert ours.converged
    assert ours.covariance is not None
    assert np.isnan(ours.covariance).any()
    assert_fits_agree(ours, reference)


def test_penalised_fits_and_inverse_hessians_are_those_of_the_sparse_product(
    penalised_data: tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense, codes, counts, exposure = penalised_data
    problem = prepare_problem(
        dense,
        codes,
        counts,
        exposure,
        dense_names=("intercept", "x1", "x2"),
        blocks=PENALISED_BLOCKS,
        model="M",
    )
    penalties = [
        [None, chain_penalty(8, smooth=3.0, ridge=0.5)],
        [None, sparse.csr_array(chain_penalty(8, smooth=0.2, ridge=0.05))],
    ]
    ours = [fit_problem(problem, given) for given in penalties]
    inverses = [
        hessian_inverse(problem, fit, given) for fit, given in zip(ours, penalties, strict=True)
    ]
    monkeypatch.setattr(_sparse, "_weighted_gram", reference_gram)
    for fit, inverse, given in zip(ours, inverses, penalties, strict=True):
        reference = fit_problem(problem, given)
        assert fit.converged
        assert_fits_agree(fit, reference)
        assert_scaled_close(inverse, hessian_inverse(problem, reference, given))
        np.testing.assert_array_equal(inverse, inverse.T)


# --- warnings point at the caller --------------------------------------------------------


def test_warnings_point_at_the_caller_of_the_model(data: Data) -> None:
    def model_fit() -> SparseFit:  # plays the part of a baseline's fit
        return sparse_fit(without_claims_in(data, [4]), max_iterations=1)

    _, caught = recorded(model_fit)
    assert len(caught) == 2
    assert {record.filename for record in caught} == {__file__}


# --- validation -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"name": 1, "labels": ("a",)}, TypeError, "name must be a str"),
        ({"name": "c", "labels": ["a"]}, TypeError, "must be a tuple of str"),
        ({"name": "c", "labels": ()}, ValueError, "at least one level"),
        ({"name": "c", "labels": ("a", "b"), "references": [0]}, TypeError, "tuple of int"),
        ({"name": "c", "labels": ("a", "b"), "references": (True,)}, TypeError, "tuple of int"),
        ({"name": "c", "labels": ("a", "b"), "references": (1, 0)}, ValueError, "increasing"),
        ({"name": "c", "labels": ("a", "b"), "references": (2,)}, ValueError, "from 0 to 1"),
        ({"name": "c", "labels": ("a",), "penalised": 1}, TypeError, "penalised must be a bool"),
    ],
)
def test_blocks_are_validated(arguments: dict[str, Any], error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        OneHotBlock(**arguments)


def test_block_effects_need_one_coefficient_per_column() -> None:
    block = OneHotBlock("c", ("a", "b", "c"), references=(1,))
    np.testing.assert_array_equal(block.effects(np.array([2.0, 3.0])), [2.0, 0.0, 3.0])
    with pytest.raises(ValueError, match="has 2 columns"):
        block.effects(np.ones(3))


def prepare(**changes: Any) -> Any:
    arguments: dict[str, Any] = {
        "dense": np.ones((4, 1)),
        "codes": [np.array([0, 1, 0, 1])],
        "counts": np.array([1.0, 0.0, 1.0, 1.0]),
        "exposure": np.ones(4),
        "dense_names": ("i",),
        "blocks": [OneHotBlock("c", ("a", "b"), references=(0,))],
        "model": "M",
    }
    arguments.update(changes)
    dense, codes, counts, exposure = (
        arguments.pop(name) for name in ("dense", "codes", "counts", "exposure")
    )
    return prepare_problem(dense, codes, counts, exposure, **arguments)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"model": None}, TypeError, "model must be a str"),
        ({"dense": np.ones(4)}, ValueError, "2-D array"),
        ({"dense": np.ones((4, 0))}, ValueError, "at least one column"),
        ({"dense": np.full((4, 1), 2.0)}, ValueError, "intercept"),
        ({"dense": np.array([[1.0], [1.0], [1.0], [np.nan]])}, ValueError, "finite"),
        ({"dense_names": ("i", "j")}, ValueError, "name the 1 columns of dense, got 2"),
        ({"dense_names": (1,)}, TypeError, "dense_names must be str"),
        ({"blocks": ["c"]}, TypeError, "OneHotBlock"),
        ({"codes": []}, ValueError, "1 blocks but 0 arrays"),
        ({"codes": np.array([[0, 1, 0, 1]])}, TypeError, "sequence of integer arrays"),
        ({"codes": "abcd"}, TypeError, "sequence of integer arrays"),
        ({"codes": [np.array([0.0, 1.0, 0.0, 1.0])]}, TypeError, "must be integers"),
        ({"codes": [np.array([0, 1, 0])]}, ValueError, r"shape \(4,\)"),
        ({"codes": [np.array([0, 1, 0, 2])]}, ValueError, "lie in 0 to 1"),
        ({"counts": np.array([1.0, -1.0, 1.0, 1.0])}, ValueError, "counts must be finite and >= 0"),
        (
            {"exposure": np.array([1.0, 0.0, 1.0, 1.0])},
            ValueError,
            "exposure must be finite and > 0",
        ),
        ({"exposure": np.ones(3)}, ValueError, r"exposure must have shape \(4,\)"),
        ({"stacklevel": 0}, ValueError, "stacklevel must be at least 1"),
        ({"stacklevel": 1.0}, TypeError, "stacklevel must be an int"),
    ],
)
def test_prepare_validates_its_arguments(
    changes: dict[str, Any], error: type, message: str
) -> None:
    with pytest.raises(error, match=message):
        prepare(**changes)


@pytest.mark.parametrize(
    ("penalties", "kwargs", "error", "message"),
    [
        (None, {}, ValueError, "is penalised: it needs a penalty"),
        ("ab", {}, TypeError, "one entry per block"),
        ([np.eye(2), None], {}, ValueError, "1 blocks but 2 penalties"),
        ([[[1.0, 0.0], [0.0, 1.0]]], {}, TypeError, "numpy array or a scipy sparse"),
        ([np.eye(3)], {}, ValueError, r"shape \(2, 2\)"),
        ([np.array([[1.0, np.inf], [np.inf, 1.0]])], {}, ValueError, "finite"),
        ([np.array([[1.0, 0.5], [0.0, 1.0]])], {}, ValueError, "symmetric"),
        ([sparse.csr_array(np.array([[1.0, 0.5], [0.0, 1.0]]))], {}, ValueError, "symmetric"),
        ([np.eye(2)], {"start": np.zeros(2)}, ValueError, r"start must have shape \(3,\)"),
        ([np.eye(2)], {"start": np.full(3, np.nan)}, ValueError, "start must be finite"),
        ([np.eye(2)], {"warn": 1}, TypeError, "warn must be a bool"),
        ([np.eye(2)], {"max_iterations": 0}, ValueError, "at least 1"),
    ],
)
def test_fit_validates_its_arguments(
    penalties: Any, kwargs: dict[str, Any], error: type, message: str
) -> None:
    problem = prepare(blocks=[OneHotBlock("c", ("a", "b"), penalised=True)])
    with pytest.raises(error, match=message):
        fit_problem(problem, penalties, **kwargs)


def test_an_unpenalised_block_takes_no_penalty_and_problems_are_typed() -> None:
    problem = prepare()
    with pytest.raises(ValueError, match="is not penalised"):
        fit_problem(problem, [np.eye(1)])
    with pytest.raises(TypeError, match="SparseProblem"):
        fit_problem("problem")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SparseFit"):
        hessian_inverse(problem, "fit")  # type: ignore[arg-type]
    fit = fit_problem(problem)
    wrong = SparseFit(np.zeros(3), None, True, 1, 0.0)
    with pytest.raises(ValueError, match=r"fit\.params must have shape \(2,\)"):
        hessian_inverse(problem, wrong)
    assert fit.converged


def test_linear_predictor_validates_its_arguments() -> None:
    block = OneHotBlock("c", ("a", "b"), references=(0,))
    codes = [np.array([0, 1])]
    with pytest.raises(ValueError, match="2-D array"):
        linear_predictor(np.ones(2), codes, np.zeros(2), [block])
    with pytest.raises(ValueError, match=r"params must have shape \(2,\)"):
        linear_predictor(np.ones((2, 1)), codes, np.zeros(3), [block])
    with pytest.raises(ValueError, match="lie in 0 to 1"):
        linear_predictor(np.ones((2, 1)), [np.array([0, 2])], np.zeros(2), [block])
