"""Parity with R limma on data with missing values (and the cases that only arise with them).

Reference values come from tests/data/make_reference_missing.R, run with **limma 3.62.1** (the newest limma available
for generating them).  For the functions involved -- eBayes, .ebayes, squeezeVar, .squeezeVar, fitFDist, fitFDistRobustly,
fitFDistUnequalDF1, lmFit, lm.series, contrasts.fit, trigammaInverse -- the limma 3.68.5 source
(Bioconductor RELEASE_3_23) is identical to 3.62.1 apart from an optional ``span`` argument added in 3.66 to eBayes /
squeezeVar / fitFDistUnequalDF1 (default NULL, behaviour unchanged), so the references hold for 3.68.5 too.

Each case is an 8-sample two-group design, ``lmFit -> contrasts.fit -> eBayes``:

* ``complete``         no missing values (legacy ``fitFDist``);
* ``nan``              8 % missing: unequal residual df -> ``fitFDistUnequalDF1`` (limma >= 3.62 default);
* ``nan_legacy``       the same with ``legacy=TRUE``;
* ``special``          a gene missing a whole group (non-estimable coefficient -> NA), genes with one observation per
                       group (df.residual = 0), zero-variance genes, a gene with no data;
* ``trend`` / ``trend_complete``  ``trend=TRUE`` with / without missing values;
* ``robust`` / ``robust_complete``  ``robust=TRUE`` with / without missing values;
* ``design2``          intercept + group design with non-orthogonal contrasts on the ``special`` data without its zero-variance genes.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import pylimma

pytestmark = pytest.mark.filterwarnings("ignore:Partial NA coefficients")
DATA = pathlib.Path(__file__).parent / "data"
D_CELL = np.repeat(np.eye(2), 4, axis=0)                       # model.matrix(~ 0 + g)
D_TREAT = np.column_stack([np.ones(8), np.repeat([0.0, 1.0], 4)])  # model.matrix(~ g)
CASES = {
    "complete": ("complete", D_CELL, np.array([[-1.0], [1.0]]), {}),
    "nan": ("nan", D_CELL, np.array([[-1.0], [1.0]]), {}),
    "nan_legacy": ("nan", D_CELL, np.array([[-1.0], [1.0]]), {"legacy": True}),
    "special": ("special", D_CELL, np.array([[-1.0], [1.0]]), {}),
    "trend": ("nan", D_CELL, np.array([[-1.0], [1.0]]), {"trend": True}),
    "trend_complete": ("complete", D_CELL, np.array([[-1.0], [1.0]]), {"trend": True}),
    "robust": ("robust", D_CELL, np.array([[-1.0], [1.0]]), {"robust": True}),
    "robust_complete": ("robust_complete", D_CELL, np.array([[-1.0], [1.0]]), {"robust": True}),
    "design2": ("special2", D_TREAT, np.array([[0.0, 1.0], [1.0, 1.0]]), {}),
}
# python attribute -> (reference column(s), tolerance)
FIELDS = {
    "coefficients": ("coef", 1e-10), "stdev_unscaled": ("su", 1e-10), "t": ("t", 1e-9), "p_value": ("p", 1e-9),
    "lods": ("B", 1e-8),
}
PER_GENE = {"sigma": 1e-10, "df_residual": 0.0, "df_prior": 1e-10, "s2_prior": 1e-10, "s2_post": 1e-10,
            "df_total": 1e-10}


@pytest.fixture(scope="module")
def ref():
    return pd.read_csv(DATA / "missing_ref.tsv", sep="\t", na_values=["NA"], keep_default_na=False, float_precision="round_trip")


@pytest.fixture(scope="module")
def inputs():
    d = pd.read_csv(DATA / "missing_input.tsv", sep="\t", na_values=["NA"], keep_default_na=False, float_precision="round_trip")
    return {k: v.set_index("gene").drop(columns="input") for k, v in d.groupby("input")}


def run(case, inputs):
    inp, design, contrasts, kw = CASES[case]
    Y = inputs[inp]
    fit = pylimma.lmFit(Y.to_numpy(), design)
    fit = pylimma.contrasts_fit(fit, contrasts)
    return pylimma.eBayes(fit, **kw)


def _same(a, b, atol, rtol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert (np.isnan(a) == np.isnan(b)).all(), "NaN pattern differs"
    ok = ~np.isnan(a)
    np.testing.assert_allclose(a[ok], b[ok], rtol=rtol if atol == 0 else 0, atol=atol if atol else 1e-300)
    return float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0


def compare(case, ref, inputs):
    """max |python - R| per field; raises on NaN-pattern mismatch."""
    r = ref[ref["case"] == case].reset_index(drop=True)
    fit = run(case, inputs)
    ncon = CASES[case][2].shape[1]
    out = {}
    for attr, (col, tol) in FIELDS.items():
        for j in range(ncon):
            v = np.asarray(getattr(fit, attr))[:, j]
            out[f"{attr}[{j}]"] = _same(v, r[f"{col}{j + 1}"], tol * (1 + np.nanmax(np.abs(r[f"{col}{j + 1}"]))) if tol else 0)
    for attr, tol in PER_GENE.items():
        v = np.broadcast_to(np.asarray(getattr(fit, attr), float), (len(r),))
        out[attr] = _same(v, r[{"sigma": "sigma", "df_residual": "df_residual", "df_prior": "df_prior",
                                "s2_prior": "s2_prior", "s2_post": "s2_post", "df_total": "df_total"}[attr]],
                          tol * (1 + np.nanmax(np.abs(r[attr if attr != "s2_post" else "s2_post"]))) if tol else 0)
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_missing_value_parity(case, ref, inputs):
    compare(case, ref, inputs)


def test_unequal_df_default_differs_from_legacy(inputs):
    """With missing values the default (limma >= 3.62) is fitFDistUnequalDF1; legacy=True is the old estimator."""
    f_new = run("nan", inputs)
    f_old = run("nan_legacy", inputs)
    assert abs(f_new.df_prior - f_old.df_prior) > 0.1


def test_non_estimable_coefficient_is_nan(inputs):
    Y = inputs["special"]
    fit = pylimma.lmFit(Y.to_numpy(), D_CELL)
    assert np.isnan(fit.coefficients[0, 0]) and np.isnan(fit.stdev_unscaled[0, 0])   # g001: group A unobserved
    assert np.isfinite(fit.coefficients[0, 1])
    c = pylimma.contrasts_fit(fit, np.array([[-1.0], [1.0]]))
    assert np.isnan(c.coefficients[0, 0]) and np.isnan(c.stdev_unscaled[0, 0])
    assert np.isnan(pylimma.eBayes(c).t[0, 0])


def test_zero_residual_df_gets_prior_variance(inputs):
    fit = pylimma.eBayes(pylimma.lmFit(inputs["special"].to_numpy(), D_CELL))
    i = 2                                                                             # g003: one obs per group
    assert fit.df_residual[i] == 0
    assert fit.s2_post[i] == pytest.approx(fit.s2_prior)
    assert fit.df_total[i] == pytest.approx(fit.df_prior)
    assert np.isfinite(fit.t[i]).all()


def test_squeeze_var_legacy_rule():
    rng = np.random.default_rng(1)
    v = rng.chisquare(5, 200) / 5
    eq = pylimma.squeezeVar(v, np.full(200, 5.0))
    assert eq["df_prior"] == pytest.approx(pylimma.squeezeVar(v, np.full(200, 5.0), legacy=True)["df_prior"])
    df = np.where(rng.uniform(size=200) < 0.2, 4.0, 5.0)
    assert pylimma.squeezeVar(v, df)["df_prior"] != pylimma.squeezeVar(v, df, legacy=True)["df_prior"]
