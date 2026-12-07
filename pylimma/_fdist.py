"""Ports of limma's ``fitFDistUnequalDF1`` and the helpers it needs.

Source: limma 3.62.1 / 3.68.5 ``R/fitFDistUnequalDF1.R`` (identical apart from the ``span`` argument added in
3.66), ``R/loessFit.R``, ``R/weightedLowess.R`` + ``src/weighted_lowess.c``, and R's ``optimize`` (``Brent_fmin``).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

_THRESHOLD = 1e-7
_EPS = np.finfo(float).eps


def logmdigamma(x):
    """``log(x) - digamma(x)`` (limma ``logmdigamma``)."""
    x = np.asarray(x, dtype=float)
    return np.log(x) - special.digamma(x)


def choose_lowess_span(n, small_n=50, min_span=0.3, power=1.0 / 3.0):
    return float(min(min_span + (1.0 - min_span) * (small_n / n) ** power, 1.0))


def brent_fmin(f, ax, bx, tol=_EPS ** 0.25):
    """R's ``optimize()`` (Brent's ``fmin``, ``Brent_fmin`` in R's ``optimize.c``); returns the minimiser."""
    c = (3.0 - math.sqrt(5.0)) * 0.5
    eps = math.sqrt(_EPS)
    a, b = float(ax), float(bx)
    v = a + c * (b - a)
    w = x = v
    d = e = 0.0
    fx = f(x)
    fv = fw = fx
    tol3 = tol / 3.0
    while True:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.0
        if abs(x - xm) <= t2 - (b - a) * 0.5:
            break
        p = q = r = 0.0
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):
            e = (b - x) if x < xm else (a - x)
            d = c * e
        else:
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1 if x < xm else -tol1
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x


def f_logsf(x, df1, df2):
    """``pf(x, df1, df2, lower.tail=FALSE, log.p=TRUE)``, with a series fallback where the tail underflows."""
    x = np.asarray(x, dtype=float)
    df1 = np.broadcast_to(np.asarray(df1, dtype=float), x.shape)
    out = np.log(stats.f.sf(x, df1, df2))
    bad = ~np.isfinite(out) & (x > 0)
    if bad.any():
        # upper tail = I_z(a, b), z = df2/(df2+df1 x), a = df2/2, b = df1/2; series in z for small z
        a = df2 / 2.0
        b = df1[bad] / 2.0
        z = df2 / (df2 + df1[bad] * x[bad])
        s = np.zeros_like(z)
        term = np.ones_like(z)
        for k in range(200):
            s = s + term * a / (a + k)
            term = term * (k - b + 1.0) / (k + 1.0) * z
            if np.all(np.abs(term) < 1e-17):
                break
        out[bad] = a * np.log(z) - special.betaln(a, b) + np.log(s) - np.log(a)
    return out


def _lm_wfit_fitted(x, y, w):
    X = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return X @ beta


def _wl_find_seeds(x, delta):
    n = x.size
    idx = [0]
    last = 0
    for pt in range(1, n - 1):
        if x[pt] - x[last] > delta:
            idx.append(pt)
            last = pt
    idx.append(n - 1)
    return np.asarray(idx)


def _wl_limits(seeds, x, w, spanweight):
    n = x.size
    starts, ends, dists = [], [], []
    for c in seeds:
        # points join the window nearest-first; on a tie the right neighbour goes first (as in the C code)
        dr = x[c + 1:] - x[c]
        dl = x[c] - x[:c][::-1]
        d = np.concatenate([dr, dl])
        side_right = np.concatenate([np.ones(dr.size, bool), np.zeros(dl.size, bool)])
        wt = np.concatenate([w[c + 1:], w[:c][::-1]])
        order = np.argsort(d, kind="stable")
        cum = np.cumsum(np.concatenate([[w[c]], wt[order]]))
        hit = np.flatnonzero(cum >= spanweight)
        m = (hit[0] if hit.size else cum.size - 1)       # number of points added
        if m > 0:
            taken = order[:m]
            nr = int(side_right[taken].sum())
            nl = m - nr
            mdist = float(d[taken[-1]])
        else:
            nr = nl = 0
            mdist = 0.0
        left, right = c - nl, c + nr
        while left > 0 and x[left] == x[left - 1]:
            left -= 1
        while right < n - 1 and x[right] == x[right + 1]:
            right += 1
        starts.append(left)
        ends.append(right)
        dists.append(mdist)
    return np.asarray(starts), np.asarray(ends), np.asarray(dists)


def _wl_fit_point(x, y, w, rw, c, left, right, dist):
    sl = slice(left, right + 1)
    xs, ys = x[sl], y[sl]
    if dist < _THRESHOLD:
        work = w[sl] * rw[sl]
        return float(np.sum(ys * work) / np.sum(work))
    work = np.power(1.0 - np.power(np.abs(x[c] - xs) / dist, 3.0), 3.0) * w[sl] * rw[sl]
    allw = work.sum()
    xmean = np.sum(work * xs) / allw
    ymean = np.sum(work * ys) / allw
    tmp = xs - xmean
    var = np.sum(tmp * tmp * work)
    covar = np.sum(tmp * (ys - ymean) * work)
    if var < _THRESHOLD:
        return float(ymean)
    slope = covar / var
    return float(slope * x[c] + (ymean - slope * xmean))


def weighted_lowess(x, y, weights, span=0.3, iterations=4, npts=200):
    """limma ``weightedLowess`` (``output.style='loess'``): fitted values in the input order."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    o = np.argsort(x, kind="stable")
    xs, ys, ws = x[o], y[o], weights[o]
    n = xs.size
    npts = int(npts + 0.5)
    if npts >= n:
        delta = 0.0
    else:
        dx = np.sort(np.diff(xs))
        cumrange = np.cumsum(dx)
        k = np.arange(npts)
        delta = float(np.min(cumrange[dx.size - 1 - k] / (npts - k)))
    totalweight = ws.sum()
    spanweight = totalweight * span
    subrange = (xs[-1] - xs[0]) / n
    seeds = _wl_find_seeds(xs, delta)
    starts, ends, dists = _wl_limits(seeds, xs, ws, spanweight)
    fit = np.zeros(n)
    rob = np.ones(n)
    for _ in range(int(iterations)):
        fit[0] = _wl_fit_point(xs, ys, ws, rob, 0, starts[0], ends[0], dists[0])
        last = 0
        for k in range(1, seeds.size):
            pt = seeds[k]
            fit[pt] = _wl_fit_point(xs, ys, ws, rob, pt, starts[k], ends[k], dists[k])
            if pt - last > 1:
                cur = xs[pt] - xs[last]
                sub = np.arange(last + 1, pt)
                if cur > _THRESHOLD * subrange:
                    slope = (fit[pt] - fit[last]) / cur
                    fit[sub] = slope * xs[sub] + (fit[pt] - slope * xs[pt])
                else:
                    fit[sub] = 0.5 * (fit[pt] + fit[last])
            last = pt
        rsd = np.abs(ys - fit)
        resid_scale = rsd.sum() / n
        ro = np.argsort(rsd, kind="stable")
        rs = rsd[ro]
        cw = np.cumsum(ws[ro])
        half = totalweight / 2.0
        cmad = 0.0
        hit = np.flatnonzero(cw >= half)
        if hit.size:
            h = hit[0]
            cmad = 3.0 * (rs[h] + rs[h + 1]) if cw[h] == half else 6.0 * rs[h]
        if cmad <= _THRESHOLD * resid_scale:
            break
        r = np.zeros(n)
        inside = rs < cmad
        r[inside] = np.power(1.0 - np.power(rs[inside] / cmad, 2.0), 2.0)
        rob[ro] = r
    out = np.empty(n)
    out[o] = fit
    return out


def loess_fit_weighted(y, x, weights, span, min_weight=1e-8, max_weight=100.0, iterations=1):
    """limma ``loessFit(y, x, weights, span, iterations, min.weight, max.weight)$fitted`` (method weightedLowess)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    out = np.full(n, np.nan)
    obs = np.isfinite(y) & np.isfinite(x)
    xo, yo = x[obs], y[obs]
    nobs = yo.size
    if nobs == 0:
        return out
    if span < 1.0 / nobs:
        out[obs] = yo
        return out
    wo = np.asarray(weights, dtype=float)[obs].copy()
    wo[np.isnan(wo)] = 0.0
    wo = np.minimum(np.maximum(wo, max(min_weight, 0.0)), max_weight)
    if wo.max() - wo.min() < 1e-15:                       # equal weights: classic lowess
        from statsmodels.nonparametric.smoothers_lowess import lowess
        fitted = lowess(yo, xo, frac=span, it=int(iterations) - 1, delta=0.01 * (xo.max() - xo.min()),
                        return_sorted=False)
        out[obs] = fitted
        return out
    if nobs < 4 + 1.0 / span:
        out[obs] = yo[wo > 0][0] if nobs == 1 else _lm_wfit_fitted(xo, yo, wo)
        return out
    out[obs] = weighted_lowess(xo, yo, wo, span=span, iterations=iterations, npts=200)
    return out


def _bh(p):
    n = p.size
    o = np.argsort(-p, kind="stable")
    ro = np.empty(n, int)
    ro[o] = np.arange(n)
    q = np.minimum.accumulate(p[o] * n / (n - np.arange(n)))
    return np.minimum(1.0, q)[ro]


def fit_fdist_unequal_df1(x, df1, covariate=None, span=None, robust=False, prior_weights=None):
    """limma ``fitFDistUnequalDF1``: returns ``dict(scale, df2[, df2_outlier, df2_shrunk])``.

    ``scale`` is a scalar, or a vector when ``covariate`` is given. Returns NaN scale/df2 when fewer than two genes are
    informative (the caller treats that as 'could not estimate prior df').
    """
    x = np.array(x, dtype=float)
    n = x.size
    df1 = np.array(np.broadcast_to(np.asarray(df1, dtype=float), (n,)))
    if np.isnan(df1).any():
        raise ValueError("NA df1 values")
    if covariate is not None:
        covariate = np.asarray(covariate, dtype=float)
        if covariate.size != n:
            raise ValueError("x and covariate are different lengths")
        if not np.isfinite(covariate).all():
            raise ValueError("covariate contains NA or infinite values")
    pw = None if prior_weights is None else np.array(prior_weights, dtype=float)
    if np.isnan(x).any():
        i = np.isnan(x)
        pw = (~i).astype(float) if pw is None else np.where(i, 0.0, pw)
        x[i] = 0.0
    if df1.min() < 0.01:
        i = df1 < 0.01
        pw = (~i).astype(float) if pw is None else np.where(i, 0.0, pw)
        df1[i] = 1.0
    has_pw = pw is not None
    inf_ = x > 0
    if has_pw:
        inf_ &= pw != 0
    n_inf = int(inf_.sum())
    if n_inf < 2:
        return {"scale": np.nan, "df2": np.nan}
    if n_inf == 2:
        if has_pw:   # limma drops the weights here but still multiplies by them -> optimize() fails
            raise ValueError("Could not estimate prior df")
        covariate, robust = None, False
    m = np.median(x[inf_])
    xpos = np.maximum(x, 1e-12 * m)
    z = np.log(xpos)
    d1 = df1 / 2.0
    e = z + logmdigamma(d1)
    w = 1.0 / special.polygamma(1, d1)
    if has_pw:
        w = w * pw
    if covariate is None:
        emean = np.sum(w * e) / np.sum(w)
    else:
        sp = choose_lowess_span(n, small_n=500) if span is None else span
        with np.errstate(divide="ignore", invalid="ignore"):
            wl = w / np.quantile(w, 0.75)
        emean = loess_fit_weighted(e, covariate, wl, span=sp, min_weight=1e-8, max_weight=100.0, iterations=1)
    d1x = d1 * xpos

    def m2ll(par):
        d2 = par / (1.0 - par)
        d2s20 = d2 * np.exp(emean - logmdigamma(d2))
        terms = -(d1 + d2) * np.log1p(d1x / d2s20) - d1 * np.log(d2s20) + special.gammaln(d1 + d2) - special.gammaln(d2)
        if has_pw:
            terms = pw * terms
        return -2.0 * np.sum(terms)

    par = brent_fmin(m2ll, 0.5, 0.9998)
    d2 = par / (1.0 - par)
    s20 = np.exp(emean - logmdigamma(d2))
    if not robust:
        return {"scale": s20, "df2": 2.0 * d2}
    df2 = 2.0 * d2
    fstat = x / s20
    right_p = stats.f.sf(fstat, df1, df2)
    left_p = 1.0 - right_p
    if left_p.min() < 0.001:
        i = left_p < 0.001
        left_p[i] = stats.f.cdf(fstat[i], df1[i], df2)
    two_sided = 2.0 * np.minimum(left_p, right_p)
    fdr = _bh(two_sided)
    fdr[fdr > 0.3] = 1.0
    if fdr.min() == 1.0:
        return {"scale": s20, "df2": df2}
    outpw = fit_fdist_unequal_df1(x, df1, covariate=covariate, span=span, robust=False, prior_weights=fdr)
    s20, df2 = outpw["scale"], outpw["df2"]
    r = stats.rankdata(fstat, method="average")
    uniform_p = (n - r + 0.5) / n
    prob_not_outlier = np.minimum(right_p / uniform_p, 1.0)
    if prob_not_outlier.min() == 1.0:
        return outpw
    i = int(np.argmin(right_p))
    min_right_p = right_p[i]
    if min_right_p == 0.0:
        df2_outlier = 0.0
        df2_shrunk = prob_not_outlier * df2
    else:
        df2_outlier = math.log(0.5) / math.log(min_right_p) * df2
        new_log_right_p = float(f_logsf(np.array([fstat[i]]), df1[i], df2_outlier)[0])
        df2_outlier = math.log(0.5) / new_log_right_p * df2_outlier
        df2_shrunk = prob_not_outlier * df2 + (1.0 - prob_not_outlier) * df2_outlier
    o = np.argsort(right_p, kind="stable")
    ordered = df2_shrunk[o]
    mm = np.cumsum(ordered) / np.arange(1, n + 1)
    imin = int(np.argmin(mm))
    ordered[: imin + 1] = mm[imin]
    df2_shrunk[o] = np.maximum.accumulate(ordered)
    return {"scale": s20, "df2": df2, "df2_outlier": df2_outlier, "df2_shrunk": df2_shrunk}
