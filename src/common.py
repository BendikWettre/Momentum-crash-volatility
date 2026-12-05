"""
Shared functions: loading the data, the HAR decomposition of VIX^2, OLS with
Newey-West standard errors, the circular block bootstrap and LaTeX output.

Timing convention. Row t of the regression data holds the outcome in month t
(WML_t, crash_t, RV_t) and predictors known at the end of month t-1:
VIX^2_{t-1}, the HAR regressors built from RV up to t-1, and the DM state
variables bear and panic, which are already dated t-1 in processed/monthly.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "processed"
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

SAMPLE_START = "1990-02"   # first month with VIX at the end of the previous month
OOS_START = "2013-04"      # first month after the Daniel-Moskowitz sample
HAC_LAGS = 6               # Newey-West lags for monthly regressions
MIN_TRAIN = 240            # minimum months in the real-time HAR estimation
CRASH_CUTOFF = -0.10       # crash = WML below -10% in a month

HAR_X = ["rv1", "rv3", "rv12"]


def load_rows(wml_col="wml_ff"):
    """Monthly regression data, one row per outcome month t (see module doc)."""
    m = pd.read_csv(PROCESSED / "monthly.csv", index_col="month")
    m.index = pd.PeriodIndex(m.index, freq="M")

    # HAR regressors known at the end of month t: last month, last quarter
    # and last year of realized variance (Corsi, 2009)
    har = pd.DataFrame({"rv1": m["rv"],
                        "rv3": m["rv"].rolling(3).mean(),
                        "rv12": m["rv"].rolling(12).mean()})

    rows = pd.DataFrame({
        "wml": 100 * m[wml_col],                    # percent per month
        "crash": (m[wml_col] < CRASH_CUTOFF).astype(float).where(m[wml_col].notna()),
        "mkt": 100 * m["mkt_rf"],
        "rv": m["rv"],                              # HAR target, month t
        "vix2": m["vix2"].shift(1),                 # end of month t-1
        "mkt_var": m["mkt_var"],                    # already dated t-1
        "bear": m["bear"],
        "panic": m["panic"],
    })
    rows[HAR_X] = har.shift(1)
    return rows


def ols(y, X):
    """OLS coefficients and residuals. X must include the constant."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def nw_cov(X, e, lags=HAC_LAGS):
    """Newey-West covariance of OLS coefficients (Bartlett kernel)."""
    n = len(e)
    xe = X * e[:, None]
    meat = xe.T @ xe
    for lag in range(1, lags + 1):
        s = xe[lag:].T @ xe[:-lag]
        meat += (1 - lag / (lags + 1)) * (s + s.T)
    bread = np.linalg.inv(X.T @ X)
    return n / (n - X.shape[1]) * bread @ meat @ bread


def add_const(df):
    return np.column_stack([np.ones(len(df)), df.to_numpy(float)])


def har_fit_predict(train, predict):
    """Fit the HAR on the train rows and return E[RV] for the predict rows."""
    b, _ = ols(train["rv"].to_numpy(float), add_const(train[HAR_X]))
    return add_const(predict[HAR_X]) @ b, b


def decompose(rows):
    """Two-step decomposition: the HAR is estimated on all rows with realized
    variance and HAR regressors (from 1928:01), which is the first step. erv_t = E_{t-1}[RV_t] from
    the fitted HAR, and vrp_t = VIX^2_{t-1} - erv_t where VIX exists.
    """
    out = rows.copy()
    # boolean mask, since bootstrap samples contain repeated months
    has_har = rows[["rv"] + HAR_X].notna().all(axis=1).to_numpy()
    har_rows = rows[has_har]
    out["erv"] = np.nan
    erv, b = har_fit_predict(har_rows, har_rows)
    out.loc[has_har, "erv"] = erv
    out["vrp"] = out["vix2"] - out["erv"]
    return out, b


def decompose_real_time(all_rows, months):
    """Real-time decomposition: for each month t, the HAR is estimated on all
    rows with outcome month before t (from 1928:01), so no future data are used."""
    usable = all_rows.dropna(subset=["rv"] + HAR_X)
    erv = pd.Series(np.nan, index=months)
    for t in months:
        train = usable.loc[:t - 1]
        if len(train) >= MIN_TRAIN:
            erv[t] = har_fit_predict(train, usable.loc[[t]])[0][0]
    return erv


def regress(df, y, xvars):
    """OLS with Newey-West t-statistics. Returns a dict of results."""
    d = df.dropna(subset=[y] + xvars)
    X = add_const(d[xvars])
    b, e = ols(d[y].to_numpy(float), X)
    se = np.sqrt(np.diag(nw_cov(X, e)))
    names = ["const"] + xvars
    r2 = 1 - e.var() / d[y].var(ddof=0)
    return {"b": pd.Series(b, names), "se": pd.Series(se, names),
            "t": pd.Series(b / se, names), "r2": r2, "n": len(d)}


def cbb_indices(n, block, rng):
    """Row indices for one circular block bootstrap sample of length n."""
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def bootstrap(rows, specs, n_boot=1999, block=12, seed=5200):
    """Circular block bootstrap for the predictive regressions.

    rows: all months with realized variance (1928:01 onward), holding
    outcomes, rv, HAR regressors, vix2 and controls. specs: dict name ->
    (y, xvars, contrasts, std), where contrasts is a dict label -> weight
    vector over ["const"] + xvars, and std = True standardizes the continuous
    regressors (all but the bear dummy) to mean 0 and SD 1 on the regression
    sample, so slopes are per standard deviation. The regressions use only
    months with VIX.

    In each draw, whole blocks of consecutive months are resampled with
    wrap-around from the full period, the HAR is re-estimated on the bootstrap
    sample and erv and vrp are rebuilt, so the bootstrap accounts for erv being
    a generated regressor and keeps the dependence between the HAR errors and
    momentum returns.

    Returns dict name -> DataFrame with the estimate, Newey-West se and t,
    bootstrap se, percentile p-value and 95% percentile interval (main), and
    percentile-t and basic bootstrap p-values (robustness).
    """
    rng = np.random.default_rng(seed)
    base, _ = decompose(rows)
    n = len(rows)

    def stats(d, y, xvars, contrasts, std):
        d = d.dropna(subset=[y, "vix2"] + xvars)
        k = len(xvars) + 1 + len(contrasts)
        sd = d[xvars].std()
        if (sd == 0).any():
            # e.g. a draw with no bear months in column (6): drop the draw
            return np.full(k, np.nan), np.full(k, np.nan)
        if std:
            cont = [v for v in xvars if v != "bear"]
            d = d.assign(**{v: (d[v] - d[v].mean()) / sd[v] for v in cont})
        X = add_const(d[xvars])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            # e.g. a draw with no bear months in column (6): drop the draw
            return np.full(k, np.nan), np.full(k, np.nan)
        b, e = ols(d[y].to_numpy(float), X)
        V = nw_cov(X, e)
        W = np.vstack([np.eye(len(b))] + [np.atleast_2d(w) for w in contrasts.values()])
        est = W @ b
        se = np.sqrt(np.einsum("ij,jk,ik->i", W, V, W))
        return est, se

    labels, sample, b_draws, t_draws = {}, {}, {}, {}
    for name, (y, xvars, contrasts, std) in specs.items():
        labels[name] = ["const"] + xvars + list(contrasts)
        sample[name] = stats(base, y, xvars, contrasts, std)
        b_draws[name] = np.empty((n_boot, len(labels[name])))
        t_draws[name] = np.empty((n_boot, len(labels[name])))

    for r in range(n_boot):
        d, _ = decompose(rows.iloc[cbb_indices(n, block, rng)])
        for name, (y, xvars, contrasts, std) in specs.items():
            est, se = stats(d, y, xvars, contrasts, std)
            b_draws[name][r] = est
            t_draws[name][r] = (est - sample[name][0]) / se

    out = {}
    for name in specs:
        est, se = sample[name]
        keep = ~np.isnan(b_draws[name]).any(axis=1)
        b_star, t_star = b_draws[name][keep], t_draws[name][keep]

        # Main: bootstrap standard error and percentile interval. The spread
        # of b* includes the first-step (HAR) uncertainty directly.
        se_boot = b_star.std(axis=0, ddof=1)
        p_perc = 2 * np.minimum((b_star <= 0).mean(axis=0), (b_star >= 0).mean(axis=0))
        ci_lo, ci_hi = np.quantile(b_star, [0.025, 0.975], axis=0)

        # Robustness: percentile-t with the Newey-West standard error. Its
        # pivot is unreliable here, because se* collapses in draws that miss
        # the few crash months, which makes t* heavy-tailed and skewed.
        t = est / se
        p_pt = 2 * np.minimum((t_star <= t).mean(axis=0), (t_star >= t).mean(axis=0))

        # Robustness: basic (reverse percentile) bootstrap, symmetric
        p_basic = (np.abs(b_star - est) >= np.abs(est)).mean(axis=0)

        out[name] = pd.DataFrame({"est": est, "se_nw": se, "t_nw": t,
                                  "se_boot": se_boot, "p_boot": p_perc,
                                  "ci_lo": ci_lo, "ci_hi": ci_hi, "p_pct_t": p_pt,
                                  "p_basic": p_basic,
                                  "n_draws": keep.sum()},
                                 index=labels[name])
    return out


def fmt_p(p):
    """Bootstrap p-value for tables; 0 draws beyond means below 1/B."""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_table(body, path, colspec, header):
    """Write a booktabs tabular to path. body and header are LaTeX row strings."""
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule",
             body, r"\bottomrule", r"\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
