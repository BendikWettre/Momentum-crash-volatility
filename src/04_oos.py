"""
Out-of-sample test over 2013:04 onward, the period after the Daniel and
Moskowitz (2016) sample.

For each month t, the predictive regression is estimated on 1990:02..t-1
(expanding window) and used to forecast month t. The predictors use only
information available at the end of t-1: the real-time HAR expected variance
and VRP from 02_decomposition.py, VIX^2 and the 126-day variance. The
benchmark is the historical mean over the same window.

    R^2_OOS = 1 - sum (y - y_hat)^2 / sum (y - y_bar)^2   (Campbell-Thompson, 2008)

Clark and West (2007) test of equal accuracy for nested models: regress
    f_t = (y - y_bar)^2 - [(y - y_hat)^2 - (y_bar - y_hat)^2]
on a constant, Newey-West t-statistic, one-sided p-value.

Outputs: output/tables/table5.tex, output/figures/figure2.pdf
"""
from math import erf, sqrt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FIGURES, OOS_START, PROCESSED, SAMPLE_START, TABLES, add_const,
                    nw_cov, ols, write_table)

MODELS = {                                    # label -> regressors
    r"$\sigma^2_{m,t-1}$ (126-day)": ["mkt_var"],
    r"$VIX^2_{t-1}$": ["vix2"],
    r"$ERV_{t-1}$": ["erv_rt"],
    r"$VRP_{t-1}$": ["vrp_rt"],
    r"$ERV_{t-1}$ and $VRP_{t-1}$": ["erv_rt", "vrp_rt"],
}
FIG_MODELS = [r"$ERV_{t-1}$", r"$VIX^2_{t-1}$", r"$VRP_{t-1}$"]
COLORS = ["#257de0", "#00b894", "#f47230"]

dec = pd.read_csv(PROCESSED / "decomposition.csv", index_col="month")
dec.index = pd.PeriodIndex(dec.index, freq="M")
data = dec.loc[SAMPLE_START:].dropna(subset=["wml", "vix2", "erv_rt"])
oos_months = data.loc[OOS_START:].index


def forecasts(y, xvars):
    """Expanding-window forecasts and historical-mean benchmark for OOS months."""
    out = pd.DataFrame(index=oos_months, columns=["y", "y_hat", "y_bar"], dtype=float)
    for t in oos_months:
        train = data.loc[:t - 1]
        b, _ = ols(train[y].to_numpy(float), add_const(train[xvars]))
        out.loc[t] = [data.loc[t, y],
                      add_const(data.loc[[t], xvars])[0] @ b,
                      train[y].mean()]
    return out


def evaluate(f):
    e_model = f["y"] - f["y_hat"]
    e_bench = f["y"] - f["y_bar"]
    r2 = 1 - (e_model ** 2).sum() / (e_bench ** 2).sum()
    cw = e_bench ** 2 - (e_model ** 2 - (f["y_bar"] - f["y_hat"]) ** 2)
    X = np.ones((len(cw), 1))
    b, e = ols(cw.to_numpy(float), X)
    t = b[0] / np.sqrt(nw_cov(X, e)[0, 0])
    p = 1 - 0.5 * (1 + erf(t / sqrt(2)))            # one-sided, H1: model better
    return r2, t, p, (e_bench ** 2 - e_model ** 2).cumsum()


results, cum = {}, {}
for y in ["wml", "crash"]:
    for label, xvars in MODELS.items():
        r2, t, p, c = evaluate(forecasts(y, xvars))
        results[(y, label)] = (r2, t, p)
        if y == "wml":
            cum[label] = c


# Table 5

lines = []
for label in MODELS:
    cells = []
    for y in ["wml", "crash"]:
        r2, t, p = results[(y, label)]
        cells += [f"{100 * r2:.2f}", f"{t:.2f}", f"{p:.3f}"]
    lines.append(f"{label} & " + " & ".join(cells) + r" \\")
header = (r" & \multicolumn{3}{c}{$R_{WML,t}$} & \multicolumn{3}{c}{Crash indicator} \\"
          "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"
          "\n" r"Predictor & $R^2_{OOS}$ (\%) & CW $t$ & $p$ & $R^2_{OOS}$ (\%) & CW $t$ & $p$ \\")
write_table("\n".join(lines), TABLES / "table5.tex", "lcccccc", header)


# Figure 2: cumulative squared-error difference against the historical mean

fig, ax = plt.subplots(figsize=(7.5, 3.4))
dates = oos_months.to_timestamp()
for label, color in zip(FIG_MODELS, COLORS):
    ax.plot(dates, cum[label], color=color, lw=1.4, label=label)
ax.axhline(0, color="black", lw=0.6)
ax.set_ylabel("Cumulative SSE difference (\\%$^2$)")
ax.grid(axis="y", color="#ececec", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.margins(x=0)
fig.tight_layout()
fig.savefig(FIGURES / "figure2.pdf")


# Checks

print(f"OOS months: {len(oos_months)} ({oos_months[0]} to {oos_months[-1]})")
for (y, label), (r2, t, p) in results.items():
    print(f"  {y:5s} {label:35s} R2_OOS={100 * r2:6.2f}%  CW t={t:5.2f}  p={p:.3f}")

# Checks quoted in the report
oos = data.loc[OOS_START:]
print(f"OOS bear months: {int(oos['bear'].sum())}, crash months: {int(oos['crash'].sum())}")
print("R2_OOS without 2020-04:")
for y in ["wml", "crash"]:
    for label, xvars in MODELS.items():
        f = forecasts(y, xvars).drop(pd.Period("2020-04", "M"))
        print(f"  {y:5s} {label:35s} {100 * evaluate(f)[0]:6.2f}%")
