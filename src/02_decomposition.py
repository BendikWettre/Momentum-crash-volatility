"""
Decomposes VIX^2 into expected variance (the quantity of risk) and the
variance risk premium (the price of risk):

    VIX^2_{t-1} = E_{t-1}[RV_t] + VRP_{t-1},

with E_{t-1}[RV_t] from a HAR model of monthly realized variance.

Two versions:
  - full-sample: HAR estimated once on all months from 1928:01, the first step
    of the two-step estimator used in 03_predictive.py. The long history pins
    down the HAR far better than the 1990-2026 VIX sample alone.
  - real-time: HAR re-estimated each month on all earlier data from 1928:01
    (at least MIN_TRAIN months), so no future data enter erv. Used as a
    robustness check and for the out-of-sample tests.

Outputs: processed/decomposition.csv, output/tables/table1.tex,
output/figures/figure1.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FIGURES, HAR_X, PROCESSED, SAMPLE_START, TABLES, add_const,
                    decompose, decompose_real_time, load_rows, nw_cov, ols, write_table)

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#d9d9d9"


def ar1(x):
    """First-order autocorrelation."""
    return x.autocorr(lag=1)


def har_table(d):
    """HAR coefficients, Newey-West t-statistics, R^2 and N."""
    X = add_const(d[HAR_X])
    y = d["rv"].to_numpy(float)
    b, e = ols(y, X)
    t = b / np.sqrt(np.diag(nw_cov(X, e)))
    r2 = 1 - e.var() / y.var()
    return b, t, r2, len(d)


rows_all = load_rows()
har_rows = rows_all.dropna(subset=["rv"] + HAR_X)          # 1928:01 onward

dec_full, b_har = decompose(har_rows)
sample_months = dec_full.loc[SAMPLE_START:].dropna(subset=["wml", "vix2"]).index
dec_full["erv_rt"] = decompose_real_time(rows_all, sample_months)
dec_full["vrp_rt"] = dec_full["vix2"] - dec_full["erv_rt"]
dec_full.to_csv(PROCESSED / "decomposition.csv", index_label="month")

dec = dec_full.loc[sample_months]          # regression sample, 1990:02 onward
sample = dec


# Table 1, Panel A: summary statistics over the regression sample

panel_a = [("WML (\\% per month)", dec["wml"]),
           ("Crash indicator", dec["crash"]),
           ("$RV_t$", dec["rv"]),
           ("$VIX^2_{t-1}$", dec["vix2"]),
           ("$ERV_{t-1}$", dec["erv"]),
           ("$VRP_{t-1}$", dec["vrp"]),
           ("$ERV_{t-1}$, real time", dec["erv_rt"]),
           ("$VRP_{t-1}$, real time", dec["vrp_rt"])]

lines = []
for label, x in panel_a:
    digits = 2 if label.startswith(("WML", "Crash")) else 3
    vals = [x.mean(), x.std(), x.min(), x.max()]
    lines.append(f"{label} & " + " & ".join(f"{v:.{digits}f}" for v in vals)
                 + f" & {ar1(x):.2f} \\\\")

corr_is = dec[["erv", "vrp"]].corr().iloc[0, 1]
corr_rt = dec[["erv_rt", "vrp_rt"]].corr().iloc[0, 1]


# Table 1, Panel B: HAR estimates

har_full = har_table(har_rows)
har_sample = har_table(sample)

lines.append(r"\midrule")
lines.append(r"\multicolumn{6}{l}{\textit{Panel B: HAR model, $RV_t = c + "
             r"\phi_1 RV_{t-1} + \phi_3 RV^{(3)}_{t-1} + \phi_{12} RV^{(12)}_{t-1} + u_t$}} \\")
lines.append(r" & $c$ & $\phi_1$ & $\phi_3$ & $\phi_{12}$ & $R^2$ \\")
for label, (b, t, r2, n) in [(f"1928--2026 ($N={har_full[3]}$)", har_full),
                             (f"1990--2026 ($N={har_sample[3]}$)", har_sample)]:
    lines.append(f"{label} & " + " & ".join(f"{v:.3f}" for v in b) + f" & {r2:.2f} \\\\")
    lines.append(" & " + " & ".join(f"({v:.2f})" for v in t) + " & \\\\")

header = (r"\multicolumn{6}{l}{\textit{Panel A: Summary statistics, "
          f"{sample.index[0].strftime('%Y:%m')}--{sample.index[-1].strftime('%Y:%m')} ($N={len(sample)}$)}}}} \\\\\n"
          r" & Mean & SD & Min & Max & AR(1) \\")
write_table("\n".join(lines), TABLES / "table1.tex", "lccccc", header)


# Figure 1: expected variance and VRP with crash months shaded

fig, ax = plt.subplots(figsize=(7.5, 3.4))
dates = dec.index.to_timestamp()
for d in dates[dec["crash"] == 1]:
    ax.axvspan(d, d + pd.offsets.MonthEnd(1), color=GREY, lw=0, zorder=0)
ax.plot(dates, dec["erv"], color=BLUE, lw=1.4, label="Expected variance $ERV_{t-1}$")
ax.plot(dates, dec["vrp"], color=ORANGE, lw=1.4, label="Variance risk premium $VRP_{t-1}$")
ax.axhline(0, color="black", lw=0.6)
ax.set_ylabel("Annualized variance")
ax.grid(axis="y", color="#ececec", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.fill_between([], [], color=GREY, label="Crash month (WML $< -10\\%$)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.margins(x=0)
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "figure1.pdf")


# Checks

print(f"Sample: {sample.index[0]} to {sample.index[-1]}, N = {len(sample)}")
print(f"HAR, first step {har_rows.index[0]}-2026: {np.round(b_har, 3)}")
print(f"corr(ERV, VRP): in-sample {corr_is:.3f}, real time {corr_rt:.3f}")
print(f"Mean VRP: {dec['vrp'].mean():.4f} (positive, as in Bollerslev et al., 2009)")
print(f"Months with negative VRP: {(dec['vrp'] < 0).sum()}")
print(f"Real-time ERV missing: {dec['erv_rt'].isna().sum()}")
