"""
Robustness checks for the main result (Table 2, columns 2 and 5), reported
in the appendix (Table A1). Each row re-estimates

    WML_t = a + b_VIX VIX^2_{t-1} + e_t
    WML_t = a + b_ERV ERV_{t-1} + b_VRP VRP_{t-1} + e_t

with circular block bootstrap p-values (HAR re-estimated in each draw):

  1. Baseline (as in Table 2)
  2-3. Block length 6 and 24 months instead of 12
  4. Percentile-t and basic-bootstrap p-values instead of percentile p-values
  5. Daniel-Moskowitz WML (all-firm breakpoints), 1990:02-2016:12, and the
     French WML over the same period, to separate construction from sample
  6. Without the three most influential months (Cook's distance, column 5)
  7. Model-free split (Bollerslev et al., 2009): RV_{t-1} and VIX^2_{t-1} - RV_{t-1}
  8. HAR estimated on the 1990-2026 VIX sample only
  9. Three-month horizon: WML_t + WML_{t+1} + WML_{t+2}

Table 4 compares bootstrap p-values for b_ERV across methods: raw units as in
Table 2, raw units with the HAR coefficients held fixed, and predictors
standardized within each draw (slope per standard deviation).

Outputs: output/tables/tableA1.tex, output/tables/table4.tex
"""
import numpy as np
import pandas as pd

from common import (SAMPLE_START, TABLES, add_const, bootstrap, decompose, fmt_p,
                    load_rows, ols, write_table)

N_BOOT = 1999          # as in 03_predictive.py, so the baseline matches Table 2
INFLUENTIAL = 3

base_rows = load_rows().dropna(subset=["rv", "rv1", "rv3", "rv12"])


def specs_for(y="wml", erv="erv", vrp="vrp"):
    return {"vix": (y, ["vix2"], {}, False), "joint": (y, [erv, vrp], {}, False)}


def summarize(res, p_col="p_boot", erv="erv", vrp="vrp"):
    v, j = res["vix"], res["joint"]
    return [(v.loc["vix2", "est"], v.loc["vix2", p_col]),
            (j.loc[erv, "est"], j.loc[erv, p_col]),
            (j.loc[vrp, "est"], j.loc[vrp, p_col])]


def n_obs(rows, y="wml"):
    return int(rows.loc[SAMPLE_START:].dropna(subset=[y, "vix2"]).shape[0])


checks = {}

# 1-4: baseline, block lengths, percentile-t
res = bootstrap(base_rows, specs_for(), n_boot=N_BOOT)
checks["Baseline"] = (summarize(res), n_obs(base_rows))
checks[r"Percentile-$t$ $p$-values"] = (summarize(res, "p_pct_t"), n_obs(base_rows))
checks["Basic bootstrap $p$-values"] = (summarize(res, "p_basic"), n_obs(base_rows))
for block in [6, 24]:
    res_b = bootstrap(base_rows, specs_for(), n_boot=N_BOOT, block=block)
    checks[f"Block length {block}"] = (summarize(res_b), n_obs(base_rows))

# 5: Daniel-Moskowitz WML
dm_rows = load_rows("wml_tot").dropna(subset=["rv", "rv1", "rv3", "rv12"])
checks[r"DM WML, 1990:02--2016:12"] = (summarize(bootstrap(dm_rows, specs_for(), n_boot=N_BOOT)),
                                       n_obs(dm_rows))
ff16_rows = base_rows.copy()
ff16_rows.loc["2017-01":, "wml"] = np.nan
checks[r"French WML, 1990:02--2016:12"] = (
    summarize(bootstrap(ff16_rows, specs_for(), n_boot=N_BOOT)), n_obs(ff16_rows))

# 6: drop the most influential months (Cook's distance in column 5)
dec, _ = decompose(base_rows)
d = dec.loc[SAMPLE_START:].dropna(subset=["wml", "vix2"])
X = add_const(d[["erv", "vrp"]])
b, e = ols(d["wml"].to_numpy(float), X)
h = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
cooks = e ** 2 / (X.shape[1] * e.var(ddof=X.shape[1])) * h / (1 - h) ** 2
top = d.index[np.argsort(cooks)[::-1][:INFLUENTIAL]]
drop_rows = base_rows.copy()
drop_rows.loc[top, "wml"] = np.nan
label = "Without " + ", ".join(str(m) for m in sorted(top))
checks[label] = (summarize(bootstrap(drop_rows, specs_for(), n_boot=N_BOOT)), n_obs(drop_rows))

# 7: model-free split, no generated regressor
btz_rows = base_rows.assign(vrp_btz=base_rows["vix2"] - base_rows["rv1"])
res = bootstrap(btz_rows, specs_for(erv="rv1", vrp="vrp_btz"), n_boot=N_BOOT)
checks[r"$RV_{t-1}$ and $VIX^2_{t-1} - RV_{t-1}$"] = (
    summarize(res, erv="rv1", vrp="vrp_btz"), n_obs(btz_rows))

# 8: HAR estimated on the VIX sample only
short_rows = base_rows.loc[SAMPLE_START:]
checks["HAR estimated on 1990--2026 only"] = (
    summarize(bootstrap(short_rows, specs_for(), n_boot=N_BOOT)), n_obs(short_rows))

# 9: three-month horizon (overlapping; the block bootstrap keeps the overlap)
h3_rows = base_rows.assign(wml3=base_rows["wml"] + base_rows["wml"].shift(-1)
                           + base_rows["wml"].shift(-2))
checks[r"3-month horizon, $\sum_{k=0}^{2} R_{WML,t+k}$"] = (
    summarize(bootstrap(h3_rows, specs_for(y="wml3"), n_boot=N_BOOT)), n_obs(h3_rows, "wml3"))


# Table A1

lines = []
for label, (cells, n) in checks.items():
    lines.append(f"{label} & " + " & ".join(f"{b:.1f} [{fmt_p(p)}]" for b, p in cells)
                 + f" & {n} \\\\")
header = r" & $\hat b_{VIX}$ & $\hat b_{ERV}$ & $\hat b_{VRP}$ & $N$ \\"
write_table("\n".join(lines), TABLES / "tableA1.tex", "lcccc", header)

for label, (cells, n) in checks.items():
    print(f"{label:55s} " + "  ".join(f"{b:7.1f} [{p:.3f}]" for b, p in cells) + f"  N={n}")


# Table 4: p-values for b_ERV by bootstrap method

fixed_rows = base_rows.assign(erv_fix=dec["erv"], vrp_fix=dec["vrp"])
CASES = [("Raw units (Table 2)", "erv", "vrp", False),
         ("Raw units, HAR held fixed", "erv_fix", "vrp_fix", False),
         ("Per standard deviation", "erv", "vrp", True)]
specs = {(y, label): (y, [e, v], {}, std)
         for y in ["wml", "crash"] for label, e, v, std in CASES}
res = bootstrap(fixed_rows, specs, n_boot=N_BOOT)
P_COLS = ["p_boot", "p_basic", "p_pct_t"]
lines = []
for y, digits, title in [("wml", 2, r"Panel A: $R_{WML,t}$ (\% per month)"),
                         ("crash", 3, "Panel B: Crash indicator")]:
    if lines:
        lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\")
    for label, e, v, std in CASES:
        r = res[(y, label)].loc[e]
        lines.append(f"{label} & {r['est']:.{digits}f} & "
                     + " & ".join(fmt_p(r[p]) for p in P_COLS) + r" \\")
        print(f"{y:5s} {label:28s} est {r['est']:8.3f}  "
              + "  ".join(f"{p} {r[p]:.3f}" for p in P_COLS))
write_table("\n".join(lines), TABLES / "table4.tex", "lcccc",
            r" & $\hat b_{ERV}$ & Percentile & Basic & Percentile-$t$ \\")
