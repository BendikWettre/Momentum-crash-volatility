"""
Predictive regressions of momentum returns on the quantity and the price of
risk, and the measurement-error decomposition of the VIX^2 coefficient.

Table 2: WML_t (Panel A) and the crash indicator 1{WML_t < -10%} (Panel B,
linear probability model) on lagged predictors, 1990:02 onward, in
annualized variance units. Newey-West t-statistics and percentile circular block bootstrap p-values, where the
bootstrap re-estimates the HAR in each draw (erv is a generated regressor).

Table 3: since VIX^2 = ERV + VRP, the OLS slope on VIX^2 alone is exactly
    b_VIX = lambda * b_ERV + (1 - lambda) * b_VRP,
    lambda = Cov(ERV, VIX^2) / Var(VIX^2),
where b_ERV and b_VRP come from the joint regression. If the VRP carries no
information about WML (b_VRP = 0), VIX^2 is ERV measured with error and
b_VIX = lambda * b_ERV: attenuation. Tested with H0: b_VRP = 0 and
H0: b_ERV = b_VRP (VIX^2 is a sufficient statistic).

Outputs: output/tables/table2.tex, output/tables/table3.tex,
processed/bootstrap_main.csv
"""
import numpy as np
import pandas as pd

from common import PROCESSED, TABLES, bootstrap, fmt_p, regress, write_table

N_BOOT = 1999
BLOCK = 12

dec = pd.read_csv(PROCESSED / "decomposition.csv", index_col="month")
rows = dec.drop(columns=["erv", "vrp"])   # rebuilt inside decompose()
ins = dec.dropna(subset=["vix2"])         # regression sample, 1990:02 onward

COLUMNS = {                       # column -> regressors
    "(1)": ["mkt_var"],
    "(2)": ["vix2"],
    "(3)": ["erv"],
    "(4)": ["vrp"],
    "(5)": ["erv", "vrp"],
    "(6)": ["erv", "vrp", "bear", "panic"],
}
DIFF = {"erv-vrp": np.array([0, 1, -1])}   # b_ERV - b_VRP in column (5)

specs = {}
for y in ["wml", "crash"]:
    for col, xvars in COLUMNS.items():
        specs[(y, col)] = (y, xvars, DIFF if col == "(5)" else {}, False)
    # real-time decomposition for Table 3 (erv_rt is held fixed in the bootstrap)
    specs[(y, "rt")] = (y, ["erv_rt", "vrp_rt"], DIFF, False)

res = bootstrap(rows, specs, n_boot=N_BOOT, block=BLOCK)
pd.concat(res, names=["y", "col", "term"]).to_csv(PROCESSED / "bootstrap_main.csv")


# Table 2

LABELS = {"mkt_var": r"$\sigma^2_{m,t-1}$ (126-day)", "vix2": r"$VIX^2_{t-1}$",
          "erv": r"$ERV_{t-1}$", "vrp": r"$VRP_{t-1}$",
          "bear": r"$I_{B,t-1}$", "panic": r"$I_{B,t-1}\sigma^2_{m,t-1}/\bar v_B$"}


def panel(y, digits):
    lines = []
    for var, label in LABELS.items():
        est, tst, pb = [], [], []
        for col in COLUMNS:
            r = res[(y, col)]
            if var in r.index:
                est.append(f"{r.loc[var, 'est']:.{digits}f}")
                tst.append(f"({r.loc[var, 't_nw']:.2f})")
                pb.append(f"[{fmt_p(r.loc[var, 'p_boot'])}]")
            else:
                est.append(""); tst.append(""); pb.append("")
        lines += [f"{label} & " + " & ".join(est) + r" \\",
                  " & " + " & ".join(tst) + r" \\",
                  " & " + " & ".join(pb) + r" \\[2pt]"]
    r2 = [regress(ins, y, COLUMNS[c])["r2"] for c in COLUMNS]
    lines.append(r"$R^2$ & " + " & ".join(f"{v:.3f}" for v in r2) + r" \\")
    return lines


body = ([r"\multicolumn{7}{l}{\textit{Panel A: $R_{WML,t}$ (\% per month)}} \\"]
        + panel("wml", 1)
        + [r"\midrule",
           r"\multicolumn{7}{l}{\textit{Panel B: Crash indicator "
           r"$\mathbf{1}\{R_{WML,t} < -10\%\}$}} \\"]
        + panel("crash", 2)
        + [r"\midrule", f"$N$ & " + " & ".join(str(regress(ins, "wml", COLUMNS[c])["n"]) for c in COLUMNS) + r" \\"])
write_table("\n".join(body), TABLES / "table2.tex", "l" + "c" * 6,
            " & " + " & ".join(COLUMNS) + r" \\")


# Table 3: measurement-error decomposition

def me_column(y, erv, vrp, joint_key):
    lam = dec[[erv, "vix2"]].cov().iloc[0, 1] / dec["vix2"].var()
    b_vix = res[(y, "(2)")].loc["vix2", "est"]
    r = res[(y, joint_key)]
    b_e, b_r = r.loc[erv, "est"], r.loc[vrp, "est"]
    return {
        "lam": lam,
        "share": dec[vrp].var() / dec["vix2"].var(),
        "corr": dec[[erv, vrp]].corr().iloc[0, 1],
        "b_vix": b_vix, "b_e": b_e, "b_r": b_r,
        "implied": lam * b_e + (1 - lam) * b_r,
        "ratio": b_vix / b_e,
        "p_r": r.loc[vrp, "p_boot"], "t_r": r.loc[vrp, "t_nw"],
        "p_d": r.loc["erv-vrp", "p_boot"], "t_d": r.loc["erv-vrp", "t_nw"],
    }


cols = {(y, k): me_column(y, *args)
        for y in ["wml", "crash"]
        for k, args in [("is", ("erv", "vrp", "(5)")), ("rt", ("erv_rt", "vrp_rt", "rt"))]}

ROWS3 = [
    ("lam", r"$\lambda = \mathrm{Cov}(ERV, VIX^2)/\mathrm{Var}(VIX^2)$", 3),
    ("share", r"$\mathrm{Var}(VRP)/\mathrm{Var}(VIX^2)$", 3),
    ("corr", r"$\mathrm{Corr}(ERV, VRP)$", 3),
    ("b_vix", r"$\hat b_{VIX}$ (VIX$^2$ alone)", None),
    ("b_e", r"$\hat b_{ERV}$ (joint)", None),
    ("b_r", r"$\hat b_{VRP}$ (joint)", None),
    ("implied", r"$\hat\lambda \hat b_{ERV} + (1-\hat\lambda)\hat b_{VRP}$", None),
    ("ratio", r"$\hat b_{VIX}/\hat b_{ERV}$", 3),
]
lines = []
for key, label, digits in ROWS3:
    vals = []
    for c in cols:
        d = digits if digits else (1 if c[0] == "wml" else 2)
        vals.append(f"{cols[c][key]:.{d}f}")
    lines.append(f"{label} & " + " & ".join(vals) + r" \\")
lines.append(r"\midrule")
lines.append(r"$H_0$: $b_{VRP} = 0$, NW $t$ [bootstrap $p$] & "
             + " & ".join(f"{cols[c]['t_r']:.2f} [{fmt_p(cols[c]['p_r'])}]" for c in cols) + r" \\")
lines.append(r"$H_0$: $b_{ERV} = b_{VRP}$, NW $t$ [bootstrap $p$] & "
             + " & ".join(f"{cols[c]['t_d']:.2f} [{fmt_p(cols[c]['p_d'])}]" for c in cols) + r" \\")
header = (r" & \multicolumn{2}{c}{$R_{WML,t}$} & \multicolumn{2}{c}{Crash indicator} \\"
          "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
          "\n" r" & In-sample & Real-time & In-sample & Real-time \\")
write_table("\n".join(lines), TABLES / "table3.tex", "lcccc", header)


# Checks

for y in ["wml", "crash"]:
    print(y.upper())
    for col in COLUMNS:
        r = res[(y, col)]
        print(f"  {col}: " + ", ".join(
            f"{v}={r.loc[v, 'est']:.3f} (t={r.loc[v, 't_nw']:.2f}, p*={r.loc[v, 'p_boot']:.3f})"
            for v in COLUMNS[col]))
    r = res[(y, "(5)")]
    print("  (5) bootstrap se / 95% CI / basic p / pct-t p:")
    for v in ["erv", "vrp"]:
        print(f"    {v}: {r.loc[v, 'se_boot']:.3f} [{r.loc[v, 'ci_lo']:.3f}, {r.loc[v, 'ci_hi']:.3f}]"
              f" {r.loc[v, 'p_basic']:.3f} {r.loc[v, 'p_pct_t']:.3f}")
    for k in ["is", "rt"]:
        c = cols[(y, k)]
        print(f"  ME {k}: lambda={c['lam']:.3f}, ratio={c['ratio']:.3f}, "
              f"b_vix={c['b_vix']:.3f} vs implied={c['implied']:.3f}")

s = ins.loc[:, ["erv", "vrp", "vix2", "mkt_var", "panic"]]
print(f"SD in regression sample: erv {s['erv'].std():.4f}, vrp {s['vrp'].std():.4f}")
print(f"corr(ERV, panic) = {s['erv'].corr(s['panic']):.2f}, corr(ERV, VRP) = {s['erv'].corr(s['vrp']):.2f}")
fit = regress(ins, "crash", ["erv", "vrp"])["b"]
p_hat = fit["const"] + fit["erv"] * ins["erv"] + fit["vrp"] * ins["vrp"]
print(f"Fitted crash probabilities, column (5): {p_hat.min():.2f} to {p_hat.max():.2f}")
print(f"Draws used in column (6): {res[('wml', '(6)')]['n_draws'].iloc[0]} of {N_BOOT}")
