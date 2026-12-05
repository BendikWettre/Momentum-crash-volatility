"""
Momentum crashes before and after the Daniel-Moskowitz (2016) sample, which
ends in 2013:03. Descriptive only: counts of crash months inside and outside
bear markets (the DM indicator), with no tests.

The periods overlap (1990:02-2013:03 is part of 1928:01-2013:03). The shorter
one is included because the rest of the report starts in 1990:02.

Output: output/tables/table6.tex
"""
import pandas as pd

from common import OOS_START, SAMPLE_START, TABLES, decompose, load_rows, write_table

rows, _ = decompose(load_rows().dropna(subset=["rv", "rv1", "rv3", "rv12", "wml", "bear"]))
split = pd.Period(OOS_START, "M")

PERIODS = {
    "1928:01--2013:03": rows.loc[:split - 1],
    "1990:02--2013:03": rows.loc[SAMPLE_START:split - 1],
    "2013:04--2026:09": rows.loc[split:],
}

cols = []
for d in PERIODS.values():
    bear, calm = d[d["bear"] == 1], d[d["bear"] == 0]
    n_crash, n_in = int(d["crash"].sum()), int(bear["crash"].sum())
    cols.append([
        f"{len(d)}", f"{len(bear)}", f"{n_crash}",
        f"{n_in} ({100 * n_in / n_crash:.0f}\\%)",
        f"{100 * bear['crash'].mean():.1f}\\%",
        f"{100 * calm['crash'].mean():.1f}\\%",
        f"{d.loc[d['crash'] == 1, 'wml'].mean():.1f}",
    ])

LABELS = ["Months", "Bear-market months", "Crash months",
          "Crash months in bear markets (share)",
          "Crash rate in bear markets", "Crash rate outside bear markets",
          r"Mean WML in crash months (\%)"]
body = "\n".join(f"{label} & " + " & ".join(c[i] for c in cols) + r" \\"
                 for i, label in enumerate(LABELS))
write_table(body, TABLES / "table6.tex", "lccc", " & " + " & ".join(PERIODS) + r" \\")


# Checks quoted in the report

for period, c in zip(PERIODS, cols):
    print(period, dict(zip(LABELS, c)))
post = PERIODS["2013:04--2026:09"]
crash = post[post["crash"] == 1]
vix_med = rows.loc[SAMPLE_START:, "vix2"].median()
erv_med = PERIODS["1928:01--2013:03"]["erv"].median()
print(f"Post-2013 crash months with VIX below its 1990-2026 median "
      f"({100 * vix_med ** 0.5:.1f}): {(crash['vix2'] < vix_med).sum()} of {len(crash)}")
print(f"ERV above its 1928-2013 median: {(crash['erv'] > erv_med).sum()} of {len(crash)} crash months, "
      f"{100 * (post['erv'] > erv_med).mean():.0f}% of all post-2013 months")
