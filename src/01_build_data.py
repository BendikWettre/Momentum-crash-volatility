"""
Builds the monthly data set used in the project and saves it to
processed/monthly.csv.

Momentum returns come from two sources:
  - Daniel-Moskowitz (DM) portfolios, 1927:01-2016:12: total-return,
    industry and within-industry ("residual") momentum, all-firm breakpoints.
  - Ken French's 10 prior-return portfolios (NYSE breakpoints), 1927:01 to
    the latest month available. This is the only series that covers the
    period after 2016.

Variables dated t but known only at the end of month t (lagged in the
analysis scripts):
  - rv: realized market variance in month t, the mean squared daily total
    market return, annualized (x 252)
  - vix2: squared VIX at the last trading day of month t, in annualized
    decimal variance, so it is a forecast of the variance over month t+1

State variables already measured at the end of month t-1 (as in Daniel and
Moskowitz, 2016):
  - bear: cumulative market return over months t-24..t-1 is negative
  - mkt_var: annualized variance of daily Mkt-RF over the last 126 days
  - panic: bear * mkt_var, scaled by the mean of mkt_var in bear months
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
PROCESSED = ROOT / "processed"

DM_FILES = {"tot": "m_m_pt_tot.txt", "ind": "m_m_pt_ind.txt", "res": "m_m_pt_res.txt"}
FRENCH_MOM_FILE = RAW / "french" / "10_Portfolios_Prior_12_2.csv"
FRENCH_FF3_MONTHLY = RAW / "french" / "F-F_Research_Data_Factors.csv"
FRENCH_FF3_DAILY = RAW / "french" / "F-F_Research_Data_Factors_daily.csv"
VIX_FILE = RAW / "vix_fred.csv"

SAMPLE_START = "1927-01"
BEAR_WINDOW = 24       # months
VAR_WINDOW = 126       # trading days (about six months)
DAYS_PER_YEAR = 252


def read_dm_wml(path):
    """Monthly WML (decile 10 minus decile 1) from a DM portfolio file."""
    long = pd.read_csv(path, sep=r"\s+", header=None,
                       names=["date", "decile", "ret", "me", "n"])
    wide = long.pivot(index="date", columns="decile", values="ret")
    wide.index = pd.to_datetime(wide.index.astype(str), format="%Y%m%d").to_period("M")
    return wide[10] - wide[1]


def read_french_block(path, date_len):
    """First data block of a Ken French CSV file, in decimals.

    The files start with a few lines of text, then a header line starting
    with a comma, then rows whose first field is a date with date_len digits.
    The block ends at the first line that does not start with such a date.
    """
    with open(path) as f:
        lines = f.read().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(","))
    rows = []
    for line in lines[header + 1:]:
        fields = [x.strip() for x in line.split(",")]
        if not (len(fields[0]) == date_len and fields[0].isdigit()):
            break
        rows.append(fields)
    columns = [c.strip() for c in lines[header].split(",")[1:]]
    data = pd.DataFrame([r[1:] for r in rows], columns=columns,
                        index=[r[0] for r in rows]).astype(float)
    if (data <= -99.99).any().any():
        raise ValueError(f"Missing values in {path.name}")
    return data / 100


# Momentum returns

mom = read_french_block(FRENCH_MOM_FILE, date_len=6)  # value-weighted block
mom.index = pd.PeriodIndex(mom.index, freq="M")

# concat keeps all months, so the French series runs past the end of DM
wml = pd.concat({f"wml_{k}": read_dm_wml(RAW / "dm" / f) for k, f in DM_FILES.items()}
                | {"wml_ff": mom["Hi PRIOR"] - mom["Lo PRIOR"]}, axis=1)


# Market return and bear indicator

ff_m = read_french_block(FRENCH_FF3_MONTHLY, date_len=6)
ff_m.index = pd.PeriodIndex(ff_m.index, freq="M")
ff_m = ff_m.rename(columns={"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RF": "rf"})
ff_m["mkt"] = ff_m["mkt_rf"] + ff_m["rf"]

# French starts in 1926-07, so early 1927 windows use the shorter history,
# as in the replication.
log_mkt = np.log1p(ff_m["mkt"])
ff_m["mkt_24m"] = np.expm1(log_mkt.rolling(BEAR_WINDOW, min_periods=1).sum().shift(1))
ff_m["bear"] = (ff_m["mkt_24m"] < 0).astype(int)
ff_m["up"] = (ff_m["mkt_rf"] > 0).astype(int)


# Realized market variance from daily data

ff_d = read_french_block(FRENCH_FF3_DAILY, date_len=8)
ff_d.index = pd.to_datetime(ff_d.index, format="%Y%m%d")

month_d = ff_d.index.to_period("M")

# DM's 126-day variance at the end of month t-1
var_daily = ff_d["Mkt-RF"].rolling(VAR_WINDOW).var() * DAYS_PER_YEAR
ff_m["mkt_var"] = var_daily.groupby(month_d).last().shift(1)

# Monthly realized variance of the total market return, known at the end of t
mkt_d = ff_d["Mkt-RF"] + ff_d["RF"]
# Mean squared daily return times 252, so short months (e.g. 2001-09 with 15
# trading days) are not understated relative to the annualized VIX^2
ff_m["rv"] = (mkt_d ** 2).groupby(month_d).mean() * DAYS_PER_YEAR


# VIX (FRED VIXCLS), last available close in month t

vix = pd.read_csv(VIX_FILE, parse_dates=["observation_date"], index_col=0)["VIXCLS"]
vix = vix.dropna()
ff_m["vix2"] = (vix.groupby(vix.index.to_period("M")).last() / 100) ** 2


# Combine

monthly = ff_m.join(wml, how="left").loc[SAMPLE_START:wml["wml_ff"].index[-1]]
v_bar_b = monthly.loc[monthly["bear"] == 1, "mkt_var"].mean()
monthly["panic"] = monthly["bear"] * monthly["mkt_var"] / v_bar_b


# Checks

def pct(x):
    return f"{100 * x:.2f}"

dm_period = monthly.loc[:"2016-12"]
print(f"Months: {len(monthly)} ({monthly.index[0]} to {monthly.index[-1]})")
print(f"DM months: {monthly['wml_tot'].notna().sum()}, VIX months: {monthly['vix2'].notna().sum()}")
print(f"Bear months, 1927:01-2013:03 / 2013:04-end: "
      f"{monthly.loc[:'2013-03', 'bear'].sum()} / {monthly.loc['2013-04':, 'bear'].sum()}"
      "  [183 in the paper]")
print("WML mean / sd, % p.a., 1927-2016:")
for c in ["wml_tot", "wml_ind", "wml_res", "wml_ff"]:
    print(f"  {c}: {pct(dm_period[c].mean() * 12)} / {pct(dm_period[c].std() * 12**0.5)}")
print("Correlation with DM total WML, 1927-2016:")
print(dm_period[["wml_tot", "wml_ind", "wml_res", "wml_ff"]].corr()["wml_tot"].round(3).to_string())
print(f"Mean rv / vix2, 1990-: {monthly.loc['1990':, 'rv'].mean():.4f} / "
      f"{monthly['vix2'].mean():.4f}  (vix2 > rv: variance risk premium)")
print(f"Crash months (French WML < -10%), 1990-: {(monthly.loc['1990':, 'wml_ff'] < -0.10).sum()}")

PROCESSED.mkdir(exist_ok=True)
monthly.to_csv(PROCESSED / "monthly.csv", index_label="month")
