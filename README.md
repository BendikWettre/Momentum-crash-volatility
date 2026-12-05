# What in VIX Predicts Momentum Crashes?

Code for the STAT 5200 final project. The project asks whether momentum
crashes respond to the quantity of market risk (expected variance) or to its
price (the variance risk premium). VIX² is split into HAR-model expected
variance and the variance risk premium (VRP), and momentum returns are
regressed on both. Since VIX² = ERV + VRP, the slope on VIX² alone is a
weighted average of the two slopes. If the VRP carries no information, VIX²
is expected variance measured with error and its slope is attenuated.

The project builds on a replication of Daniel and Moskowitz (2016),
"Momentum crashes", *Journal of Financial Economics* 122(2), 221–247
([replication repository](https://github.com/BendikWettre/Replication-in-Python)).

## Output

| Script | Output | Content |
|---|---|---|
| `01_build_data.py` | `processed/monthly.csv` | Monthly momentum returns, market data, realized variance, VIX²; prints checks |
| `02_decomposition.py` | `table1.tex`, `figure1.pdf`, `processed/decomposition.csv` | HAR model, expected variance and VRP (full-sample and real-time) |
| `03_predictive.py` | `table2.tex`, `table3.tex` | Predictive regressions with block bootstrap; measurement-error decomposition |
| `04_oos.py` | `table5.tex`, `figure2.pdf` | Out-of-sample R² and Clark–West tests, 2013:04 onward |
| `05_robustness.py` | `table4.tex`, `tableA1.tex` | Comparison of bootstrap methods; robustness checks for the appendix |
| `06_post2013.py` | `table6.tex` | Crash months before and after 2013 |

Tables are written to `output/tables/` and figures to `output/figures/`.
`common.py` holds the shared functions (data loading, HAR, Newey–West,
circular block bootstrap).

## How to run

Requires Python 3.11 or later (developed with 3.14).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the six scripts in order. The bootstrap uses a fixed seed,
so results are reproducible. The full run takes a few minutes.

## Data

All data are free to download. They are not included in the repository;
place them in `raw/` as below. Files in `raw/` are never edited; all
cleaning happens in `01_build_data.py`.

```
raw/
  dm/m_m_pt_tot.txt, m_m_pt_ind.txt, m_m_pt_res.txt
  french/10_Portfolios_Prior_12_2.csv
  french/F-F_Research_Data_Factors.csv
  french/F-F_Research_Data_Factors_daily.csv
  vix_fred.csv
```

- **Daniel–Moskowitz momentum portfolios** (`raw/dm/`): archive
  `DM_data_2017_03.tar.gz` from Kent Daniel's
  [data page](http://www.kentdaniel.net/data.php), returns 1927:01–2016:12.
  Deciles sorted on returns from *t*−12 to *t*−2, all-firm breakpoints,
  value-weighted. Used as a robustness check.
- **Kenneth French data library**
  ([link](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)),
  current versions (here built from the 202609 CRSP database):
  *10 Portfolios Formed on Prior (12-2) Return* (monthly, value-weighted
  block; the main WML series, NYSE breakpoints), *Fama/French 3 Factors*
  (monthly) and *Fama/French 3 Factors [Daily]*.
- **VIX**: series `VIXCLS` from
  [FRED](https://fred.stlouisfed.org/series/VIXCLS), downloaded as CSV
  (daily, 1990-01-02 onward).

## Repository structure

```
raw/          original data files (not in the repository)
processed/    generated data (not in the repository)
src/          analysis scripts and shared functions
output/       tables (.tex) and figures (.pdf)
run_all.py    runs the full pipeline
```
