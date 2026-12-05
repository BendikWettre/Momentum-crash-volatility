"""Runs the full pipeline, from raw data to all tables and figures."""
import subprocess
import sys
from pathlib import Path

SCRIPTS = ["01_build_data.py", "02_decomposition.py", "03_predictive.py",
           "04_oos.py", "05_robustness.py", "06_post2013.py"]

src = Path(__file__).resolve().parent / "src"
for script in SCRIPTS:
    print(f"\n=== {script}")
    subprocess.run([sys.executable, str(src / script)], check=True, cwd=src.parent)
