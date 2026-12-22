"""Run the complete analysis pipeline from the project root.

Usage:
    python code/run_all.py

Scripts are executed in dependency order. The manuscript comparison is run last.
"""
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

SCRIPTS = [
    "01_reduction_models.py",
    "02_composition_analysis.py",
    "03_ce5_allocation.py",
    "04_hierarchy_figure.py",
    "06_independent_protocol.py",
    "07_stoichiometric_analysis.py",
    "08_measurement_discrepancy.py",
    "09_reactor_effect_analysis.py",
    "10_physical_model.py",
    "11_protocol_condition_analysis.py",
    "12_domain_analysis.py",
    "13_uncertainty_analysis.py",
    "14_engineering_analysis.py",
    "05_check_against_manuscript.py",
]

start = time.time()
for script in SCRIPTS:
    script_path = CODE / script
    print(f"\n=== {script} ===", flush=True)
    runpy.run_path(str(script_path), run_name="__main__")

print("\nAnalysis pipeline completed.", flush=True)
print(f"Tables:  {ROOT / 'outputs' / 'tables'}", flush=True)
print(f"Figures: {ROOT / 'outputs' / 'figures'}", flush=True)
print(f"Elapsed: {time.time() - start:.1f} s", flush=True)
