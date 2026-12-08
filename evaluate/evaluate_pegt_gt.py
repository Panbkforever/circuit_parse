"""Compatibility entry point for the audited frozen-run PEGT evaluator v4."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("evaluate_pegt_connectivity_v4.py")), run_name="__main__")
