"""Canonical original RetinexNet panel."""
from pathlib import Path
import runpy

def show(catalog=None):
    return runpy.run_path(str(Path(__file__).with_name("standard_panel.py")))["show"](catalog)
