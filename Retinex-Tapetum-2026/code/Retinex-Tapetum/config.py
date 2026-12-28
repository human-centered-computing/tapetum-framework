"""Compatibility import for the canonical config/config.py."""
from pathlib import Path
import runpy
_source=Path(__file__).resolve().parent/'config'/'config.py'
globals().update({k:v for k,v in runpy.run_path(str(_source)).items() if not k.startswith('__')})
