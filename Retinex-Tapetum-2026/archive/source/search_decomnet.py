"""Compatibility import for the canonical Search/1-DecomNet implementation."""
import importlib.util
import sys
from pathlib import Path
_path=Path(__file__).resolve().parent/"Search"/"1-DecomNet"/"search_decomnet.py"
_spec=importlib.util.spec_from_file_location("_retinex_decomnet_search",_path)
_module=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=_module
_spec.loader.exec_module(_module)
for _name in ("DecomSearchConfig","WEIGHT_KEYS","LOSS_KEYS","REFERENCE","ALL_WEIGHT_KEYS","ALL_LOSS_KEYS","PROFILES","profile_config","components","objective","validation","fit","search_decomnet","search_retinex_pair","export_validation_maps","comparison_contact_sheets"):
    globals()[_name]=getattr(_module,_name)
