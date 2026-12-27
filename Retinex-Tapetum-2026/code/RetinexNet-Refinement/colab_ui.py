"""Original RetinexNet Refinement panel, sharing controls and metric conventions."""
# START — Changed by Murat Delen
from pathlib import Path
import importlib.util
def _load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def show(catalog=None):
    here=Path(__file__).resolve().parent
    runner=_load('retinex_1c_refinement_runner',here/'colab_runner.py')
    shared=_load('retinex_refinement_shared_ui',here.parent/'RetinexNet-3C-Refinement'/'colab_ui.py')
    shared.show(catalog,runner=runner)
# END — Changed by Murat Delen
