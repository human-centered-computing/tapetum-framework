"""Independent 1C Refinement entry point; shared verified Wiener workflow."""
# START — Changed by Murat Delen
from pathlib import Path
import importlib.util
_spec=importlib.util.spec_from_file_location('retinex_1c_refinement_shared',Path(__file__).resolve().parents[1]/'RetinexNet-3C-Refinement'/'colab_runner.py')
_shared=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_shared)
_shared.MODEL='RetinexNet-Refinement'
_shared.BASE_MODEL='RetinexNet'
_shared.FROZEN_CHANNELS=1
# The evaluator CLI must execute this wrapper, not the default 3C entry point.
# The configured implementation remains entirely separate from the 3C module.
def __getattr__(name):
    return getattr(_shared,name)
if __name__=='__main__':_shared.main()
# END — Changed by Murat Delen
