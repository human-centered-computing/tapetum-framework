# @title 5.1.2. RetinexNet-3C-Refinement — Eğitim ve Test
# START — Changed by Murat Delen
# Title: Immutable GitHub Code loader
# Description: Colab only downloads and verifies source, then opens the chosen panel.
from pathlib import Path
import hashlib, urllib.request, importlib.util
_revision='fe60bbf4861f465e8021e20097e57371e2462efa'
_url='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'+_revision+'/Retinex-Tapetum-2026/code/bootstrap.py'
_data=urllib.request.urlopen(_url,timeout=60).read()
if hashlib.sha256(_data).hexdigest()!='111724fa928e28150491752f59f3b476d7e555a56e4655d822f158b1b6dbc4ad':raise ValueError('Bootstrap SHA mismatch')
_path=Path('/content/Retinex-Tapetum-2026/code/bootstrap.py');_path.parent.mkdir(parents=True,exist_ok=True);_path.write_bytes(_data)
_spec=importlib.util.spec_from_file_location('retinex_code_bootstrap',_path);_bootstrap=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_bootstrap)
_code=_bootstrap.load(_revision,'2c03a5a3643d9b2c68d71b211f373c46a033cb25ea625c2b55d436d5c40c3e1c')
_ui_spec=importlib.util.spec_from_file_location('retinex_refinement_ui',_code/'RetinexNet-3C-Refinement/colab_ui.py')
_ui=importlib.util.module_from_spec(_ui_spec);_ui_spec.loader.exec_module(_ui)
_ui.show(globals().get('DATASETS',{}))
# END — Changed by Murat Delen
