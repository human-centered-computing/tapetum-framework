# @title GitHub — İlk Kurulum
# START — Changed by Murat Delen
# Title: Immutable GitHub Code loader
# Description: Colab only downloads and verifies source, then opens the chosen panel.
from pathlib import Path
import hashlib, urllib.request, importlib.util
_revision='3f7024d6ad68cad38b65782f06a1c4fcc7ccce47'
_url='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'+_revision+'/Retinex-Tapetum-2026/code/bootstrap.py'
_data=urllib.request.urlopen(_url,timeout=60).read()
if hashlib.sha256(_data).hexdigest()!='195f4ce5d94285a0e5d6d05f086ef7565e41931a5d09ff9ac50a3b3026d54a00':raise ValueError('Bootstrap SHA mismatch')
_path=Path('/content/Retinex-Tapetum-2026/code/bootstrap.py');_path.parent.mkdir(parents=True,exist_ok=True);_path.write_bytes(_data)
_spec=importlib.util.spec_from_file_location('retinex_code_bootstrap',_path);_bootstrap=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_bootstrap)
_code=_bootstrap.load(_revision,'8c03614208b7128db10f5ab6f8b3037e05d5ada77c8ba992f295d0df61570f3b')

print('Project directories ready:',_code.parent)

import sys
if str(_code) not in sys.path:sys.path.insert(0,str(_code))
import project_standards as _standards
_standards.show(globals().get('DATASETS',{}))

print('Code Development Standard (read-only):')
print((_code.parent/'application'/'comparison_standard.json').read_text())
