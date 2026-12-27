"""Fetch the model source tree from an immutable GitHub revision."""
# START — Changed by Murat Delen
# Title: Verified Code directory loader
# Description: Keep Colab as a launcher; pin and verify every fetched code file.
import hashlib,json,re,urllib.request,importlib,sys
from pathlib import Path
from urllib.parse import quote

REPO='https://raw.githubusercontent.com/human-centered-computing/tapetum-framework/'
def load(revision,manifest_sha,root='/content/Retinex-Tapetum-2026'):
    if not re.fullmatch('[a-f0-9]{40}',revision):raise ValueError('Use exact Git commit')
    base=REPO+revision+'/Retinex-Tapetum-2026/code/'
    def fetch(name):
        with urllib.request.urlopen(base+quote(name,safe='/'),timeout=60) as stream:return stream.read()
    data=fetch('manifest.json')
    if hashlib.sha256(data).hexdigest()!=manifest_sha:raise ValueError('Manifest SHA mismatch')
    files=json.loads(data)
    for folder in ('application','code','colab','datasets','models','tests','results','archive'):
        (Path(root)/folder).mkdir(parents=True,exist_ok=True)
    # Fixed development standard, intentionally separate from editable defaults.
    standard=Path(root)/'application'/'comparison_standard.json'
    standard_sha='d82419985c6bed6b0e3da9f5d7dd21a28031604719b4b2e98edd2eda6079a0ba'
    if not standard.is_file() or hashlib.sha256(standard.read_bytes()).hexdigest()!=standard_sha:
        with urllib.request.urlopen(REPO+revision+'/Retinex-Tapetum-2026/application/comparison_standard.json',timeout=60) as stream:payload=stream.read()
        if hashlib.sha256(payload).hexdigest()!=standard_sha:raise ValueError('Comparison standard SHA mismatch')
        tmp=standard.with_suffix('.json.partial');tmp.write_bytes(payload);tmp.replace(standard)
    dest=Path(root)/'code'
    for name,digest in files.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts or not re.fullmatch('[a-f0-9]{64}',digest):raise ValueError('Invalid manifest')
        target=dest/rel
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==digest:continue
        payload=fetch(name)
        if hashlib.sha256(payload).hexdigest()!=digest:raise ValueError('Source SHA mismatch: '+name)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            backup=target.with_name(target.name+'.previous-'+hashlib.sha256(target.read_bytes()).hexdigest()[:12])
            if not backup.exists():backup.write_bytes(target.read_bytes())
        tmp=target.with_suffix(target.suffix+'.partial');tmp.write_bytes(payload);tmp.replace(target)
    # Colab retains imported modules across cells. Refresh changed helpers,
    # so prior notebook cells cannot leave old routing or standards in memory.
    importlib.invalidate_caches()
    for helper in ('output_paths','project_standards'):
        mod=sys.modules.get(helper)
        expected_path=dest/(helper+'.py')
        if mod is None or not expected_path.is_file() or Path(getattr(mod,'__file__','')).resolve()!=expected_path.resolve():continue
        actual=hashlib.sha256(expected_path.read_bytes()).hexdigest()
        if getattr(mod,'_verified_source_sha',None)!=actual:
            callbacks=dict(getattr(mod,'_callbacks',{}))
            importlib.reload(mod)
            if helper=='project_standards':mod._callbacks.update(callbacks)
            mod._verified_source_sha=actual
    print('Verified GitHub Code:',revision,'files:',len(files),flush=True)
    return dest
# END — Changed by Murat Delen
