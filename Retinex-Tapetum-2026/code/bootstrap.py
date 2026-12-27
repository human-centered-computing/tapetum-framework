"""Fetch the model source tree from an immutable GitHub revision."""
# START — Changed by Murat Delen
# Title: Verified Code directory loader
# Description: Keep Colab as a launcher; pin and verify every fetched code file.
import hashlib,json,re,urllib.request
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
    print('Verified GitHub Code:',revision,'files:',len(files),flush=True)
    return dest
# END — Changed by Murat Delen
