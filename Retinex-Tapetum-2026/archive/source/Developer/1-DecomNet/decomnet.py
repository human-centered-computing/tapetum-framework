"""Stage 1: frozen DecomNet; strict weights and lossless output."""
import sys
from pathlib import Path
import torch
from tensor_io import read_image, write_stage, digest, code_identity
SOURCE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE))

def load_torch_checkpoint(path,device='cpu'):
    from model_signed import create_model
    state=torch.load(path,map_location='cpu',weights_only=True)
    # Explicit architecture metadata; do not infer or silently replace weights.
    cfg=state.get('config',state.get('settings',{}))
    if not isinstance(cfg,dict):cfg={}
    settings=state.get('experiment_settings',{})
    if isinstance(settings,dict):cfg={**settings,**cfg}
    if not {'variant','base','lambda_max'}<=cfg.keys():
        raise ValueError('Checkpoint lacks variant/base/lambda_max. Use explicit model override.')
    net=create_model(cfg['variant'],int(cfg['base']),float(cfg['lambda_max']))
    net.load_state_dict(state['model'],strict=True)
    return net.eval().to(device)

def load_model(path,variant,base,lambda_max,device='cpu'):
    from model_signed import create_model
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=create_model(variant,base,lambda_max)
    net.load_state_dict(state.get('model',state),strict=True)
    return net.eval().to(device)

def run(low, model, folder, *, sample, weight_id, backend='pytorch', source_id=None):
    with torch.inference_mode():
        R,L=model(low)
    if R.shape!=low.shape or L.shape!=low.shape:raise ValueError('Developer 3C requires RGB R and RGB L.')
    return write_stage(folder,{'low':low,'R':R,'L':L,'recon_low':R*L},stage='decomnet',sample=sample,
            provenance={'checkpoint':weight_id,'backend':backend,'source':source_id,'code':code_identity(__file__)})

def tf3c_checkpoint(prefix,device='cpu'):
    """Read native TF checkpoint, map exact HWIO kernels to existing 3C PyTorch graph.
    Conversion is inference-only and never modifies weights on disk.
    """
    import tensorflow as tf
    from model_decomnet_rgb import RetinexNetRGBDecom
    import numpy as np
    from tensor_io import as_tensor
    reader=tf.train.load_checkpoint(str(prefix))
    net=RetinexNetRGBDecom(3)
    layers=[('shallow','shallow_feature_extraction')]+[(f'features.{i}.0',f'activated_layer_{i}') for i in range(5)]+[('projection','recon_layer')]
    state={}
    for pt,tfname in layers:
        k=reader.get_tensor('DecomNet/'+tfname+'/kernel')
        b=reader.get_tensor('DecomNet/'+tfname+'/bias')
        state[pt+'.weight']=as_tensor(np.asarray(k.transpose(3,2,0,1),dtype=np.float32))
        state[pt+'.bias']=as_tensor(np.asarray(b,dtype=np.float32))
    net.load_state_dict(state,strict=True)
    return net.eval().to(device)

def tf_checkpoint_id(prefix):
    files=sorted(Path(prefix).parent.glob(Path(prefix).name+'.*'))
    if not any(p.suffix=='.index' for p in files) or not any('.data-' in p.name for p in files):raise FileNotFoundError(prefix)
    return {p.name:digest(p) for p in files if p.is_file()}
