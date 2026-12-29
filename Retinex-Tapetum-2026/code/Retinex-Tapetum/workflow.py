"""Joint RetinexTapetum training and independent standard evaluation."""
import argparse,csv,hashlib,json,math,random,shutil,statistics,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from shared_refinement import SharedRefinement, CONTRACT, features as shared_features, objective as shared_objective
from model import RetinexTapetum,TapetumAttention,CNN64Refinement
from joint_losses import joint_objective,decomposition_objective,WEIGHTS,LOSS_PROTOCOL
from losses import charbonnier_loss,ssim_loss
from config import JOINT_DEFAULTS,load_profile,dataset_label
import evaluate_metrics as ev
from inference_controls import switches,subset_name,ablation_result_path,infer,bypass_notes,MAP_NAMES

HERE=Path(__file__).resolve().parent
MODEL=HERE.name
FULL=('psnr','ssim','lpips')
BLIND=('niqe','brisque','pi','loe')
NOISE=('reflectance-noise','illumination-noise','relit-noise','enhanced-noise')
OPTIONS=FULL+BLIND+NOISE+('performance','visual')
EVAL_PIN='c7cdef4a1ab0e470a675980b31d868dcb7a24aa6'
SOURCE_FILES=('model.py', 'joint_losses.py', 'losses.py', 'config.py', 'config/config.py', 'workflow.py', 'evaluate_metrics.py', 'refinement_experiment.py', 'shared_refinement.py', 'inference_controls.py')
# Explicit historical 25-channel training sources; accepted ONLY for inference.
# Resume remains the strict current architecture/loss/source protocol.
LEGACY_INFERENCE_SOURCES = [('ba204b9284a32ebb1c305c8f4aef59917b1861c2',
  'joint-rgb-tapetum-structure-v1',
  {'config.py': 'd34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
   'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae',
   'joint_losses.py': '0b770e3d88eb3e2c40d05d6f1c158d573d2402b7676e47439b5ae6542f76f4de',
   'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
   'model.py': '343219529acd82db7f091465ee75d3ff9cdf11480a0a1c09ee55f30492009651',
   'workflow.py': '2b75df4eeb30f0c0b4c88564a5cc14f3861b31f2f731c84886d4b4e7ac74a4e5'}),
 ('bd6b946c9a0eccbfca94407d0f4adc7b0693abd7',
  'joint-rgb-tapetum-structure-chroma1-v2',
  {'config.py': 'd34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
   'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae',
   'joint_losses.py': '95b120e4e33b03cafb5f9b1321c22a9f856afa12b09a626d3c9460056ad0daf0',
   'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
   'model.py': '343219529acd82db7f091465ee75d3ff9cdf11480a0a1c09ee55f30492009651',
   'workflow.py': '2b75df4eeb30f0c0b4c88564a5cc14f3861b31f2f731c84886d4b4e7ac74a4e5'}),
 ('3b78cc94c9b70dc0e6a92aff1583939190496c02',
  'joint-rgb-tapetum-structure-chroma1-v2',
  {'config.py': 'd34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
   'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae',
   'joint_losses.py': '95b120e4e33b03cafb5f9b1321c22a9f856afa12b09a626d3c9460056ad0daf0',
   'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
   'model.py': '343219529acd82db7f091465ee75d3ff9cdf11480a0a1c09ee55f30492009651',
   'workflow.py': 'c28a18b86765e7f4a92ef7e8bc459ed050d8aa3d41dc0890bce5fffd833b08bb'})]
HF26_SOURCE={'model.py':'5cec59852a5e8f3499b26dfdab2e6dd52dafd4c1f2f54dc645776e639a77eabf',
 'joint_losses.py':'abf4f61b2ae97cfe972c05bdb098f9b5314106372e1607ee568e50fc916165a2',
 'losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
 'config.py':'d34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
 'workflow.py':'27570d1118eef41888ac44f7edb4475890670eadac6ce53859b15fe186361683',
 'evaluate_metrics.py':'63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}
V7_SOURCE={'model.py':'a780c744dea3296b4fa4b22e4b1774075d859fe1c73a0cff89135e16b0c9822b',
 'joint_losses.py':'c62129e5aad4b7556ab19f04976eecce32580957950688576fb591e50df77903',
 'losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6',
 'config.py':'d34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
 'workflow.py':'03241738d6bdc40ad1b2377412e18ee71bd499f52d7494476ae2d313e358d184',
 'evaluate_metrics.py':'63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}
STAGED_LOSS_PROTOCOL=LOSS_PROTOCOL+'-staged-v1'
REFINEMENT_EXPERIMENT_PROTOCOL=LOSS_PROTOCOL+'-refinement-only-v1'
SEQUENCE_LOSS_PROTOCOL=LOSS_PROTOCOL+'-sequence-v1'
BASE_ONLY_PROTOCOL=LOSS_PROTOCOL+'-base-only-v1'
PREVIOUS_STANDARD_SOURCES=[{'model.py': 'fd61d84fd89db118ee5db87f696de7653c455d2b44fd49a474b487da0a1dc3b2', 'joint_losses.py': 'bce46d7c5ba43f63df2a2547662db5c2214cf2d35db009bb6501409e66dfc9c5', 'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6', 'config.py': 'fa703e41011b73ac89ecc46995a9d57e388331a38a99c7b97d858bade8b465c9', 'config/config.py': '7cc7faee37b66c129fd462ba08a63f682758a4dbf1d24fc7ed9ef98782dd4ab2', 'workflow.py': 'c0974f63da0303ed0a4122cd6e4e77cd2b0e2ec70e5b5678daa115393954f32e', 'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}, {'model.py': 'fd61d84fd89db118ee5db87f696de7653c455d2b44fd49a474b487da0a1dc3b2', 'joint_losses.py': '507a31cf24aded76df96fb8e99d52fc15d46552b9b60859538a945133869b07a', 'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6', 'config.py': 'fa703e41011b73ac89ecc46995a9d57e388331a38a99c7b97d858bade8b465c9', 'config/config.py': '7cc7faee37b66c129fd462ba08a63f682758a4dbf1d24fc7ed9ef98782dd4ab2', 'workflow.py': 'a6c4280e2ab3df2405f968893345e8736b138475c6df4e5cc5fe6505221d1251', 'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}, {'model.py': 'c622d1931d382ec4660dbcd5b99f288dc3c157f832780b2f5f9f3e450678cdb4', 'joint_losses.py': 'bce46d7c5ba43f63df2a2547662db5c2214cf2d35db009bb6501409e66dfc9c5', 'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6', 'config.py': 'fa703e41011b73ac89ecc46995a9d57e388331a38a99c7b97d858bade8b465c9', 'config/config.py': '7cc7faee37b66c129fd462ba08a63f682758a4dbf1d24fc7ed9ef98782dd4ab2', 'workflow.py': 'f39eba1f6c681e383a8de0100ca9fa45f4c8fc2134702b5497be73468696ff7e', 'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae', 'refinement_experiment.py': '036b8a331446bfe14c8d1e3a93e13d124fdd634bae543511bd9f9b95bb18410d'}]
STAGED_V1_SOURCE={'model.py':'1efc991765c8bc8eda4bd59ba0b8e2aa58e6881ef0a9c6ff02301df2423c58fa',
'joint_losses.py':'2fc43dce64477803524af10920598b6646175d51524b5b5b7b537f8a7b9d7083',
'losses.py':'50d810b5f99de0f3a0e44d15510b53e5c7e4eee9c337c938a65be24252bd6',
'config.py':'d34010da6628b7ca63e438cb0dbae9736770e2f72b71cf41e52055fe3adde79d',
'workflow.py':'af03f9a0f398229fd4d9854ca19096e03a5a8853006e0319c89bbbe9db237488',
'evaluate_metrics.py':'63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae'}
STAGED_V1_SOURCE['losses.py']='50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6'

PREVIOUS_STANDARD_SOURCES.append({'model.py': 'c622d1931d382ec4660dbcd5b99f288dc3c157f832780b2f5f9f3e450678cdb4', 'joint_losses.py': '507a31cf24aded76df96fb8e99d52fc15d46552b9b60859538a945133869b07a', 'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6', 'config.py': 'fa703e41011b73ac89ecc46995a9d57e388331a38a99c7b97d858bade8b465c9', 'config/config.py': '374e4c3e7cf5d78e894d7029e57d3d6926dd5d626a40f6edc5dfdb4841896085', 'workflow.py': '8af86869bb4789b2b283c22f57546a2ff29f78da84a686951c21b98a03fb9233', 'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae', 'refinement_experiment.py': '8f733c063e8772659efe354e8524a1b165e4a08795a95001ee17e8ff5f8e60e4'})

PREVIOUS_STANDARD_SOURCES.append({'model.py': '2341aa2a6ff6a1f9c5907347de11025ce59c36d7c2029cc79e15a8ac71869bcd', 'joint_losses.py': '507a31cf24aded76df96fb8e99d52fc15d46552b9b60859538a945133869b07a', 'losses.py': '50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6', 'config.py': 'fa703e41011b73ac89ecc46995a9d57e388331a38a99c7b97d858bade8b465c9', 'config/config.py': '374e4c3e7cf5d78e894d7029e57d3d6926dd5d626a40f6edc5dfdb4841896085', 'workflow.py': '6045f69d156dd6ec7e59b6ae6e435fea8636f0eab5c0d2327f0c1c13d9b0dabe', 'evaluate_metrics.py': '63474d370561270dc87e2cd3c113ceba1db3b09cd112e292c7f07bc8a71829ae', 'refinement_experiment.py': 'ed767f655b6a23b5505553d99e073cf548f3cbc0b179298357c269d09a8d7c1d', 'shared_refinement.py': 'a9ad53b47cc8cc4d7e0f3ac2d69af792b4a575c6379c8b9b3c04c5fed258b950', 'inference_controls.py': 'd1941ccc4b7b5965363423d7a67191f2a2f81ca3d16965eb12ff30dc279d9c36'})

def checkpoint_attention_hf(proto):
    """Return True for historical HF26; False for exact current and historical 25-channel sources."""
    if proto['architecture']==RetinexTapetum.ARCHITECTURE and ((proto.get('loss_protocol') in (LOSS_PROTOCOL,STAGED_LOSS_PROTOCOL,REFINEMENT_EXPERIMENT_PROTOCOL,SEQUENCE_LOSS_PROTOCOL,BASE_ONLY_PROTOCOL) and (proto['sources']==sources() or proto['sources'] in PREVIOUS_STANDARD_SOURCES)) or (proto.get('loss_protocol')==LOSS_PROTOCOL and proto['sources']==V7_SOURCE) or (proto.get('loss_protocol') in (LOSS_PROTOCOL,STAGED_LOSS_PROTOCOL) and proto['sources']==STAGED_V1_SOURCE)):
        return False
    if proto['architecture']==RetinexTapetum.HF26_ARCHITECTURE and proto.get('loss_protocol')=='joint-rgb-tapetum-structure-chroma1-v2' and proto['sources']==HF26_SOURCE:
        return True
    if proto['architecture']==RetinexTapetum.LEGACY_ARCHITECTURE and any(proto.get('loss_protocol')==loss and proto['sources']==source for _,loss,source in LEGACY_INFERENCE_SOURCES):
        return False
    raise ValueError('Checkpoint architecture, loss protocol or source differs; use the exact historic training source.')
def sha(p): return ev.sha(p)
def atomic_json(p,x):
    t=p.with_suffix('.partial');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def atomic_pt(p,x):
    t=p.with_suffix('.partial');torch.save(x,t);t.replace(p)
def index(p):
    out={}
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix.lower() in ev.IMAGE_EXTENSIONS:
            k=f.stem.casefold()
            if k in out:raise ValueError('Duplicate image '+k)
            out[k]=f
    if not out:raise ValueError('Empty image directory '+str(p))
    return out
def pairs(root,split):
    a,b=index(root/split/'Low'),index(root/split/'Normal')
    if a.keys()!=b.keys():raise ValueError('Low/Normal pairs differ')
    return [(k,a[k],b[k]) for k in a]
def fingerprint(items):return {k:[sha(p),sha(q) if q else None] for k,p,q in items}
def load(p):
    with Image.open(p) as im:return np.asarray(im.convert('RGB'),dtype=np.float32)/255.
def pair_read(p,q):
    x,y=load(p),load(q)
    if x.shape!=y.shape:raise ValueError('Image shapes differ')
    return x,y
def tensor(x,device):
    x=np.ascontiguousarray(x)
    try:t=torch.as_tensor(x,device=device,dtype=torch.float32)
    except RuntimeError as e:
        if 'numpy' not in str(e).lower():raise
        t=torch.tensor(x.tolist(),device=device,dtype=torch.float32)
    return t.permute(0,3,1,2)
def array(x):
    x=x.detach().cpu().permute(0,2,3,1)
    try:return x.numpy()
    except RuntimeError as e:
        if 'numpy' not in str(e).lower():raise
        return np.asarray(x.tolist(),dtype=np.float32)
def batch(items,batch_size,crop,seed,epoch,device):
    rng=random.Random(seed+epoch);ids=list(range(len(items)));rng.shuffle(ids)
    for start in range(0,len(ids),batch_size):
        rows=[]
        for i in ids[start:start+batch_size]:
            _,p,q=items[i];x,y=pair_read(p,q);h,w=x.shape[:2]
            if min(h,w)<crop:raise ValueError('Crop exceeds image: '+str(p))
            u,v=rng.randrange(h-crop+1),rng.randrange(w-crop+1);m=rng.randrange(8)
            def aug(z):
                z=np.rot90(z[u:u+crop,v:v+crop],m//2)
                return np.flipud(z) if m%2 else z
            context=TapetumAttention.global_features(tensor(x[None],'cpu'))
            rows.append((aug(x),aug(y),context))
        xy=[tensor(np.stack(z),device) for z in zip(*[(x,y) for x,y,_ in rows])]
        yield xy[0],xy[1],torch.cat([c for _,_,c in rows]).to(device)
def center(p,q,crop,device):
    x,y=pair_read(p,q);h,w=x.shape[:2];n=min(crop,h,w);i=(h-n)//2;j=(w-n)//2
    return tensor(x[i:i+n,j:j+n][None],device),tensor(y[i:i+n,j:j+n][None],device),TapetumAttention.global_features(tensor(x[None],'cpu')).to(device)

def export_pngs(folder,out,x,y,intermediate,map_selection=None,raw_intermediates=False,residual_scale=.08):
    folder.mkdir(parents=True,exist_ok=True)
    values={'Input':array(x)[0],'Enhanced':array(out['enhanced'])[0]}
    if y is not None:values['Normal']=array(y)[0]
    raw_values={}
    if intermediate:
        mapping={'Reflectance':'reflectance_low','Illumination':'illumination_low','RelitIllumination':'illumination_t',
          'Base':'base_enhanced','RGBAttentionMap':'tapetum_attention','DarknessGatedSpatialAmplificationMap':'lambda_map',
          'DarknessPrior':'dark_prior','SpatialStrength':'spatial_strength','IlluminationHeadroom':'headroom','SelectedGate':'selected_gate','TapetumIncrement':'tapetum_increment','CleanReflectance':'clean_reflectance','CleanIllumination':'clean_illumination',
          'WienerHighFrequency':'frequency_high','Residual':'residual'}
        for name,key in mapping.items():
            if map_selection is not None and name not in map_selection:continue
            v=array(out[key])[0]
            raw_values[name]=v
            if name=='WienerHighFrequency':v=.5+v/2
            elif name=='Residual':v=.5+v/(2*residual_scale)
            values[name]=v
    for name,v in values.items():
        if not np.isfinite(v).all():raise ValueError('Nonfinite image '+name)
        # Signed maps retain negative values in NPY; PNG zero is mid-gray.
        # İşaretli haritaların ham NPY değeri korunur; PNG'de sıfır orta gridir.
        preview = (v + 1.0) / 2.0 if name in ('SpatialStrength','TapetumIncrement','DarknessGatedSpatialAmplificationMap') else v
        z=(np.clip(preview,0,1)*255).astype(np.uint8)
        Image.fromarray(z[...,0] if z.shape[-1]==1 else z).save(folder/(name+'.png'))
        if intermediate and name in raw_values and (raw_intermediates or name in ('RGBAttentionMap','SpatialStrength','IlluminationHeadroom','SelectedGate','TapetumIncrement','DarknessGatedSpatialAmplificationMap','Illumination','RelitIllumination')):
            np.save(folder/(name+'.npy'),raw_values[name].astype(np.float32))
    return list(values)

def stamp():return time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}'
def promote(stage,dest,backup):
    if not (stage/'complete.json').is_file():raise ValueError('Incomplete stage')
    dest.parent.mkdir(parents=True,exist_ok=True)
    old=dest.with_name(dest.name+('-backup-' if backup else '-rollback-')+stamp())
    if dest.is_symlink() or stage.is_symlink():raise ValueError('Symlink paths prohibited')
    if dest.exists():dest.rename(old)
    try:stage.rename(dest)
    except BaseException:
        if old.exists():old.rename(dest)
        raise
    if old.exists() and not backup:shutil.rmtree(old)

def sources():return {n:sha(HERE/n) for n in SOURCE_FILES}
def train(dataset,out,epochs=JOINT_DEFAULTS['epochs'],batch_size=JOINT_DEFAULTS['batch_size'],crop=JOINT_DEFAULTS['crop'],seed=JOINT_DEFAULTS['seed'],lr=JOINT_DEFAULTS['lr'],base=JOINT_DEFAULTS['base'],
          resume=True,overwrite=False,backup=True,png=False,device='cuda',refinement_epochs=0,profile='default',refinement_head='original',residual_mode='tanh',ssim_weight=None,edge_noise_weight=0.,base_only=False,decomposition_epochs=0,visual_root=None):
    if refinement_epochs<0 or decomposition_epochs<0:raise ValueError('Invalid phase epochs')
    sequence=decomposition_epochs>0
    if base_only and refinement_epochs:raise ValueError('Base-only cannot train Refinement')
    if sequence and not (base_only or refinement_epochs):raise ValueError('Sequence requires Base-only or Refinement')
    custom=refinement_head!='original' or residual_mode!='tanh' or ssim_weight is not None or edge_noise_weight!=0
    if custom and refinement_epochs<1:raise ValueError('New Refinement requires staged training')
    if refinement_head not in ('original','cnn64','shared64') or residual_mode not in ('tanh','linear'):raise ValueError('Invalid model choice')
    if min(epochs,batch_size,base)<1 or crop<16 or not 0<lr:raise ValueError('Invalid settings')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required')
    tr=pairs(dataset,'Train');va=[]
    # Official split: every Train pair is eligible for fitting; Test is not read by training.
    print(f'Official split: {len(tr)} Train pairs; 0 held out for validation',flush=True)
    protocol=dict(architecture=RetinexTapetum.ARCHITECTURE,loss_protocol=LOSS_PROTOCOL,train=fingerprint(tr),validation={},checkpoint_selection='terminal_epoch',data_split='official_train_test',epochs=epochs,
          batch=batch_size,crop=crop,seed=seed,lr=lr,base=base,illumination_update="L+T*H*where(H<0,min_RGB(L),1-max_RGB(L)); H,G,Lambda are one spatial channel; T 25->64->64->3; global context calculated before crop; signed Wiener HF only in Refinement; Tapetum edge-aware noise weight 0.05; H 12->64->64->64->64->1 contrast-rich dilated CNN, detached signed least-squares target",weights=WEIGHTS,sources=sources(),
          optimizer='Adam; one joint loss and optimizer',dataset=dataset_label(dataset))
    chosen=load_profile(profile,dataset_label(dataset))
    from copy import deepcopy
    original=deepcopy(WEIGHTS)
    WEIGHTS.clear();WEIGHTS.update(chosen['weights'])
    protocol['weights']=deepcopy(WEIGHTS);protocol['profile']={k:v for k,v in chosen.items() if k!='domains'}
    protocol['learning_rate_schedule']='phase-local epochs 1-20 initial lr; epoch 21+ initial lr * 0.1'
    staged=base_only or sequence or refinement_epochs>0
    if staged:
        protocol.update(loss_protocol=STAGED_LOSS_PROTOCOL,training_mode='staged',refinement_epochs=refinement_epochs,
            optimizer='Adam independently per stage; phase 1 best frozen; phase 2 refiner only')
    if sequence:
        protocol.update(loss_protocol=SEQUENCE_LOSS_PROTOCOL,training_mode='sequence',decomposition_epochs=decomposition_epochs,optimizer='Adam per phase; frozen best DecomNet then H/T then optional Refinement')
    if base_only:
        protocol.update(loss_protocol=BASE_ONLY_PROTOCOL,training_mode='sequence-base' if sequence else 'base-only',base_only=True)
    if custom:
        protocol.update(loss_protocol=REFINEMENT_EXPERIMENT_PROTOCOL,refinement_objective=dict(head=refinement_head,mode=residual_mode,ssim_weight=ssim_weight if ssim_weight is not None else WEIGHTS['Refinement']['ssim'],edge_noise_weight=edge_noise_weight,multiscale_gradient=0.,color=0.))
    if refinement_head=='shared64':protocol['shared_refinement']=CONTRACT
    if out.exists() and not overwrite:
        if (out/'complete.json').is_file():raise FileExistsError('Completed checkpoint preserved; choose overwrite')
        if not resume:raise FileExistsError('Existing checkpoint preserved; choose resume or overwrite')
    stage=out.parent/('.pending-joint-'+stamp());out.parent.mkdir(parents=True,exist_ok=True)
    if resume and not overwrite:
        for p in sorted(out.parent.glob('.pending-joint-*'),reverse=True):
            if (p/'protocol.json').is_file() and (p/'last.pt').is_file() and json.loads((p/'protocol.json').read_text())==protocol:
                stage=p;break
        if stage.exists()==False and (out/'last.pt').is_file():
            if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Resume protocol differs')
            shutil.copytree(out,stage)
    stage.mkdir(exist_ok=True);atomic_json(stage/'protocol.json',protocol)
    torch.manual_seed(seed)
    model=RetinexTapetum(base=base).to(device)
    if refinement_head=='cnn64':model.refine_net=CNN64Refinement().to(device)
    if refinement_head=='shared64':
        torch.manual_seed(seed);model.refine_net=SharedRefinement().to(device)
    model.refine_net.alpha=chosen['defaults']['refinement_alpha'];model.refine_net.residual_mode=residual_mode
    def configure(phase):
        for name,net in [('DecomNet',model.decom_net),('T',model.tapetum_net),('H',model.lambda_map_net),('Refinement',model.refine_net)]:
            active=phase=='joint' or (phase=='decomposition' and name=='DecomNet') or (phase=='base' and name!='Refinement' and (not sequence or name!='DecomNet')) or (phase=='refinement' and name=='Refinement')
            net.requires_grad_(active)
        return torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=chosen['defaults']['refinement_lr'] if phase=='refinement' else lr)
    def forward_loss(x,y,context,phase):
        if phase=='decomposition':return decomposition_objective(model,x,y)
        if phase=='refinement':
            with torch.no_grad():
                v=model(x,attention_context=context,refinement_enabled=False)
                features=shared_features(x,v['base_enhanced'],v['reflectance_low'],v['illumination_low'],v['frequency_high']) if refinement_head=='shared64' else torch.cat([x,v['base_enhanced'],v['tapetum_attention'],v['lambda_map'].expand_as(v['tapetum_attention']),v['frequency_high']],1)
            residual=model.refine_net(features)
            final=v['base_enhanced']+residual
            if refinement_head=='shared64':
                loss=shared_objective(final,y,x,WEIGHTS['Refinement']['charbonnier'],protocol['refinement_objective']['ssim_weight'],edge_noise_weight)
            elif custom:
                from refinement_experiment import objective
                loss=objective(final,y,x,ssim_weight=protocol['refinement_objective']['ssim_weight'],edge_noise_weight=edge_noise_weight)
            else:loss=WEIGHTS['Refinement']['charbonnier']*charbonnier_loss(final,y)+WEIGHTS['Refinement']['ssim']*ssim_loss(final,y)
            return loss,{'Refinement':float(loss.detach())}
        v=model(x,y,attention_context=context,refinement_enabled=phase!='base')
        return joint_objective(v,x,y,model.tapetum_net,model.lambda_map_net,context,include_refinement=phase!='base')
    first=0;best=float('inf');history=[];phase='decomposition' if sequence else 'base' if staged else 'joint';opt=configure(phase)
    if (stage/'last.pt').is_file():
        state=torch.load(stage/'last.pt',map_location=device,weights_only=True)
        if state['protocol']!=protocol:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(state['model']);first=state['epoch'];history=state['history'];best=state['best']
        phase=state.get('phase',phase);opt=configure(phase);opt.load_state_dict(state['optimizer'])
    total=decomposition_epochs+epochs+refinement_epochs
    for epoch in range(first,total):
        if sequence and epoch>=decomposition_epochs and phase=='decomposition':
            frozen=torch.load(stage/'decomposition-best.pt',map_location=device,weights_only=True)
            model.load_state_dict(frozen['model']);phase='base';best=float('inf');opt=configure(phase)
            print('DecomNet tamamlandı; son epoch ağırlıkları donduruldu. H ve T birlikte öğreniyor.',flush=True)
        if refinement_epochs and epoch>=decomposition_epochs+epochs and phase=='base':
            frozen=torch.load(stage/'base-best.pt',map_location=device,weights_only=True)
            model.load_state_dict(frozen['model']);phase='refinement';best=float('inf');opt=configure(phase)
            print('Aşama 2/2: Son Base checkpoint yüklendi; DecomNet, T ve H donduruldu. Yalnız Refinement öğreniyor.',flush=True)
        phase_index=epoch if phase in ("decomposition","joint") else epoch-decomposition_epochs if phase=="base" else epoch-decomposition_epochs-epochs
        phase_lr=(chosen["defaults"]["refinement_lr"] if phase=="refinement" else lr)*(1. if phase_index<20 else .1)
        for group in opt.param_groups:group["lr"]=phase_lr
        model.train()
        if phase=='decomposition':
            for net in (model.tapetum_net,model.lambda_map_net,model.refine_net):net.eval()
        elif sequence and phase=='base':model.decom_net.eval();model.refine_net.eval()
        if phase=='refinement':
            for net in (model.decom_net,model.tapetum_net,model.lambda_map_net):net.eval()
        scores=[];groups={}
        for x,y,context in batch(tr,batch_size,crop,seed,epoch-decomposition_epochs-epochs if phase=='refinement' and refinement_head=='shared64' else epoch,device):
            opt.zero_grad(set_to_none=True);loss,terms=forward_loss(x,y,context,phase);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],chosen['defaults']['refinement_grad_clip' if phase=='refinement' else 'grad_clip'],error_if_nonfinite=True);opt.step()
            scores.append(float(loss.detach()))
            for k,z in terms.items():groups.setdefault(k,[]).append(z)
        model.eval()
        val=statistics.mean(scores)
        record=dict(epoch=epoch+1,train=val,lr=phase_lr,losses={k:statistics.mean(v) for k,v in groups.items()})
        if staged:record.update(phase=phase,phase_epoch=epoch+1 if phase=='decomposition' else epoch+1-decomposition_epochs if phase=='base' else epoch+1-decomposition_epochs-epochs)
        history.append(record)
        improved=True;best=val  # terminal epoch, no validation or test selection
        state=dict(protocol=protocol,epoch=epoch+1,phase=phase,model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best)
        if improved:atomic_pt(stage/('decomposition-best.pt' if phase=='decomposition' else 'base-best.pt' if phase=='base' else 'best.pt'),state)
        atomic_pt(stage/'last.pt',state)
        if staged:
            phase_n=decomposition_epochs if phase=='decomposition' else epochs if phase=='base' else refinement_epochs
            print(f'{ {"decomposition":"DecomNet","base":"Tapetum" if sequence else "Base","refinement":"Refinement"}[phase] } | Epoch {record["phase_epoch"]}/{phase_n} | loss {record["train"]:.6f} | terminal checkpoint',flush=True)
        else:print(f'Epoch {epoch+1}/{epochs} | loss {record["train"]:.6f} | terminal checkpoint',flush=True)
        # A visualization is optional; never let it prevent saving an epoch.
        if png:
            try:
                with torch.no_grad():
                    k,p,q=tr[0];x,y,context=center(p,q,crop,device);v=infer(model,x,switches(False,False,False,False)) if phase=='decomposition' else model(x,y,attention_context=context,refinement_enabled=phase!='base')
                    target=(Path(visual_root) if visual_root else stage/'TrainingVisuals')/phase/f'epoch-{record.get("phase_epoch",epoch+1):04d}'/k
                    names=export_pngs(target,v,x,y,True)
                    ev.montage(target/'Preview.png',[(n,target/(n+'.png')) for n in names])
                    from map_preview import make_preview
                    try:
                        preview=make_preview(target)
                    except Exception as exc:
                        print('Formül önizlemesi oluşturulamadı:',exc,flush=True)
                        preview=target/'Preview.png'
                    print('PNG_PREVIEW:'+str(preview),flush=True)
            except Exception as exc:
                print('Eğitim görseli atlandı; checkpoint kaydedildi:',exc,flush=True)
    atomic_json(stage/'Hyperparameters.json',protocol);atomic_json(stage/'history.json',history)
    if base_only:shutil.copyfile(stage/'base-best.pt',stage/'best.pt')
    receipt=dict(protocol=protocol,best_sha=sha(stage/'best.pt'),history=history)
    if sequence:receipt['decomposition_best_sha']=sha(stage/'decomposition-best.pt')
    if staged:receipt['base_best_sha']=sha(stage/'base-best.pt')
    atomic_json(stage/'complete.json',receipt)
    promote(stage,out,backup);WEIGHTS.clear();WEIGHTS.update(original);print('Eğitim tamamlandı:',out,flush=True)

def flat_mask(x):
    from scipy.ndimage import gaussian_filter
    s=gaussian_filter(x.astype('float64'),sigma=(3,3,0))
    gy,gx=np.gradient(s,axis=(0,1));g=np.sqrt(np.mean(gx**2+gy**2,axis=2))/np.maximum(s.mean(axis=2),.05)
    e=np.ones(g.shape,bool);e[:7]=False;e[-7:]=False;e[:,:7]=False;e[:,-7:]=False
    if not e.any():raise ValueError('Noise needs >14px')
    return e&(g<=np.quantile(g[e],.2))
def noise(x,mask):
    from scipy.ndimage import uniform_filter
    y=x@np.array([.299,.587,.114],dtype=np.float32) if x.shape[-1]==3 else x[...,0]
    local=uniform_filter(y,15,mode='constant')
    return float(100*np.sqrt(np.mean(((y-local)/np.maximum(local,.05))[mask]**2)))
def test(dataset,weights,out,paired,metrics,png=True,overwrite=False,backup=True,device='cuda',
         rgb_attention=True,spatial_amplification=True,refinement=True,wiener_high_frequency=True,maps=None,canonical_base=False):
    if canonical_base:refinement=False;wiener_high_frequency=False
    selected=switches(rgb_attention,spatial_amplification,refinement,wiener_high_frequency)
    if maps is not None and (set(maps)-set(MAP_NAMES)):raise ValueError('Unknown intermediate map')
    subset=not all(selected.values())
    if not canonical_base:out=ablation_result_path(out,selected)
    print('Test networks:',subset_name(selected),'output:',out,flush=True)
    if set(metrics)-set(OPTIONS):raise ValueError('Unknown metric')
    metrics=tuple(k for k in metrics if paired or k not in FULL)
    if not metrics:raise ValueError('Select metrics')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required')
    if out.exists() and not overwrite:raise FileExistsError('Existing results preserved')
    done=json.loads((weights/'complete.json').read_text());proto=done['protocol']
    if proto.get('base_only') and selected['refinement']:raise ValueError('Base-only checkpoint cannot enable untrained Refinement')
    attention_hf=checkpoint_attention_hf(proto)
    if sha(weights/'best.pt')!=done['best_sha']:raise ValueError('Checkpoint hash differs')
    state=torch.load(weights/'best.pt',map_location=device,weights_only=True)
    if state['protocol']!=proto:raise ValueError('Checkpoint protocol differs')
    m=RetinexTapetum(base=proto['base'],attention_high_frequency=attention_hf).to(device)
    if proto.get('refinement_objective',{}).get('head')=='cnn64':m.refine_net=CNN64Refinement().to(device)
    if proto.get('refinement_objective',{}).get('head')=='shared64':m.refine_net=SharedRefinement().to(device)
    m.load_state_dict(state['model'],strict=True);m.refine_net.alpha=proto.get('profile',{}).get('defaults',{}).get('refinement_alpha',.08);m.refine_net.residual_mode=proto.get('refinement_objective',{}).get('mode','tanh');m.eval()
    items=pairs(dataset,'Test') if paired else [(k,p,None) for k,p in index(dataset/'Test'/'Low' if (dataset/'Test'/'Low').is_dir() else dataset/'Low' if (dataset/'Low').is_dir() else dataset).items()]
    evm=ev.MetricEngine([k for k in metrics if k in FULL+BLIND],device)
    stage=out.parent/('.pending-test-'+stamp());stage.mkdir(parents=True)
    rows=[];receipts=[];timing=[]
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    with torch.no_grad():
        for i,(k,p,q) in enumerate(items,1):
            x=load(p);y=load(q) if q else None
            if y is not None and x.shape!=y.shape:raise ValueError('Pair shape differs')
            xx=tensor(x[None],device);yy=tensor(y[None],device) if q else None
            infer(m,xx,selected);sync();t=time.perf_counter();v=infer(m,xx,selected);sync();ms=1000*(time.perf_counter()-t);timing.append(ms)
            dest=stage/'Images'/k;names=export_pngs(dest,v,xx,yy,png,maps,raw_intermediates=subset or maps is not None or proto.get('loss_protocol')==REFINEMENT_EXPERIMENT_PROTOCOL,residual_scale=m.refine_net.alpha)
            if subset or maps is not None or not attention_hf:
                atomic_json(dest/'NetworkSwitches.json',dict(selected=selected,bypasses=bypass_notes(selected,attention_hf),attention_high_frequency=attention_hf))
            row={'image':k,**evm.score(ev.rgb(dest/'Enhanced.png'),ev.rgb(dest/'Input.png'),ev.rgb(dest/'Normal.png') if q else None)}
            if proto.get('loss_protocol')==REFINEMENT_EXPERIMENT_PROTOCOL:
                raw=array(v['raw_enhanced'])[0]
                np.save(dest/'EnhancedRaw.npy',raw.astype(np.float32))
                row.update(raw_below_zero_fraction=float((raw<0).mean()),raw_above_one_fraction=float((raw>1).mean()),raw_residual_abs_mean=float(np.abs(array(v['residual'])[0]).mean()))
            mask=flat_mask(x) if set(metrics)&set(NOISE) else None
            for key,src in zip(NOISE,('reflectance_low','illumination_low','illumination_t','enhanced')):
                if key in metrics:row[key]=noise(np.clip(array(v[src])[0],0,1),mask)
            if 'performance' in metrics:row['inference_ms']=ms
            rows.append(row);receipts.append(dict(image=k,low_sha256=sha(p),normal_sha256=sha(q) if q else None,enhanced_sha256=sha(dest/'Enhanced.png')))
            if 'visual' in metrics:
                (stage/'Visuals').mkdir(exist_ok=True);ev.montage(stage/'Visuals'/(k+'.png'),[(n+(' ['+bypass_notes(selected,attention_hf)[n]+']' if n in bypass_notes(selected,attention_hf) else ''),dest/(n+'.png')) for n in names])
                if subset and png:
                    from map_preview import make_preview
                    make_preview(dest,stage/'Visuals'/(k+'-Formulas.png'))
            print(f'Test {i}/{len(items)}: {k}',flush=True)
    summary={'images':len(rows),**{k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!='image'}}
    summary['allocated_parameters']=sum(p.numel() for p in m.parameters())
    summary['parameters']=sum(p.numel() for k,p in m.named_parameters() if selected['refinement'] or not k.startswith('refine_net.'))
    if 'performance' in metrics:summary['FPS']=1000*len(timing)/sum(timing)
    for name,data in [('per_image.csv',rows),('summary.csv',[summary])]:
        with (stage/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    result_protocol=dict(source=proto['sources'],loss_protocol=proto['loss_protocol'],metric_source=EVAL_PIN,paired=paired,metrics=metrics,
        metric_convention='RGB 8-bit exports; noise relative luminance RMS proxy on common input mask; no target in inference',
        model_training=proto,checkpoint_hashes={'best.pt':done['best_sha']},test=receipts,intermediate_png=png,
        timing_protocol='One warmup then model inference; batch 1; CUDA synchronized; no IO' if subset else 'One warmup then full model inference; batch 1; CUDA synchronized; no IO')
    if subset or proto['sources']!=sources():
        result_protocol['inference_source']=dict(sources(),**{'inference_controls.py':sha(HERE/'inference_controls.py')})
    if maps is not None:result_protocol['intermediate_maps']=list(maps)
    if subset:
        result_protocol['inference_ablation']=dict(selected=selected,subset=subset_name(selected),bypasses=bypass_notes(selected,attention_hf),checkpoint_unchanged=True,attention_high_frequency=attention_hf)
    atomic_json(stage/'protocol.json',result_protocol)
    atomic_json(stage/'Hyperparameters.json',proto);atomic_json(stage/'complete.json',summary)
    promote(stage,out,backup);print('Test tamamlandı:',out,flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train'); t.add_argument('--dataset',type=Path,required=True);t.add_argument('--output',type=Path,required=True)
    for name in ('epochs','batch_size','crop','seed','base','lr'):
        default=JOINT_DEFAULTS[name]
        t.add_argument('--'+name.replace('_','-'),type=type(default),default=None,dest=name)
    t.add_argument('--refinement-head',choices=('original','cnn64','shared64'),default='original');t.add_argument('--residual-mode',choices=('tanh','linear'),default='tanh');t.add_argument('--ssim-weight',type=float);t.add_argument('--edge-noise-weight',type=float,default=0.);t.add_argument('--profile',default='auto');t.add_argument('--base-only',action='store_true');t.add_argument('--decomposition-epochs',type=int,default=0);t.add_argument('--visual-root',type=Path);t.add_argument('--refinement-epochs',type=int,default=0);t.add_argument('--resume',action='store_true');t.add_argument('--overwrite',action='store_true');t.add_argument('--backup',action='store_true')
    t.add_argument('--png',action='store_true');t.add_argument('--device',default='cuda')
    q=sub.add_parser('test')
    for name in ('dataset','weights','output'):q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--paired',action='store_true');q.add_argument('--metrics',nargs='+',choices=OPTIONS,required=True)
    q.add_argument('--disable-rgb-attention',action='store_false',dest='rgb_attention');q.add_argument('--disable-spatial-amplification',action='store_false',dest='spatial_amplification');q.add_argument('--disable-refinement',action='store_false',dest='refinement');q.add_argument('--disable-wiener-high-frequency',action='store_false',dest='wiener_high_frequency');q.add_argument('--maps',nargs='*',choices=MAP_NAMES);
    q.add_argument('--canonical-base',action='store_true');q.add_argument('--png',action='store_true');q.add_argument('--overwrite',action='store_true');q.add_argument('--backup',action='store_true');q.add_argument('--device',default='cuda')
    a=vars(p.parse_args(argv));action=a.pop('action');a['out']=a.pop('output')
    if action=='train':
        selected=load_profile(a['profile'],dataset_label(a['dataset']))['defaults']
        for name in ('epochs','batch_size','crop','seed','base','lr'):
            if a[name] is None:a[name]=selected[name]
    (train if action=='train' else test)(**a)
if __name__=='__main__': main()
