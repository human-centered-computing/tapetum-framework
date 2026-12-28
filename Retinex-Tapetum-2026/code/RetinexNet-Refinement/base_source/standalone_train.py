"""Original RetinexNet — standalone project-protocol training.

The model is executed from the bundled author's exact local model.py via the
verified TensorFlow-v1 graph loader, channel count fixed to 1. No source fetch.
Training loop uses the same project protocol and checkpoint layout as Colab 4.1.
"""
import argparse,json,os,time
from pathlib import Path
import random
import numpy as np
import os
from PIL import Image
from protocol_workflow import (
    UPSTREAM_REV, UPSTREAM_BLOB, sha, pairs, fingerprint, batches, write_json, graph_model,
)
HERE=Path(__file__).resolve().parent
WORKFLOW_SHA='d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890'
MODEL_SHA='a53c8aea6e7129ff5ec076e7391fc33120c05554b826fad1881f844bfe4dac31'

def verified_model():
    for path,digest in ((HERE/'model.py',MODEL_SHA),(HERE/'protocol_workflow.py',WORKFLOW_SHA)):
        if not path.is_file() or sha(path)!=digest: raise ValueError('Missing or modified bundled source: '+str(path))
    return (HERE/'model.py').read_bytes()

def tensorflow():
    os.environ.setdefault('TF_USE_LEGACY_KERAS','1')
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    return tf

def local_checkpoint(tf, folder):
    """A moved Colab weight directory can retain an old absolute checkpoint path.

    Read the recorded prefix basename and restore only from the supplied directory.
    Do not rewrite checkpoint metadata or follow a path outside the supplied folder.
    """
    folder=Path(folder).resolve()
    state=tf.train.get_checkpoint_state(str(folder))
    if state is None or not state.model_checkpoint_path:
        raise FileNotFoundError('No checkpoint state: '+str(folder))
    prefix=folder/Path(state.model_checkpoint_path).name
    if not Path(str(prefix)+'.index').is_file() or not list(folder.glob(prefix.name+'.data-*')):
        raise FileNotFoundError('Incomplete checkpoint: '+str(prefix))
    return str(prefix)

def train_one(a,raw,tf,items,train_id,validation,validation_id):
    c=1
    out=a.model_root
    existing=out.exists()
    if existing and not a.resume:raise FileExistsError(f'New experiment required: {out}')
    out.mkdir(parents=True,exist_ok=True)
    protocol={'upstream':UPSTREAM_REV,'source_blob':UPSTREAM_BLOB,'channels':c,'train':train_id,'validation':validation_id,'split_seed':42,'validation_ratio':.1,'checkpoint_selection':'minimum native phase validation loss on fixed held-out patches',
        'epochs_decom':a.epochs_decom,'epochs_relight':a.epochs_relight,'batch':a.batch,'crop':a.crop,'lr':a.lr,'seed':a.seed,
        'loss':'upstream exact coefficients; 3C channelwise smoothness','target':'paired normal RGB','dataset':a.dataset.name,'workflow_sha256':sha(HERE/'protocol_workflow.py')}
    if existing:
        if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Resume protocol mismatch')
        if (out/'complete.json').exists():print(f'RetinexNet already complete',flush=True);return
    else:write_json(out/'protocol.json',protocol)
    m,sess=graph_model(raw,c,a.seed,tf)
    history=[]
    state_dir=out/'Resume';state_dir.mkdir(exist_ok=True)
    all_saver=tf.train.Saver(max_to_keep=2)
    phases=[('Decom',a.epochs_decom,m.train_op_Decom,m.loss_Decom,m.saver_Decom),('Relight',a.epochs_relight,m.train_op_Relight,m.loss_Relight,m.saver_Relight)]
    start_phase=0;start_epoch=0
    if (state_dir/'state.json').exists():
        state=json.loads((state_dir/'state.json').read_text())
        all_saver.restore(sess,str(state_dir/state['checkpoint']));start_phase=state['phase'];start_epoch=state['epoch'];history=state['history']
        print(f'Resume {c}C phase={start_phase}, epoch={start_epoch}',flush=True)
    try:
        for phase_index,(phase,n,op,loss,saver) in enumerate(phases):
            if phase_index<start_phase:continue
            folder=out/phase;folder.mkdir(exist_ok=True)
            for ep in range(start_epoch if phase_index==start_phase else 0,n):
                total,steps=0.,0
                started=time.perf_counter()
                lr=a.lr if ep<20 else a.lr/10.
                for x,y in batches(items,a.batch,a.crop,a.seed,ep):
                    _,v=sess.run([op,loss],{m.input_low:x,m.input_high:y,m.lr:lr})
                    if not np.isfinite(v):raise ValueError('Nonfinite training loss')
                    total+=float(v);steps+=1
                    if steps%20==0:print(f'RetinexNet {phase} epoch {ep+1}/{n} batch {steps}/{len(items)//a.batch}',flush=True)
                if steps==0:raise ValueError('Batch larger than train split')
                scores=[]
                for x,y in batches(validation,1,a.crop,42,0):
                    v=sess.run(loss,{m.input_low:x,m.input_high:y,m.lr:lr})
                    if not np.isfinite(v):raise ValueError('Nonfinite validation loss')
                    scores.append(float(v))
                if len(scores)!=len(validation):raise ValueError('Incomplete validation traversal')
                val=sum(scores)/len(scores)
                prior=[r['validation'] for r in history if r['phase']==phase]
                improved=not prior or val<min(prior)
                history.append({'phase':phase,'epoch':ep+1,'loss':total/steps,'validation':val,'seconds':time.perf_counter()-started})
                write_json(out/'history.json',history)
                print(f'{phase} validation {val:.6f} (best={improved})',flush=True)
                print(f'RetinexNet {phase} epoch {ep+1}/{n}, loss {total/steps:.6f}',flush=True)
                if improved:
                    saver.save(sess,str(folder/f'RetinexNet-{phase}'),global_step=(ep+1)*steps)
                if ep+1==n:
                    best=tf.train.latest_checkpoint(str(folder))
                    if not best:raise FileNotFoundError('Missing validation-best checkpoint')
                    saver.restore(sess,best)
                checkpoint=all_saver.save(sess,str(state_dir/'full'),global_step=len(history))
                write_json(state_dir/'state.json',{'checkpoint':Path(checkpoint).name,'phase':phase_index+1 if ep+1==n else phase_index,'epoch':0 if ep+1==n else ep+1,'history':history})
                preview_root=os.environ.get('RETINEX_TRAIN_VISUAL_ROOT','')
                if preview_root:
                    try:
                        key,lp,npth=items[0];a_low=np.asarray(Image.open(lp).convert('RGB'),dtype=np.float32)/255.;a_norm=np.asarray(Image.open(npth).convert('RGB'),dtype=np.float32)/255.
                        r,l,delta,enh=[v[0] for v in sess.run([m.output_R_low,m.output_I_low,m.output_I_delta,m.output_S],{m.input_low:a_low[None]})]
                        dest=Path(preview_root)/phase/f'epoch-{ep+1:04d}'/key;dest.mkdir(parents=True,exist_ok=True)
                        for name,v in {'Input':a_low,'Normal':a_norm,'Reflectance':r,'Illumination':l,'RelitIllumination':delta,'Enhanced':enh}.items():
                            z=(np.clip(v,0,1)*255).astype(np.uint8);Image.fromarray(z[...,0] if z.shape[-1]==1 else z).save(dest/(name+'.png'))
                    except Exception as exc:print('Eğitim haritası atlandı; checkpoint güvenli:',exc,flush=True)

        write_json(out/'complete.json',{'protocol':protocol,'decom':local_checkpoint(tf,out/'Decom'),'relight':local_checkpoint(tf,out/'Relight')})
    finally:sess.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--model-root',type=Path,required=True,help='Explicit checkpoint directory (Decom/Relight/Resume directly below this path)')
    p.add_argument('--epochs-decom',type=int,default=100)
    p.add_argument('--epochs-relight',type=int,default=100)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--crop',type=int,default=96)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--save-every',type=int,default=20)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.epochs_decom,a.epochs_relight,a.batch,a.crop,a.save_every)<1 or not a.lr>0:p.error('Positive hyperparameters required')
    a.model_root=a.model_root.resolve()
    raw=verified_model()
    train=pairs(a.dataset,'Train')
    test=pairs(a.dataset,'Test')
    train_id=fingerprint(train)
    test_id=fingerprint(test)
    if {tuple(v) for v in train_id.values()} & {tuple(v) for v in test_id.values()}:raise ValueError('Identical Train/Test pairs overlap')
    train=list(train);random.Random(42).shuffle(train)
    n=max(1,round(len(train)*.1))
    if n>=len(train):raise ValueError('Need at least two Train pairs')
    validation,train=train[:n],train[n:]
    train_id,validation_id=fingerprint(train),fingerprint(validation)
    print(f'Fixed split: {len(train)} train, {len(validation)} validation, {len(test)} test',flush=True)
    train_one(a,raw,tensorflow(),train,train_id,validation,validation_id)

if __name__=='__main__':main()
