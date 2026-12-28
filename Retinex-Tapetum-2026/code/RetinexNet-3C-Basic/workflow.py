"""Full RetinexNet 1C versus channel-only 3C: native author's TF graph, two stages."""
import argparse, ast, csv, hashlib, json, math, os, random, time, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

UPSTREAM_REV='fdc15ebc179209d17c77371a825df351a5be3ff5'
UPSTREAM_BLOB='ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0'
def blob_sha(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def upstream(cache):
    p=Path(cache)
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(f'https://raw.githubusercontent.com/weichen582/RetinexNet/{UPSTREAM_REV}/model.py',timeout=60) as r:b=r.read()
        if blob_sha(b)!=UPSTREAM_BLOB:raise ValueError('Upstream hash mismatch')
        p.write_bytes(b)
    if blob_sha(p.read_bytes())!=UPSTREAM_BLOB:raise ValueError('Upstream hash mismatch')
    return p
def build_source(raw,channels):
    assert channels in (1,3)
    if blob_sha(raw)!=UPSTREAM_BLOB:raise ValueError('Unexpected upstream source')
    s=raw.decode('utf-8')
    # Same upstream source; only channel-required edits in the 3C path.
    if channels==3:
        replacements=[
            ("tf.layers.conv2d(conv, 4, kernel_size, padding='same', activation=None, name='recon_layer')","tf.layers.conv2d(conv, 6, kernel_size, padding='same', activation=None, name='recon_layer')"),
            ('conv[:,:,:,3:4]','conv[:,:,:,3:6]'),
            ("tf.layers.conv2d(feature_fusion, 1, 3, padding='same', activation=None)","tf.layers.conv2d(feature_fusion, 3, 3, padding='same', activation=None)"),
            ('concat([I_low, I_low, I_low])','I_low'),
            ('concat([I_high, I_high, I_high])','I_high'),
            ('concat([I_delta, I_delta, I_delta])','I_delta'),
            ("return tf.abs(tf.nn.conv2d(input_tensor, kernel, strides=[1, 1, 1, 1], padding='SAME'))",
             "kernel = tf.tile(kernel, [1, 1, tf.shape(input_tensor)[-1], 1])\n        return tf.abs(tf.nn.depthwise_conv2d(input_tensor, kernel, strides=[1, 1, 1, 1], padding='SAME'))")]
        for old,new in replacements:
            if s.count(old)!=1:raise ValueError('Unexpected original source structure: '+old)
            s=s.replace(old,new)
    tree=ast.parse(s)
    wanted={'concat','DecomNet','RelightNet','lowlight_enhance'}
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
    if {n.name for n in nodes}!=wanted:raise ValueError('Upstream model definitions missing')
    return compile(ast.Module(body=nodes,type_ignores=[]),'<verified-RetinexNet>','exec')
def graph_model(raw,c,seed,tf):
    tf.reset_default_graph();tf.set_random_seed(seed)
    scope={'tf':tf,'np':np,'os':os,'time':time,'random':random}
    exec(build_source(raw,c),scope)
    opt=tf.ConfigProto();opt.gpu_options.allow_growth=True
    sess=tf.Session(config=opt)
    try:m=scope['lowlight_enhance'](sess)
    except BaseException:sess.close();raise
    return m,sess

def index(folder):
    out={}
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
            k=p.stem.casefold()
            if k in out:raise ValueError('Duplicate image key '+k)
            out[k]=p
    if not out:raise ValueError('Empty split: '+str(folder))
    return out
def pairs(root,split):
    a,b=index(root/split/'Low'),index(root/split/'Normal')
    if a.keys()!=b.keys():raise ValueError(f'{split} low/normal keys differ')
    return [(k,a[k],b[k]) for k in a]
def load(p):
    with Image.open(p) as im:return np.asarray(im.convert('RGB'),dtype=np.float32)/255.
def pair_read(a,b):
    x,y=load(a),load(b)
    if x.shape!=y.shape:raise ValueError('Pair shape mismatch '+str(a))
    return x,y
def fingerprint(items):return {k:[sha(a),sha(b)] for k,a,b in items}
def aug(x,mode):
    x=np.rot90(x,mode//2)
    return np.flipud(x) if mode%2 else x
def batches(items,batch,crop,seed,epoch):
    # Same reproducible patch plan and augmentation for both arms, no Test data.
    rng=random.Random(seed+epoch)
    ids=list(range(len(items)));rng.shuffle(ids)
    for start in range(0,len(ids)-batch+1,batch):
        a=[];b=[]
        for i in ids[start:start+batch]:
            _,p,q=items[i];x,y=pair_read(p,q);h,w=x.shape[:2]
            if min(h,w)<crop:raise ValueError('Crop larger than image '+str(p))
            u,v=rng.randrange(h-crop+1),rng.randrange(w-crop+1);m=rng.randrange(8)
            a.append(aug(x[u:u+crop,v:v+crop],m));b.append(aug(y[u:u+crop,v:v+crop],m))
        yield np.stack(a),np.stack(b)
def write_json(path,content):
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(content,indent=2,sort_keys=True,allow_nan=False));tmp.replace(path)
def train_one(a,raw,c,tf,items,train_id):
    out=a.model_root/f'RetinexNet-{c}C'
    existing=out.exists()
    if existing and not a.resume:raise FileExistsError(f'New experiment required: {out}')
    out.mkdir(parents=True,exist_ok=True)
    protocol={'upstream':UPSTREAM_REV,'source_blob':UPSTREAM_BLOB,'channels':c,'train':train_id,
        'epochs_decom':a.epochs_decom,'epochs_relight':a.epochs_relight,'batch':a.batch,'crop':a.crop,'lr':a.lr,'seed':a.seed,
        'loss':'upstream exact coefficients; 3C channelwise smoothness','target':'paired normal RGB','dataset':a.dataset.name,'workflow_sha256':sha(Path(__file__))}
    if existing:
        if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Resume protocol mismatch')
        if (out/'complete.json').exists():print(f'{c}C already complete',flush=True);return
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
                    if steps%20==0:print(f'{c}C {phase} epoch {ep+1}/{n} batch {steps}/{len(items)//a.batch}',flush=True)
                if steps==0:raise ValueError('Batch larger than train split')
                history.append({'phase':phase,'epoch':ep+1,'loss':total/steps,'seconds':time.perf_counter()-started})
                write_json(out/'history.json',history)
                print(f'{c}C {phase} epoch {ep+1}/{n}, loss {total/steps:.6f}',flush=True)
                if (ep+1)%a.save_every==0 or ep+1==n:
                    saver.save(sess,str(folder/f'RetinexNet-{phase}'),global_step=(ep+1)*steps)
                checkpoint=all_saver.save(sess,str(state_dir/'full'),global_step=len(history))
                write_json(state_dir/'state.json',{'checkpoint':Path(checkpoint).name,'phase':phase_index+1 if ep+1==n else phase_index,'epoch':0 if ep+1==n else ep+1,'history':history})
        write_json(out/'complete.json',{'protocol':protocol,'decom':tf.train.latest_checkpoint(str(out/'Decom')),'relight':tf.train.latest_checkpoint(str(out/'Relight'))})
    finally:sess.close()
def noise(x,mask):
    from scipy.ndimage import uniform_filter
    y=x@np.array([.299,.587,.114],dtype=np.float32) if x.shape[-1]==3 else x[...,0]
    local=uniform_filter(y,15,mode='constant')
    return float(100*np.sqrt(np.mean(((y-local)/np.maximum(local,.05))[mask]**2)))
def flat_mask(x):
    from scipy.ndimage import gaussian_filter
    s=gaussian_filter(x.astype('float64'),sigma=(3,3,0))
    gy,gx=np.gradient(s,axis=(0,1));g=np.sqrt(np.mean(gx**2+gy**2,axis=2))/np.maximum(s.mean(axis=2),.05)
    e=np.ones(g.shape,bool);e[:7]=False;e[-7:]=False;e[:,:7]=False;e[:,-7:]=False
    if not e.any():raise ValueError('Noise needs >14px')
    return e&(g<=np.quantile(g[e],.2))
def save_tensor(p,x):
    np.save(str(p)+'.npy',x.astype(np.float32))
    v=(np.clip(x,0,1)*255).astype(np.uint8)
    Image.fromarray(v[...,0] if v.shape[-1]==1 else v).save(str(p)+'.png')
def test_one(a,raw,tf,items,train_id,c):
    folder=a.model_root/f'RetinexNet-{c}C';done=json.loads((folder/'complete.json').read_text())
    prot=done['protocol']
    if prot['train']!=train_id or prot['channels']!=c or prot['upstream']!=UPSTREAM_REV or prot['workflow_sha256']!=sha(Path(__file__)):raise ValueError('Checkpoint provenance differs')
    out=a.output/f'RetinexNet-{c}C'
    if out.exists():raise FileExistsError('Choose a new output experiment: '+str(out))
    out.mkdir(parents=True)
    m,sess=graph_model(raw,c,a.seed,tf)
    try:
        for phase,saver in [('Decom',m.saver_Decom),('Relight',m.saver_Relight)]:
            path=tf.train.latest_checkpoint(str(folder/phase))
            if not path:raise FileNotFoundError(str(folder/phase))
            saver.restore(sess,path)
        timing={}
        params={'Decom':sum(int(np.prod(v.shape.as_list())) for v in m.var_Decom),
                'Relight':sum(int(np.prod(v.shape.as_list())) for v in m.var_Relight)}
        for i,(key,p,q) in enumerate(items,1):
            x,y=pair_read(p,q)
            ops=[m.output_R_low,m.output_I_low,m.output_I_delta,m.output_S]
            feed={m.input_low:x[None]}
            # Warmup each shape once immediately before timed execution.
            sess.run(ops,feed)
            start=time.perf_counter();r,l,d,s=sess.run(ops,feed)
            timing[key]=1000*(time.perf_counter()-start)
            r,l,d,s=[v[0] for v in (r,l,d,s)]
            if not all(np.isfinite(v).all() for v in (r,l,d,s)):raise ValueError('Nonfinite inference')
            if c==1:l=l[...,:1];d=d[...,:1]
            enhanced=np.clip(s,0,1)
            root=out/key;root.mkdir()
            for name,v in [('Input',x),('Normal',y),('Reflectance',r),('Illumination',l),('RelitIllumination',d),('Reconstruction',r*l),('EnhancedRaw',s),('Enhanced',enhanced)]:save_tensor(root/name,v)
            print(f'{c}C test {i}/{len(items)}: {key}',flush=True)
        write_json(out/'complete.json',{'protocol':prot,'test':fingerprint(items),'timing_ms':timing,'params':params,'devices':[{'name':v.name,'type':v.device_type,'physical':v.physical_device_desc} for v in sess.list_devices()],
            'training_history':json.loads((folder/'history.json').read_text())})
    finally:sess.close()

NAMES={'psnr':'PSNR','ssim':'SSIM','lpips':'LPIPS','reflectance-noise':'Reflectance Noise (%)',
       'illumination-noise':'Illumination Noise (%)','relit-noise':'Relit Illumination Noise (%)','enhanced-noise':'Enhanced Noise (%)'}
NOISE_COMPONENTS={'reflectance-noise':'Reflectance','illumination-noise':'Illumination','relit-noise':'RelitIllumination','enhanced-noise':'Enhanced'}
def visual_pair(folders,key,out):
    from PIL import ImageDraw
    kinds=['Input','Illumination','Reflectance','Enhanced','Normal']
    ims=[[Image.open(folder/key/(k+'.png')).convert('RGB') for k in kinds] for folder in folders]
    w,h=ims[0][0].size;gap=8;label=120;head=26
    sheet=Image.new('RGB',(label+5*w+6*gap,head+2*h+3*gap),'white');draw=ImageDraw.Draw(sheet)
    for j,k in enumerate(kinds):draw.text((label+gap+j*(w+gap),5),k,fill='black')
    for i,row in enumerate(ims):
        y=head+gap+i*(h+gap);draw.text((5,y+5),['RetinexNet 1C','RetinexNet 3C'][i],fill='black')
        for j,im in enumerate(row):sheet.paste(im,(label+gap+j*(w+gap),y))
    sheet.save(out/(key+'.png'))
def compare(a):
    folders=[a.output/f'RetinexNet-{c}C' for c in (1,3)]
    records=[json.loads((f/'complete.json').read_text()) for f in folders]
    ps=[r['protocol'] for r in records]
    if ps[0]['channels']!=1 or ps[1]['channels']!=3 or {k:v for k,v in ps[0].items() if k!='channels'}!={k:v for k,v in ps[1].items() if k!='channels'} or records[0]['test']!=records[1]['test']:raise ValueError('Training or test protocols differ')
    keys=list(records[0]['test']); dest=a.output/'Comparison';dest.mkdir(exist_ok=True)
    selected=a.metrics; lp=None
    if 'ssim' in selected:from skimage.metrics import structural_similarity
    if 'lpips' in selected:
        import torch,lpips
        lp=lpips.LPIPS(net='alex').eval()
    if 'visual' in selected:(dest/'Visuals').mkdir(exist_ok=True)
    # Fingerprint all saved tensor bytes and exact protocols, so unselected metrics
    # can be retained only for this unchanged paired test.
    source_id=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    dig=hashlib.sha256(source_id.encode())
    for key in keys:
        for folder in folders:
            for k in ('Input','Normal','Reflectance','Illumination','RelitIllumination','Enhanced'):
                dig.update(sha(folder/key/(k+'.npy')).encode())
    source_id=dig.hexdigest()
    cache=dest/'metrics-cache.json';data=json.loads(cache.read_text()) if cache.exists() else {}
    rows=data.get('rows',{}) if data.get('source')==source_id else {}
    for i,key in enumerate(keys,1):
        pairs=[{k:np.load(f/key/(k+'.npy'),allow_pickle=False) for k in ('Input','Normal','Reflectance','Illumination','RelitIllumination','Enhanced')} for f in folders]
        if not np.array_equal(pairs[0]['Input'],pairs[1]['Input']) or not np.array_equal(pairs[0]['Normal'],pairs[1]['Normal']):raise ValueError('Input or normal reference mismatch '+key)
        x,y=pairs[0]['Input'],pairs[0]['Normal']
        mask=flat_mask(x) if any(k in NOISE_COMPONENTS for k in selected) else None
        row=rows.setdefault(key,{})
        for key_m in selected:
            if key_m in ('visual','performance'):continue
            values=[]
            for parts in pairs:
                z=parts['Enhanced']
                if key_m=='psnr':
                    mse=float(np.mean((z-y)**2));v=None if mse==0 else -10*math.log10(mse)
                elif key_m=='ssim':v=float(structural_similarity(z,y,channel_axis=-1,data_range=1.))
                elif key_m=='lpips':
                    with torch.no_grad():v=float(lp(torch.from_numpy(z).permute(2,0,1)[None]*2-1,torch.from_numpy(y).permute(2,0,1)[None]*2-1).item())
                else:v=noise(np.clip(parts[NOISE_COMPONENTS[key_m]],0,1),mask)
                values.append(v)
            v,w=values
            row[key_m]={'1C':v,'3C':w,'improvement':None if v is None or w is None else (w-v if key_m in ('psnr','ssim') else v-w)}
        if 'visual' in selected:visual_pair(folders,key,dest/'Visuals')
        print(f'Comparison {i}/{len(keys)}: {key}',flush=True)
    if 'performance' in selected:
        perf=[]
        def stats(r):
            arr=list(r['timing_ms'].values()); n=len(arr)
            return {'DecomNet parameters':r['params']['Decom'],'RelightNet parameters':r['params']['Relight'],
                'Total parameters':sum(r['params'].values()),'Mean latency (ms)':float(np.mean(arr)),
                'Median latency (ms)':float(np.median(arr)),'FPS (total images / total seconds)':1000*n/sum(arr),
                'Decom training seconds':sum(x['seconds'] for x in r['training_history'] if x['phase']=='Decom'),
                'Relight training seconds':sum(x['seconds'] for x in r['training_history'] if x['phase']=='Relight')}
        # Only compare timings as matched-device absolute figures; explicitly record devices.
        first,second=map(stats,records)
        comparable=records[0]['devices']==records[1]['devices']
        for k,v in first.items():
            w=second[k];perf.append({'metric':k,'1C':v,'3C':w,'difference_3C_minus_1C':w-v if (comparable or 'parameters' in k) else None})
        with (dest/'performance.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=perf[0].keys());w.writeheader();w.writerows(perf)
        write_json(dest/'performance.json',{'same_device_description':comparable,'devices':[r['devices'] for r in records],
            'method':'One warmup and one synchronized session.run per image (batch=1); file IO excluded. Training times are epoch wall-clock including data loading; not pure GPU time. FPS total images divided by summed timed seconds.','rows':perf})
        print(json.dumps(perf,indent=2),flush=True)
    write_json(cache,{'source':source_id,'rows':rows})
    merged=[{'image':k,'metric':NAMES[m],**r} for k in keys for m,r in rows.get(k,{}).items()]
    summary=[]
    for m,name in NAMES.items():
        valid=[r[m] for r in rows.values() if m in r and r[m]['improvement'] is not None]
        if valid:summary.append({'metric':name,**{k:float(np.mean([v[k] for v in valid])) for k in ('1C','3C','improvement')},'n':len(valid)})
    if merged:
        for file,values in [('per_image.csv',merged),('mean_improvement.csv',summary)]:
            if values:
                with (dest/file).open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=values[0].keys());w.writeheader();w.writerows(values)
    write_json(dest/'report.json',{'reference':'normal','source':source_id,'protocols':ps,'test':records[0]['test'],'summary':summary,'noise':'relative luminance RMS proxy on common input mask; not chromatic or ground truth'})
    print(json.dumps(summary,indent=2),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--model-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--upstream-cache',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--train',action='store_true');p.add_argument('--test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--compare',action='store_true');p.add_argument('--channels',type=int,choices=[1,3],nargs='+',default=[1,3])
    p.add_argument('--epochs-decom',type=int,default=120);p.add_argument('--epochs-relight',type=int,default=120);p.add_argument('--batch',type=int,default=16);p.add_argument('--crop',type=int,default=48);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);p.add_argument('--save-every',type=int,default=20)
    p.add_argument('--metrics',nargs='+',choices=list(NAMES)+['visual','performance'],default=list(NAMES)+['visual','performance'])
    a=p.parse_args()
    if not(a.train or a.test or a.smoke or a.compare) or min(a.epochs_decom,a.epochs_relight,a.batch,a.crop,a.save_every)<1 or not a.lr>0:raise ValueError('Invalid settings')
    if a.compare and not(a.train or a.test or a.smoke):compare(a);return
    raw=upstream(a.upstream_cache).read_bytes()
    os.environ.setdefault('TF_USE_LEGACY_KERAS','1')
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    if a.smoke:
        for c in (1,3):
            m,sess=graph_model(raw,c,a.seed,tf)
            try:
                x=np.random.default_rng(a.seed).random((1,16,16,3),dtype=np.float32)*.2;y=x*3
                feed={m.input_low:x,m.input_high:y,m.lr:a.lr}
                v=sess.run(m.loss_Decom,feed);sess.run(m.train_op_Decom,feed)
                before=sess.run(m.var_Decom);v2=sess.run(m.loss_Relight,feed);sess.run(m.train_op_Relight,feed)
                after=sess.run(m.var_Decom)
                assert all(np.array_equal(b,d) for b,d in zip(before,after))
                out=sess.run(m.output_S,feed)
                assert out.shape==x.shape and np.isfinite(out).all() and np.isfinite([v,v2]).all()
                print(f'{c}C native graph, both losses, one step, frozen DecomNet and RGB output: PASS',flush=True)
            finally:sess.close()
        if not(a.train or a.test):return
    train=pairs(a.dataset,'Train');test=pairs(a.dataset,'Test')
    train_id=fingerprint(train)
    test_id=fingerprint(test)
    if {tuple(v) for v in train_id.values()}&{tuple(v) for v in test_id.values()}:raise ValueError('Identical Train/Test pairs overlap')
    if a.train:
        for c in a.channels:train_one(a,raw,c,tf,train,train_id)
    if a.test:
        for c in a.channels:test_one(a,raw,tf,test,train_id,c)
    if a.compare:compare(a)
if __name__=='__main__':main()
