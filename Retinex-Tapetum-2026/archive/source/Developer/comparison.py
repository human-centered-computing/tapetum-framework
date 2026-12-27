"""Controlled paired/candidate comparison; exact float metrics and preview grids."""
import csv,json,math
from pathlib import Path
from statistics import mean
from PIL import Image,ImageDraw
import numpy as np
import torch
from tensor_io import read_stage,read_image,as_numpy,upstream
from metrics import image_metrics

def descriptors(x):
    y=x.clamp(0,1); lum=(.299*y[:,0:1]+.587*y[:,1:2]+.114*y[:,2:3]) if y.shape[1]==3 else y
    histogram=np.histogram(as_numpy(lum),bins=256,range=(0,1))[0]; p=histogram[histogram>0]/histogram.sum()
    gradients=[]
    if lum.shape[-1]>1:gradients.append(float((lum[:,:,:,1:]-lum[:,:,:,:-1]).abs().mean()))
    if lum.shape[-2]>1:gradients.append(float((lum[:,:,1:,:]-lum[:,:,:-1,:]).abs().mean()))
    out={'mean_luminance':float(lum.mean()),'std_luminance':float(lum.std(unbiased=False)),
         'entropy_bits':float(-(p*np.log2(p)).sum()),'mean_abs_gradient':mean(gradients) if gradients else 0.,
         'clip_fraction':float(((x<0)|(x>1)).float().mean()),'mean_tensor':float(x.mean()),'min_tensor':float(x.min()),'max_tensor':float(x.max())}
    if y.shape[1]==3:
        rg=y[:,0]-y[:,1];yb=(y[:,0]+y[:,1])/2-y[:,2]
        out['colorfulness']=float(torch.sqrt(rg.var(unbiased=False)+yb.var(unbiased=False))+.3*torch.sqrt(rg.mean()**2+yb.mean()**2))
        out.update({f'mean_{c}':float(y[:,i].mean()) for i,c in enumerate('RGB')})
    return out

def measure(x,ref=None,models=None,selected=None):
    row=descriptors(x)
    if selected is not None:
        always={'mean_tensor','min_tensor','max_tensor'}
        row={k:v for k,v in row.items() if k in selected or k in always or (k.startswith('mean_') and k[-1:] in 'RGB' and 'rgb_means' in selected)}
    if ref is not None and x.shape==ref.shape and (selected is None or bool(set(selected)&{'psnr','ssim','psnr_rgb','mae_rgb','mse_rgb'})):
        row.update(image_metrics(x.clamp(0,1),ref))
        for i,c in enumerate('RGB'):
            mse=row['mse_rgb'][i]
            row['psnr_'+c]=100. if mse==0 else -10*math.log10(mse)
            row['mae_'+c]=row['mae_rgb_8bit'][i]
            row['mse_'+c]=row['mse_rgb'][i]
        if selected is not None:
            for k in ('psnr','ssim'):
                if k not in selected:row.pop(k,None)
            for prefix,option in [('psnr_','psnr_rgb'),('mae_','mae_rgb'),('mse_','mse_rgb')]:
                if option not in selected:
                    for k in list(row):
                        if k.startswith(prefix):row.pop(k)
    if models and x.shape[1]==3:
        for name,metric in models.items():
            if metric is None:continue
            if name in ('lpips','dists') and ref is None:continue
            try:row[name]=float(metric(x.clamp(0,1),ref).item() if name in ('lpips','dists') else metric(x.clamp(0,1)).item())
            except Exception as e:row[name+'_error']=str(e)[:200]
    return row

def compare(run,items,baseline,candidate,device='cpu',iqa=(),dataset_root=None,selected=None,label=''):
    from developer import folders
    if baseline==candidate:raise ValueError('Choose two distinct candidate IDs.')
    if label and (Path(label).name!=label or label in ('.','..')):raise ValueError('Use a simple comparison label.')
    dest=run/'Comparison'/(baseline+'__vs__'+candidate+('--'+label if label else ''))
    if selected is not None:
        iqa=[m for m in iqa if m in selected]
    dest.mkdir(parents=True,exist_ok=False)
    rows=[];status={k:'NOT_REQUESTED' for k in ('lpips','dists','niqe','brisque','piqe')};models={}
    if iqa:
        try:import pyiqa
        except ImportError:status.update({k:'NOT_COMPUTED: pyiqa not installed' for k in iqa})
        else:
            for name in iqa:
                try:models[name]=pyiqa.create_metric(name,device=device);status[name]='enabled'
                except Exception as e:status[name]='NOT_COMPUTED: '+str(e)[:200]
    for sample,_,normal in items:
        d,s,bt,br=folders(run,baseline,sample); _,_,ct,cr=folders(run,candidate,sample)
        x,dm=read_stage(d,device=device,expected_stage='decomnet');y,sm=read_stage(s,device=device,expected_stage='auxiliary')
        from dataset_arrays import read as read_dataset_image
        ref=read_dataset_image(dataset_root,normal,device) if normal and dataset_root else (read_image(normal,device) if normal else None)
        stages={'decomnet':(d,x),'signals':(s,y)}
        groups=[]
        for name,tp,rp in [(baseline,bt,br),(candidate,ct,cr)]:
            r,rm=read_stage(rp,device=device,expected_stage='reconstruction')
            if not tp.exists() or upstream(tp)!=rm['provenance']['tapetum']:
                options=[q/sample for q in (run/'3-Tapetum-Module').iterdir() if (q/sample/'manifest.json').is_file()]
                matches=[q for q in options if upstream(q)==rm['provenance']['tapetum']]
                if not matches:raise ValueError('Missing exact Tapetum input for reconstruction.')
                tp=matches[0]
            t,tm=read_stage(tp,device=device,expected_stage='tapetum')
            if tm['provenance']['decomnet']!=upstream(d) or tm['provenance']['signals']!=upstream(s) or rm['provenance']['tapetum']!=upstream(tp):raise ValueError('Not a controlled comparison.')
            group={**stages,'tapetum':(tp,t),'reconstruction':(rp,r)};groups.append(group)
            for stage,(_,maps) in group.items():
                for key,tensor in maps.items():
                    target=x['low'] if key=='recon_low' else ref if key in ('I_base','enhanced') else None
                    rows.append({'sample':sample,'candidate':name,'stage':stage,'tensor':key,**measure(tensor,target,models if key in ("low","recon_low","I_base","enhanced") else None,selected)})
        # Preview grids fixed tile dimensions; quantitative metrics use NPY only.
        keys=[('decomnet','low'),('decomnet','R'),('decomnet','L'),('signals','HF'),('signals','D'),('tapetum','T'),('tapetum','Lambda'),('tapetum','L_t'),('reconstruction','I_base'),('reconstruction','residual'),('reconstruction','enhanced')]
        w,h=180,130; sheet=Image.new('RGB',(w*len(keys),2*(h+24)),'white');draw=ImageDraw.Draw(sheet)
        for r,group in enumerate(groups):
            for c,(stage,key) in enumerate(keys):
                im=Image.open(group[stage][0]/(key+'.png')).convert('RGB');im.thumbnail((w,h))
                sheet.paste(im,(c*w,r*(h+24)+24));draw.text((c*w+2,r*(h+24)+2),f'{[baseline,candidate][r]} | {key}',fill='black')
        sheet.save(dest/(sample+'.png'))
    keys=sorted({k for row in rows for k in row}); 
    with (dest/'per-image.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    groups={}
    for row in rows:
        group=groups.setdefault((row['candidate'],row['stage'],row['tensor']),[])
        group.append(row)
    means=[]
    for (name,stage,tensor),rr in groups.items():
        means.append({'candidate':name,'stage':stage,'tensor':tensor,'n':len(rr),**{key:mean([r[key] for r in rr if isinstance(r.get(key),(float,int))]) for key in keys if any(isinstance(r.get(key),(float,int)) for r in rr)}})
    with (dest/'mean.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in means for k in r}));writer.writeheader();writer.writerows(means)
    base={(r['stage'],r['tensor']):r for r in means if r['candidate']==baseline}; deltas=[]
    for r in means:
        if r['candidate']!=candidate:continue
        b=base[(r['stage'],r['tensor'])]
        deltas.append({'stage':r['stage'],'tensor':r['tensor'],**{k:r[k]-b[k] for k in r if k!='n' and isinstance(r[k],(float,int)) and isinstance(b.get(k),(float,int))}})
    with (dest/'delta.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in deltas for k in r}));writer.writeheader();writer.writerows(deltas)
    (dest/'manifest.json').write_text(json.dumps({'baseline':baseline,'candidate':candidate,'samples':len(items),'iqa_status':status,'selected_metrics':selected,'reference_available':any(n is not None for _,_,n in items),'diagnostic_reference_assisted':json.loads((run/'dataset.json').read_text()).get('diagnostic_reference_assisted',False),'metrics':'Float32 NPY, bounded RGB for reference IQA; descriptors are not perceptual quality scores.'},indent=2))
    return dest
