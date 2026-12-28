"""Formula-labelled, fixed-scale previews of saved raw model outputs.
Does not modify model, checkpoint, metric inputs, or individual PNG/NPY files.
"""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PANELS = (
    ('Input', 'Input (X)', 'RGB low-light input'),
    ('Normal', 'Normal (Y)', 'RGB reference'),
    ('Enhanced', 'Enhanced', 'clip(R * L_t + residual, 0, 1)'),
    ('Reflectance', 'Reflectance (R)', 'DecomNet: RGB reflectance'),
    ('Illumination', 'Illumination (L)', 'DecomNet: RGB illumination'),
    ('DarknessPrior', 'Darkness Prior (D)', 'D = 1 - luminance(L)'),
    ('SpatialStrength', 'Amplification Network Output (H)', 'H = tanh(F_Lambda([L, D]))'),
    ('IlluminationHeadroom', 'Illumination Headroom', '1 - max_RGB(L) (shared budget)'),
    ('SelectedGate', 'Selected Gate (G)', 'G = min(L) if H<0, else 1-max(L)'),
    ('DarknessGatedSpatialAmplificationMap', 'Darkness-Gated Spatial Map', 'Lambda = H * G'),
    ('RGBAttentionMap', 'RGB Attention Map (T)', 'T = sigmoid(F_T(features))'),
    ('TapetumIncrement', 'Tapetum Increment', 'Delta L = Lambda * T'),
    ('RelitIllumination', 'Relit Illumination (L_t)', 'L_t = L + Lambda * T'),
    ('Base', 'Base Reconstruction', 'I_base = R * L_t'),
    ('CleanReflectance', 'Clean Reflectance', 'Wiener(R)'),
    ('CleanIllumination', 'Clean Illumination', 'Wiener(L)'),
    ('WienerHighFrequency', 'Wiener High Frequency', 'Signed high-frequency luminance'),
    ('Residual', 'Residual Refinement', 'RGB residual: [-0.08, +0.08]'),
)
SIGNED = {'SpatialStrength', 'DarknessGatedSpatialAmplificationMap', 'TapetumIncrement', 'WienerHighFrequency', 'Residual'}

def make_preview(folder, output=None):
    folder = Path(folder)
    output = Path(output) if output else folder / 'Preview-Formulas.png'
    raw={}
    switch_file=folder/'NetworkSwitches.json'
    switches=json.loads(switch_file.read_text()) if switch_file.is_file() else None
    notes=switches['bypasses'] if switches else {}
    hf26=switches.get('attention_high_frequency') if switches else None
    for name,_,_ in PANELS:
        path=folder/(name+'.npy')
        if path.is_file(): raw[name]=np.load(path,allow_pickle=False)
    # Infer legacy vs shared budget from saved Lambda shape, never relabel old results.
    shared = bool(switches) or ('DarknessGatedSpatialAmplificationMap' in raw and raw['DarknessGatedSpatialAmplificationMap'].shape[-1] == 1)
    if 'Illumination' in raw and 'SpatialStrength' in raw:
        L,H=raw['Illumination'],raw['SpatialStrength']
        lower,upper = (L.min(axis=-1,keepdims=True),1-L.max(axis=-1,keepdims=True)) if shared else (L,1-L)
        if 'SelectedGate' not in raw: raw['SelectedGate']=np.where(H<0,lower,upper)
    panels = [p for p in PANELS if (folder / (p[0]+'.png')).is_file() or p[0]=='SelectedGate' and p[0] in raw]
    if not panels:
        raise ValueError(f'No saved maps: {folder}')
    width, height, cols = 326, 302, 4
    canvas = Image.new('RGB', (width*cols, 100+height*((len(panels)+cols-1)//cols)), '#f3f5f8')
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=22)
    heading = ImageFont.load_default(size=16)
    font = ImageFont.load_default(size=14)
    heading_text='Retinex-Tapetum | L_t = L + Lambda * T'
    if switches:
        heading_text+=' | '+', '.join(label+' '+('ON' if switches['selected'][k] else 'OFF') for k,label in [('rgb_attention','T'),('spatial_amplification','H'),('refinement','Ref'),('wiener_high_frequency','HF')])
    draw.text((16, 8),heading_text,fill='#15243a',font=title)
    rule = 'Lambda (1ch) = H * min_RGB(L) (H<0) or H * (1-max_RGB(L)) (H>=0)' if shared else 'Lambda = H * L (H<0) or H * (1-L) (H>=0)'
    draw.text((16, 42), rule + ' | signed: black negative, gray zero, white positive', fill='#15243a', font=font)
    checks=[]
    for result,needed,calc in [
        ('DarknessGatedSpatialAmplificationMap',('SpatialStrength','SelectedGate'),lambda h,g:h*g),
        ('TapetumIncrement',('DarknessGatedSpatialAmplificationMap','RGBAttentionMap'),lambda lam,t:lam*t),
        ('RelitIllumination',('Illumination','TapetumIncrement'),lambda l,inc:l+inc),
    ]:
        if result in raw and all(k in raw for k in needed):
            checks.append(float(np.max(np.abs(raw[result]-calc(*(raw[k] for k in needed))))))
    if checks:
        err=max(checks)
        draw.text((16,63),f'Raw NPY formula check: {"PASS" if err<=1e-6 else "FAIL"} | max abs error = {err:.2e}',fill='#14633c' if err<=1e-6 else '#b91c1c',font=font)
    for i,(name,label,formula) in enumerate(panels):
        x, y = (i%cols)*width, 100+(i//cols)*height
        draw.rounded_rectangle((x+5,y+3,x+width-5,y+height-4),radius=7,fill='white',outline='#cbd5e1')
        draw.text((x+13,y+10),label,fill='#15243a',font=heading)
        if name=='RGBAttentionMap' and hf26 is not None:formula='T = sigmoid(F_T(features_'+('26' if hf26 else '25')+'))'
        if not shared and name=='IlluminationHeadroom': formula='1 - L (RGB; brightening budget)'
        if not shared and name=='SelectedGate': formula='G = L if H<0, else 1-L'
        draw.text((x+13,y+32),notes.get(name,formula),fill='#a14205' if name in notes else '#334155',font=font)
        if name=='SelectedGate':
            z=np.uint8(np.clip(raw[name],0,1)*255)
            im=Image.fromarray(z[...,0] if z.shape[-1]==1 else z).convert('RGB')
        else:
            with Image.open(folder/(name+'.png')) as saved:
                im=saved.convert('RGB')
        thumb = ImageOps.contain(im, (296,202), method=Image.Resampling.NEAREST)
        canvas.paste(thumb,(x+(width-thumb.width)//2,y+54+(202-thumb.height)//2))
        if name in raw:
            a=raw[name]
            stats=f'Raw min {a.min():+.3f} | max {a.max():+.3f} | std {a.std():.3f}'
            draw.text((x+13,y+258),stats,fill='#334155',font=font)
        scale = ('[-1, +1] (zero = mid-gray)' if name in SIGNED else '[0, 1] (black to white)')
        if name=='Residual': scale='[-0.08, +0.08] (zero = mid-gray)'
        draw.text((x+13,y+279),scale,fill='#334155',font=font)
    output.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(output)
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,help='One saved image/epoch folder or parent directory')
    a=p.parse_args()
    folders = [a.folder] if (a.folder/'Input.png').is_file() else sorted({p.parent for p in a.folder.rglob('Input.png')})
    for folder in folders:
        print(make_preview(folder))
    if not folders:
        p.error('No saved map folders found')

if __name__=='__main__':
    main()
