"""Stage 2: immutable deterministic auxiliary signals; no model training."""
import torch
from tensor_io import read_stage,write_stage,upstream,code_identity
from model import high_frequency_luminance,rgb_to_luminance

def run(decom_folder,out,device='cpu',pool_size=15):
    if pool_size<1 or pool_size%2!=1:raise ValueError('HF pool requires positive odd size.')
    x,m=read_stage(decom_folder,['low','L'],device,expected_stage='decomnet')
    with torch.inference_mode():
        hf=high_frequency_luminance(x['low'],pool_size)
        darkness=(1-rgb_to_luminance(x['L'])).clamp(0,1)
        # Explicit additional signed illumination HF; does not replace original HF.
        illumination_hf=high_frequency_luminance(x['L'],pool_size)
    return write_stage(out,{'HF':hf,'D':darkness,'L_HF':illumination_hf},stage='auxiliary',sample=m['sample'],
        provenance={'decomnet':upstream(decom_folder),'pool_size':pool_size,'code':code_identity(__file__)},modes={'HF':'signed','L_HF':'signed'})
