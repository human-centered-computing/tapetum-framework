"""Stage 4: independently selectable reconstruction and refinement."""
import torch
from tensor_io import read_stage,write_stage,upstream,code_identity

def run(decom_folder,signal_folder,tapetum_folder,out,model=None,*,weight_id=None,variant='base',device='cpu',hf_signal=True,detail_source='HF',allow_counterfactual=False):
    x,m=read_stage(decom_folder,['low'],device,expected_stage='decomnet')
    s,sm=read_stage(signal_folder,[detail_source],device,expected_stage='auxiliary')
    t,tm=read_stage(tapetum_folder,['T','Lambda','I_base'],device,expected_stage='tapetum')
    if sm['provenance']['decomnet']!=upstream(decom_folder) or tm['provenance']['decomnet']!=upstream(decom_folder) or tm['provenance']['signals']!=upstream(signal_folder):
        raise ValueError('Frozen dependency mismatch.')
    if len({m['sample'],sm['sample'],tm['sample']})!=1:raise ValueError('Sample mismatch.')
    options={'hf':hf_signal,'detail_source':detail_source}
    trained=getattr(model,'developer_training_ablation',None)
    counterfactual=trained is not None and trained!=options
    if counterfactual and not allow_counterfactual:raise ValueError('Refiner inference switches differ from training.')
    if detail_source not in ('HF','L_HF'):raise ValueError('Choose HF or L_HF.')
    if detail_source=='L_HF' and variant.startswith('refine-sis'):raise ValueError('SIS uses input-luminance HF; choose HF.')
    with torch.inference_mode():
        base=t['I_base']
        hf=s[detail_source] if hf_signal else torch.zeros_like(s[detail_source])
        if model is None:
            if variant!='base':raise ValueError('Refinement requires exact checkpoint.')
            residual=torch.zeros_like(base)
        elif variant.startswith('refine-'):
            from model_refinement import structural_information_signal
            if hf_signal and variant.startswith('refine-sis'):hf,_=structural_information_signal(x['low'],hf)
            residual=model.refine_net(torch.cat([base,hf,t['T']],1))
        else:
            residual=model.refine_net(torch.cat([x['low'],base,t['T'],t['Lambda'],hf],1))
        raw=base+residual; enhanced=raw.clamp(0,1)
    return write_stage(out,{'I_base':base,'residual':residual,'raw':raw,'enhanced':enhanced},stage='reconstruction',sample=m['sample'],
        provenance={'decomnet':upstream(decom_folder),'signals':upstream(signal_folder),'tapetum':upstream(tapetum_folder),'checkpoint':weight_id,
                    'variant':variant,**options,'training_ablation':trained,'inference_counterfactual':counterfactual,'code':code_identity(__file__)},modes={'I_base':'positive','residual':'signed','raw':'positive'})
