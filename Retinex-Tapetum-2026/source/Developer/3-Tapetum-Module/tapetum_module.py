"""Stage 3: independent RGB, spatial, darkness feature and darkness gate controls."""
import torch
from rgb_attention import rgb_attention
from dark_spatial_amplification import spatial_amplification
from tensor_io import read_stage,write_stage,upstream,code_identity

def tapetum_forward(model,low,R,L,D,*,rgb=True,dark=True,spatial=True,d_signal=True,fixed_gain=1.):
    from model_signed import SignedRetinexTapetum,signed_illumination
    if fixed_gain<0 or not __import__('math').isfinite(fixed_gain):raise ValueError('Invalid fixed spatial gain.')
    feature=D if d_signal else torch.zeros_like(D)
    effective_dark=dark and spatial and d_signal
    T=rgb_attention(model,low,L,feature,rgb)
    if spatial:
        strength,gain=spatial_amplification(model,L,feature,effective_dark)
    else: strength=torch.full_like(L,fixed_gain);gain=strength
    if not rgb and not spatial:
        # Both learned branches disabled: identity illumination (no implicit boost).
        strength=torch.zeros_like(L);gain=torch.zeros_like(L);Lt=L
    elif isinstance(model,SignedRetinexTapetum):
        Lt=signed_illumination(L,T,strength,feature,effective_dark,max(model.lambda_max,fixed_gain if not spatial else 0))
    else: Lt=L*(1+gain*T)
    return {'T':T,'strength':strength,'Lambda':gain,'L_t':Lt,'I_base':R*Lt}

def run(decom_folder,signal_folder,out,model,*,weight_id,variant,device='cpu',rgb=True,dark=True,spatial=True,d_signal=True,fixed_gain=1.,allow_counterfactual=False):
    x,m=read_stage(decom_folder,['low','R','L'],device,expected_stage='decomnet')
    s,sm=read_stage(signal_folder,['D'],device,expected_stage='auxiliary')
    if sm['sample']!=m['sample'] or sm['provenance']['decomnet']!=upstream(decom_folder):raise ValueError('Frozen dependency mismatch.')
    trained=getattr(model,'developer_training_ablation',None)
    options={'rgb':rgb,'dark':dark,'spatial':spatial,'d_signal':d_signal,'fixed_gain':fixed_gain}
    counterfactual=trained is not None and trained!=options
    if counterfactual and not allow_counterfactual:raise ValueError('Inference switches differ from training ablation. Explicit allow-counterfactual required.')
    with torch.inference_mode(): result=tapetum_forward(model,**{k:x[k] for k in ('low','R','L')},D=s['D'],**options)
    return write_stage(out,result,stage='tapetum',sample=m['sample'],
        provenance={'decomnet':upstream(decom_folder),'signals':upstream(signal_folder),'checkpoint':weight_id,'variant':variant,
                    **options,'effective_dark_gate':dark and spatial and d_signal,'training_ablation':trained,'inference_counterfactual':counterfactual,
                    'code':code_identity(__file__,__import__('rgb_attention').__file__,__import__('dark_spatial_amplification').__file__)},modes={'T':'signed','strength':'positive','Lambda':'positive','L_t':'positive','I_base':'positive'})
