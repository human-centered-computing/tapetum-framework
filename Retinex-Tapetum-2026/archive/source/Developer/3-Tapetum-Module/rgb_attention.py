"""RGB Tapetum attention is an independently replaceable component."""
import torch

def rgb_attention(model,low,L,D,enabled=True):
    if not enabled:return torch.ones_like(L)
    if not hasattr(model,'tapetum_net'):raise ValueError('RGB attention weights not present.')
    return model.tapetum_net(torch.cat([low,L,D],1))
