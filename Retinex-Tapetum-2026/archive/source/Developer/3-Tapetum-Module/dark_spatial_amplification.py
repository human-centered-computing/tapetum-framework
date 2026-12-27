"""Darkness-gated spatial amplification independently replaceable."""
import torch

def spatial_amplification(model,L,D,enabled=True):
    strength=model.lambda_map_net.lambda_max*model.lambda_map_net.net(torch.cat([L,D],1))
    return strength,strength*D if enabled else strength
