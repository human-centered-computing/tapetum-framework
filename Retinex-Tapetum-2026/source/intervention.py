"""Reference-assisted RGB channel intervention; NEVER a benchmark or training set."""
import torch

def mix_channels(low,normal,channels):
    """Copy selected RGB channels exactly, preserving dtype and all other bytes."""
    if low.shape!=normal.shape or low.ndim not in (3,4) or low.shape[-3]!=3 or low.dtype!=normal.dtype:
        raise ValueError("Aligned RGB tensors of the same dtype required.")
    if channels=="NONE":
        channels=""
    if any(ch not in "RGB" for ch in channels) or len(set(channels))!=len(channels):
        raise ValueError("Use NONE or a unique RGB subset.")
    hybrid=low.clone()
    for ch in channels:
        hybrid[..., "RGB".index(ch),:,:]=normal[..., "RGB".index(ch),:,:]
    return hybrid

def channel_mae_8bit(candidate,normal):
    diff=(candidate.float()-normal.float()).abs()
    if candidate.dtype!=torch.uint8:
        diff=diff*255
    dims=tuple(i for i in range(diff.ndim) if i!=diff.ndim-3)
    return diff.mean(dim=dims).tolist()
