"""Raw float metrics, per-image means; exact MSE=0 uses legacy 100 dB convention."""
import torch
from losses import ssim_loss

def image_metrics(pred, target):
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[0] != 1:
        raise ValueError("Expected one aligned RGB image pair.")
    diff=(pred-target).float()
    mse=diff.square().mean().item()
    return {"psnr": 100.0 if mse==0 else -10.0*__import__('math').log10(mse),
            "ssim": float((1-ssim_loss(pred,target)).item()),
            "mae_rgb_8bit": (diff.abs().mean(dim=(0,2,3))*255).tolist(),
            "mse_rgb":diff.square().mean(dim=(0,2,3)).tolist()}
