"""Explicit provisional training defaults copied from the original paired profiles.

No environment lookups, directories, downloads, or training at import time.
The six old paired profiles were identical; these are reference values, not
new optimized hyperparameters. Review before running research experiments.
"""
from dataclasses import dataclass, asdict

# Original objective constants.
W_CHAR, W_SSIM, W_COLOR, W_CHROMA = 1.0, 0.35, 0.06, 0.12
W_ATTN, W_EDGE, W_DARK_NOISE, W_LPIPS = 0.012, 0.04, 0.01, 0.08
LPIPS_LOSS_RESIZE = 256
W_RECON_LOW, W_RECON_HIGH, W_REFLECT = 1.0, 0.85, 0.06
W_SMOOTH_LOW, W_SMOOTH_HIGH, W_SMOOTH_ENH = 0.08, 0.08, 0.06

VARIANTS = ("baseline", "full", "no-rgb", "no-dark", "neither", "refine-hf", "refine-sis", "refine-hf-lite", "refine-sis-lite")
TRAINED_ABLATION = ("full", "no-rgb", "no-dark", "neither")

@dataclass(frozen=True)
class TrainConfig:
    dataset_root: str
    run_dir: str
    variant: str = "full"
    epochs: int = 120
    batch_size: int = 2
    crop_size: int = 256
    base: int = 128
    learning_rate: float = 0.00046948014087030786
    min_lr: float = 2.12826357198832e-05
    lambda_max: float = 1.35
    grad_clip: float = 3.0
    val_ratio: float = 0.10
    seed: int = 42
    split_seed: int = 42
    lpips_weight: float = W_LPIPS
    patience: int = 45
    objective: str = "full"
    device: str = "auto"
    allow_lpips_download: bool = False

    def validate(self):
        if self.objective not in ("full","simple") or (self.objective=="simple" and self.lpips_weight!=0):
            raise ValueError("Simple objective requires zero LPIPS training weight.")
        if self.variant not in VARIANTS:
            raise ValueError("Unknown model variant.")
        if min(self.epochs,self.batch_size,self.crop_size,self.base,self.patience) < 1 or self.crop_size < 2:
            raise ValueError("Invalid training dimensions.")
        if not 0 < self.val_ratio < 1 or not 0 < self.min_lr <= self.learning_rate or self.lambda_max < 0 or self.lpips_weight < 0:
            raise ValueError("Invalid optimization settings.")
        return self

    def experiment_settings(self):
        """All scientific and schedule settings used to reject incompatible resume."""
        settings = asdict(self)
        for key in ("dataset_root", "run_dir", "device", "allow_lpips_download"):
            settings.pop(key)
        return settings
