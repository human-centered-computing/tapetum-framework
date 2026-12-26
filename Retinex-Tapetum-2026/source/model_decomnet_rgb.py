"""RetinexNet DecomNet architecture independently expressed in PyTorch.

Wei et al., BMVC 2018; author reference https://github.com/weichen582/RetinexNet/blob/master/model.py
Same max-RGB input cue, 9x9 shallow convolution, five 3x3/64 ReLU layers,
and sigmoid projection; the intentional architecture change is six output
channels instead of four (RGB reflectance and RGB illumination).
"""
import torch
import torch.nn as nn

class RetinexNetRGBDecom(nn.Module):
    def __init__(self, illumination_channels=3):
        super().__init__()
        if illumination_channels not in (1,3):raise ValueError("Illumination must have 1 or 3 channels")
        self.illumination_channels=illumination_channels
        # Avoid shape-dependent constructor random draws influencing shared trunk initialization.
        with torch.random.fork_rng(devices=[]):
            self.shallow=nn.Conv2d(4,64,kernel_size=9,padding=4)
            self.features=nn.Sequential(*(nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.ReLU()) for _ in range(5)))
            self.projection=nn.Conv2d(64,3+illumination_channels,3,padding=1)
        for layer in self.modules():
            if isinstance(layer,nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    def forward(self,rgb):
        if rgb.ndim!=4 or rgb.shape[1]!=3:raise ValueError("Expected N x 3 x H x W RGB")
        merged=torch.cat([rgb.amax(dim=1,keepdim=True),rgb],dim=1)
        out=torch.sigmoid(self.projection(self.features(self.shallow(merged))))
        return out[:,:3],out[:,3:]
