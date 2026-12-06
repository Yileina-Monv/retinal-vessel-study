"""Native-grid U-Net with one less reduction in encoder and decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from retinal_m0.model import UNet


class NativeDetailUNet(UNet):
    def __init__(self):
        super().__init__()
        self.ups[-1] = nn.Conv2d(64, 32, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False), nn.GroupNorm(4, 16),
            nn.SiLU(), nn.Conv2d(16, 32, 1),
        )
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def initialize(self, original):
        state = dict(original.state_dict())
        kernel = state["ups.3.weight"]
        state["ups.3.weight"] = kernel.mean((2, 3)).T[:, :, None, None].contiguous()
        missing, extra = self.load_state_dict(state, strict=False)
        assert all(key.startswith("detail.") for key in missing) and not extra

    def forward(self, x):
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            if i == 0:
                x = x + self.detail(x)
            if i < 4:
                skips.append(x)
                if i > 0:
                    x = F.max_pool2d(x, 2)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.head(x)
