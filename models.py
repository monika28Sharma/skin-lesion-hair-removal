"""DenoiseNet and HairRemovalNet exactly as in Table 4 (40,451 and 77,379 parameters)."""
import torch
import torch.nn as nn


class DenoiseNet(nn.Module):
    """Conv(3->64) ReLU Conv(64->64) ReLU Conv(64->3), output = x + residual."""
    def __init__(self, ch=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class HairRemovalNet(nn.Module):
    """2-layer encoder + 2-layer decoder at full resolution, output = x + residual."""
    def __init__(self, ch=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x):
        return x + self.decoder(self.encoder(x))


class HairPipeline(nn.Module):
    """Inference wrapper: DenoiseNet then HairRemovalNet, output clipped to [0, 1]."""
    def __init__(self, denoise, hair):
        super().__init__()
        self.denoise, self.hair = denoise, hair

    def forward(self, x):
        return self.hair(self.denoise(x)).clamp(0, 1)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("DenoiseNet", count_params(DenoiseNet()), "(Table 4: 40,451)")
    print("HairRemovalNet", count_params(HairRemovalNet()), "(Table 4: 77,379)")
