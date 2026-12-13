"""TAEF2 tiny autoencoder (weights: madebyollin/taef2), defined here to match its state dict."""
from torch import nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def conv(i, o, **kw):
    return nn.Conv2d(i, o, 3, padding=1, **kw)


class Block(nn.Module):
    def __init__(self, pool):
        super().__init__()
        self.conv = nn.Sequential(conv(64, 64), nn.ReLU(), conv(64, 64), nn.ReLU(), conv(64, 64))
        self.pool = nn.Sequential(nn.Conv2d(64, 256, 1, bias=False), nn.GroupNorm(4, 256), nn.ReLU(),
                                  nn.Conv2d(256, 64, 1, bias=False)) if pool else None

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return nn.functional.relu(self.conv(x) + x)


class Stack(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def blocks(n, pool=False):
    return [Block(pool) for _ in range(n)]


def load():
    down = lambda: conv(64, 64, stride=2, bias=False)
    up = lambda: [nn.Upsample(scale_factor=2), conv(64, 64, bias=False)]
    m = nn.Module()
    m.encoder = Stack(conv(3, 64), *blocks(1), down(), *blocks(3), down(), *blocks(3), down(),
                      *blocks(3, True), conv(64, 32))
    m.decoder = Stack(conv(32, 64), nn.ReLU(), *blocks(3, True), *up(), *blocks(3), *up(), *blocks(3), *up(),
                      *blocks(1), conv(64, 3))
    m.load_state_dict(load_file(hf_hub_download("madebyollin/taef2", "taef2.safetensors")))
    return m.eval()
