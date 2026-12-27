"""Matched architectures. Only Linear / Conv2d weights are quantized."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("FP32", "W8", "T3", "B1")
SUPPORTED = (*MODES, "W4")
DEFAULTS = {"gcn": 32, "cnn": 16, "gpt": 96}
CONTEXT = 64


@torch.no_grad()
def quantize(w, mode):
    """One gain per output row / convolution filter. Threshold 0.7 * mean |w|."""
    dims = tuple(range(1, w.ndim))
    v = w.abs()
    a = v.mean(dims, keepdim=True)
    if mode == "B1":
        q = torch.where(w >= 0, 1.0, -1.0)
    elif mode == "T3":
        mask = v > 0.7 * a
        q = torch.sign(w) * mask
        a = (v * mask).sum(dims, keepdim=True) / mask.sum(dims, keepdim=True).clamp_min(1)
    elif mode in ("W8", "W4"):
        limit = 127 if mode == "W8" else 7
        a = (v.amax(dims, keepdim=True) / limit).clamp_min(1e-12)
        q = (w / a).round().clamp_(-limit, limit)
    else:
        raise ValueError(mode)
    return q, a


def weight(m):
    if m.mode == "FP32":
        return m.weight
    q, s = quantize(m.weight, m.mode)
    value = q * s
    # Exact quantized forward values and identity surrogate gradient.
    if torch.is_grad_enabled():
        return value + (m.weight - m.weight.detach())
    return value


class Linear(nn.Linear):
    mode = "FP32"

    def forward(self, x):
        return F.linear(x, weight(self), self.bias)


class Conv(nn.Conv2d):
    mode = "FP32"

    def forward(self, x):
        return self._conv_forward(x, weight(self), self.bias)


def set_mode(net, mode):
    if mode not in SUPPORTED:
        raise ValueError(mode)
    for m in net.modules():
        if isinstance(m, (Linear, Conv)):
            m.mode = mode
    return net


class GCN(nn.Module):
    """Two normalized message-passing steps. No labels in the graph features."""

    def __init__(self, width):
        super().__init__()
        self.up = Linear(1433, width, bias=False)
        self.down = Linear(width, 7, bias=False)
        for m in [self.up, self.down]:
            nn.init.xavier_uniform_(m.weight)

    def forward(self, x, adj):
        if self.training:
            x = torch.sparse_coo_tensor(
                x.indices(), F.dropout(x.values(), 0.5, True), x.shape, is_coalesced=True
            )
        h = torch.sparse.mm(x, weight(self.up).T)
        h = F.relu(torch.sparse.mm(adj, h))
        h = F.dropout(h, 0.5, self.training)
        return torch.sparse.mm(adj, self.down(h))


class CNN(nn.Module):
    def __init__(self, width):
        super().__init__()

        def conv(a, b):
            return nn.Sequential(Conv(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

        self.net = nn.Sequential(
            conv(1, width),
            nn.MaxPool2d(2),
            conv(width, 2 * width),
            nn.MaxPool2d(2),
            conv(2 * width, 4 * width),
            conv(4 * width, 4 * width),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Dropout(0.20),
            Linear(4 * width * 9, 10),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.qkv = Linear(d, 3 * d, bias=False)
        self.proj = Linear(d, d, bias=False)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(Linear(d, 4 * d, bias=False), nn.GELU(), Linear(4 * d, d, bias=False))
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.proj(z.transpose(1, 2).contiguous().view(b, t, d)))
        return x + self.drop(self.mlp(self.n2(x)))


class GPT(nn.Module):
    """Three pre-norm decoder blocks. Input/output embedding is tied and stays floating."""

    def __init__(self, d):
        super().__init__()
        if d % 4:
            raise ValueError("width must be divisible by 4")
        self.tok = nn.Embedding(65, d)
        self.pos = nn.Parameter(torch.empty(1, CONTEXT, d))
        self.blocks = nn.Sequential(*[Block(d) for _ in range(3)])
        self.norm = nn.LayerNorm(d)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)
        for block in self.blocks:
            for m in [block.proj, block.mlp[-1]]:
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(6))

    def forward(self, x):
        h = self.tok(x) + self.pos[:, : x.size(1)]
        return F.linear(self.norm(self.blocks(h)), self.tok.weight)


def create(arch, mode="FP32", width=0):
    net = {"gcn": GCN, "cnn": CNN, "gpt": GPT}[arch](width or DEFAULTS[arch])
    return set_mode(net, mode)
