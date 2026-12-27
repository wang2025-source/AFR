"""Core spatial, histogram, and polarity-invariant operators for AFR."""
import torch
import torch.nn.functional as F


def grid(x):
    return torch.stack(
        torch.meshgrid(
            *(torch.arange(n, device=x.device, dtype=x.dtype) for n in x.shape[-2:]),
            indexing="ij",
        )
    )[None]


def warp(x, flow):
    h, w = flow.shape[-2:]
    coords = (grid(flow) + flow) * flow.new_tensor([2 / (h - 1), 2 / (w - 1)])[None, :, None, None] - 1
    return F.grid_sample(x, coords.flip(1).movedim(1, -1), padding_mode="border", align_corners=True)


def resize_flow(flow, shape):
    scale = flow.new_tensor([a / b for a, b in zip(shape, flow.shape[-2:])])
    return F.interpolate(flow, shape, mode="bilinear", align_corners=False) * scale[None, :, None, None]


def avg(x, n):
    return F.avg_pool2d(x, n, 1, n // 2, count_include_pad=False)


def distribution(x):
    idx = (x.flatten(1) * 255).round().long().clamp(0, 255)
    return x.new_zeros(len(x), 256).scatter_add_(1, idx, torch.ones_like(idx, dtype=x.dtype)) / idx.size(1)


def remap(y, ir, v, amount):
    def smooth(h):
        h = F.avg_pool1d(h[:, None], 5, 1, 2, count_include_pad=False)[:, 0] + 1e-4
        h = h / h.sum(1, keepdim=True)
        return h.cumsum(1) - 0.5 * h

    src = smooth(distribution(y))
    target = smooth(0.5 * (distribution(ir) + distribution(v)))
    j = torch.searchsorted(target, src).clamp(1, 255)

    def interp(lut, x):
        i = x.long().clamp(0, 254)
        return torch.lerp(lut.gather(1, i), lut.gather(1, i + 1), x - i)

    lo = target.gather(1, j - 1)
    lut = (j - 1 + ((src - lo) / (target.gather(1, j) - lo).clamp_min(1e-6)).clamp(0, 1)) / 255
    z = interp(lut, 255 * y.flatten(1)).view_as(y)
    return torch.lerp(y, z, amount)


def differential(x):
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    dy = p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]
    dx = p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]
    return torch.cat([dy, dx], 1)


def descriptor(x):
    d = differential(x)
    u, v = d.chunk(2, 1)
    energy = d.square().sum(1, keepdim=True)
    return torch.cat([u.square() - v.square(), 2 * u * v, energy], 1) / (energy + 0.0006)
