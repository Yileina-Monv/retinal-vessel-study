"""Tile-level interventions for the 2026-12-23 extension. No study data required.

Pass a frozen U-Net, one normalized NCHW tile and normalized xy coordinates
(N by 2, align_corners=False) to read_tile. Device and precision are the caller's
choice. The self-test uses only a small random CPU model and synthetic inputs.
"""
from itertools import product
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scale_bc_20261217" / "replay"))
from common import up
from gridded import back
from lattice import merge, pack, run_grid
from model import UNet
from paired import tail

SCALES = dict(zip("nzahbt", (1, 1.5, 1.875, 2.25, 2.625, 3)))
RADII = {"r100": 1, "r125": 1.25, "r150": 1.5, "r175": 1.75, "r200": 2,
         "s125": 1.25, "s150": 1.5}


def stencil(radius, sham, like):
    """Three taps on five sites. The sham keeps the original tap centroids."""
    axis = torch.arange(-2, 3, dtype=like.dtype, device=like.device)
    if not sham:
        return (1 - (axis[None] - radius*axis[1:4, None]).abs()).clamp_min(0)
    v = (radius-1)*(2-radius)
    w = axis.new_zeros((3, 5))
    w[0, :3] = w[2, 2:] = axis.new_tensor([v/2, 1-v, v/2])
    w[1, 2] = 1
    return w


def early(m, x, radius, sham=False):
    state = {}
    for i, layer in enumerate(m.encoders):
        if i < 2:
            for j in (0, 3):
                kernel = layer[j].weight
                with torch.autocast(device_type=x.device.type, enabled=False):
                    t = stencil(radius, sham, kernel)
                    w = t.T @ (kernel.reshape(-1, 3, 3) @ t)
                x = F.conv2d(x, w.reshape(*kernel.shape[:2], 5, 5), padding=2)
                x = F.relu(layer[j+1](x))
        else:
            x = layer(x)
        state[f"E{i}" if i < 4 else "B"] = x
        if i < 4:
            x = F.max_pool2d(x, 2)
    return tail(m, state, "B")


def settings(study):
    if study == "lattice":
        yield from product((2, 3), repeat=4)
    elif study == "integer":
        for a, b, p in product((1, 2), repeat=3):
            yield a, b, p, p
    else:
        raise ValueError(study)


def logits(m, tile, study):
    if study == "runs":
        for s, scale in SCALES.items():
            x = up(tile, scale)
            yield s+"_r100", m(x)
            if scale > 1:
                for k, r in RADII.items():
                    if k != "r100":
                        yield s+"_"+k, early(m, x, r, k.startswith("s"))
    else:
        x = up(tile, 4.5 if study == "lattice" else 3)
        for a, b, p, d in settings(study):
            yield f"G{a}{b}{p}{d}", run_grid(m, x, b, p, d, True, {"E0": a, "E1": a})


@torch.inference_mode()
def read_tile(m, tile, xy, study):
    if tile.shape[:2] != (1, 3) or tile.shape[-1] != tile.shape[-2] or tile.shape[-1] % 128:
        raise ValueError("Supply one square RGB tile with side divisible by 128")
    out = {}
    for name, y in logits(m, tile, study):
        for mode, prob in (("area", back(y, tile.shape[-1])[:, None]), ("direct", y.float().sigmoid())):
            out[name+"_"+mode] = F.grid_sample(prob, xy.float()[None, None],
                                                align_corners=False)[0, 0, 0]
    return out


def dense(m, x, a, b, p, d):
    """Independent convolution check by dilation instead of splitting phases."""
    def block(x, layer, step):
        for j in (0, 3):
            z = F.conv2d(x, layer[j].weight, padding=step, dilation=step)
            x = F.relu(layer[j+1](z))
        return x

    skips = []
    for i, layer in enumerate(m.encoders):
        x = block(x, layer, a if i < 2 else b)
        if i < 4:
            skips.append(x)
            x = merge(F.max_pool2d(pack(x, p), 2), p)
    for dec, conv, skip in zip(m.decoders, m.ups, reversed(skips)):
        y = merge(conv(pack(x, p)), p)
        x = block(torch.cat((y, skip), 1), dec, d)
    return m.head(x)


@torch.inference_mode()
def test():
    torch.manual_seed(20261223)
    m = UNet(widths=(2, 4, 4, 4, 4), groups=2).double().eval()
    x = torch.randn(1, 3, 96, 96, dtype=torch.float64)
    for key, r in RADII.items():
        t = stencil(r, key.startswith("s"), x)
        pos = x.new_tensor([-2, -1, 0, 1, 2])
        centers = (1 if key.startswith("s") else r)*pos[1:4]
        var = (r-1)*(2-r)
        torch.testing.assert_close(t.sum(1), torch.ones_like(centers))
        torch.testing.assert_close(t @ pos, centers)
        torch.testing.assert_close(t @ pos.square()-centers.square(), x.new_tensor([var, 0, var]))
    for study in ("lattice", "integer"):
        for a, b, p, d in settings(study):
            y = run_grid(m, x, b, p, d, True, {"E0": a, "E1": a})
            torch.testing.assert_close(y, dense(m, x, a, b, p, d), atol=1e-8, rtol=1e-8)
    for r in (1, 2):
        torch.testing.assert_close(early(m, x, r), dense(m, x, r, 1, 1, 1))
    tile = torch.randn(1, 3, 128, 128)
    xy = torch.tensor([[0., 0.], [-0.24, 0.19], [0.8, 0.7]])
    m.float()
    runs, grid, integer = (read_tile(m, tile, xy, s) for s in ("runs", "lattice", "integer"))
    if list(map(len, (runs, grid, integer))) != [72, 32, 16]:
        raise ValueError("Missing treatments")
    for mode in ("area", "direct"):
        torch.testing.assert_close(runs["t_r100_"+mode], integer["G1111_"+mode])
        torch.testing.assert_close(runs["t_r200_"+mode], integer["G2111_"+mode], atol=1e-4, rtol=1e-4)
    print("OK. 7 stencils, 24 lattice states, 120 readouts and both 3x anchors.")


if __name__ == "__main__":
    test()
