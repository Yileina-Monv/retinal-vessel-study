"""Synthetic CPU checks for the original probe, grid and intervention code."""
import numpy as np
import torch
from torch.nn import functional as F

from bands import bands
from common import threshold
from lattice import merge, pack, run_grid
from model import UNet
from paired import collect, read, tail
from pooling import STAGES, held
from signal_test import FOCUS, patch_all


@torch.inference_mode()
def test_mechanism():
    torch.manual_seed(20261217)
    model = UNet().eval()
    base = torch.randn(1, 3, 64, 64) * .05
    line = base.clone()
    line[:, 1, 12:52, 30:33] -= .5
    states = []
    for size in (64, 96):
        x, y = [F.interpolate(a, (size, size), mode="bilinear", align_corners=False)
                for a in (base, line)]
        erased, intact = collect(model, x), collect(model, y)
        assert list(intact) == STAGES and len(STAGES) == 21
        states.append(intact["E3"])
        torch.testing.assert_close(intact["logit"], model(y))
        for cut in ("rgb", "P2", "E3", "B", "D2", "D0"):
            torch.testing.assert_close(tail(model, intact, cut), model(y))
        for j in range(4):
            torch.testing.assert_close(held(intact, intact, j), intact[f"P{j}"])

        # Check every state against a separate direct decode. Bit 8 is the E3 skip.
        patched = dict(patch_all(model, x, y, active=True, verify=True, focus=True))
        assert set(patched) == set(FOCUS)
        for mask, actual in patched.items():
            z = (intact if mask & 16 else erased)["B"]
            for j, i in enumerate((3, 2, 1, 0)):
                skip = (intact if mask & (1 << i) else erased)[f"E{i}"]
                z = model.decoders[j](torch.cat([model.ups[j](z), skip], dim=1))
            torch.testing.assert_close(actual, read(model.head(z)))
        assert not torch.equal(patched[31], patched[23])

    # Verify cosine decomposition and all-phase packing independently of any photograph.
    b = bands(*states)
    torch.testing.assert_close(b["common"] + b["detail"] - b["native"], states[1])
    grid = F.interpolate(line, scale_factor=3, mode="bilinear", align_corners=False)
    for pitch in (2, 3):
        tiled = pack(grid, pitch)
        assert tiled.numel() == grid.numel()
        torch.testing.assert_close(merge(tiled, pitch), grid)
        expected = merge(model(tiled), pitch)
        torch.testing.assert_close(run_grid(model, grid, pitch, pitch, pitch, tied=False), expected)
    # A boundary tie may leave part of the 15 per mille allowance unused.
    bg = np.array([.95, .9, .9, .9, .1])
    assert (bg > threshold(bg, 200)).sum() == 1


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    test_mechanism()
    print("PASS | synthetic CPU | 21 probes | 8 masks at both scales | cosine bands | 2 grid pitches")
