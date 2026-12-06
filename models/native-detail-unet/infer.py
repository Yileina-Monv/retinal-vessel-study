"""Infer a native-resolution vessel mask with the packaged checkpoint."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from retinal_m0.inference import tiled_probability
from network import NativeDetailUNet


def load(folder, device="cuda"):
    cfg = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if cfg.get("architecture") == "context":
        from context_model import NativeContextUNet
        net = NativeContextUNet()
    else:
        net = NativeDetailUNet()
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    net.to(device).eval()
    return SimpleNamespace(net=net, device=device, threshold=cfg["threshold"],
        mean=torch.tensor(cfg["mean"])[:, None, None], std=torch.tensor(cfg["std"])[:, None, None])


def probability(rgb, model):
    raw = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    x = ((raw / 255 - model.mean) / model.std) * (raw.amax(0, keepdim=True) > 10)
    h, w = x.shape[-2:]
    x = torch.nn.functional.pad(x, (0, max(0, 512 - w), 0, max(0, 512 - h)))
    prob, _ = tiled_probability(model.net, x, device=model.device, amp=model.device == "cuda")
    return prob[:h, :w].numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load(Path(__file__).resolve().parent, args.device)
    with Image.open(args.image) as im:
        pr = probability(np.asarray(im.convert("RGB")), model)
    Image.fromarray(((pr >= model.threshold) * 255).astype(np.uint8)).save(args.out)
