"""Read-only check of the private handoff after copying all files to another machine.
Does not import torch, run the notebook, unpack patient files or access the network.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from colab_l4 import KIT, archived_windows
from drive_checkpoint21 import TAGS, checked
from pack_colab21 import pack


def verify(folder):
    if not __debug__:
        raise RuntimeError("Run without -O so the validation checks are enabled")
    folder = Path(folder).resolve(strict=True)
    data = json.loads((folder / "handoff.sha256.json").read_bytes())
    files = {f["file"]: f for f in data["files"]}
    assert len(files) == len(data["files"]) == 17
    assert data["required_gpu"] == "L4" and data["private_kit_sha256"] == KIT
    assert data["local_complete"] == dict(stage="grid20", weight="I27", completed=72,
                                          total=121, archive="BC20-local-0072.zip")
    for name, entry in files.items():
        path = (folder / name).resolve(strict=True)
        assert path.parent == folder and path.name == name
        assert path.stat().st_size == entry["bytes"], name
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"], name

    parts = json.loads((folder / "parts.json").read_bytes())
    assert parts["combined"] == KIT and len(parts["parts"]) == 7
    h = hashlib.sha256()
    for i in range(1, 8):
        name = f"PR26-219-private.zip.{i:03d}"
        assert parts["parts"][name][:2] == [files[name]["bytes"], files[name]["sha256"]]
        with (folder / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
    assert h.hexdigest() == KIT

    nb = json.loads((folder / "BC20_L4.ipynb").read_bytes())
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    source = "".join(nb["cells"][1]["source"])
    ast.parse(source)
    with tempfile.TemporaryDirectory() as scratch:
        code_hash = pack(Path(scratch) / "code.zip")
    assert code_hash == files["BC20-L4-code.zip"]["sha256"]
    assert f'expected = "{code_hash}"' in source

    old = checked((folder / "BC20-local-0049.zip").read_bytes())
    new = checked((folder / "BC20-local-0072.zip").read_bytes())
    assert len(old) == 98 and all(new[k] == val for k, val in old.items())
    assert len(archived_windows(folder)) == 72
    with zipfile.ZipFile(folder / "BC20-baseline.zip") as z:
        records = json.loads(z.read("SHA256.json"))
        for name in ("space20", "phase20", "readout20", "content20", "kernel20"):
            entries = json.loads(z.read(f"continuation/summary/audit20_{name}.json"))["results"][0]["files"]
            assert len(entries) == len(TAGS) and {e["tag"] for e in entries} == set(TAGS)
            for e in entries:
                blob = z.read(e["archive"])
                assert hashlib.sha256(blob).hexdigest() == e["sha256"] == records[e["archive"]]
    print("PASS 17 files, 7 input parts, matching notebook and code, 25 baselines, 72 complete pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the original handoff.sha256.json and 17 files")
    verify(parser.parse_args().folder)
