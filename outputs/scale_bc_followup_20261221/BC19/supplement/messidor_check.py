"""Read-only check of the authorized ADCIS archives. Never downloads or extracts images.
With no flags, inspect file names only. --pixels is for the private compute runtime.
A missing archive or duplicate name must never be treated as a successful recovery.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "retinal-vessel-study/data_checks/maples_dr_2026-09-11/archives"
MASKS = ("Vessels", "Hemorrhages", "BrightUncertains", "RedUncertains")
NEED_SHA = "74f848f8d9d6ee929aa3ebec57519128d2d7a6099220e0511662a0a92dddb595"
LABEL_SHA = "88351ef4942f4772043df9ba794cb2e5c64bdf2410208a6044f2347d42496c68"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def reference(needed, labels):
    data = needed.read_bytes()
    require(digest(data) == NEED_SHA, "The original 60-photo checklist changed")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    targets = {r["messidor_stem"] for r in rows}
    require(len(rows) == len(targets) == 60, "Expected 60 unique IDs")
    names = Counter(labels.namelist())
    groups = {}
    for split, n in (("test", 60), ("train", 138)):
        keys = {PurePosixPath(x).stem for x in names if x.startswith(split + "/Vessels/") and x.endswith(".png")}
        require(len(keys) == n and not keys.intersection(groups), "Unexpected MAPLES split")
        for key in keys:
            for mask in MASKS:
                member = f"{split}/{mask}/{key}.png"
                require(names[member] == 1, "Missing or repeated mask: " + member)
            groups[key] = split
    require(targets == {k for k in groups if groups[k] == "test"}, "Incorrect target IDs")
    return groups


def verify_pixels(photo, labels, key, split, known):
    from PIL import Image
    with Image.open(io.BytesIO(photo)) as im:
        require(im.format == "TIFF" and im.mode == "RGB" and im.n_frames == 1, "Not one RGB TIFF")
        size = im.size
        require(size in {(1440, 960), (2240, 1488), (2304, 1536)}, "Unexpected image dimensions")
        rgb = digest(im.tobytes())
    for mask in MASKS:
        with Image.open(io.BytesIO(labels.read(f"{split}/{mask}/{key}.png"))) as lab:
            require(lab.format == "PNG" and lab.size == size, "Mask size mismatch")
            lab.load()
            if mask == "Vessels":
                require(lab.getbbox() is not None, "Empty vessel mask")
    if known:
        if split == "train":
            require(known[key] == rgb, "RGB mismatch with the recovered 138")
        else:
            require(rgb not in known.values(), "Duplicate of an existing photo")
    return dict(rgb_sha256=rgb, uid=digest(("scaleBC-v1/" + rgb).encode())[:12],
                size=list(size), tiff_sha256=digest(photo))


def scan(args):
    known = {}
    if args.pixels:
        require(digest(args.labels.read_bytes()) == LABEL_SHA, "Unexpected MAPLES archive")
        if args.prior is not None:
            with args.prior.open(encoding="utf-8-sig") as f:
                known = {r["source_id"]: r["rgb_sha256"] for r in csv.DictReader(f) if r["historical"] == "1"}
    with zipfile.ZipFile(args.labels) as labels:
        groups = reference(args.needed, labels)
        if args.pixels and args.prior is not None:
            require(set(known) == {k for k in groups if groups[k] == "train"}, "Wrong prior key table")
        found, hashes, volumes = {}, set(), {}
        for path in sorted(args.folder.glob("Base*.zip")):
            require(re.fullmatch(r"Base[123][1234]\.zip", path.name) is not None, "Check volume name: " + path.name)
            with zipfile.ZipFile(path) as z:
                counts = Counter()
                for item in z.infolist():
                    rel = PurePosixPath(item.filename)
                    key = rel.stem
                    if rel.suffix.lower() not in {".tif", ".tiff"} or key not in groups:
                        continue
                    require(key not in found, "Repeated photo ID: " + key)
                    require(0 < item.file_size < 64 * 1024**2 and not (item.flag_bits & 1), "Invalid TIFF member")
                    split = groups[key]
                    row = dict(split=split, volume=path.name, member=item.filename, bytes=item.file_size)
                    if args.pixels:
                        row.update(verify_pixels(z.read(item), labels, key, split, known))
                        require(row["rgb_sha256"] not in hashes, "Repeated RGB photo: " + key)
                        hashes.add(row["rgb_sha256"])
                    found[key] = row
                    counts[split] += 1
                volumes[path.name] = dict(counts)
        missing = sorted(k for k in groups if groups[k] == "test" and k not in found)
        summary = dict(mode="pixels" if args.pixels else "names_only", volumes=volumes,
                       target_matches=60-len(missing), archive_matches=len(found),
                       checked_against_138=bool(known), total_required_for_original_replay=198)
        return dict(summary=summary, missing_target_ids=missing, matches=found)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ARCHIVES / "messidor")
    p.add_argument("--labels", type=Path, default=ARCHIVES / "maples_dr/MAPLES-DR.zip")
    p.add_argument("--needed", type=Path, default=ROOT / "BC19/received/MAPLES_needed.csv")
    p.add_argument("--pixels", action="store_true", help="Decode images and verify masks. Use private cloud compute.")
    p.add_argument("--prior", type=Path, help="Optional 219-image private key.csv for pixel cross-checking")
    p.add_argument("--report", type=Path, help="New private JSON file. Existing files are never overwritten.")
    args = p.parse_args()
    require(args.folder.is_dir(), "Missing MESSIDOR directory")
    require(not args.prior or args.pixels, "--prior requires --pixels")
    result = scan(args)
    print(json.dumps(result["summary"], indent=2))
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return 2 if result["missing_target_ids"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
