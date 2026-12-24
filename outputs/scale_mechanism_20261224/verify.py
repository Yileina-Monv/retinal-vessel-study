"""Offline, standard-library checks of the public table and its paired contrasts."""
import csv
import hashlib
from itertools import product
from math import isclose, isfinite, prod
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TABLE = HERE / "results.csv"
L4 = HERE.parent / "scale_bc_followup_20261221" / "L4" / "results.csv"
DIGEST = "98e217461fbad6d6538b7f1891b6cf05ea5f9d588be2e6ceb3a1b1468f824737"
KEY = "study endpoint domain weight metric".split()
FIELDS = KEY + "images unit mean lo hi".split()
TAGS = ("I27", "M27", "I28", "I29", "M28")
PHOTOS = {"IDRiD": (74, 72), "MAPLES": (47, 43)}


def check(x, y, key):
    if not isclose(x, y, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{key} differs: {x} vs {y}")


def read(file):
    cells = {}
    with file.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError("Unexpected table header")
        for r in rows:
            k = tuple(r[a] for a in KEY)
            _, endpoint, domain, tag, _ = k
            n, unit = int(r["images"]), r["unit"]
            upper = PHOTOS[domain][int(endpoint in ("site_D1", "RMS"))]
            m, lo, hi = (float(r[a]) for a in ("mean", "lo", "hi"))
            if (None in r or k in cells or tag not in TAGS + ("first2", "check3", "avg5")
                    or not 10 <= n <= upper or not all(map(isfinite, (m, lo, hi))) or lo > hi
                    or unit not in ("pct", "ratio", "pp") or (unit == "ratio") != (endpoint == "RMS")
                    or (unit == "pct" and not (0 <= min(lo, m) and max(hi, m) <= 100))
                    or (unit == "ratio" and min(lo, m) <= 0)):
                raise ValueError(f"Invalid row {k}")
            cells[k] = n, unit, m, lo, hi
    if len(cells) != 3244 or len({k[0] for k in cells}) != 16:
        raise ValueError("Incomplete study coverage")
    return cells


def verify(cells):
    # Recombine model means only when the denominator is complete in every model.
    for k, (n, unit, m, _, _) in cells.items():
        study, ep, domain, tag, metric = k
        members = {"first2": TAGS[:2], "check3": TAGS[2:], "avg5": TAGS}.get(tag)
        if not members or n != PHOTOS[domain][int(ep in ("site_D1", "RMS"))]:
            continue
        rows = [cells.get((study, ep, domain, t, metric)) for t in members]
        if all(r and r[:2] == (n, unit) for r in rows):
            values = [r[2] for r in rows]
            expected = prod(values)**(1/len(values)) if unit == "ratio" else sum(values)/len(values)
            check(m, expected, k)

    for s, e, d, w in {k[:4] for k in cells}:
        def x(metric):
            return cells[s, e, d, w, metric][2]

        def eq(metric, expected):
            check(x(metric), expected, (s, e, d, w, metric))

        if s == "runs":
            eq("z_vs_n", x("z_r100") - x("n_r100"))
            eq("h_vs_z", x("h_r100") - x("z_r100"))
            for a in "ab":
                eq(a+"_prefer_large", x(a+"_r175") - x(a+"_r125"))
            eq("primary", x("b_prefer_large") - x("a_prefer_large"))
            if e == "D1":
                eq("z_vs_n", x("gain") - x("loss"))
                eq("gain", x("retained_new") + x("relost_new"))
                eq("high_loss", x("relost_new") + x("lost_shared"))
                eq("h_vs_z", x("high_new") - x("high_loss"))
        elif s == "whole_order":
            eq("difference", x("input_first") - x("output_only"))
        elif s == "whole_rank":
            eq("difference", x("hard_gain") - x("rest_gain"))
        elif s == "grid384":
            eq("grid_minus_ordinary", x("grid") - x("ordinary"))
        elif s == "colour416":
            eq("colour_effect", x("original") - x("erase_g"))
            eq("green_vs_rb", x("erase_rb") - x("erase_g"))
            for color in ("red", "blue"):
                eq("green_vs_"+color, x("std_g") - x("std_"+color[0]))
        elif s == "skip416":
            for key, old in (("original", "original"), ("erased", "erase_g")):
                eq(key, cells["colour416", e, d, w, old][2])
            eq("withdrawal", x("original") - x("off"))
            eq("withdrawal", x("withdrawal_z") - x("withdrawal_n"))
            eq("rescue", x("only") - x("erased"))
        elif s == "route21":
            eq("net", cells["grid20", e, d, w, "net"][2])
            eq("h_adj_full", x("h_raw_full") - x("h_sham_full"))
            eq("h_adj_full", sum(x("h_adj_share_"+a) for a in ("shallow", "three", "bottleneck")))
            eq("extra_expand_adj", x("h_adj_full") - x("z_expand_adj"))
            eq("h_adj_solo3", x("h_adj_Eonly") + x("h_adj_Gonly") + x("h_adj_interEG"))
        elif s == "route_points":
            check(x("saved") + x("new") - x("broken"), cells["route21", e, d, w, "h_raw_full"][2], s)
        elif s.startswith("matched_"):
            eq("contrast", x("raw_diff") - x("sham_diff"))
        elif s == "lattice":
            eq("natural", x("G2222") - x("G3333"))
            eq("recover_A", x("G3222") - x("G2222"))
            eq("reverse_A", x("G2333") - x("G3333"))
            eq("recover_B", x("G2322") - x("G2222"))
            for suffix in map("".join, product("23", repeat=3)):
                eq("c4_A_"+suffix, x("G3"+suffix) - x("G2"+suffix))
        elif s == "integer":
            eq("recover_A", x("G2111") - x("G1111"))
            eq("residual_A", x("G2111") - x("ordinary_z"))
            eq("BO_interaction_after_A", x("G2222") - x("G2211") - x("G2122") + x("G2111"))
            eq("BO_after_A", x("B_after_A") + x("O_after_AB"))
            eq("grid_vs_ordinary_z", x("residual_A") + x("BO_after_A"))

    # The L4 intervals used an earlier resampling scheme. Compare n and means.
    cross = {"intact": "original", "erased": "erased", "total": "colour_effect",
             "E3_remove": "withdrawal", "E3_only": "rescue"}
    seen = set()
    with L4.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["analysis"] != "green" or r["series"] != "site_D1_delta":
                continue
            t, metric = r["tag"], r["metric"]
            if t in TAGS[:2] and metric in cross:
                s = "colour416" if metric == "total" else "skip416"
                k = s, "site_D1", r["domain"], t, cross[metric]
                check(cells[k][0], int(r["images"]), k)
                check(cells[k][2], float(r["mean"]), k)
                seen.add(k)
    if len(seen) != 20:
        raise ValueError("Missing L4 comparisons")


def main():
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python verify.py [recount.csv]")
    cells = read(TABLE)
    verify(cells)
    if hashlib.sha256(TABLE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Public table bytes changed")
    if len(sys.argv) == 2:
        other = read(Path(sys.argv[1]))
        if cells.keys() != other.keys():
            raise ValueError("Different study cells")
        for k, vals in cells.items():
            if vals[:2] != other[k][:2]:
                raise ValueError(f"Different denominator or unit for {k}")
            for a, b in zip(vals[2:], other[k][2:]):
                check(a, b, k)
    print(f"OK. {len(cells)} rows, 16 studies, paired contrasts and 20 L4 comparisons.")


if __name__ == "__main__":
    main()
