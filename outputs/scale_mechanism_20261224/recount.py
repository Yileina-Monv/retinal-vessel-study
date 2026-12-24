"""Recount the public group estimates from authorized, precomputed study records.

No GPU, images or training. Only the requested aggregate CSV is written. The
historical analysis code in BC20 supplies the paired statistics and path effects.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "scale_bc_followup_20261221" / "BC20"))
from photo20 import FIRST, TAGS20, aggregate20, frame20, log20, match20, mm20
from route_stats21 import effects as path_effects

FIELDS = "study endpoint domain weight metric images unit mean lo hi".split()
SIZES = {"IDRiD": (74, 4498), "MAPLES": (47, 411)}
ORIENTED = {"IDRiD": (72, 659), "MAPLES": (43, 147)}
ENDPOINTS = ("D1", "D0", "D1_5", "D1_30", "direct")
SCALES = "nzahbt"
RADII = ("r100", "r125", "r150", "r175", "r200")
MODES = ("area", "direct")
ROUTE_METRICS = (
    "net h_raw_full h_sham_full h_adj_full h_adj_solo3 h_adj_last3 "
    "h_adj_share_shallow h_adj_share_three h_adj_share_bottleneck "
    "z_expand_adj extra_expand_adj h_adj_Eonly h_adj_Gonly h_adj_localE h_adj_interEG"
).split()


def load(folder, meta, count, positions=None, paired=None):
    """Check identities, score order, ties, budget and any available point digest."""
    path = folder / meta["tag"] / meta["uid"]
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    obj = data if isinstance(data, dict) else {"rows": data}
    if paired is not None:
        assert all(obj[k] == paired[k] for k in ("device", "source", "environment"))
    src = path.with_suffix(".npz")
    if "points_sha" in obj:
        assert hashlib.sha256(src.read_bytes()).hexdigest() == obj["points_sha"]
    entries = obj["rows"]
    with np.load(src, allow_pickle=False) as arrays:
        assert arrays["arms"].tolist() == [r["arm"] for r in entries]
        scores = arrays["targets"].astype(np.float64)
        xy = arrays["pos"] if "pos" in arrays else None
        pick = arrays["pick"] if "pick" in arrays else None
        if "cut" in arrays:
            np.testing.assert_array_equal(arrays["cut"], [r["cut"] for r in entries])
    n = entries[0]["n"]
    assert scores.shape == (count, 2, n) and np.isfinite(scores).all()
    assert (scores[:, 1] >= scores[:, 0]).all()
    if positions is not None:
        np.testing.assert_array_equal(positions, xy)
    if xy is not None:
        assert xy.shape == (n, 2) and len(np.unique(xy, axis=0)) == n
    if pick is not None:
        assert len(np.unique(pick)) == len(pick) and ((0 <= pick) & (pick < n)).all()
    rows, hits, peak = {}, {}, {}
    for r, s in zip(entries, scores):
        k = r["arm"]
        assert all(r[c] == v for c, v in meta.items()) and r["n"] == n
        assert k not in rows and 0 <= 1000 * r["used_fp"] <= 15 * r["ring"]
        assert np.isfinite(r["cut"])
        rows[k], hits[k], peak[k] = r, s[1] > r["cut"], s[1]
        for j in (0, 1):
            h = s[j] > r["cut"]
            assert h.mean() == r[f"D{j}"]
            if pick is not None and len(pick) and f"site_D{j}" in r:
                assert h[pick].mean() == r[f"site_D{j}"]
        for q in (5, 30):
            if f"cut_{q}" in r:
                assert (s[1] > r[f"cut_{q}"]).mean() == r[f"D1_{q}"]
    return obj, rows, hits, peak, xy, pick


def verify_coverage(roster, expected):
    assert set(domain for domain, _ in roster.values()) == set(expected)
    for domain, counts in expected.items():
        size = [len(points) for d, points in roster.values() if d == domain]
        assert (len(size), sum(size)) == counts


def follow_points(hits):
    n, z, h = (hits[f"{s}_r100_area"] for s in "nzh")
    new = ~n & z
    return dict(gain=new.mean(), loss=(n & ~z).mean(),
                retained_new=(new & h).mean(), relost_new=(new & ~h).mean(),
                lost_shared=(n & z & ~h).mean(), high_new=(~z & h).mean(),
                high_loss=(z & ~h).mean())


def scale_contrasts(x):
    out = {k: x[k] for k in (["n_r100"] + [s+"_"+r for s in SCALES[1:] for r in RADII])}
    for s, base in (("z", "n"), ("h", "z"), ("t", "z")):
        out[s+"_vs_"+base] = x[s+"_r100"] - x[base+"_r100"]
    for s in ("a", "b"):
        out[s+"_prefer_large"] = x[s+"_r175"] - x[s+"_r125"]
    out["primary"] = out["b_prefer_large"] - out["a_prefer_large"]
    out["b_align_minus_r200"] = x["b_r175"] - x["b_r200"]
    out["t_align_z"] = x["t_r200"] - x["z_r100"]
    out["h_align_base"] = x["h_r150"] - x["h_r100"]
    out["t_align_base"] = x["t_r200"] - x["t_r100"]
    return out


def fixed_contrasts(x):
    out = dict(x)
    out.update(natural=x["G2222"] - x["G3333"], recover_A=x["G3222"] - x["G2222"],
               reverse_A=x["G2333"] - x["G3333"], recover_B=x["G2322"] - x["G2222"],
               recover_AB=x["G3322"] - x["G2222"], high_after_A_vs_z=x["G3222"] - x["G3333"])
    for suffix in map("".join, itertools.product("23", repeat=3)):
        out["c4_A_"+suffix] = x["G3"+suffix] - x["G2"+suffix]
    return out


def integer_contrasts(x, ref):
    z = ref["z_r100"]
    h, a, ab, ao, end = (x[k] for k in ("G1111", "G2111", "G2211", "G2122", "G2222"))
    return dict(**x, ordinary_z=z, ordinary_gap=h-z, recover_A=a-h, reverse_A=x["G1222"]-end,
                residual_A=a-z, B_after_A=ab-a, O_after_A=ao-a, O_after_AB=end-ab,
                BO_after_A=end-a, BO_interaction_after_A=(end-ab)-(ao-a), grid_vs_ordinary_z=end-z)


def values(rows, endpoint):
    mode = "_direct" if endpoint == "direct" else "_area"
    column = "D1" if endpoint == "direct" else endpoint
    return {k.removesuffix(mode): r[column] for k, r in rows.items() if k.endswith(mode)}


def matched(rows, hits, peak, keys):
    """Original misses at high zoom, matched within photo and frozen model."""
    z, h, a, control = keys
    dist = log20(peak[h]) - log20(rows[h]["cut"])
    i, j = match20(hits[z] & ~hits[h], ~hits[z] & ~hits[h], dist, 0.25)
    assert np.all(abs(dist[i] - dist[j]) <= 0.25 + 1e-12)
    actual = mm20(hits[a][i]) - mm20(hits[a][j])
    sham = mm20(hits[control][i]) - mm20(hits[control][j])
    return dict(raw_diff=actual, sham_diff=sham, contrast=actual-sham)


def late(meta, xy, paths, add, sites):
    _, g, _, _, _, grid_pick = load(paths.checkpoints / "grid20", meta, 24)
    _, r, h, p, _, pick = load(paths.checkpoints / "route21", meta, 46)
    assert g["z_orig"]["n"] == r["z_orig"]["n"] == len(xy)
    # These two archives store indices on the original reference list, not coordinates.
    np.testing.assert_array_equal(grid_pick, pick)
    if meta["uid"] in sites:
        np.testing.assert_array_equal(xy[pick], sites[meta["uid"]])
    else:
        assert len(pick) == 0
    for ep in ("D1", "D0", "D1_5", "D1_30", "site_D1"):
        if ep == "site_D1" and not len(pick):
            continue
        v = {k: row[ep] for k, row in g.items()}
        add("grid20", ep, dict(net=v["h_orig"]-v["z_orig"], g_net=v["G222"]-v["G333"],
                               sep_net=v["sep2"]-v["sep3"]))
        y = path_effects({k: row[ep] for k, row in r.items()})
        add("route21", ep, {k: y[k] for k in ROUTE_METRICS})
    keys = ["z_orig", "h_orig", "h_change_7", "h_sham_7"]
    add("matched_route", "D1", matched(r, h, p, keys))
    z, high, expanded, _ = (h[k] for k in keys)
    add("route_points", "D1", dict(saved=(z & ~high & expanded).mean(),
                                    new=(~z & ~high & expanded).mean(),
                                    broken=(high & ~expanded).mean()))

    for study, count in (("lattice", 32), ("integer", 16)):
        data, rows, hits, peak, _, _ = load(paths.grids / study, meta, count, xy)
        _, ref, refhits, _, _, _ = load(paths.grids / (study+"_ref"), meta,
                                         8 if study == "lattice" else 6, xy, data)
        for ep in ENDPOINTS:
            x = values(rows, ep)
            out = fixed_contrasts(x) if study == "lattice" else integer_contrasts(x, values(ref, ep))
            add(study, ep, out)
        mid = refhits["z_r100_area"]
        if study == "lattice":
            keys = ["G3333_area", "G2222_area", "G3222_area", "G2222_area"]
            add("matched_lattice", "D1", matched(rows, hits, peak, keys))
            lost = mid & ~refhits["h_r100_area"]
            grid_lost = hits[keys[0]] & ~hits[keys[1]]
            common = grid_lost & lost
            treated = refhits["h_r150_area"]
            add("lattice_points", "D1", dict(still_lost=mm20(grid_lost[lost]),
                rec_grid_on_both=mm20(hits[keys[2]][common]),
                rec_ordinary_on_both=mm20(treated[common]),
                rec_both_on_both=mm20((treated & hits[keys[2]])[common])))
        else:
            a, b, c = ((hits[k+"_area"] != mid).mean() for k in ("G1111", "G2111", "G2222"))
            add("integer_points", "D1", dict(before=a, after_early=b, after_all=c))


def earlier_tables(root, roster):
    """Restrict earlier runs to this cohort before estimating any effects."""
    def read(file):
        t = frame20(root / file)
        return t[t.uid.isin(roster)]

    sites = {k: t[["y", "x"]].to_numpy() for k, t in read("sites_near.csv").groupby("uid")}
    verify_coverage({k: (roster[k][0], v) for k, v in sites.items()}, ORIENTED)
    ranks = read("fusion.csv").query("kind=='prob' and metric=='D0' and tag in @FIRST")
    ranks = ranks.set_index(["tag", "uid"])
    assert ranks.index.is_unique and len(ranks) == len(FIRST)*len(roster)
    tables = {}
    for tag in FIRST:
        def cells(source, column):
            df = read(f"{source}_{tag}.csv")
            assert set(df.tag) == {tag}
            assert (1000*df.used_fp <= 15*df.ring).all()
            return df.pivot(index="uid", columns="arm", values=column)

        whole = cells("whole", "D1")
        edit = cells("signal_test", "site_D1")
        assert set(whole.index) == set(roster) and set(edit.index) == set(sites)
        pool = read(f"pooling_{tag}.csv")
        assert set(pool.tag) == {tag} and set(pool.uid) == set(sites)
        assert len(pool) == 2*sum(map(len, sites.values()))
        assert not pool.duplicated(["uid", "site", "scale"]).any()
        by_scale = pool.groupby(["uid", "scale"]).mean(numeric_only=True).unstack()
        tables[tag] = (whole, edit, by_scale)
    return sites, ranks, tables


def earlier(meta, xy, paths, add, sources):
    sites, ranks, tables = sources
    tag, uid = meta["tag"], meta["uid"]
    whole, edit, pool = tables[tag]
    t, rank = whole.loc[uid], ranks.loc[(tag, uid)]
    assert rank.domain == meta["domain"] and rank.n == len(xy)
    add("whole_order", "D1", dict(input_first=t["s1.5"]-t.s1, output_only=t.post-t.s1,
                                  difference=t["s1.5"]-t.post))
    hard, rest = rank.hard_z-rank.hard_n, rank.rest_z-rank.rest_n
    add("whole_rank", "D0", dict(hard_gain=hard, rest_gain=rest, difference=hard-rest))

    _, _, h, _, _, _ = load(paths.early / "matched", meta, 13, xy)
    n, z, wide, close = (h[k] for k in ("native", "zoom", "G333", "G222"))
    new, repeat = ~n & z, ~wide & close
    ordinary, grid = z.mean()-n.mean(), close.mean()-wide.mean()
    add("grid384", "D1", dict(ordinary=ordinary, grid=grid, grid_minus_ordinary=grid-ordinary,
        encoder=h["G233"].mean()-wide.mean(), hop=h["G323"].mean()-wide.mean(),
        decoder=h["G332"].mean()-wide.mean(), independent=h["sep2"].mean()-h["sep3"].mean(),
        ordinary_gain=new.mean(), grid_gain=repeat.mean(), common=(new & repeat).mean(),
        repeated_on_gain=mm20(repeat[new]), ordinary_on_grid_gain=mm20(new[repeat])))
    if uid not in sites:
        return
    _, _, raw, _, _, pick = load(paths.early / "signal_focus", meta, 16, xy)
    np.testing.assert_array_equal(xy[pick], sites[uid])
    s = {k: h[pick] for k, h in raw.items()}
    for prefix in "nz":
        for idx, arm in (("31", "original"), ("0", "erase_g")):
            assert s[prefix+"_"+idx].mean() == edit.loc[uid, prefix+"_"+arm]
    diff = {k[2:]: edit.loc[uid, "z_"+k[2:]] - edit.loc[uid, k]
            for k in edit if k.startswith("n_")}
    add("colour416", "site_D1", dict(**diff, colour_effect=diff["original"]-diff["erase_g"],
        green_vs_rb=diff["erase_rb"]-diff["erase_g"], green_vs_red=diff["std_g"]-diff["std_r"],
        green_vs_blue=diff["std_g"]-diff["std_b"], direction=diff["rotated"]-diff["erase"],
        location=diff["offsite"]-diff["erase"]))

    def delta(k):
        return s["z_"+k].mean() - s["n_"+k].mean()

    new = ~s["n_31"] & s["z_31"]
    add("skip416", "site_D1", dict(original=delta("31"), erased=delta("0"), off=delta("23"),
        only=delta("8"), withdrawal=delta("31")-delta("23"), rescue=delta("8")-delta("0"),
        withdrawal_n=s["n_31"].mean()-s["n_23"].mean(),
        withdrawal_z=s["z_31"].mean()-s["z_23"].mean(), removed_on_new=mm20(~s["z_23"][new])))
    ratios = {}
    for layer in ("rgb", "P0", "E1", "E2", "E3"):
        pair = pool.loc[uid, "rms_"+layer]
        assert min(pair.z, pair.n) > 0
        ratios[layer+"_ratio"] = np.log(pair.z/pair.n)
    add("crop192", "RMS", ratios)


def summarize(groups):
    """Means and 95% intervals by photo. Suppress all strata below 10 photos."""
    parts = []
    for (study, endpoint), rows in groups.items():
        t = pd.DataFrame(rows)
        tags = FIRST if study in {"whole_order", "whole_rank", "grid384", "colour416",
                                  "skip416", "crop192"} else TAGS20
        expected = ORIENTED if endpoint in ("site_D1", "RMS") else SIZES
        assert set(t.tag) == set(tags)
        if study not in {"matched_route", "matched_lattice", "lattice_points", "grid384", "skip416"}:
            assert t.notna().all().all()
        assert t.groupby(["domain", "tag"]).size().to_dict() == {
            (dom, tag): n for dom, (n, _) in expected.items() for tag in tags}
        metrics = [k for k in t if k not in ("domain", "uid", "tag")]
        core = endpoint in ("D1", "site_D1", "RMS") or study == "whole_rank"
        keep_tags = core and study not in {"integer_points", "lattice_points"} and not study.startswith("matched_")
        res = aggregate20(t, [], metrics, raw=metrics if endpoint == "RMS" else (), alltags=keep_tags)
        res = res[res.images >= 10].copy()
        if endpoint == "RMS":
            res[["mean", "lo", "hi"]] = np.exp(res[["mean", "lo", "hi"]])
            res["unit"] = "ratio"
        if not core or study.startswith("matched_"):
            res = res[res.weight == "avg5"].copy()
        if study in {"runs", "lattice", "integer"}:
            # Absolute hit rates vs paired changes, both scaled by 100.
            absolute = res.metric.str.fullmatch("[nzahbt]_r[0-9]{3}|G[123]{4}|ordinary_z")
            res.loc[absolute, "unit"] = "pct"
        if study in {"integer_points", "lattice_points"}:
            res["unit"] = "pct"
        res.loc[res.metric.isin({"repeated_on_gain", "ordinary_on_grid_gain", "removed_on_new"}), "unit"] = "pct"
        res["study"], res["endpoint"] = study, endpoint
        parts.append(res[FIELDS])
    result = pd.concat(parts, ignore_index=True).sort_values(FIELDS[:5])
    assert not result.duplicated(FIELDS[:5]).any()
    assert np.isfinite(result[["mean", "lo", "hi"]]).all().all()
    return result


def recount(paths):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit")
    groups, roster = defaultdict(list), {}
    for tag in TAGS20:
        files = sorted((paths.runs / tag).glob("*.json"))
        assert len(files) == sum(n for n, _ in SIZES.values())
        for file in files:
            head = json.loads(file.read_text(encoding="utf-8"))["rows"][0]
            meta = dict(uid=file.stem, tag=tag, domain=head["domain"])
            _, rows, hits, _, xy, _ = load(paths.runs, meta, 72)
            assert xy is not None
            domain, known = roster.setdefault(file.stem, (meta["domain"], xy))
            assert domain == meta["domain"]
            np.testing.assert_array_equal(known, xy)
            for ep in ENDPOINTS:
                contrast = scale_contrasts(values(rows, ep))
                if ep == "D1":
                    contrast.update(follow_points(hits))
                groups["runs", ep].append(dict(**meta, **contrast))
    verify_coverage(roster, SIZES)
    sources = earlier_tables(paths.tables, roster)
    for uid, (domain, xy) in sorted(roster.items()):
        for tag in TAGS20:
            meta = dict(uid=uid, tag=tag, domain=domain)

            def add(study, endpoint, values):
                groups[study, endpoint].append(dict(**meta, **values))

            if tag in FIRST:
                earlier(meta, xy, paths, add, sources)
            late(meta, xy, paths, add, sources[0])
    return summarize(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "tables", "runs", "checkpoints", "grids", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    inputs = (args.early, args.tables, args.runs, args.checkpoints, args.grids)
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve()) for p in inputs):
        parser.error("Select a new output path, outside the input folders")
    table = recount(args)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        table.to_csv(f, index=False, float_format="%.10f", lineterminator="\n")
    print(f"Recounted {len(table)} aggregate rows")


if __name__ == "__main__":
    main()
