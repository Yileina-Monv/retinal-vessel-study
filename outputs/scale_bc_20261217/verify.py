"""Public consistency checks. Only reads the published group summaries and report."""
import csv
import math
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TAGS = ("I27", "I28", "I29", "M27", "M28")
SIZES = {"IDRiD": (81, 74, 4498, 72), "MAPLES": (198, 59, 470, 55)}


def close(a, b):
    # Each input statistic is independently rounded to six decimal places.
    if abs(a - b) > 4e-6:
        raise ValueError(f"Aggregate mismatch: {a} vs {b}")


def load_tables():
    values = {}
    fields = {"tag", "domain", "series", "unit", "metric", "images", "mean", "lo", "hi"}
    optional = {"left", "right", "points", "zoom_ratio", "ratio_lo", "ratio_hi"}
    for file in sorted((ROOT / "results").glob("*.csv")):
        with file.open(encoding="utf8", newline="") as stream:
            rows = csv.DictReader(stream)
            assert fields <= set(rows.fieldnames) <= fields | optional
            for r in rows:
                key = tuple([file.stem] + [r[k] for k in ("tag", "domain", "series", "metric", "unit")])
                assert key not in values and None not in r, key
                assert 55 <= int(r["images"]) <= SIZES[r["domain"]][0], key
                for k in ("lo", "mean", "hi"):
                    assert math.isfinite(float(r[k])), key
                assert float(r["lo"]) <= float(r["hi"]), key
                values[key] = r
    return values


def verify():
    data = load_tables()
    assert len({k[0] for k in data}) == 32
    for domain, (total, eligible, points, directional) in SIZES.items():
        for k in ("D0", "D1", "D1_5", "D1_30", "fixed_D1", "far_recall", "dice"):
            panel = data["panel", "avg", domain, "all", k, "pp"]
            members = [data["whole", tag, domain, "s1.5-s1", k, "pp"] for tag in TAGS]
            for r in [panel, *members]:
                assert int(r["images"]) == (total if k in ("far_recall", "dice") else eligible)
                close(float(r["left"]) - float(r["right"]), float(r["mean"]))
            close(mean(float(r["mean"]) for r in members), float(panel["mean"]))
            if k in ("D1", "far_recall"):
                print(f"{domain} {k}: {float(panel['mean']):+.2f} pp "
                      f"[{float(panel['lo']):.2f}, {float(panel['hi']):.2f}]")

        for tag in ("I27", "M27"):
            def get(table, series, metric, unit="pp", field="mean"):
                row = data[table, tag, domain, series, metric, unit]
                n = directional if table in ("pooling", "delivery", "trace") else eligible
                assert int(row["images"]) == n, (table, tag, domain, series, metric)
                return float(row[field])

            for k in ("D0", "D1"):
                for col, denominator in (("points", points), ("mean", 100)):
                    a, b, c, d, net = [get("transitions", k, t, field=col)
                                        for t in ("gain", "loss", "stay", "absent", "net")]
                    close(a + b + c + d, denominator)
                    close(a - b, net)
                close(get("transitions", k, "net"), get("whole", "s1.5-s1", k))

            for table, series, parts in (
                ("pitch", "matched_D1", ("encoder", "hops", "decoder")),
                ("bands", "D1_E3", ("common", "extra")),
                ("delivery", "site_D1_delta", ("E1", "E3", "other")),
            ):
                close(sum(get(table, series, p) for p in parts), get(table, series, "total"))
            for key in ("total", "intact", "erased", "E3_remove", "E1_remove", "other_remove"):
                close(get("delivery", "site_D1_z", key) - get("delivery", "site_D1_n", key),
                      get("delivery", "site_D1_delta", key))
            for arm in ("orig", "low"):
                for a, b in ((384, 576), (576, 864)):
                    close(get("density", "D1_all", f"level_{arm}{b}") -
                          get("density", "D1_all", f"level_{arm}{a}"),
                          get("density", "D1_all", f"{arm}{b}-{arm}{a}"))
            stages = [k for k in data if k[:4] == ("pooling", tag, domain, "rms")]
            assert len(stages) == 21
            e3 = get("pooling", "rms", "E3", "activation", "zoom_ratio")
            raw = get("trace", "gap", "E3_remove", "logit")
            matched = get("trace", "gap", "same_l2", "logit")
            close(raw - matched, get("trace", "gap", "attenuation_same_l2", "logit"))
            loss = get("delivery", "site_D1_delta", "E3_remove")
            print(f"{domain} {tag}: E3 RMS ratio {e3:.3f}, D1 loss {loss:.2f} pp, "
                  f"L2-matched logit effect {matched/raw:.1%} of original")
    for md in ROOT.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf8")):
            if not link.startswith("https://"):
                assert (ROOT / link).exists(), (md, link)
    print(f"PASS | {len(data)} group summaries | no individual records required")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    verify()
