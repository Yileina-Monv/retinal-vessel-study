"""Reproduce headline comparisons from the archived development measurements."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
FINAL = "model_closure_20261201"


def rows(stage, filename):
    with (OUTPUTS / stage / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_scale_choice():
    guards = rows("scale_tradeoff_20261129", "historical_guards.csv")
    winners = [r["winner"] for r in guards if r["max_drop_pp"] == "1"]
    assert winners == ["1+1.5", "1+1.5"]
    contrasts = rows("scale_mechanism_transfer_20261128", "factorial_contrasts.csv")
    field = {r["domain"]: round(float(r["mean"]), 2) for r in contrasts
             if (r["model"], r["contrast"], r["metric"]) == ("unet", "single_scale_matched_field", "D1")}
    assert field == {"idrid": 13.55, "maples": 25.62}
    paired = rows("resolution_transfer_20261129", "paired.csv")
    differences = {(r["domain"], r["contrast"]): round(float(r["mean"]), 2) for r in paired
                   if (r["resolution"], r["metric"], r["mode"]) == ("original", "D1", "diagnostic")}
    for domain, expected in [("idrid", (15.06, 4.69)), ("maples", (16.79, 0.76))]:
        actual = tuple(differences[domain, key] for key in ("enlarge", "advantage"))
        assert actual == expected
        print(domain, "1.5x minus native / fusion (pp):", actual)


def check_final_models():
    roles = defaultdict(dict)
    for r in rows("training_scale_d_20261129", "splits.csv"):
        fold = roles[r["fold"]]
        assert r["image"] not in fold
        fold[r["image"]] = r["role"]
    assert len(roles) == 3
    for fold in roles.values():
        assert Counter(fold.values()) == {"fit": 30, "calibration": 6, "dev": 18}

    reports = rows(FINAL, "per_image.csv")
    keys = {(r["domain"], r["fold"], r["image"], r["arm"], r["budget"]) for r in reports}
    assert len(keys) == len(reports) == 6900
    point_rates = defaultdict(lambda: defaultdict(list))
    point_counts = {}
    for r in reports:
        domain, image, arm = r["domain"], r["image"], r["arm"]
        assert int(r["budget_fp"]) * 1000 <= int(r["budget"]) * int(r["ring"])
        if domain == "idrid":
            assert roles[r["fold"]][image] == "dev"
        if r["budget"] != "15":
            continue
        count = int(r["n"])
        assert point_counts.setdefault((domain, image), count) == count
        if count:
            rate = int(r["matched_hits"]) / count
            assert abs(rate - float(r["matched"])) < 1e-12
            point_rates[domain, arm][image].append(rate)
        else:
            assert not r["matched"] and int(r["matched_hits"]) == 0

    for domain, support, expected in [
        ("idrid", (36, 35, 2075), (50.67, 50.67, 53.09)),
        ("maples", (28, 15, 172), (62.00, 62.00, 65.57)),
    ]:
        counts = [n for (d, _), n in point_counts.items() if d == domain]
        assert (len(counts), sum(n > 0 for n in counts), sum(counts)) == support
        recalls = []
        for arm in ("reference", "compact1.5", "mix_standard"):
            per_image = point_rates[domain, arm]
            repeats = 2 if domain == "maples" else 1
            assert all(len(values) == repeats for values in per_image.values())
            recalls.append(round(100 * mean(mean(values) for values in per_image.values()), 2))
        assert tuple(recalls) == expected
        print(domain, "teacher / efficient / performance recall (%):", recalls)

    changes = [r for r in rows(FINAL, "point_changes.csv")
               if r["domain"] == "idrid" and r["arm"] == "mix_standard"]
    assert tuple(sum(int(float(r[k])) for r in changes) for k in ("gain", "loss", "second_alone")) == (112, 31, 110)
    timings = rows(FINAL, "latency.csv")
    assert len({(r["domain"], r["image"], r["arm"], r["repeat"]) for r in timings}) == len(timings) == 414
    for domain, expected in [("idrid", (0.209, 0.125, 0.586)), ("maples", (0.515, 0.323, 1.428))]:
        seconds = tuple(round(mean(float(r["seconds"]) for r in timings
                                   if r["domain"] == domain and r["arm"] == arm), 3)
                        for arm in ("teacher", "efficiency", "performance"))
        assert seconds == expected
        print(domain, "teacher / efficient / performance seconds per image:", seconds)


if __name__ == "__main__":
    check_scale_choice()
    check_final_models()
