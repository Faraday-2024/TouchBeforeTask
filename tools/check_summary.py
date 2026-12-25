"""Recalculate the 08G paired comparisons from the published tables, standard library only."""
import csv
import math
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parents[1] / "work" / "probe8g" / "results"


def read(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(found, reference):
    if not math.isclose(found, float(reference), rel_tol=1e-9, abs_tol=1e-11):
        raise ValueError(f"Mismatch: {found} vs {reference}")


def main():
    pairs = read("pairs_by_surface")
    detail = read("pairs_detail")
    summary = read("pairs_summary")
    purchases = read("purchases")
    costs = read("purchase_summary")
    for label, task in (("A", "first3"), ("B", "last3")):
        values = {}
        for method in ("cross", "energy"):
            rows = [r for r in pairs if (r["task"], r["method"]) == (task, method)]
            if len(rows) != 10 or len({r["pair"] for r in rows}) != 10:
                raise ValueError("Expected ten surface pairs")
            ref = next(r for r in summary if (r["task"], r["method"]) == (task, method))
            for r in rows:
                items = [v for v in detail if (v["task"], v["method"], v["pair"]) == (task, method, r["pair"])]
                for key in ("cost", "swapped"):
                    check(fmean(float(v[key]) for v in items), r[key])
            for key in ("cost", "swapped"):
                values[method, key] = fmean(float(v[key]) for v in rows)
                check(values[method, key], ref[key])
            if method == "cross":
                wins = sum(float(v["cost"]) < float(v["swapped"]) for v in rows)
        print(f"{label}  matched {values['cross', 'cost']:.4f}  swapped {values['cross', 'swapped']:.4f}"
              f"  wins {wins}/10  energy {values['energy', 'cost']:.4f}")
        for rule in ("old", "margin"):
            def selected(row):
                return row["task"] == task and row["rule"] == rule and float(row["price"]) == 0.05
            src = [r for r in purchases if selected(r)]
            ref = next(r for r in costs if selected(r))
            for key in ("cost", "stop", "rate", "random"):
                check(fmean(float(r[key]) for r in src), ref[key])
            print(f"   {rule}  cost {float(ref['cost']):.4f}  stop {float(ref['stop']):.4f}  rate {float(ref['rate']):.1%}")


if __name__ == "__main__":
    main()
