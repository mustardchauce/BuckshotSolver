"""Recompute V4 Fast pass rates and search latency from the bundled simulation sample."""
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import mean


def rate(name, won, total):
    # Wilson score interval, one observation per independently simulated start.
    p, z = won / total, 1.96
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / scale
    print(f"{name:16} {won}/{total}  {p:.2%}  [{center - radius:.2%}, {center + radius:.2%}]")


def main():
    path = Path(__file__).with_name("v4fast.jsonl")
    trials = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len({r["seed"] for r in trials}) != len(trials):
        raise ValueError("Duplicate simulation seeds")
    single = [t["won"] for t in trials if t["stages"] == 1]
    pairs = [t["won"] for t in trials if t["stages"] == 2]
    first = sum(n >= 1 for n in pairs)
    both = pairs.count(2)
    rate("Single", single.count(1), len(single))
    rate("First", first, len(pairs))
    rate("Second | first", both, first)
    rate("Both", both, len(pairs))

    ms = sorted(x for t in trials for x in t["decision_ms"])
    incomplete = sum(t["timeouts"] for t in trials)
    below = sum(t < 1000 for t in ms)
    print(f"{len(ms)} decisions, {incomplete} timed out, {below} under 1 s ({below/len(ms):.2%})")
    print(f"Mean {mean(ms):.3f} ms, max {ms[-1]:.3f} ms")
    for q in (50, 90, 95, 99):
        print(f"P{q} {ms[ceil(q * len(ms) / 100) - 1]:.3f} ms")


if __name__ == "__main__":
    main()
