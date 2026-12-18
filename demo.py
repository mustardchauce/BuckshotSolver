"""Compare small synthetic information sets with BuckshotSolver."""
import json
from math import isclose
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from lab import __version__
from lab.policy import service
from continuation import goal_probability
import native_backend
import search


def main():
    cases = json.loads(Path(__file__).with_name("examples.json").read_bytes())
    print(f"BuckshotSolver {__version__} | Offline examples")
    if any(c["expected"].get("solver_version", __version__) != __version__ for c in cases):
        print("These estimates were recorded with a different version of BuckshotSolver.")
    with service.active(), patch.object(native_backend, "worker_count", lambda *args: 1):
        print(f"{'Case':<14} {'Action':<12} {'Goal':<8} {'Estimate':>9} {'Nodes':>7} {'Time':>10}")
        for case in cases:
            request = dict(mode="public", public=case["public"], engine="auto",
                           value_model="continuation", reserve_weight=1,
                           max_depth=30, max_nodes=40_000_000, extended_budget=True, seconds=9)
            started = perf_counter()
            result = search.solve_request(request)
            ms = (perf_counter() - started) * 1000
            action = result["action"]["item"] or result["action"]["target"]
            goal = result.get("goal_estimate")
            expected = case["expected"]
            if (not result["debug"]["tree_complete"] or not goal
                    or action != expected["action"] or goal["kind"] != expected["goal"]
                    or not isclose(goal["probability"], expected["probability"], abs_tol=1e-6)):
                raise RuntimeError(f"{case['id']}: unexpected decision {action}, estimate {goal}")
            print(f"{case['id']:<14} {action:<12} {goal['kind']:<8} "
                  f"{goal['probability']:>9.2%} {result['nodes']:>7} {ms:>7.2f} ms")
            if case["id"] in ("clear", "carry"):
                for row in result["ranking"]:
                    move = row["action"]["item"] or row["action"]["target"]
                    if move in ("MAGNIFIER", "OPPONENT") and move != action:
                        death = row["probabilities"]["death_before_reload"]
                        chance = goal_probability(row["score"], death, goal["kind"] == "carry")
                        print(f"  alternative  {move:<12} {goal['kind']:<8} {chance:>9.2%}")


if __name__ == "__main__":
    main()
