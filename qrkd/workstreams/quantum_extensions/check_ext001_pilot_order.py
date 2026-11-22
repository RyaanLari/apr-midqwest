"""Resolve one exact signal tie under EXT-001-D1-A2."""
from itertools import permutations


def order_signal_tie(costs_by_id, expected_scope):
    """Map an ID to (accounting scope, median cold shots or None) before ordering."""
    if expected_scope is None:
        raise ValueError("A defined reference scope is required")
    comparable = all(
        scope == expected_scope and type(shots) is int and shots > 0
        for scope, shots in costs_by_id.values()
    )
    if comparable:
        return sorted(costs_by_id, key=lambda method: (costs_by_id[method][1], method))
    return sorted(costs_by_id)


if __name__ == "__main__":
    scope = "example-bank/cold-forward-vjp/identical-draws"
    a = ("A", (scope, 100))
    c = ("C", (scope, 50))
    cases = (
        ((a, ("B", (scope, None)), c), ["A", "B", "C"]),
        ((a, ("B", (scope, 75)), c), ["C", "B", "A"]),
        ((a, ("B", (scope, 50)), c), ["B", "C", "A"]),
        ((a, ("B", ("ten-use-amortized", 75)), c), ["A", "B", "C"]),
        ((("A", (scope, 50)), ("B", (scope, 50)), c), ["A", "B", "C"]),
    )
    checked = 0
    for entries, expected in cases:
        for order in permutations(entries):
            actual = order_signal_tie(dict(order), scope)
            assert actual == expected, (order, actual, expected)
            checked += 1
    print(f"{checked} permutation checks passed across {len(cases)} synthetic cost cases.")
