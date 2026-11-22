"""Reference adjudication of the registered EXT-001 projection shot comparison."""
from fractions import Fraction

GRID = (64, 256, 1024, 4096)
SEEDS = (127, 257, 521)


def first_qualifying(quality):
    """Map each grid level to its set of jointly kernel/VJP-accurate batch seeds."""
    if set(quality) != set(GRID) or any(set(mask) - set(SEEDS) for mask in quality.values()):
        raise ValueError("Expected the frozen shot levels and batch seeds")
    return next((shots for shots in GRID if len(set(quality[shots])) >= 2), None)


def costs(rows, shots, projected):
    """Return (cold shots, total shots across ten eligible uses) for n=4, r=2."""
    if rows < 8 or rows > 24 or shots not in GRID:
        raise ValueError("Row count or shot level outside the registered comparison")
    rotations = 16
    pairs = rows * (rows - 1) // 2
    if projected:
        student = 3 * rows * (2 + 2 * rotations)
        teacher = 3 * rows
    else:
        student = pairs * (1 + 4 * rotations)
        teacher = pairs
    return shots * (student + teacher), shots * (10 * student + teacher)


def adjudicate(rows, parent_quality, candidate_quality, alignment_and_permutation):
    """Rows maps each informative seed to its row count. Other correctness gates precede this."""
    if set(rows) != set(SEEDS):
        return "pending: three informative batches required", ()
    if set(alignment_and_permutation) - set(SEEDS):
        raise ValueError("Unexpected seed in the joint signal mask")
    parent_level = first_qualifying(parent_quality)
    candidate_level = first_qualifying(candidate_quality)
    if parent_level is None or candidate_level is None:
        return "unresolved: shot grid exhausted", ()
    common = set(parent_quality[parent_level]) & set(candidate_quality[candidate_level])
    deciding = []
    for seed in SEEDS:
        parent_cold, _ = costs(rows[seed], parent_level, projected=False)
        candidate_cold, _ = costs(rows[seed], candidate_level, projected=True)
        if seed in common and seed in alignment_and_permutation and 2 * candidate_cold <= parent_cold:
            deciding.append(seed)
    return ("pass" if len(deciding) >= 2 else "fail"), tuple(deciding)


if __name__ == "__main__":
    assert costs(24, 64, True) == (161280, 1571328)
    assert costs(24, 64, False) == (1165824, 11499264)
    print("B=24, q=64, cold shots, parent and candidate:", 1165824, 161280)
    print("Ten-use shots per step:", Fraction(11499264, 10), Fraction(1571328, 10))
    rows = dict.fromkeys(SEEDS, 24)
    all_pass = {q: SEEDS for q in GRID}
    disjoint = {q: SEEDS[1:] if q == 64 else SEEDS for q in GRID}
    first_two = {q: SEEDS[:2] if q == 64 else SEEDS for q in GRID}
    assert adjudicate(rows, all_pass, all_pass, SEEDS[:2]) == ("pass", SEEDS[:2])
    assert adjudicate(rows, first_two, disjoint, SEEDS) == ("fail", (257,))
    assert adjudicate(rows, first_two, first_two, SEEDS[1:]) == ("fail", (257,))
    late_candidate = {q: () if q == 64 else SEEDS for q in GRID}
    assert adjudicate(rows, all_pass, late_candidate, SEEDS) == ("fail", ())
    assert adjudicate(rows, late_candidate, all_pass, SEEDS) == ("pass", SEEDS)
    never = dict.fromkeys(GRID, ())
    assert adjudicate(rows, never, all_pass, SEEDS)[0].startswith("unresolved")
    assert adjudicate({127: 24}, all_pass, all_pass, SEEDS)[0].startswith("pending")
    print("All first-grid, shared-batch, primary-cost and censoring checks passed.")
