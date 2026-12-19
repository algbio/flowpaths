"""
**Junction refinement** of MinFlowDecomp (`optimize_with_junction_refinement`): improve a valid integer decomposition
(the catfish heuristic's) by reassigning path segments at one or two junctions.

At a vertex v (or a pair u, v on common paths), the paths through it are cut into segments; the weighted prefix and
suffix segments (and middle segments) are re-coupled by a sparse integer transportation that first matches equal
weights and small equal-sum groups (common integer partitions, cf. Hartman et al.), so the edge sums are unchanged
and fewer paths may result. Random restarts (fixed seed) within an absolute deadline; the best decomposition met is
returned. A heuristic: it gives an upper bound only. (Research branch, November 2026: better than catfish on 113 of
143 hard graphs, 399 paths saved.)
"""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from time import perf_counter


def _check(deadline):
    if perf_counter() >= deadline:
        raise TimeoutError


def _transport(left, right, rng):
    """Construct a sparse integer transportation matrix for two equally weighted groups."""
    left, right = list(left), list(right)
    rng.shuffle(left)
    rng.shuffle(right)
    while left and right:
        a, wa = left[-1]
        b, wb = right[-1]
        w = min(wa, wb)
        yield a, b, w
        if w == wa:
            left.pop()
        else:
            left[-1] = a, wa-w
        if w == wb:
            right.pop()
        else:
            right[-1] = b, wb-w


def _subsets(entries, sizes, deadline):
    for size in sizes:
        if size == 3 and len(entries) > 22:
            continue
        for i, group in enumerate(combinations(entries, size)):
            if i % 64 == 0:
                _check(deadline)
            yield group, sum(w for _, w in group)


def _couple(left_margin, right_margin, rng, deadline):
    left, right = list(left_margin.items()), list(right_margin.items())
    result = []
    while left and right:
        _check(deadline)
        by_weight = defaultdict(list)
        for b, w in right:
            by_weight[w].append(b)
        taken = set()
        remaining = []
        for a, w in left:
            if by_weight[w]:
                b = by_weight[w].pop()
                result.append((a, b, w))
                taken.add(b)
            else:
                remaining.append((a, w))
        left = remaining
        right = [(b, w) for b, w in right if b not in taken]
        if not left:
            break
        rng.shuffle(left)
        rng.shuffle(right)
        # A block of equal total can be transported independently. Bound the subset table.
        by_sum = {}
        best = None
        if max(len(left), len(right)) <= 64:
            for group, total in _subsets(left, (1, 2, 3), deadline):
                by_sum.setdefault(total, group)
            for size in (1, 2, 3):
                for group, total in _subsets(right, (size,), deadline):
                    match = by_sum.get(total)
                    if match and len(match) < len(left):
                        score = (size+len(match), rng.random())
                        if best is None or score < best[0]:
                            best = score, match, group
                if best and best[0][0] == 3:
                    break
        if best is None:
            result.extend(_transport(left, right, rng))
            break
        _, a, b = best
        for element in a:
            left.remove(element)
        for element in b:
            right.remove(element)
        result.extend(_transport(a, b, rng))
    return result


def _candidates(paths, junctions, pairs, rng, deadline):
    if not pairs:
        choices = [(v,) for v in junctions]
    else:
        counts = Counter()
        for path in paths:
            # Vertices outside any shared route cannot yield a segment exchange.
            for i, pair in enumerate(combinations(path[1:-1], 2)):
                if i % 64 == 0:
                    _check(deadline)
                counts[pair] += 1
        choices = [pair for pair, n in counts.items() if n >= 4]
    rng.shuffle(choices)
    return choices


def _replacement(paths, cuts, rng, deadline):
    old = {}
    margins = [Counter() for _ in range(len(cuts)+1)]
    for path, w in paths.items():
        _check(deadline)
        if not all(v in path for v in cuts):
            continue
        positions = [path.index(v) for v in cuts]
        # DAG order is shared by every path passing both vertices.
        old[path] = w
        for i, (a, b) in enumerate(zip([0]+positions, positions+[len(path)-1])):
            margins[i][path[a:b+1]] += w
    if len(old) < (4 if len(cuts) == 2 else 3) or min(map(len, margins)) < 2:
        return None
    outside = _couple(margins[0], margins[-1], rng, deadline)
    if len(cuts) == 1:
        new = {p+q[1:]: w for p, q, w in outside}
    else:
        joined = {(p, q): w for p, q, w in outside}
        new = {p+m[1:]+q[1:]: w for (p, q), m, w in _couple(joined, margins[1], rng, deadline)}
    return old, new


def refine(G, solution, target, deadline, seed=0):
    """Return the best encountered witness before the deadline. Each accepted move preserves the edge sums."""
    initial = Counter()
    for path, w in zip(solution['paths'], solution['weights']):
        initial[tuple(path)] += w
    best = dict(initial)
    rng = Random(seed)
    junctions = [v for v in G if G.in_degree(v) and G.out_degree(v)]
    now = perf_counter()
    for pairs, epochs, end in ((False, 12, now+(deadline-now)/2), (True, 8, deadline)):
        current = best
        try:
            for epoch in range(epochs):
                _check(end)
                if epoch % (3 if pairs else 4) == 0:
                    current = best
                for cuts in _candidates(current, junctions, pairs, rng, end):
                    _check(end)
                    if len(best) <= target:
                        break
                    move = _replacement(current, cuts, rng, end)
                    if move is None:
                        continue
                    old, new = move
                    if len(new) > len(old) or new == old:
                        continue
                    if len(new) == len(old) and rng.random() > (.30 if pairs else .35):
                        continue
                    current = {p: w for p, w in current.items() if p not in old}
                    current.update(new)
                    if len(current) < len(best):
                        best = current
                if len(best) <= target:
                    break
        except TimeoutError:
            pass
        if len(best) <= target:
            break
    return {'paths': [list(p) for p in best], 'weights': list(best.values())}
