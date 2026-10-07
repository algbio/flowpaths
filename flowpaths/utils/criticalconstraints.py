"""
Critical subpath constraints (notes/38): the constraints that alone force an extra path.

With subpath constraints (e.g. the contigs of a viral contig variation graph), the number of paths k of a model is often
taken as the minimum number of source-sink paths that cover the graph and contain every constraint (the minimum path
cover with the constraints, `MinPathCover`). A misassembled (chimeric) contig is incompatible with the true haplotypes and
forces one more path: the cover drops by one without it. `critical_subpath_constraints` finds these constraints by group
testing over minimum flows (no ILP): the cover is monotone in the set of constraints, so removing a group that does not
lower it clears all its members. Optionally the critical constraints of a round are removed and the next round is run.

This is a diagnostic / pre-processing helper, **not** an exact optimization: dropping a constraint changes the problem
(a critical constraint may also be a true one). On the Huizenga-thesis HCV / HIV graphs whose cover exceeds the number of
haplotypes, dropping the critical contigs before `MinPathCover` + `kLeastAbsErrors` gives k = h and the true haplotypes
(notes/38 §B).

Constraints with gaps (consecutive items that are not adjacent) are first completed where the gap has a unique bridge
(see `constraintgaps.fill_unique_gaps`); the remaining gaps split a constraint into its contiguous blocks, which only
relaxes it (the cover computed is then a lower bound on the `MinPathCover` with the gapped constraints).
"""

import copy


def _instance(G, subpath_constraints, cover_type, elements_to_ignore):
    import flowpaths.nodeexpandeddigraph as nedg
    import flowpaths.stdag as stdag
    from flowpaths.utils import constrainedcovers, constraintgaps
    if cover_type == "node":
        H = copy.deepcopy(G)
        attr = str(id(H)) + "_flow_attr"
        for v in H.nodes():
            H.nodes[v][attr] = 0
        ne = nedg.NodeExpandedDiGraph(H, node_flow_attr=attr)
        D = stdag.stDAG(ne)
        constraints = ne.get_expanded_subpath_constraints([list(c) for c in subpath_constraints])
        ignored = set(elements_to_ignore or [])
        required = [(f"{v}.0", f"{v}.1") for v in G.nodes() if v not in ignored]
    elif cover_type == "edge":
        D = stdag.stDAG(G)
        constraints = [[tuple(e) for e in c] for c in subpath_constraints]
        ignored = {tuple(e) for e in (elements_to_ignore or [])}
        required = [e for e in G.edges() if e not in ignored]
    else:
        raise ValueError(f"cover_type must be 'node' or 'edge', not {cover_type!r}")
    filled, _ = constraintgaps.fill_unique_gaps(D, constraints)
    blocks = [list(constrainedcovers.contiguous_blocks(c)) for c in filled]
    return D, required, blocks


def critical_subpath_constraints(G, subpath_constraints: list, cover_type: str = "node", elements_to_ignore=None,
                                 max_rounds: int = 1) -> dict:
    """
    The subpath constraints that alone force an extra path.

    Parameters
    ----------
    - `G`: a DAG (`networkx.DiGraph`).
    - `subpath_constraints`: lists of nodes (`cover_type="node"`) or of edges (`cover_type="edge"`).
    - `cover_type`: `"node"` (the paths cover every node, as `MinPathCover(G, cover_type="node")`) or `"edge"`.
    - `elements_to_ignore`: nodes (edges) that need not be covered.
    - `max_rounds`: after a round, its critical constraints are removed and the next round looks for constraints that
      became critical (at most this many rounds).

    Returns
    -------
    A dict with `critical` (the indices, in `subpath_constraints`, of the constraints found critical, in all rounds),
    `rounds` (a list with the indices of each round), `k_before` and `k_after` (the cover with all constraints and
    without the critical ones; `None` if there is no cover), and `cover_calls` (the number of minimum flows).
    """
    from flowpaths.utils import constrainedcovers
    D, required, blocks = _instance(G, subpath_constraints, cover_type, elements_to_ignore)
    calls = [0]

    def size(indices):
        calls[0] += 1
        s, _ = constrainedcovers.edge_min_cover(D, required_edges=required,
                                                constraints=[b for j in indices for b in blocks[j]])
        return None if s is None else int(s)

    keep = list(range(len(subpath_constraints)))
    k = size(keep)
    result = {"critical": [], "rounds": [], "k_before": k, "k_after": k, "cover_calls": 0}
    if k is None:
        result["cover_calls"] = calls[0]
        return result
    for _ in range(max(0, int(max_rounds))):
        found, stack = [], [list(keep)]
        while stack:
            group = stack.pop()
            removed = set(group)
            s = size([j for j in keep if j not in removed])
            if s is None or s >= k:
                continue
            if len(group) == 1:
                found.append(group[0])
            else:
                stack += [group[:len(group) // 2], group[len(group) // 2:]]
        if not found:
            break
        found.sort()
        result["rounds"].append(found)
        result["critical"] += found
        keep = [j for j in keep if j not in set(found)]
        k = size(keep)
    result["k_after"] = k
    result["cover_calls"] = calls[0]
    return result


def _support(G, constraint, cover_type, flow_attr, ignored):
    """The smallest flow value of the elements (nodes or edges) of a constraint, and the largest flow value of G."""
    if cover_type == "node":
        values = [G.nodes[v].get(flow_attr) for v in constraint if v not in ignored]
        everything = [d.get(flow_attr) for v, d in G.nodes(data=True) if v not in ignored]
    else:
        values = [G.edges[e].get(flow_attr) for e in map(tuple, constraint) if e not in ignored]
        everything = [d.get(flow_attr) for u, v, d in G.edges(data=True) if (u, v) not in ignored]
    values = [x for x in values if x is not None]
    everything = [x for x in everything if x is not None]
    return (min(values) if values else None), (max(everything) if everything else None)


_CACHE = {}


def drop_critical_subpath_constraints(G, subpath_constraints: list, cover_type: str = "node", elements_to_ignore=None,
                                      flow_attr: str = None, max_support: float = None, max_rounds: int = 5):
    """
    The subpath constraints without the critical ones (see `critical_subpath_constraints`), dropped round by round (at
    most `max_rounds`). With `max_support` (and `flow_attr`), a critical constraint is dropped only if its support, the
    smallest flow value of its elements, is below `max_support` times the largest flow value of the graph. Returns
    `(kept constraints, info)`, where `info` has `dropped` (indices in `subpath_constraints`), `k_before`, `k_after`
    (the minimum path cover with the constraints, before and after) and `cover_calls`. Not exact: it changes the input.
    The result is cached for the same graph object and constraints (e.g. the models of NumPathsOptimization).
    """
    from flowpaths.utils import constrainedcovers
    ignored = set(tuple(e) if isinstance(e, (list, tuple)) else e for e in (elements_to_ignore or []))
    key = (id(G), G.number_of_nodes(), G.number_of_edges(), cover_type, flow_attr, max_support, max_rounds,
           tuple(tuple(tuple(x) if isinstance(x, (list, tuple)) else x for x in c) for c in subpath_constraints),
           tuple(sorted(map(str, ignored))))
    if key in _CACHE:
        kept_idx, info = _CACHE[key]
        return [subpath_constraints[j] for j in kept_idx], dict(info)
    D, required, blocks = _instance(G, subpath_constraints, cover_type, list(ignored))
    calls = [0]

    def size(indices):
        calls[0] += 1
        s, _ = constrainedcovers.edge_min_cover(D, required_edges=required,
                                                constraints=[b for j in indices for b in blocks[j]])
        return None if s is None else int(s)

    keep = list(range(len(subpath_constraints)))
    k = size(keep)
    info = {"dropped": [], "rounds": 0, "k_before": k, "k_after": k}
    largest = None
    for _ in range(max(0, int(max_rounds))):
        if k is None:
            break
        found, stack = [], [list(keep)]
        while stack:
            group = stack.pop()
            removed = set(group)
            s = size([j for j in keep if j not in removed])
            if s is None or s >= k:
                continue
            if len(group) == 1:
                found.append(group[0])
            else:
                stack += [group[:len(group) // 2], group[len(group) // 2:]]
        if max_support is not None and flow_attr is not None:
            gated = []
            for j in found:
                support, largest = _support(G, subpath_constraints[j], cover_type, flow_attr, ignored)
                if support is not None and largest and support < max_support * largest:
                    gated.append(j)
            found = gated
        if not found:
            break
        info["rounds"] += 1
        info["dropped"] += sorted(found)
        keep = [j for j in keep if j not in set(found)]
        k = size(keep)
    info["k_after"] = k
    info["cover_calls"] = calls[0]
    if len(_CACHE) > 16:
        _CACHE.clear()
    _CACHE[key] = (list(keep), dict(info))
    return [subpath_constraints[j] for j in keep], info


def apply_drop_option(option, G, subpath_constraints, cover_type, flow_attr, elements_to_ignore, caller):
    """The model parameter `subpath_constraints_drop_critical` (False, True, or a dict with `max_support` / `max_rounds`):
    returns (constraints, info or None)."""
    if not option or not subpath_constraints:
        return subpath_constraints, None
    if option is True:
        option = {}
    if not isinstance(option, dict) or not set(option) <= {"max_support", "max_rounds"}:
        from .logging import logger
        logger.error(f"{caller}: subpath_constraints_drop_critical must be a bool or a dict with keys max_support, max_rounds, not {option!r}")
        raise ValueError(f"subpath_constraints_drop_critical must be a bool or a dict with keys max_support, max_rounds, not {option!r}")
    kept, info = drop_critical_subpath_constraints(
        G, subpath_constraints, cover_type=cover_type, elements_to_ignore=elements_to_ignore, flow_attr=flow_attr,
        max_support=option.get("max_support"), max_rounds=option.get("max_rounds", 5))
    return kept, info
