"""
The closure of subsequence constraints, and the removal of the implied ones (option
`optimize_with_constraint_closure` of `MinPathsMinDiscordantNodes`).

A subsequence constraint C = (c_1, ..., c_r) (nodes of a DAG) must be contained, in this order, in some solution path
(of weight at least the minimum weight). Every source-to-sink path containing C also contains

- the dominators of c_1 (the nodes on every path from a source to c_1),
- for every i, the nodes on every c_i-c_{i+1} path (the dominators of c_{i+1} in the part of the DAG between them),
- the post-dominators of c_r (the nodes on every path from c_r to a sink),

so the *closure* of C (these nodes and C, in topological order) is contained in the same paths: replacing C by its
closure changes no feasible solution. A constraint C' whose closure is a subset of the closure of another constraint C
is *implied*: the path covering C, with its weight, covers C' (in a DAG, a path containing the nodes of C' contains them
in topological order, the order of C'). Removing the implied constraints changes no feasible solution either.

The paths are assumed to go from a node of in-degree 0 to a node of out-degree 0 (no additional starts or ends).
Read-pair constraints (pairs of nodes) are often implied (e.g. (a, c) by (a, b) when every b-sink path passes c), and
the model has k binaries and rows per constraint.
"""

import networkx as nx


def _dominator_chain(idom: dict, v, root) -> list:
    """The strict dominators of `v` in the dominator tree `idom` rooted at `root`, without `root`."""
    chain = []
    while v in idom and idom[v] != v:
        v = idom[v]
        if v == root:
            break
        chain.append(v)
    return chain


def close_and_reduce_constraints(G: nx.DiGraph, constraints: list, mode: str = "close") -> tuple:
    """
    Returns `(new_constraints, statistics)`. `mode`: `"reduce"` (remove the implied constraints, keep the others as
    given) or `"close"` (also replace every kept constraint by its closure). The constraints are lists of nodes of the
    DAG `G`, whose paths go from a node of in-degree 0 to a node of out-degree 0 (no additional starts or ends).
    """
    if mode not in ("close", "reduce"):
        raise ValueError(f"constraint closure mode must be 'close' or 'reduce', not {mode!r}")
    stats = {"mode": mode, "constraints_in": len(constraints), "constraints_out": len(constraints),
             "closure_nodes_added": 0}
    # Empty constraints (if any) are kept as given
    empty = [list(c) for c in constraints if len(c) == 0]
    constraints = [list(c) for c in constraints if len(c) > 0]
    if not constraints:
        return empty, stats
    source, sink = ("__closure_source__",), ("__closure_sink__",)
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from(G.edges())
    for v in G.nodes():
        if G.in_degree(v) == 0:
            H.add_edge(source, v)
        if G.out_degree(v) == 0:
            H.add_edge(v, sink)
    position = {v: i for i, v in enumerate(nx.topological_sort(H))}
    idom = nx.immediate_dominators(H, source)
    ipdom = nx.immediate_dominators(H.reverse(copy=False), sink)
    descendants, ancestors = {}, {}

    def desc(v):
        if v not in descendants:
            descendants[v] = nx.descendants(H, v)
        return descendants[v]

    def anc(v):
        if v not in ancestors:
            ancestors[v] = nx.ancestors(H, v)
        return ancestors[v]

    closures = []
    for C in constraints:
        nodes = set(C)
        nodes.update(_dominator_chain(idom, C[0], source))
        nodes.update(_dominator_chain(ipdom, C[-1], sink))
        for a, b in zip(C[:-1], C[1:]):
            if a == b:
                continue
            if b not in desc(a):
                # infeasible constraint (checked elsewhere): its nodes stay as given
                continue
            sub = H.subgraph((desc(a) & anc(b)) | {a, b})
            nodes.update(_dominator_chain(nx.immediate_dominators(sub, a), b, a))
        nodes.discard(source)
        nodes.discard(sink)
        closures.append(sorted(nodes, key=lambda v: position[v]))

    # C_j is implied if its closure is a subset of the closure of another constraint (the first of equal ones is kept).
    # The candidates C_i contain every node of C_j, so they are found among the constraints containing its rarest node.
    sets = [frozenset(c) for c in closures]
    containing = {}
    for i, S in enumerate(sets):
        for v in S:
            containing.setdefault(v, []).append(i)
    keep = []
    for j, Sj in enumerate(sets):
        rarest = min(Sj, key=lambda v: len(containing[v]))
        implied = any(i != j and Sj <= sets[i] and (Sj != sets[i] or i < j) for i in containing[rarest])
        if not implied:
            keep.append(j)
    if mode == "reduce":
        new_constraints = [list(constraints[j]) for j in keep]
    else:
        new_constraints = [closures[j] for j in keep]
        stats["closure_nodes_added"] = sum(len(closures[j]) - len(set(constraints[j])) for j in keep)
    new_constraints += empty
    stats["constraints_out"] = len(new_constraints)
    return new_constraints, stats
