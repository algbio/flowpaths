"""
The closure of subsequence constraints, and the removal of the implied ones (option
`optimize_with_constraint_closure` of MinPathsMinDiscordantNodes; notes/43 §2).

A subsequence constraint C = (c_1, ..., c_r) (nodes of a DAG) must be contained, in this order, in some solution path
(of weight at least the minimum weight). Every source-to-sink path containing C also contains

- the dominators of c_1 (the nodes on every path from a source to c_1),
- for every i, the nodes on every c_i-c_{i+1} path (the dominators of c_{i+1} in the part of the DAG between them),
- the post-dominators of c_r (the nodes on every path from c_r to a sink),

so the *closure* of C (these nodes and C, in topological order) is contained in the same paths: replacing C by its
closure changes no feasible solution (it generalizes the gap filling of `constraintgaps.py`, which adds the bridges
of the gaps with a unique path, to nodes forced but not contiguous). A constraint C' whose closure is a subset of the
closure of another constraint C is *implied*: the path covering C, with its weight, covers C' (in a DAG, a path
containing the nodes of C' contains them in topological order, the order of C'). Removing the implied constraints
changes no feasible solution either.

The MultiTrans read-pair constraints (pairs of nodes) are often implied (e.g. (a, c) by (a, b) when every b-sink path
passes c), and the model has k binaries and rows per constraint.
"""

import networkx as nx


def _dominator_chain(idom: dict, v, root) -> list:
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
    stats = {"constraints_in": len(constraints), "constraints_out": len(constraints), "closure_nodes_added": 0}
    if not constraints:
        return list(constraints), stats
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
            between = (desc(a) & anc(b)) | {a, b}
            sub = H.subgraph(between)
            if b not in sub or not nx.has_path(sub, a, b):
                # infeasible constraint (checked elsewhere): keep it as given
                continue
            nodes.update(_dominator_chain(nx.immediate_dominators(sub, a), b, a))
        nodes.discard(source)
        nodes.discard(sink)
        closures.append(sorted(nodes, key=lambda v: position[v]))

    sets = [frozenset(c) for c in closures]
    keep = []
    for j, Sj in enumerate(sets):
        implied = any(i != j and Sj <= sets[i] and (Sj != sets[i] or i < j) for i in range(len(sets)))
        if not implied:
            keep.append(j)
    if mode == "reduce":
        new_constraints = [list(constraints[j]) for j in keep]
    else:
        new_constraints = [closures[j] for j in keep]
        stats["closure_nodes_added"] = sum(len(closures[j]) - len(set(constraints[j])) for j in keep)
    stats["constraints_out"] = len(new_constraints)
    return new_constraints, stats
