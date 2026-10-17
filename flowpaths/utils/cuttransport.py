"""Necessary integral path-count/flow transports for exact DAG decomposition.

Every decomposition into k positive integral-weight paths induces an integral
path-count flow q_e and, at each vertex (or pair of one-crossing cuts), joint
counts n_ab and joint carried flow z_ab. Their row and column margins are q
and the observed edge flows. Since each counted path weighs at least one,
n_ab <= z_ab <= min(f_a, f_b) n_ab. Infeasibility proves that no k-path
decomposition exists. Feasibility is only a relaxation: path weights may be
rematched across successive transports. No primal certificate is returned.

Public scope is deliberately narrow: a DAG with conserved nonnegative integer
flows on every edge and no subpath constraints or ignored edges. Source and
sink augmentation has exactly inferred total flows. k<=total_flow is required
when interpreting exact-k infeasibility as infeasibility with at most k paths:
any smaller positive integral decomposition can be split to k counted paths.
"""
import math
import time

import networkx as nx

from flowpaths.stdag import stDAG
from .solverwrapper import SolverWrapper


def transport_bound(G, k, flow_attr="flow", solver_options=None, cuts=()):
    """Solve a necessary fixed-k relaxation; return status and timing, no solution.

    cuts is an iterable of pairs of positive one-crossing edge cuts. It can be
    omitted to use vertex transports only. The cuts are independently checked
    by shortest/longest crossing-count DP before they are used.
    """
    start = time.perf_counter()
    options = dict(solver_options or {})
    budget = options.get("time_limit", float("inf"))
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("cut transport needs a DAG")
    flows = {}
    for u, v, data in G.edges(data=True):
        f = data[flow_attr]
        if not math.isfinite(f) or f < 0 or f != round(f):
            raise ValueError("cut transport needs nonnegative integer flows")
        if f:
            flows[(u, v)] = int(f)
    positive = nx.DiGraph()
    positive.add_edges_from((u,v,{flow_attr:f}) for (u,v),f in flows.items())
    if not flows:
        return {"status":"kOptimal", "wall":time.perf_counter()-start, "trivial_zero_flow":True}
    for v in positive:
        if positive.in_degree(v) and positive.out_degree(v):
            if sum(flows[e] for e in positive.in_edges(v)) != sum(flows[e] for e in positive.out_edges(v)):
                raise ValueError("cut transport needs conserved flow")
    H=stDAG(positive)
    for v in H.successors(H.source):
        flows[(H.source,v)] = sum(flows[e] for e in positive.out_edges(v))
    for v in H.predecessors(H.sink):
        flows[(v,H.sink)] = sum(flows[e] for e in positive.in_edges(v))
    total = sum(flows[(H.source,v)] for v in H.successors(H.source))
    if k >= total:
        return {"status":"kOptimal", "wall":time.perf_counter()-start, "trivial_unit_flow":True}
    if k < 1:
        return {"status":"kInfeasible", "wall":time.perf_counter()-start}
    order=list(nx.topological_sort(H))
    reach={v:set() for v in order}
    for v in reversed(order):
        for w in H.successors(v):reach[v].add(w);reach[v].update(reach[w])
    pre={H.source:total};post={H.sink:total}
    for v in order:
        if v!=H.source:pre[v]=max(min(pre[u],flows[(u,v)]) for u in H.predecessors(v))
    for v in reversed(order):
        if v!=H.sink:post[v]=max(min(post[w],flows[(v,w)]) for w in H.successors(v))
    bound={e:min(pre[e[0]],flows[e],post[e[1]]) for e in H.edges()}
    if any(math.ceil(flows[e]/bound[e]) > k for e in H.edges()):
        return {"status":"kInfeasible", "wall":time.perf_counter()-start, "edge_capacity_certificate":True}
    solver=SolverWrapper(**options)
    edges=list(H.edges())
    q=solver.add_variables(edges,name_prefix="tr_q",lb=[math.ceil(flows[e]/bound[e]) for e in edges],
                           ub=[min(k,flows[e]) for e in edges],var_type="integer")
    solver.add_constraint(solver.quicksum(q[(H.source,v)] for v in H.successors(H.source))==k,name="tr_k")
    blocks=[]
    for v in order:
        if v in (H.source,H.sink):continue
        incoming=list(H.in_edges(v));outgoing=list(H.out_edges(v))
        # Trivial 1xN and Nx1 blocks add nothing beyond q conservation.
        solver.add_constraint(solver.quicksum(q[e] for e in incoming)==solver.quicksum(q[e] for e in outgoing),name=f"tr_cons_{v}")
        if len(incoming)>1 and len(outgoing)>1:blocks.append((incoming,outgoing))
    checked=set()
    def check_cut(C):
        C=tuple(dict.fromkeys(tuple(e) for e in C))
        if any(e not in flows for e in C):raise ValueError("cut edges must have positive constrained flow")
        key=frozenset(C)
        if key not in checked:
            lo={H.source:0};hi={H.source:0}
            for v in order:
                if v==H.source:continue
                lo[v]=min(lo[u]+((u,v) in key) for u in H.predecessors(v))
                hi[v]=max(hi[u]+((u,v) in key) for u in H.predecessors(v))
            if lo[H.sink]!=1 or hi[H.sink]!=1:raise ValueError("cut is not one crossing")
            checked.add(key)
        return list(C)
    for A,B in cuts:blocks.append((check_cut(A),check_cut(B)))
    num_joint=0
    for bid,(A,B) in enumerate(blocks):
        pairs=[(i,j) for i,a in enumerate(A) for j,b in enumerate(B)
               if a==b or a[1]==b[0] or b[1]==a[0] or b[0] in reach[a[1]] or a[0] in reach[b[1]]]
        num_joint+=len(pairs)
        n=solver.add_variables(pairs,name_prefix=f"tr_n{bid}",lb=0,
                               ub=[min(k,flows[A[i]],flows[B[j]]) for i,j in pairs],var_type="integer")
        z=solver.add_variables(pairs,name_prefix=f"tr_z{bid}",lb=0,
                               ub=[min(flows[A[i]],flows[B[j]]) for i,j in pairs],var_type="integer")
        for i,j in pairs:
            U=min(bound[A[i]],bound[B[j]])
            solver.add_constraint(z[i,j]>=n[i,j],name=f"tr_pos_{bid}_{i}_{j}")
            solver.add_constraint(z[i,j]<=U*n[i,j],name=f"tr_cap_{bid}_{i}_{j}")
        for side,C in enumerate((A,B)):
            for c,e in enumerate(C):
                incident=[p for p in pairs if p[side]==c]
                solver.add_constraint(solver.quicksum(n[p] for p in incident)==q[e],name=f"tr_nm_{bid}_{side}_{c}")
                solver.add_constraint(solver.quicksum(z[p] for p in incident)==flows[e],name=f"tr_zm_{bid}_{side}_{c}")
    solver.set_objective(solver.quicksum([]),sense="minimize")
    build=time.perf_counter()-start
    res={"build":build,"blocks":len(blocks),"joint_pairs":num_joint,"edge_counts":len(edges)}
    if build>=budget:return dict(res,status="kTimeLimit",wall=build)
    solver.set_time_limit(budget-build);solver.optimize()
    return dict(res,status=solver.get_model_status(),wall=time.perf_counter()-start)
