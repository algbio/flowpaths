import flowpaths.stdigraph as stdigraph
import flowpaths.stdag as stdag
import flowpaths.abstractsourcesinkgraph as abssg
import flowpaths.utils.dominators as dominators
from collections import deque

def find_path(adj_dict, s, t):
    """
    Find a path from s to t using DFS. Returns the list of nodes of the path, or `[s]` if t is not reachable from s.

    The DFS is iterative (with an explicit stack of neighbor iterators), so that it works also on graphs with paths
    longer than Python's recursion limit. It explores the neighbors in the same order as a recursive DFS would.
    """
    path = [s]
    if s == t:
        return path
    visited = {s}
    # stack[i] iterates over the out-neighbors of path[i] not yet explored
    stack = [iter(adj_dict[s])]
    while stack:
        advanced = False
        for neighbor in stack[-1]:
            if neighbor not in visited:
                path.append(neighbor)
                if neighbor == t:
                    return path
                visited.add(neighbor)
                stack.append(iter(adj_dict[neighbor]))
                advanced = True
                break
        if not advanced:
            # Backtrack, since the last node of the path does not lead to t
            stack.pop()
            if stack:
                path.pop()
    return path

def find_idom(adj_dict, s, t) -> list:
    
    # find arbitrary s-t path p
    p = find_path(adj_dict, s, t)

    # add reversed path to G
    # and remove the original edges of the path
    for i in range(len(p)-1):
        adj_dict[p[i]].remove(p[i+1])  # remove original edges
        adj_dict[p[i+1]].append(p[i])

    n            = len(adj_dict)
    i            = 1
    component = dict()  # [0] * n
    for v in adj_dict.keys():
        component[v] = 0
    q            = deque()  # queue.Queue's locking dominated the running time
    component[s] = 1
    first_node   = 0
    first_bridge = None
    q.append(s)

    while component[t]==0: #do while :(

        if i!=1:
            #find first node u of P with component[u]=0. all in all we pay |P| time for this
            while component[p[first_node]] != 0:
                first_node += 1

            first_bridge = ( p[first_node-1] ,p[first_node] )
            break

        while q:
            u = q.popleft()
            for v in adj_dict[u]:
                if component[v]==0:
                    q.append(v)
                    component[v]=i
        i = i+1

    #recover original adjacency relation
    for i in range(len(p)-1):
        u,v = p[i],p[i+1]
        adj_dict[v].pop()      #remove reversed edges
        adj_dict[u].append(v)  #reinsert removed edges

    return first_bridge

def _arc_immediate_dominators_via_bridges(G : abssg.AbstractSourceSinkGraph):
    """
    The immediate s- and t-dominator of every edge of `G` (a dict each, in the order of `G.edges`), with one O(m)
    bridge search (`find_idom`) per edge, so O(m^2) in total. Kept for testing `_arc_immediate_dominators`.
    """
    s_idoms = dict()
    t_idoms = dict()

    adj_dict = {u: list(G.successors(u)) for u in G.nodes()}
    adj_dict_rev = {u: list(G.predecessors(u)) for u in G.nodes()}

    for (u,v) in G.edges:

        s_idom = find_idom(adj_dict_rev, u, G.source)
        t_idom = find_idom(adj_dict    , v,   G.sink)
        s_idoms[(u,v)] = tuple(reversed(s_idom)) if s_idom != None else G.source
        t_idoms[(u,v)] = t_idom                  if t_idom != None else G.sink

    return s_idoms, t_idoms

def _arc_immediate_dominators(G : abssg.AbstractSourceSinkGraph):
    """
    Same output as `_arc_immediate_dominators_via_bridges`, but from the dominator trees of the node-split graph
    (see `dominators.ArcDominance`, which uses networkx.immediate_dominators).

    The immediate s-dominator of an edge `(u,v)` is the deepest edge on all `G.source`-`u` paths (i.e. the
    `u`-`G.source` bridge closest to `u` in the reverse graph, which `find_idom` finds), or `G.source` if there is
    no such edge. Symmetrically for the immediate t-dominator, with `v` and `G.sink`.
    """
    dom = dominators.ArcDominance(G)
    s_idoms = dict()
    t_idoms = dict()
    for (u,v) in G.edges:
        s_idom = dom.s_nearest[u]
        t_idom = dom.t_nearest[v]
        s_idoms[(u,v)] = s_idom if s_idom is not None else G.source
        t_idoms[(u,v)] = t_idom if t_idom is not None else G.sink
    return s_idoms, t_idoms

def maximal_safe_sequences_via_dominators(G : abssg.AbstractSourceSinkGraph, X = set(), use_bridges : bool = False) -> list :
    """
    The maximal safe sequences of edges for the covers of the edges in `X` with `G.source`-`G.sink` paths (or walks,
    if `G` has cycles), as in Sena, Rizzi, Tomescu (ESA 2025, arXiv:2411.03871 App. B) and Sena et al. (arXiv:2511.19153).

    Every edge `e` in `X` has the safe sequence extension(e) = (the edges on all `G.source`-`e` paths) + `e` +
    (the edges on all `e`-`G.sink` paths), which contains all edges (trusted or not) of the arc dominator chains of
    `e`. The function returns the maximal ones (without duplicates), in the order of the "cores" found by the loop
    below (which depends on the iteration order of `X`).

    The immediate arc dominators are computed with `_arc_immediate_dominators` (networkx dominators), or, if
    `use_bridges` is True, with the older one-bridge-search-per-edge `_arc_immediate_dominators_via_bridges`
    (O(m^2), kept for testing). Both give the same output, in the same order. The rest takes time O(m) plus the
    total length of the output, which can be quadratic (e.g. a chain of bubbles joined by single edges).
    """

    if X == None or len(X) == 0:
        return []

    if use_bridges:
        s_idoms, t_idoms = _arc_immediate_dominators_via_bridges(G)
    else:
        s_idoms, t_idoms = _arc_immediate_dominators(G)

    T_s = dominators.Arc_Dominator_Tree(G.number_of_nodes(), G.source, s_idoms, G.edges, X, G.id+str("_s-domtree"))
    T_t = dominators.Arc_Dominator_Tree(G.number_of_nodes(), G.sink  , t_idoms, G.edges, X, G.id+str("_t-domtree"))

    leaves_s_X = [ node for node,children in T_s.children_X.items() if len(children)==0 ] #those nodes in X that do not s-dominate other nodes with respect to X

    cores = []
    for leaf in leaves_s_X: # O(m): the paths are unitary, so no node can belong to two distinct s- (or t-) unitary paths
        s_unitary_path = T_s.find_unitary_path_X(leaf,   "up")

        # `leaf` is a core iff its unitary path going down in T_t (following unique X-children) is a prefix of
        # `s_unitary_path` and ends in an X-leaf of T_t. We walk the T_t path lazily, stopping at the first
        # mismatch, so this costs O(len(s_unitary_path)); the s-unitary paths are disjoint, so the loop is O(m).
        # (Materializing the whole T_t path, as done before, costs O(m^2) in the worst case.)
        node = leaf
        i = 0
        while i < len(s_unitary_path) and s_unitary_path[i] == node:
            children = T_t.children_X[node]
            if len(children) == 1:
                node = children[0]
                i += 1
                continue
            if len(children) == 0:
                cores.append(leaf)
            break

    maximal_safe_sequences = []
    for core in cores: # O(length of all maximal safe sequences), with no duplicates
        s_doms = T_s.get_dominators(core)
        t_doms = T_t.get_dominators(core)
        maximal_safe_sequences.append( s_doms[::-1] + t_doms[1:] )
    
    return maximal_safe_sequences

def _maximal_safe_sequences_via_dominators_reference(G : abssg.AbstractSourceSinkGraph, X = set()) -> list :
    """
    The previous implementation of `maximal_safe_sequences_via_dominators` (flowpaths up to commit babbdec), verbatim:
    one bridge search per edge, and the T_t unitary paths materialized in full. Kept only for testing.
    """

    if X == None or len(X) == 0:
        return []

    s_idoms, t_idoms = _arc_immediate_dominators_via_bridges(G)

    T_s = dominators.Arc_Dominator_Tree(G.number_of_nodes(), G.source, s_idoms, G.edges, X, G.id+str("_s-domtree"))
    T_t = dominators.Arc_Dominator_Tree(G.number_of_nodes(), G.sink  , t_idoms, G.edges, X, G.id+str("_t-domtree"))

    leaves_s_X = [ node for node,children in T_s.children_X.items() if len(children)==0 ]

    cores = []
    for leaf in leaves_s_X:
        s_unitary_path = T_s.find_unitary_path_X(leaf,   "up")
        t_unitary_path = T_t.find_unitary_path_X(leaf, "down")
        
        if len(t_unitary_path) > len(s_unitary_path):
            continue

        i=0
        good_sequence = True
        while good_sequence and i<len(t_unitary_path):
            if s_unitary_path[i] != t_unitary_path[i]:
                good_sequence = False
            else:
                i=i+1
                
        if i == len(t_unitary_path) and T_t.is_leaf_X(t_unitary_path[len(t_unitary_path)-1]):
            assert(good_sequence==True)
            cores.append(leaf)

    maximal_safe_sequences = []
    for core in cores:
        s_doms = T_s.get_dominators(core)
        t_doms = T_t.get_dominators(core)
        maximal_safe_sequences.append( s_doms[::-1] + t_doms[1:] )
    
    return maximal_safe_sequences
