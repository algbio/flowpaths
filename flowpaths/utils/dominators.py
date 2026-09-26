class Arc_Dominator_Tree:

    def __init__(self, n:int, start:str, idoms:dict, edgelist : list, X : set, id:str):
        self.id              = id
        self.n               = n
        self.start           = start
        self.X               = X
        self.idom            = idoms
        self.children        = {e: [] for e in edgelist}
        self.children[start] = []

        for node,idom in self.idom.items():
            self.children[idom].append(node)

        self.idom_X            = dict()
        # self.idom_X[start]     = start
        self.children_X        = {e: [] for e in X}
        self.children_X[start] = []
        self.build_children_relation_X()

    def is_leaf_X(self, arc : tuple):
        # if arc not in self.children_X:
        #     return False
        return len(self.children_X[arc])==0

    def has_unique_child_X(self, arc : tuple):
        # if arc not in self.children_X:
        #     return False
        return len(self.children_X[arc])==1
    
    def get_dominators(self, arc : tuple):
        dominators = []
        while arc != self.start:
            dominators.append(arc)
            arc = self.idom[arc]
        return dominators
    
    def build_children_relation_X(self):

        # Iterative preorder DFS over the dominator tree (the tree can be deeper than Python's recursion limit).
        # Recall that X is a set of arcs. The term "node" is to allude to nodes of the dominator tree.
        # Children are pushed in reverse order, so that they are visited in the same order as by a recursive DFS.
        stack = [(self.start, self.start)]
        while stack:
            node, last_in_X = stack.pop()
            if node != last_in_X and node in self.X: # note that sink and source are never in X
                self.children_X[last_in_X].append(node)
                self.idom_X[node] = last_in_X
                last_in_X = node
            for child in reversed(self.children[node]):
                stack.append((child, last_in_X))

    #a unitary path in a dominator tree is a path towards the root such that every node has exactly one children except the deepest node
    def find_unitary_path_X(self, arc : tuple, mode : str):
        if mode == "up":
            fn = ( lambda node : self.idom_X[node]        if self.has_unique_child_X(self.idom_X[node]) and self.idom_X[node] != self.start else node )
        if mode == "down":
            fn = ( lambda node : self.children_X[node][0] if self.has_unique_child_X(node)                                                  else node )

        path = [arc]
        while arc != fn(arc):
            arc = fn(arc)
            path.append(arc)
        return path


def immediate_dominators(succ: list, root: int) -> list:
    """
    Immediate dominators of a flow graph, with the Lengauer-Tarjan algorithm ("simple" version, with path
    compression but without balanced linking), in time O(m log n).

    Parameters
    ----------
    - `succ: list`
        `succ[x]` is the list of out-neighbors of node `x`, the nodes being the integers `0, ..., len(succ)-1`.
        The graph can have cycles.
    - `root: int`
        The start node.

    Returns
    ----------
    - A tuple `(idom, preorder)`: `idom[x]` is the immediate dominator of `x`, with `idom[root] = root`, and
      `idom[x] = -1` if `x` is not reachable from `root`; `preorder` lists the nodes reachable from `root` in DFS
      preorder, so that `idom[x]` comes before `x` in it (for all `x != root`).

    Everything is iterative, so there is no recursion limit on the depth of the graph.
    """
    n = len(succ)
    dfnum = [-1] * n
    vertex = []   # vertex[i] = node with DFS number i
    parent = []   # parent[i] = DFS number of the DFS-tree parent of vertex[i]

    # Iterative DFS, numbering the nodes in preorder
    dfnum[root] = 0
    vertex.append(root)
    parent.append(-1)
    stack = [(root, iter(succ[root]))]
    while stack:
        x, it = stack[-1]
        for y in it:
            if dfnum[y] == -1:
                dfnum[y] = len(vertex)
                parent.append(dfnum[x])
                vertex.append(y)
                stack.append((y, iter(succ[y])))
                break
        else:
            stack.pop()

    N = len(vertex)
    # Predecessors, in DFS numbers, restricted to the reachable nodes
    pred = [[] for _ in range(N)]
    for i in range(N):
        for y in succ[vertex[i]]:
            pred[dfnum[y]].append(i)

    semi = list(range(N))
    idom = [0] * N
    ancestor = [-1] * N
    label = list(range(N))
    bucket = [[] for _ in range(N)]

    def evaluate(v):
        if ancestor[v] == -1:
            return v
        # Path compression, iterative: collect the path to the (current) forest root, then compress top-down
        path = []
        x = v
        while ancestor[ancestor[x]] != -1:
            path.append(x)
            x = ancestor[x]
        while path:
            y = path.pop()
            a = ancestor[y]
            if semi[label[a]] < semi[label[y]]:
                label[y] = label[a]
            ancestor[y] = ancestor[a]
        return label[v]

    for w in range(N - 1, 0, -1):
        sw = semi[w]
        for v in pred[w]:
            u = evaluate(v)
            if semi[u] < sw:
                sw = semi[u]
        semi[w] = sw
        bucket[sw].append(w)
        p = parent[w]
        ancestor[w] = p
        for v in bucket[p]:
            u = evaluate(v)
            idom[v] = u if semi[u] < semi[v] else p
        bucket[p] = []

    for w in range(1, N):
        if idom[w] != semi[w]:
            idom[w] = idom[idom[w]]

    result = [-1] * n
    result[root] = root
    for w in range(1, N):
        result[vertex[w]] = vertex[idom[w]]

    return result, vertex


class ArcDominance:
    """
    Arc (edge) dominators of an s-t graph `G` (a `stDAG` or a `stDiGraph`, possibly with cycles), with respect to
    its global source (dominators) and to its global sink (post-dominators).

    An edge `f` s-dominates a node `x` if every `G.source`-`x` path contains `f`, and t-dominates `x` if every
    `x`-`G.sink` path contains `f`. These are the edges on all such paths, i.e. the "bridges" of Cairo et al.

    They are computed on the node-split graph, where every edge `(u,v)` becomes a new node between `u` and `v`:
    `f` s-dominates `x` iff the node of `f` dominates `x` in the split graph. One run of `immediate_dominators`
    from `G.source` (and one on the reverse split graph from `G.sink`) thus gives all arc dominators, in time
    O(m log m) in total, instead of one O(m) bridge search per edge.

    After construction:

    - `s_nearest[x]` is the deepest edge (as a tuple of `G.edges`) s-dominating node `x`, or `None`;
    - `t_nearest[x]` is the deepest edge t-dominating node `x` (i.e. the one closest to `x`), or `None`.

    The immediate s-dominator of an edge `(u,v)` (among the edges) is `s_nearest[u]` and its immediate
    t-dominator is `t_nearest[v]`.

    Raises `ValueError` if some node of `G` is not reachable from `G.source`, or does not reach `G.sink`.
    """

    def __init__(self, G):
        self.G = G
        nodes = list(G.nodes())
        edges = list(G.edges())
        self.edges = edges
        n = len(nodes)
        index = {x: i for i, x in enumerate(nodes)}
        succ = [[] for _ in range(n + len(edges))]
        pred = [[] for _ in range(n + len(edges))]
        for j, (u, v) in enumerate(edges):
            e = n + j
            iu, iv = index[u], index[v]
            succ[iu].append(e)
            succ[e].append(iv)
            pred[iv].append(e)
            pred[e].append(iu)

        self.s_nearest = self._nearest_edge_dominators(nodes, edges, succ, index[G.source], "reachable from the source")
        self.t_nearest = self._nearest_edge_dominators(nodes, edges, pred, index[G.sink], "reaching the sink")

    @staticmethod
    def _nearest_edge_dominators(nodes, edges, succ, root, what) -> dict:
        n = len(nodes)
        idom, preorder = immediate_dominators(succ, root)
        if len(preorder) != len(succ):
            unreachable = [nodes[x] for x in range(n) if idom[x] == -1]
            raise ValueError(f"ArcDominance: every node must be {what}, but these are not: {unreachable[:10]}")
        # nearest[x] = index of the deepest edge-node that strictly dominates the split-graph node x, or -1.
        # The idom of x precedes x in `preorder`, so one pass suffices.
        nearest = [-1] * len(succ)
        for x in preorder[1:]:
            d = idom[x]
            nearest[x] = d if d >= n else nearest[d]
        return {nodes[x]: (edges[nearest[x] - n] if nearest[x] != -1 else None) for x in range(n)}

    def s_dominators_of_node(self, x) -> list:
        """The edges s-dominating node `x`, from the closest to `x` up to the one closest to `G.source`."""
        result = []
        f = self.s_nearest[x]
        while f is not None:
            result.append(f)
            f = self.s_nearest[f[0]]
        return result

    def t_dominators_of_node(self, x) -> list:
        """The edges t-dominating node `x`, from the closest to `x` down to the one closest to `G.sink`."""
        result = []
        f = self.t_nearest[x]
        while f is not None:
            result.append(f)
            f = self.t_nearest[f[1]]
        return result
