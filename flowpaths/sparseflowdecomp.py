import time
import math
import networkx as nx
import numpy as np
import flowpaths.stdag as stdag
import flowpaths.abstractpathmodeldag as pathmodel
from flowpaths.utils import weighttype
import flowpaths.utils as utils


class SparseFlowDecomp(pathmodel.AbstractPathModelDAG):
    """
    Decomposes an exact or inexact flow into a sparse set of weighted paths with the
    Blended Pairwise Conditional Gradient (BPCG) algorithm, following
    Besançon, "Efficient Sparse Flow Decomposition Methods for RNA Multi-Assembly", ECAI 2025.

    Over the convex hull $\\mathcal{X}$ of source-to-sink path incidence vectors, it solves
    $\\min_{x \\in \\mathcal{X}} \\frac{1}{2|E|} \\| x - \\frac{\\langle x, r\\rangle}{\\|r\\|^2} r \\|^2$,
    where $r$ is the input flow. The active set of the final iterate gives the paths, and its
    convex weights rescaled by $\\alpha = \\langle x, r\\rangle / \\|x\\|^2$ give the path weights.
    """

    # Default solver parameters
    max_iterations = 10000
    epsilon = 1e-7
    early_stopping = True

    # The type that weight_type="auto" means if all input values are integers. Here float (so "auto" always means float):
    # the integer weights of this method are its float weights rounded, which increases the loss.
    auto_weight_type_on_integer_data = float

    def __init__(
        self,
        G: nx.DiGraph,
        flow_attr: str,
        weight_type: type | str = "auto",
        optimization_options: dict = {},
        solver_options: dict = {},
    ):
        """
        Initialize the Sparse Flow Decomposition model, minimizing the least-square reconstruction error.

        Parameters
        ----------
        - `G : nx.DiGraph`

            The input directed acyclic graph, as networkx DiGraph. It may have several sources and sinks.

        - `flow_attr : str`

            The attribute name from where to get the flow values on the edges. Flow conservation is not required.

        - `weight_type : type | str`, optional

            The type of the weights: `int`, `float`, or `"auto"` (the default), which means `float` in this model. With
            `int`, the path weights are rounded after the optimization, which increases the loss. See
            [weight type](weight-type.md).

        - `optimization_options : dict`, optional

            - `"early_stopping"` (default `True`): stop as soon as the rounded integer decomposition
              reproduces the input flow exactly.

        - `solver_options : dict`, optional

            - `"time_limit"` (default `inf`): time limit in seconds.
            - `"max_iterations"` (default `10000`): maximum number of BPCG iterations.
            - `"epsilon"` (default `1e-7`): tolerance on the Frank-Wolfe gap.

        Raises
        ------
        `ValueError`

        - If `weight_type` is not `int`, `float` or `"auto"`.
        - If some edge does not have the flow attribute specified as `flow_attr`.
        - If the graph contains edges with negative (<0) flow values, or all flow values are zero.
        - If the graph is not acyclic.
        """
        weight_type, self.weight_type_reason = weighttype.resolve_weight_type(weight_type, G, flow_attr, model=self)
        if weight_type not in [int, float]:
            utils.logger.error(f"{__name__}: weight_type must be either int or float, not {weight_type}")
            raise ValueError(f"weight_type must be either int or float, not {weight_type}")

        self.G = G
        self.flow_attr = flow_attr
        self.weight_type = weight_type
        self.optimization_options = optimization_options
        self.solver_options = solver_options
        self.time_limit = solver_options.get("time_limit", math.inf)

        # stDAG checks acyclicity and adds a global source and sink (isolated nodes carry no flow)
        self._stG = stdag.stDAG(G.subgraph([n for n in G.nodes() if G.degree(n) > 0]))
        self._edges = list(G.edges())
        self._edge_index = {e: i for i, e in enumerate(self._edges)}
        flows = []
        for u, v, data in G.edges(data=True):
            if flow_attr not in data:
                utils.logger.error(f"{__name__}: Edge ({u},{v}) does not have the flow attribute {flow_attr}.")
                raise ValueError(f"Edge ({u},{v}) does not have the flow attribute {flow_attr}.")
            if data[flow_attr] < 0:
                utils.logger.error(f"{__name__}: Edge ({u},{v}) has negative flow value {data[flow_attr]}.")
                raise ValueError(f"Edge ({u},{v}) has negative flow value {data[flow_attr]}.")
            flows.append(float(data[flow_attr]))
        self._r = np.array(flows)
        self._r_norm2 = self._r @ self._r
        if self._r_norm2 == 0:
            utils.logger.error(f"{__name__}: All flow values are zero.")
            raise ValueError("All flow values are zero.")

        self.solve_statistics = weighttype.statistics(self.weight_type, self.weight_type_reason)
        self._solution = None
        self._is_solved = False

        utils.logger.info(f"{__name__}: initialized with graph id = {utils.fpid(G)}")

    def _loss(self, x):
        xr = x @ self._r
        return 0.5 * (x @ x - xr * xr / self._r_norm2) / len(x)

    def _gradient(self, x):
        return (x - (x @ self._r) / self._r_norm2 * self._r) / len(x)

    def _lmo(self, direction):
        """Shortest source-to-sink path with edge lengths `direction` (DP in topological order).
        Returns the path as a tuple of nodes of G and its incidence vector."""
        stG = self._stG
        dist = {stG.source: 0.0}
        pred = {}
        for u in stG.topological_order:
            if u not in dist:
                continue
            for v in stG.successors(u):
                idx = self._edge_index.get((u, v))
                d = dist[u] + (direction[idx] if idx is not None else 0.0)
                if v not in dist or d < dist[v]:
                    dist[v], pred[v] = d, u
        path = []
        v = pred[stG.sink]
        while v != stG.source:
            path.append(v)
            v = pred[v]
        path.reverse()
        vec = np.zeros(len(self._edges))
        for e in zip(path[:-1], path[1:]):
            vec[self._edge_index[e]] = 1.0
        return tuple(path), vec

    def _step_size(self, x, d, gamma_max):
        """Exact line search for the least-square loss along x - gamma * d, clipped to [0, gamma_max]."""
        r, r2 = self._r, self._r_norm2
        dr = d @ r
        denom = (d @ d) * r2 - dr * dr
        if denom <= 1e-12 * r2:  # d (almost) parallel to r: loss constant along d
            return gamma_max
        gamma = (r2 * (x @ d) - dr * (x @ r)) / denom
        return min(max(gamma, 0.0), gamma_max)

    def _scaled_weights(self, x, weights, rounded):
        """Conic path weights alpha * lambda, with alpha = <x,r>/||x||^2 the optimal scaling of x."""
        w = (x @ self._r) / (x @ x) * weights
        return np.round(w) if rounded else w

    def solve(self) -> bool:
        """
        Solves the sparse flow decomposition problem with the BPCG algorithm (Algorithm 1 of the paper).

        Returns
        -------
        - `bool`: True if a solution was computed.
        """
        start_time = time.perf_counter()
        max_iterations = self.solver_options.get("max_iterations", SparseFlowDecomp.max_iterations)
        epsilon = self.solver_options.get("epsilon", SparseFlowDecomp.epsilon)
        early_stopping = self.optimization_options.get("early_stopping", SparseFlowDecomp.early_stopping)

        # Active set: path tuples, incidence matrix (one row per path) and convex weights
        path, vec = self._lmo(np.ones(len(self._edges)))
        paths, atoms, weights = [path], vec[None, :], np.ones(1)
        x = vec.copy()
        status, fw_gap, iterations = "max_iterations", None, 0
        for _ in range(max_iterations):
            if time.perf_counter() - start_time > self.time_limit:
                status = "time_limit"
                break
            if early_stopping and np.allclose(self._scaled_weights(x, weights, True) @ atoms, self._r):
                status = "early_stopping"
                break

            grad = self._gradient(x)
            v_path, v = self._lmo(grad)
            fw_gap = grad @ (x - v)
            if fw_gap <= epsilon:
                status = "optimal"
                break
            scores = atoms @ grad
            a_idx, s_idx = int(np.argmax(scores)), int(np.argmin(scores))

            if scores[a_idx] - scores[s_idx] >= fw_gap:
                # Pairwise step: move weight from away vertex a to local FW vertex s
                gamma_max = weights[a_idx]
                gamma = self._step_size(x, atoms[a_idx] - atoms[s_idx], gamma_max)
                weights[a_idx] -= gamma
                weights[s_idx] += gamma
                if gamma >= gamma_max:
                    keep = np.arange(len(paths)) != a_idx
                    paths = [p for p, k in zip(paths, keep) if k]
                    atoms, weights = atoms[keep], weights[keep]
            else:
                # FW step towards the LMO vertex v
                gamma = self._step_size(x, x - v, 1.0)
                if gamma >= 1.0:
                    paths, atoms, weights = [v_path], v[None, :], np.ones(1)
                else:
                    weights *= 1 - gamma
                    if v_path in paths:
                        weights[paths.index(v_path)] += gamma
                    else:
                        paths.append(v_path)
                        atoms = np.vstack([atoms, v])
                        weights = np.append(weights, gamma)
            # Recompute x from the active set to avoid accumulating numerical errors
            weights = np.maximum(weights, 0.0)
            weights /= weights.sum()
            x = weights @ atoms
            iterations += 1

        # Build the solution from the active set
        # Early stopping certifies that the rounded weights reproduce the flow exactly
        path_weights = self._scaled_weights(x, weights, self.weight_type == int or status == "early_stopping")
        keep = path_weights > 0
        reconstructed = path_weights[keep] @ atoms[keep]
        self._solution = {
            "paths": [list(p) for p, k in zip(paths, keep) if k],
            "weights": [self.weight_type(w) for w in path_weights[keep]],
            "loss": float(np.sum((reconstructed - self._r) ** 2)),
        }
        self.solve_statistics = {
            **weighttype.statistics(self.weight_type, self.weight_type_reason),
            "solve_time": time.perf_counter() - start_time,
            "iterations": iterations,
            "status": status,
            "objective": float(self._loss(x)),
            "fw_gap": None if fw_gap is None else float(fw_gap),
        }
        self.set_solved()
        return True

    def get_solution(self):
        """
        Retrieves the solution for the sparse flow decomposition problem.

        Returns
        -------
        - `solution: dict`

            A dictionary containing the solution paths (key `"paths"`, as lists of nodes), their weights
            (key `"weights"`), and the squared reconstruction error $\\sum_{e} (f_e - \\sum_{i: e \\in P_i} w_i)^2$ (key `"loss"`).

        Raises
        -------
        - `exception` If model is not solved.
        """
        self.check_is_solved()
        return self._solution

    def get_objective_value(self):
        self.check_is_solved()
        return self._solution["loss"]

    def is_valid_solution(self) -> bool:
        """Checks that every solution path is a source-to-sink path of G with a positive weight."""
        self.check_is_solved()
        for path, weight in zip(self._solution["paths"], self._solution["weights"]):
            if weight <= 0 or self.G.in_degree(path[0]) > 0 or self.G.out_degree(path[-1]) > 0:
                return False
            if any(not self.G.has_edge(u, v) for u, v in zip(path[:-1], path[1:])):
                return False
        return True

    def get_lowerbound_k(self):
        # Inexact flows need not cover all edges, so no nontrivial lower bound holds in general
        return 1
