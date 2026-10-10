import math

import flowpaths.utils as utils
from flowpaths.kleastsquares import kLeastSquares
from flowpaths.utils import componentsplit


class kPoissonDeviance(kLeastSquares):
    """
    The k-PoissonDeviance model (research/better-model, notes/48): $k$ weighted paths that maximize the Poisson
    likelihood of the observed flow values. If the flow value $f_e$ of every edge is a Poisson count with mean the
    flow $\\phi_e = \\sum_{i : e \\in P_i} w_i$ explained by the paths, then the paths of maximum likelihood minimize the
    Poisson deviance

    $$
    \\sum_{e} c_e \\, D(f_e, \\phi_e), \\qquad D(f, \\phi) = 2\\left(f \\ln \\frac{f}{\\phi} - f + \\phi\\right), \\quad D(0, \\phi) = 2\\phi,
    $$

    where $c_e \\in [0,1]$ is the error scaling factor (1 by default). Near $\\phi_e = f_e$, $D \\approx (f_e - \\phi_e)^2 / f_e$:
    a least-squares fit whose errors are measured in units of the Poisson standard deviation $\\sqrt{f_e}$, so that an error
    of 10 on an edge of flow 100 costs as much as an error of 1 on an edge of flow 1, and not 100 times more as in
    `kLeastSquares` (or 10 times more as in `kLeastAbsErrors`). Since $D(f, \\phi) \\to \\infty$ as $\\phi \\to 0$, every edge
    with $f_e > 0$ (not ignored, not an additional edge) is covered by some path: as in `kMinPathError` and in a flow
    decomposition, and unlike in `kLeastAbsErrors` and `kLeastSquares`, which may leave low-flow edges unexplained.

    It is `kLeastSquares` with the square $d^2$ of the residual $d_e = f_e - \\phi_e$ replaced by the convex function
    $D(f_e, f_e - d_e)$, solved by the same piecewise-linear outer approximation (tangents, with both solvers). The tangents
    are at the explained flows $\\phi = f + z\\sqrt{f}$, $z \\in \\{-4, -3.75, \\dots, 4\\}$ (rounded to integers with
    `weight_type=int`), then geometrically (ratio 1.5) further away, and at the ends of the range of $\\phi$
    ($\\phi \\geq 1$ with integer weights, $\\phi \\geq 10^{-3} f_e$ otherwise). With integer weights and integer flow values,
    the approximation is exact at the explained flows that are breakpoints, in particular at $\\phi_e = f_e$; elsewhere in
    the central range it under-estimates $D$ by at most about 0.016 per edge.

    All the parameters are those of [`kLeastSquares`](k-least-squares.md), except `exact` (always the piecewise-linear
    model) and `least_squares_breakpoints` (only a dict of residual breakpoints per edge is accepted, as passed by the
    component split). The optimizations of `kLeastSquares` stay valid (they depend only on the objective being a sum of
    convex per-edge terms of the residuals, with minimum 0 at $\\phi_e = f_e$), with these changes:

    - every edge with $f_e > 0$ is a trusted edge for safety (it is covered in every solution of finite objective value);
    - `get_lowerbound_k()` is the width of these edges (with the subpath constraints);
    - the objective-bound heuristic evaluates its solutions with $D$;
    - the given-weights safety (`R_agg`, quadratic budget) is not used;
    - a given `objective_upper_bound` is used for the trusted edges, but not to shrink the residual ranges.
    """

    def __init__(self, G, flow_attr: str, k: int = None, **kwargs):
        kwargs["exact"] = False
        spec = kwargs.get("least_squares_breakpoints", None)
        if spec is not None and not isinstance(spec, dict):
            utils.logger.error(f"{__name__}: least_squares_breakpoints must be None or a dict of residual breakpoints per edge")
            raise ValueError("least_squares_breakpoints must be None or a dict of residual breakpoints per edge")
        super().__init__(G, flow_attr, k=k, **kwargs)
        self.solve_statistics["least_squares_method"] = "poisson_deviance_pwl"

    # ------------------------------------------------------------------ the loss
    @staticmethod
    def deviance(f: float, phi: float) -> float:
        """The Poisson deviance D(f, phi) of the observed value f with mean phi."""
        if f <= 0:
            return 2.0 * max(phi, 0.0)
        if phi <= 0:
            return math.inf
        return 2.0 * (f * math.log(f / phi) - f + phi)

    def _edge_loss(self, edge, residual: float) -> float:
        f = self.G.edges[edge][self.flow_attr]
        return self.deviance(f, f - residual)

    def _phi_lo(self, f: float) -> float:
        """The smallest explained flow of an edge of flow value f > 0."""
        return 1.0 if self.weight_type == int else 1e-3 * f

    def _get_residual_range(self, u, v) -> tuple:
        """The range [f - phi_max, f - phi_lo] of the residual d = f - phi (phi_lo > 0 if f > 0, 0 otherwise)."""
        f = self.G[u][v][self.flow_attr]
        hi = f - self._phi_lo(f) if f > 0 else 0.0
        lo = f - self.phi_max
        if lo > hi:
            # phi_max < phi_lo (e.g. f in (0, 1) with integer weights and all other flows below 1): only phi = phi_lo
            lo = hi
        return lo, hi

    def _get_residual_breakpoints(self, u, v, residual_range) -> list:
        spec = self.least_squares_breakpoints
        if isinstance(spec, dict) and (u, v) in spec:
            return list(spec[(u, v)])
        f = self.G[u][v][self.flow_attr]
        lo, hi = residual_range
        if f <= 0:
            return [0.0]
        phi_lo, phi_hi = f - hi, f - lo
        s = math.sqrt(f)
        phis = [f + 0.25 * j * s for j in range(-16, 17)]
        x = f + 4 * s
        while x < phi_hi:
            x = f + (x - f) * 1.5
            phis.append(x)
        x = f - 4 * s
        while x > phi_lo:
            x = x / 1.5
            phis.append(x)
        phis += [phi_lo, phi_hi, f]
        out = set()
        for p in phis:
            p = min(max(p, phi_lo), phi_hi)
            if self.weight_type == int:
                out.add(float(min(max(round(p), math.ceil(phi_lo)), math.floor(phi_hi))))
            else:
                out.add(float(p))
        return sorted(f - p for p in out if phi_lo <= p <= phi_hi)

    def _edge_loss_upper_bound(self, edge, residual_range) -> float:
        return max(self._edge_loss(edge, residual_range[0]), self._edge_loss(edge, residual_range[1]))

    def _add_edge_loss_tangents(self, edge, x, t, breakpoints, name_prefix) -> int:
        f = self.G.edges[edge][self.flow_attr]
        count = 0
        for j, a in enumerate(sorted(set(breakpoints))):
            phi = f - a
            if f > 0 and phi <= 0:
                continue
            value = self.deviance(f, phi)
            slope = -2.0 if f <= 0 else 2.0 * a / phi    # d/dd of D(f, f - d)
            # t >= value + slope * (x - a)
            self.solver.add_constraint(t >= slope * x + (value - slope * a), name=f"{name_prefix}_tangent_{j}")
            count += 1
        return count

    # ------------------------------------------------------------------ optimizations
    def _get_edges_forced_by_objective_upper_bound(self) -> set:
        # Every non-ignored edge of positive flow is covered in every solution of finite objective value
        forced = {(u, v) for (u, v) in self.edge_indexes_basic if self.G[u][v][self.flow_attr] > 0}
        self.solve_statistics["objective_upper_bound_trusted_edges"] = len(forced)
        return forced

    def _objective_bound_edge_cost(self, edge, flow_value: float, explained_flow: float) -> float:
        return self.edge_error_scaling.get(edge, 1) * self.deviance(flow_value, explained_flow)

    def _objective_bound_uncovered_edge_cost(self, edge, flow_value: float) -> float:
        return math.inf if flow_value > 0 and self.edge_error_scaling.get(edge, 1) > 0 else 0.0

    def _given_weights_safety_instance(self):
        return "the given-weights safety (R_agg) is for the squared errors, not for the Poisson deviance"

    def get_lowerbound_k(self):
        """The width of the non-ignored edges of positive flow (every solution covers them; all of them with
        `cover_every_edge`), with the subpath constraints."""
        if self._lowerbound_k is not None:
            return self._lowerbound_k
        self._lowerbound_k = max(1, self.G.get_width(
            edges_to_ignore=set(self.edges_to_ignore) | set(self.additional_edges) |
            (set() if self.cover_every_edge else self.G.get_zero_flow_edges(self.flow_attr)),
            subpath_constraints=self.subpath_constraints if len(self.subpath_constraints) > 0 else None,
            subpath_constraints_coverage=self.subpath_constraints_coverage,
            subpath_constraints_coverage_length=self.subpath_constraints_coverage_length,
            subpath_constraints_used=self.subpath_constraints_used,
            subpath_constraints_used_length=self.subpath_constraints_used_length,
            length_attr=self.length_attr,
            solver_options=getattr(self, "solver_options", None),
            on_timeout="lower_bound",
        ))
        return self._lowerbound_k

    def _component_split_adapter(self):
        return kPoissonDevianceAdapter()


class kPoissonDevianceAdapter(componentsplit.kLeastSquaresAdapter):
    """The component split of kPoissonDeviance: as kLeastSquares, with an uncovered edge of positive flow costing infinity."""

    def model_class(self):
        return kPoissonDeviance

    def uncovered_cost(self, factor, flow_value):
        return math.inf if flow_value > 0 and factor > 0 else 0.0
