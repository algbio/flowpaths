"""Opt-in reusable root-PFC-LP prices for positive-weight path safety.

For any |theta_g|<=c_g, L1 error is at least sum_g theta_g(Phi_g-f_g).
Minimizing this expression per layer with target avoidance is therefore a lower
bound on every solution avoiding the target in all positive-weight paths. One
root LP supplies prices for all queries; no avoidance LP/ILP is solved here.
Zero-weight and empty layers contribute zero, including when their structural
path contains the target. Domains are outer domains of the existing labeled
model; no new symmetry representative is chosen after model construction.
"""
import math
import time
import networkx as nx
from flowpaths.utils import timebudget
from flowpaths.utils.safetypropagation import Reach


def _index(variable):
    return int(variable.index)


def root_prices(model, seconds):
    """Solve a copy of the fully constructed root LP, preserving the MIP."""
    if any(cost<0 or not math.isfinite(cost) or not math.isfinite(flow)
           for groups in model._edge_error_groups_of_model_edge.values() for _,flow,cost,_ in groups):
        return None,'unsupported L1 coefficients or observations'
    wrapper = model.solver
    wrapper._apply_pending_bound_updates()
    if wrapper.external_solver == 'highs':
        import highspy
        source = wrapper.solver
        lp = source.getLp()
        root = highspy.Highs()
        for key, value in {'output_flag':False, 'threads':1, 'random_seed':0, 'time_limit':seconds,
                           'primal_feasibility_tolerance':1e-6, 'dual_feasibility_tolerance':1e-6,
                           'solve_relaxation':True}.items():
            root.setOptionValue(key,value)
        root.passModel(lp)
        root.run()
        if root.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return None, 'root LP not optimal'
        names, duals = list(lp.row_names_), list(root.getSolution().row_dual)
        def coefficient(row,column):
            status,columns,values=source.getRowEntries(row)
            return next((float(value) for col,value in zip(columns,values) if col==column),0.0)
        lowers, uppers = list(lp.col_lower_), list(lp.col_upper_)
        objective = root.getObjectiveValue()
        row_lowers,row_uppers=list(lp.row_lower_),list(lp.row_upper_)
        costs=list(lp.col_cost_)
        matrix=lp.a_matrix_
        starts,indices,values=list(matrix.start_),list(matrix.index_),list(matrix.value_)
        # Preserve either compressed orientation without a SciPy dependency.
        if matrix.format_==highspy.MatrixFormat.kColwise:
            columns=[list(zip(indices[starts[j]:starts[j+1]],values[starts[j]:starts[j+1]])) for j in range(len(costs))]
        else:
            assert matrix.format_==highspy.MatrixFormat.kRowwise
            columns=[[] for _ in costs]
            for row in range(len(duals)):
                for p in range(starts[row],starts[row+1]):
                    columns[indices[p]].append((row,values[p]))
        offset=lp.offset_
    elif wrapper.external_solver == 'gurobi':
        import gurobipy as gp
        source = wrapper.solver
        source.update()
        root = source.relax()
        root.Params.OutputFlag = 0
        root.Params.Threads = 1
        root.Params.Seed = 0
        root.Params.TimeLimit = seconds
        root.Params.FeasibilityTol = 1e-6
        root.Params.OptimalityTol = 1e-6
        root.optimize()
        if root.Status != gp.GRB.OPTIMAL:
            root.dispose()
            return None, 'root LP not optimal'
        names = root.getAttr('ConstrName',root.getConstrs())
        duals = root.getAttr('Pi',root.getConstrs())
        lowers = root.getAttr('LB',root.getVars())
        uppers = root.getAttr('UB',root.getVars())
        objective = root.ObjVal
        source_rows,source_columns=source.getConstrs(),source.getVars()
        row_lowers=[c.RHS if c.Sense in ('>','=') else -float('inf') for c in source_rows]
        row_uppers=[c.RHS if c.Sense in ('<','=') else float('inf') for c in source_rows]
        costs=[v.Obj for v in source_columns]
        columns=[]
        for variable in source_columns:
            column=source.getCol(variable)
            columns.append([(column.getConstr(j).index,column.getCoeff(j)) for j in range(column.size())])
        offset=source.ObjCon
        def coefficient(row,column):
            return source.getCoeff(source_rows[row],source_columns[column])
        assert [v.VarName for v in root.getVars()] == [v.VarName for v in source.getVars()]
        root.dispose()
    else:
        return None, 'unsupported solver'
    by_name = {}
    duplicate = set()
    for row,(name, dual) in enumerate(zip(names,duals)):
        if name in by_name:
            duplicate.add(name)
        by_name[name] = (row,dual)
    theta, base, scale = {}, 0.0, 1.0
    given = getattr(model,'solution_weights_superset',None)
    grouped = model._edge_error_groups_of_model_edge
    for edge, groups in grouped.items():
        u,v = edge
        for j, (_,flow,cost,representative) in enumerate(groups):
            if given is None:
                suffix = '' if j==0 else f'_{j}'
                a = f'9aa_u={u}_v={v}_i={model.k-1}{suffix}'
                b = f'9ab_u={u}_v={v}_i={model.k-1}{suffix}'
            else:
                suffix = '' if representative==edge else f'_{representative[0]}_{representative[1]}'
                a,b = f'9aa_u={u}_v={v}{suffix}',f'9ab_u={u}_v={v}{suffix}'
            if a not in by_name or b not in by_name or a in duplicate or b in duplicate:
                return None, 'missing or ambiguous error rows'
            ia,da=by_name[a]
            ib,db=by_name[b]
            error_column=_index(model.edge_errors_vars[representative])
            ca,cb=coefficient(ia,error_column),coefficient(ib,error_column)
            if abs(abs(ca)-1)>1e-9 or abs(abs(cb)-1)>1e-9:
                return None,'unexpected error-row normalization'
            # HiGHS can normalize the same overloaded inequality as a lower
            # row, while Gurobi keeps an upper row. Recover the actual sign.
            price = max(-cost,min(cost,-da*ca+db*cb))
            if not math.isfinite(price):
                return None, 'nonfinite price'
            theta[edge] = theta.get(edge,0.0)+price
            base -= price*flow
            scale += abs(price*flow)
    bounds = []
    for i in range(model.k):
        if given is not None:
            lo=hi=float(given[i])
        else:
            index = _index(model.path_weights_vars[i])
            lo,hi=lowers[index],uppers[index]
        if not (0 <= lo <= hi < 1e90) or not math.isfinite(hi):
            return None, 'unsupported full weight domain'
        bounds.append((lo,hi))
    # Retain the full dual as a second, stronger affine minorant. Enforcing
    # signs against actual row bounds makes this valid for any row prices,
    # including numerical duals which are not exactly LP-dual-feasible.
    signed=[]
    constant=float(offset)
    for y,lo,hi in zip(duals,row_lowers,row_uppers):
        if y>0 and lo<=-1e90 or y<0 and hi>=1e90:
            y=0.0
        signed.append(y)
        if y:
            constant+=y*(lo if y>0 else hi)
    residual=[c-math.fsum(signed[row]*value for row,value in col) for c,col in zip(costs,columns)]
    residual_scale=1+abs(constant)+math.fsum(abs(r)*max(abs(lo),abs(hi))
                 for r,lo,hi in zip(residual,lowers,uppers) if r)
    if not all(math.isfinite(value) for value in [base,scale,constant,residual_scale]+residual):
        return None,'nonfinite dual minorant'
    return {'theta':theta,'base':base,'scale':scale,'bounds':bounds,
            'lowers':lowers,'uppers':uppers,'root_objective':objective,
            'affine_constant':constant,'residual':residual,'residual_scale':residual_scale},None


def shortest_avoiding(G, allowed, prices, target=None, order=None):
    """DAG shortest path; a contiguous DAG target has at most two states/node.

    A positive prefix state can occur only at its unique endpoint. Target edges
    never repeat, so a mismatch falls back to its first edge or to state zero.
    """
    order = order if order is not None else list(nx.topological_sort(G))
    word = tuple(target or ())
    positions = {edge:i for i,edge in enumerate(word)}
    distance={G.source:{0:0.0}}
    for u in order:
        current=distance.get(u,{})
        for v in G.successors(u):
            edge=(u,v)
            if edge not in allowed:
                continue
            destination=distance.setdefault(v,{})
            pos=positions.get(edge,-1)
            for state,cost in current.items():
                nxt = (1 if pos==0 else state+1 if pos>=0 and pos==state else 0) if word else 0
                if word and nxt==len(word):
                    continue
                value=cost+prices.get(edge,0.0)
                if value < destination.get(nxt,float('inf')):
                    destination[nxt]=value
    return min(distance.get(G.sink,{}).values(),default=float('inf'))


class DualPathOracle:
    """Fixed prices, full labeled-layer domains, reusable target certificates."""
    def __init__(self,model,prices):
        self.model,self.data=model,prices
        self.G=model.G_model
        self.order=list(nx.topological_sort(self.G))
        self.reach=Reach(self.G)
        self.layers=[]
        self.base_distances=[]
        for i,(lo,hi) in enumerate(prices['bounds']):
            required,allowed=0,self.reach.full
            for e in self.reach.edges:
                var=model.edge_vars[e[0],e[1],i]
                index=_index(var)
                if prices['uppers'][index] < 0.5 or (*e,i) in model.edges_set_to_zero:
                    allowed &= ~self.reach.bit(e)
                if prices['lowers'][index] > 0.5 or (*e,i) in model.edges_set_to_one:
                    required |= self.reach.bit(e)
            allowed &= self.reach.comparable(required)
            edges=set(self.reach.sorted_edges(allowed))
            empty=bool(model.allow_empty_paths and not required)
            self.layers.append((edges,lo,hi,empty,required))
            self.base_distances.append(shortest_avoiding(self.G,edges,prices['theta'],order=self.order))

    @staticmethod
    def _weighted_minimum(distance,lo,hi,empty):
        # A zero-weight nonempty path and an allowed empty layer can contain the
        # target structurally without being a positive-weight witness.
        if math.isinf(distance):
            return 0.0 if lo==0 or empty else float('inf')
        result=min(lo*distance,hi*distance)
        return min(0.0,result) if lo==0 or empty else result

    def bound(self,target):
        total=self.data['base']
        for edges,lo,hi,empty,_ in self.layers:
            distance=shortest_avoiding(self.G,edges,self.data['theta'],target,self.order)
            total+=self._weighted_minimum(distance,lo,hi,empty)
        return total

    def compatible_layers(self,target):
        result=[]
        mask=self.reach.mask(target)
        for i,(allowed,lo,hi,empty,required) in enumerate(self.layers):
            if hi<=0 or not set(target)<=allowed:
                continue
            cone=self.reach.comparable(required|mask)
            edges={e for e in allowed if self.reach.bit(e)&cone}
            if math.isfinite(shortest_avoiding(self.G,edges,{},order=self.order)):
                result.append(i)
        return result


class FullDualPathOracle(DualPathOracle):
    """All row prices, with original x/w/product identities restored per layer.

    F(z) >= gamma + r.z for every row-feasible z. Non-block variables are
    minimized over their original column bounds. Layer blocks restore x to a
    path and the declared products pi=w*x. Each fixed-weight endpoint reduces
    to a DAG shortest path with edge prices r_x+w*r_pi. The minimum over paths
    and w in [L,H] is attained at L or H. At w=0, target avoidance is waived.
    """
    def __init__(self,model,prices):
        super().__init__(model,prices)
        residual=prices['residual']
        used=set()
        self.blocks=[]
        products=getattr(model,'_core_weight_products',{})
        given=getattr(model,'solution_weights_superset',None)
        for i,(allowed,lo,hi,empty,required) in enumerate(self.layers):
            linear,weighted={},{}
            for edge in self.reach.edges:
                j=_index(model.edge_vars[(*edge,i)])
                assert j not in used
                used.add(j)
                linear[edge]=residual[j]
                product=products.get((*edge,i))
                if product is not None:
                    j=_index(product)
                    assert j not in used
                    used.add(j)
                    weighted[edge]=residual[j]
            weight_cost=0.0
            if given is None:
                j=_index(model.path_weights_vars[i])
                assert j not in used
                used.add(j)
                weight_cost=residual[j]
            self.blocks.append((linear,weighted,weight_cost))
        self.constant=prices['affine_constant']+math.fsum(
            min(r*prices['lowers'][j],r*prices['uppers'][j])
            for j,r in enumerate(residual) if j not in used and r)

    def bound(self,target):
        total=self.constant
        for (allowed,lo,hi,empty,required),(linear,weighted,wcost) in zip(self.layers,self.blocks):
            values=[]
            for w in {lo,hi}:
                costs={e:linear.get(e,0)+w*weighted.get(e,0) for e in allowed}
                distance=shortest_avoiding(self.G,allowed,costs,target if w>0 else None,self.order)
                values.append(w*wcost+distance)
                if empty:
                    values.append(w*wcost)
            total+=min(values)
        return total

    def ceiling(self):
        """Q-independent feasible choices upper-bound each priced minimum.

        These are feasible in the layer outer domain for every Q: a zero-weight
        structural path (including Q), or an allowed empty path. This ceiling
        bounds the certificate, not the original avoidance objective.
        """
        total=self.constant
        for (allowed,lo,hi,empty,required),(linear,weighted,wcost) in zip(self.layers,self.blocks):
            values=[]
            if lo==0:
                values.append(shortest_avoiding(self.G,allowed,linear,order=self.order))
            if empty:
                values.append(min(lo*wcost,hi*wcost))
            total+=min(values,default=float('inf'))
        return total


def candidates(model,maximum):
    if maximum<=0:
        return []
    explicit=model.optimization_options.get('dual_safety_candidates',None)
    if explicit is not None:
        return [tuple(map(tuple,q)) for q in explicit][:maximum]
    solution=getattr(model,'_objective_bound_heuristic_solution',None)
    weights=getattr(model,'_objective_bound_heuristic_weights',None)
    if solution is None or weights is None:
        return []
    from flowpaths.utils.givenweightssafety import model_path_nodes
    known=[set(q) for q in getattr(model,'safe_lists',[]) or []]
    found=[]
    seen=set()
    # Round-robin by length and incumbent path to avoid spending every query on
    # the first path. All candidates come from the same pre-search incumbent.
    paths=[]
    for walk,w in zip(solution[1],weights):
        if w<=0:
            continue
        nodes=model_path_nodes(model,walk)
        p=tuple(e for e in zip(nodes[:-1],nodes[1:]) if e[0]!=model.G_model.source and e[1]!=model.G_model.sink)
        if p:
            paths.append(p)
    for size in (None,8,4,2):
        for p in paths:
            length=len(p) if size is None else min(size,len(p))
            for start in range(len(p)-length+1):
                q=p[start:start+length]
                if len(q)<2 or q in seen or any(set(q)<=s for s in known):
                    continue
                seen.add(q)
                found.append(q)
                if len(found)>=maximum:
                    return found
    return found


def before_solve(model):
    optimization_options=getattr(model,'optimization_options',{})
    if not optimization_options.get('optimize_with_reusable_dual_safety',False) or getattr(model,'_reusable_dual_done',False):
        return
    model._reusable_dual_done=True
    stats=model.solve_statistics
    if type(model).__name__!='kLeastAbsErrors' or getattr(model,'annotated_mode',False):
        stats['dual_safety_status']='skipped: unsupported model'
        return
    if not getattr(model,'optimize_with_product_flow_conservation',False) or model.additional_edges_lambda<0:
        stats['dual_safety_status']='skipped: PFC required or negative extra-edge penalty'
        return
    start=time.perf_counter()
    seconds=min(float(optimization_options.get('dual_safety_time_limit',2.0)),timebudget.remaining(model))
    targets=candidates(model,int(optimization_options.get('dual_safety_max_candidates',100)))
    U=stats.get('objective_upper_bound')
    if U is None:
        U=getattr(model,'objective_upper_bound',None)
    if seconds<=0 or U is None or not targets:
        stats['dual_safety_status']='skipped: no budget, cutoff or candidates'
        return
    deadline=start+seconds
    data,reason=root_prices(model,max(1e-3,min(seconds*.6,timebudget.remaining(model))))
    stats['dual_safety_lp_time']=time.perf_counter()-start
    if data is None:
        stats['dual_safety_status']='skipped: '+reason
        stats['dual_safety_time']=time.perf_counter()-start
        return
    oracle=DualPathOracle(model,data)
    full_oracle=FullDualPathOracle(model,data)
    model._reusable_dual_oracle=oracle
    model._reusable_full_dual_oracle=full_oracle
    model._reusable_dual_queries=[]
    stats.update(dual_safety_root_objective=data['root_objective'],dual_safety_cutoff=U,
                 dual_safety_candidates=len(targets),dual_safety_checked=0,dual_safety_certified=0,
                 dual_safety_added_ones=0,dual_safety_safe_length=0)
    apply=bool(optimization_options.get('dual_safety_apply',True))
    scale=data['scale']+sum(hi*sum(abs(data['theta'].get(e,0)) for e in edges)
                            for edges,lo,hi,empty,req in oracle.layers)
    margin=1e-6*max(1.0,abs(U),scale,data['residual_scale'])
    # Exact obstruction: a zero/empty option in every priced layer makes each
    # target contribution <=0. Thus no target bound can exceed this ceiling.
    error_blocked=all(lo==0 or empty for edges,lo,hi,empty,req in oracle.layers) and data['base']<=U+margin
    stats['dual_safety_error_price_blocked']=error_blocked
    stats['dual_safety_ceiling']=data['base'] if error_blocked else None
    full_ceiling=full_oracle.ceiling()
    stats['dual_safety_full_ceiling']=full_ceiling
    if error_blocked and full_ceiling<=U+margin:
        stats.update(dual_safety_status='blocked by zero/empty layer options',
                     dual_safety_analytic_skip=len(targets),dual_safety_time=time.perf_counter()-start)
        stats['dual_safety_pricing_time']=stats['dual_safety_time']-stats['dual_safety_lp_time']
        return
    for q in targets:
        if time.perf_counter()>=deadline:
            break
        if not q or any(q[i][1]!=q[i+1][0] for i in range(len(q)-1)) or any(not oracle.G.has_edge(*e) for e in q):
            continue
        error_bound=-float('inf') if error_blocked else oracle.bound(q)
        full_bound=full_oracle.bound(q)
        bound=max(error_bound,full_bound)
        certified=bound>U+margin
        model._reusable_dual_queries.append({'pattern':q,'bound':bound,'full_bound':full_bound,
            'error_bound':error_bound,'cutoff':U,'margin':margin,'certified':certified})
        stats['dual_safety_checked']+=1
        if not certified:
            continue
        layers=oracle.compatible_layers(q)
        if not layers:
            # The cutoff might be infeasible; do not manufacture a certificate
            # with no realizable positive-layer witness.
            continue
        stats['dual_safety_certified']+=1
        stats['dual_safety_safe_length']+=len(q)
        if not apply:
            continue
        if len(layers)==1:
            i=layers[0]
            for u,v in q:
                if (u,v,i) not in model.edges_set_to_one:
                    model.solver.add_constraint(model.edge_vars[u,v,i]==1,name=f'dual_safe_{stats["dual_safety_checked"]}_{u}_{v}_{i}')
                    model.edges_set_to_one[u,v,i]=True
                    stats['dual_safety_added_ones']+=1
        else:
            witness=model.solver.add_variables(layers,name_prefix=f'dual_witness_{stats["dual_safety_checked"]}_',var_type='binary')
            model.solver.add_constraint(model.solver.quicksum(witness.values())>=1)
            for i in layers:
                for u,v in q:
                    model.solver.add_constraint(model.edge_vars[u,v,i]>=witness[i])
    stats['dual_safety_status']='applied' if apply else 'measured'
    stats['dual_safety_time']=time.perf_counter()-start
    stats['dual_safety_pricing_time']=stats['dual_safety_time']-stats['dual_safety_lp_time']
    stats['edge_variables=1']=stats.get('edge_variables=1',0)+stats['dual_safety_added_ones']
    if stats['dual_safety_certified'] and apply:
        stats['optimizations_applied'].add('optimize_with_reusable_dual_safety')
