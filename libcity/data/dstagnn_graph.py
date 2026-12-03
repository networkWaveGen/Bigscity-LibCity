"""Exact train-period transport graphs and finite matrix Chebyshev supports."""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from libcity.data.physical_periods import complete_period_indices


@dataclass(frozen=True)
class DayMeasure:
    weights: np.ndarray
    directions: np.ndarray
    finite_periods: int
    zero_periods: int


def day_measure(values):
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=2 or not all(values.shape) or np.isinf(values).any():
        raise ValueError('DSTAGNN daily vectors must be nonempty [period,phase] without infinities')
    observed=values[np.isfinite(values).all(axis=1)]
    finite=len(observed)
    if not finite: raise ValueError('DSTAGNN node has no complete finite training period')
    peak=np.abs(observed).max(axis=1);positive=peak>0
    zero=int(np.count_nonzero(~positive));observed=observed[positive];peak=peak[positive]
    if not len(observed): return DayMeasure(np.empty(0),np.empty((0,values.shape[1])),finite,zero)
    scaled=observed/peak[:,None];length=np.sqrt(np.square(scaled).sum(axis=1))
    directions=scaled/length[:,None]
    # Common scaling cancels from probabilities; never square large/small raw values.
    relative=(peak/peak.max())*length;represented=relative>0
    relative=relative[represented];directions=directions[represented]
    weights=relative/relative.sum()
    return DayMeasure(weights,directions,finite,zero)


class TransportConstraints:
    """Reuse sparse marginal constraints under an explicit nonzero-entry budget."""
    def __init__(self,budget=1_000_000):
        if type(budget) is not int or budget<0: raise ValueError('Transport constraint budget must be nonnegative')
        self.budget,self.used,self.peak=budget,0,0
        self.cache=OrderedDict();self.builds,self.hits,self.solves=0,0,0

    def get(self,rows,columns):
        if type(rows) is not int or type(columns) is not int or min(rows,columns)<1:
            raise ValueError('Transport dimensions must be positive integers')
        key=(rows,columns)
        if key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);return self.cache[key]
        from scipy.sparse import coo_matrix
        variables=np.arange(rows*columns)
        row_indices=np.repeat(np.arange(rows),columns)
        column_indices=rows+np.tile(np.arange(columns),rows)
        keep=column_indices<rows+columns-1
        matrix=coo_matrix((np.ones(len(variables)+int(keep.sum())),
            (np.r_[row_indices,column_indices[keep]],np.r_[variables,variables[keep]])),
            shape=(rows+columns-1,rows*columns)).tocsr()
        self.builds+=1
        if matrix.nnz<=self.budget:
            while self.cache and self.used+matrix.nnz>self.budget:
                _,old=self.cache.popitem(last=False);self.used-=old.nnz
            self.cache[key]=matrix;self.used+=matrix.nnz;self.peak=max(self.peak,self.used)
        return matrix


def balanced_transport(p,q,cost,constraints=None):
    p=np.asarray(p,dtype=np.float64);q=np.asarray(q,dtype=np.float64);cost=np.asarray(cost,dtype=np.float64)
    if (p.ndim!=1 or q.ndim!=1 or not len(p) or not len(q) or cost.shape!=(len(p),len(q)) or
            not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(cost).all() or
            np.any(p<0) or np.any(q<0) or np.any(cost<0) or np.any(cost>2)):
        raise ValueError('DSTAGNN transport needs finite probabilities and costs in [0,2]')
    if not np.isclose(p.sum(),1.,rtol=0,atol=1e-12) or not np.isclose(q.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('DSTAGNN transport marginals must each sum to one')
    p=p/p.sum();q=q/q.sum()
    left,right=p>0,q>0;p=p[left];q=q[right];cost=cost[np.ix_(left,right)]
    if np.all(cost==cost[0,0]): return float(cost[0,0])
    if len(p)==1: return float(cost[0]@q)
    if len(q)==1: return float(p@cost[:,0])
    from scipy.optimize import linprog
    constraints=constraints if constraints is not None else TransportConstraints()
    matrix=constraints.get(len(p),len(q));constraints.solves+=1
    result=linprog(cost.ravel(),A_eq=matrix,b_eq=np.r_[p,q[:-1]],bounds=(0,None),method='highs')
    if not result.success or result.fun is None or not np.isfinite(result.fun):
        raise ValueError(f'DSTAGNN transport LP failed: {result.status}: {result.message}')
    plan=np.asarray(result.x).reshape(cost.shape)
    if (not np.isfinite(plan).all() or np.any(plan < -1e-6) or
            not np.allclose(plan.sum(axis=1),p,rtol=0,atol=1e-6) or
            not np.allclose(plan.sum(axis=0),q,rtol=0,atol=1e-6) or
            not np.isclose(np.sum(plan*cost),result.fun,rtol=1e-7,atol=1e-7) or not -1e-6<=result.fun<=2+1e-6):
        raise ValueError('DSTAGNN transport solver returned an invalid coupling')
    return float(np.clip(result.fun,0.,2.))


def transport_distance(left,right,constraints=None):
    if not len(left.weights) and not len(right.weights): return 0.
    if not len(left.weights) or not len(right.weights): return 1.
    cost=1-np.clip(left.directions@right.directions.T,-1.,1.)
    return balanced_transport(left.weights,right.weights,cost,constraints)


def transport_graph(history,clock,end,interval,*,period_steps=0,sparsity=.01,constraint_budget=1_000_000):
    history=np.asarray(history,dtype=np.float64)
    if history.ndim!=2 or not all(history.shape) or len(history)!=len(clock):
        raise ValueError('DSTAGNN graph requires aligned [time,node] observations')
    if type(sparsity) not in (int,float) or not np.isfinite(sparsity) or not 0<=sparsity<=1:
        raise ValueError('DSTAGNN sparsity must be in [0,1]')
    indices,report=complete_period_indices(clock,end,interval,period_steps)
    measures=[]
    for node in range(history.shape[1]):
        try: measures.append(day_measure(history[indices,node]))
        except ValueError as error: raise ValueError(f'DSTAGNN node {node}: {error}') from error
    nodes=history.shape[1];similarity=np.zeros((nodes,nodes),dtype=np.float64)
    constraints=TransportConstraints(constraint_budget)
    for left in range(nodes):
        for right in range(left+1,nodes):
            distance=transport_distance(measures[left],measures[right],constraints)
            similarity[left,right]=similarity[right,left]=1-distance
    count=int(nodes*sparsity)
    selected=np.zeros((nodes,nodes),dtype=bool)
    # Preserve floor(N*sparsity), self-distance one and the original row selection.
    order=np.argsort(1-similarity,axis=1,kind='stable')[:,:count]
    selected[np.arange(nodes)[:,None],order]=True
    prior=similarity+np.eye(nodes);column_mean=prior.mean(axis=0)
    # Only the sign survives the original R>0 binarization. This also defines
    # its zero-column-mean limit without introducing inf or nan.
    positive=prior*np.where(column_mean<0,-1.,1.)[None,:]>0
    relevance=(selected|np.eye(nodes,dtype=bool))&positive
    report.update(nodes=nodes,selected_per_row=count,adjacency_edges=int(selected.sum()),relevance_edges=int(relevance.sum()),
        finite_periods=[measure.finite_periods for measure in measures],
        positive_mass_periods=[len(measure.weights) for measure in measures],zero_periods=[measure.zero_periods for measure in measures],
        transport_pairs=nodes*(nodes-1)//2,lp_solves=constraints.solves,constraint_builds=constraints.builds,
        constraint_cache_hits=constraints.hits,constraint_cache_peak_nnz=constraints.peak,
        relevance='LibCity binary positive normalized relevance',backend='exact cosine transport; scipy.optimize.linprog highs when nontrivial')
    return dict(adjacency=selected.astype(np.float32),relevance=relevance.astype(np.float32),similarity=similarity,diagnostics=report)


def scaled_laplacian(adjacency):
    graph=np.array(adjacency,dtype=np.float64,copy=True)
    if graph.ndim!=2 or not len(graph) or graph.shape[0]!=graph.shape[1] or not np.isfinite(graph).all() or np.any(graph<0):
        raise ValueError('DSTAGNN spectral graph must be finite nonnegative and square')
    np.fill_diagonal(graph,0.)  # Self weights cancel algebraically from D-A.
    scale=graph.max();identity=np.eye(len(graph))
    if scale==0: return -identity
    graph/=scale;laplacian=np.diag(graph.sum(axis=1))-graph
    eigenvalues=np.linalg.eigvalsh(laplacian) if np.array_equal(graph,graph.T) else np.linalg.eigvals(laplacian).real
    largest=float(eigenvalues.max())
    if not np.isfinite(largest) or largest<=0: raise ValueError('DSTAGNN Laplacian has no positive finite spectral scale')
    return 2*(laplacian/largest)-identity


def chebyshev_basis(adjacency,order):
    if type(order) is not int or order<1: raise ValueError('DSTAGNN Chebyshev order must be positive')
    scaled=scaled_laplacian(adjacency);values=[np.eye(len(scaled))]
    if order>1: values.append(scaled)
    for index in range(2,order): values.append(2*(scaled@values[-1])-values[-2])
    result=np.stack(values)
    if not np.isfinite(result).all(): raise ValueError('DSTAGNN Chebyshev recurrence overflowed')
    return result
