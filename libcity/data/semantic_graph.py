"""Train-only physical-period profiles and DTW semantic graphs, without pickle."""
from importlib.metadata import version

import numpy as np


def periodic_training_profile(history,clock,end,interval,period_steps=0):
    history=np.asarray(history,dtype=np.float64);clock=np.asarray(clock)
    if history.ndim!=2 or not all(history.shape) or clock.shape!=(len(history),) or clock.dtype.kind!='M' or np.isnat(clock).any():
        raise ValueError('Semantic profiles require [time,nodes] and a finite datetime clock')
    if type(end) is not int or not 0<end<=len(history) or type(interval) is not int or interval<1 or type(period_steps) is not int or period_steps<0:
        raise ValueError('Semantic profile training boundary, interval or period is invalid')
    if not period_steps:
        if 604800%interval: raise ValueError('Semantic weekly period requires an exact sampling interval divisor')
        period_steps=604800//interval
    observed=history[:end]
    if np.isinf(observed).any(): raise ValueError('Semantic training observations cannot contain infinities')
    steps=(clock[:end].astype('datetime64[ns]')-np.datetime64('1970-01-05','ns'))//np.timedelta64(interval,'s')
    phases=steps%period_steps;finite=np.isfinite(observed)
    total=np.zeros((period_steps,history.shape[1]),dtype=np.float64)
    counts=np.zeros(total.shape,dtype=np.int64)
    np.add.at(total,phases,np.where(finite,observed,0.));np.add.at(counts,phases,finite)
    if np.any(counts==0): raise ValueError('Semantic period has phases/nodes without finite training observations; supply enough history or an explicit shorter period')
    return (total/counts).T,counts.T


def exact_dtw(left,right):
    left=np.asarray(left,dtype=np.float64);right=np.asarray(right,dtype=np.float64)
    if left.ndim!=1 or right.ndim!=1 or not len(left) or not len(right) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Exact DTW requires nonempty finite one-dimensional sequences')
    previous_previous=np.full(len(left)+1,np.inf);previous_previous[0]=0.
    previous=np.full_like(previous_previous,np.inf)
    for diagonal in range(len(left)+len(right)-1):
        indices=np.arange(max(0,diagonal-len(right)+1),min(len(left),diagonal+1))
        current=np.full_like(previous,np.inf)
        values=np.minimum(np.minimum(previous[indices],previous[indices+1]),previous_previous[indices])
        current[indices+1]=np.abs(left[indices]-right[diagonal-indices])+values
        previous_previous,previous=previous,current
    return float(previous[-1])


def dtw_distance_matrix(profile,*,backend='fastdtw',radius=1):
    profile=np.asarray(profile,dtype=np.float64)
    if profile.ndim!=2 or not all(profile.shape) or not np.isfinite(profile).all():
        raise ValueError('Semantic DTW requires finite [nodes,period_steps] profiles')
    if type(radius) is not int or radius<1: raise ValueError('Semantic DTW requires a positive radius')
    if backend=='fastdtw':
        try:
            from fastdtw import fastdtw
        except ImportError as error:
            raise ImportError('Cold FastDTW preprocessing requires pip install -e ".[dtw]"; exact NumPy DTW is also available') from error
        def distance(left,right): return float(fastdtw(left[:,None],right[:,None],radius=radius,dist=1)[0])
        implementation='fastdtw '+version('fastdtw')+':'+fastdtw.__module__
    elif backend=='exact':
        distance=exact_dtw;implementation='exact_numpy_antidiagonal_v1'
    else: raise ValueError('Semantic DTW backend must be fastdtw or exact')
    matrix=np.zeros((len(profile),len(profile)),dtype=np.float64)
    for origin in range(len(profile)):
        for destination in range(origin+1,len(profile)):
            value=distance(profile[origin],profile[destination]);matrix[origin,destination]=matrix[destination,origin]=value
    if not np.isfinite(matrix).all() or np.any(matrix<0): raise ValueError('DTW produced a nonfinite or negative distance')
    return matrix,implementation


def dtw_semantic_graph(profile,*,backend='fastdtw',radius=1,threshold=.83):
    if not np.isfinite(threshold) or not 0<=threshold<1: raise ValueError('Semantic DTW threshold must be in [0,1)')
    matrix,implementation=dtw_distance_matrix(profile,backend=backend,radius=radius)
    scale=float(matrix.std())
    similarity=np.exp(-matrix/scale) if scale>0 else np.ones_like(matrix)
    weights=np.where(similarity>threshold,similarity,0.)
    return dict(distance=matrix,similarity=similarity,weights=weights,scale=scale,backend=implementation)


def line_distributions(weights,negative_power=.75):
    weights=np.asarray(weights,dtype=np.float64)
    if weights.ndim!=2 or not len(weights) or weights.shape[0]!=weights.shape[1] or not np.isfinite(weights).all() or np.any(weights<0):
        raise ValueError('LINE requires finite nonnegative square semantic weights')
    if not np.isfinite(negative_power) or negative_power<0: raise ValueError('LINE negative power must be finite and nonnegative')
    edges=np.stack(np.nonzero(weights>0));values=weights[edges[0],edges[1]]
    if not len(values): raise ValueError('LINE semantic graph has no positive edges')
    probabilities=values/values.sum()
    degrees=weights.sum(1)
    mass=np.power(degrees,negative_power);negative=mass/mass.sum()
    return edges,probabilities,negative
