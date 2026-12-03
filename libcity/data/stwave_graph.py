"""Uncentered distance kernels, rank-threshold DTW graphs and STWave spectra."""
import math

import numpy as np

from libcity.data.multispans_graph import canonical_subspace,finite_graph,spectral_operator
from libcity.data.physical_periods import complete_period_profile


def distance_affinity(distance,threshold=0.):
    distance=np.asarray(distance,dtype=np.float64)
    if distance.ndim!=2 or not len(distance) or distance.shape[0]!=distance.shape[1] or np.isnan(distance).any() or np.any(distance<0):
        raise ValueError('STWave road distances must be nonnegative square values or infinity for missing edges')
    if type(threshold) not in (int,float) or not np.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('STWave distance threshold must be in [0,1]')
    present=np.isfinite(distance);values=distance[present];result=np.zeros_like(distance)
    peak=float(values.max()) if len(values) else 0.
    scaled=values/peak if peak else values
    deviation=float(scaled.std()) if len(values) else 0.
    if deviation:
        with np.errstate(over='ignore',under='ignore'):weights=np.exp(-np.square(scaled/deviation))
    else:
        # Limit as sigma -> 0: zero-distance links remain one, positive links zero.
        weights=(values==0).astype(np.float64)
    result[present]=np.where(weights>=threshold,weights,0.)
    return result,dict(kernel='uncentered_exp_minus_squared_distance_over_std',observed_pairs=len(values),
        reference_scale=peak,scaled_std=deviation,distance_std=peak*deviation,threshold=threshold)


def temporal_threshold_graph(distance):
    distance=np.asarray(distance,dtype=np.float64)
    if distance.ndim!=2 or not len(distance) or distance.shape[0]!=distance.shape[1] or not np.isfinite(distance).all() or np.any(distance<0) or not np.array_equal(distance,distance.T) or np.any(np.diag(distance)!=0):
        raise ValueError('STWave DTW distances must be finite nonnegative symmetric with zero diagonal')
    rank=min(int(len(distance)*math.log2(len(distance))),distance.size-1)
    threshold=float(np.partition(distance.ravel(),rank)[rank])
    graph=(distance<=threshold).astype(np.float64)
    return graph,dict(rank=rank,threshold=threshold,edges=int(np.count_nonzero(graph)),tie_policy='inclusive; diagonal and both directions count')


def periodic_profile(history,clock,end,interval,period_steps=0):
    history=np.asarray(history,dtype=np.float64)
    if history.ndim!=2:
        raise ValueError('STWave profiles require aligned [time,nodes] observations')
    mean,counts,report=complete_period_profile(history,clock,end,interval,period_steps)
    return mean.T,counts.T,report


def fit_temporal_graph(history,clock,end,interval,*,period_steps=0,backend='fastdtw',radius=6):
    from libcity.data.semantic_graph import dtw_distance_matrix
    profile,counts,report=periodic_profile(history,clock,end,interval,period_steps)
    distance,implementation=dtw_distance_matrix(profile,backend=backend,radius=radius)
    graph,selection=temporal_threshold_graph(distance)
    return dict(graph=graph,distance=distance,diagnostics=dict(report,**selection,backend=implementation))


def local_neighbors(adjacency):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    graph=finite_graph(adjacency);nodes=len(graph);count=int(math.log2(nodes))
    distances=dijkstra(csr_matrix(graph),directed=True)
    np.fill_diagonal(distances,np.inf)
    neighbors=np.repeat(np.arange(nodes)[:,None],count,axis=1)
    counts=[]
    for node in range(nodes):
        ordered=np.argsort(distances[node],kind='stable')
        selected=ordered[np.isfinite(distances[node,ordered])][:count]
        neighbors[node,:len(selected)]=selected
        counts.append(len(selected))
    return neighbors.astype(np.int64),dict(neighbors_per_node=count,reachable_selected=counts,
        self_padding=int(nodes*count-sum(counts)),cost='original_affinity_as_path_cost',order='distance_then_node_index')


def graph_spectrum(adjacency,width):
    graph=finite_graph(adjacency)
    if type(width) is not int or width<1:raise ValueError('STWave spectrum width must be a positive integer')
    operator,active=spectral_operator(graph)
    laplacian=np.zeros_like(graph);laplacian[np.ix_(active,active)]=operator
    values,vectors=np.linalg.eigh(laplacian)
    tolerance=np.finfo(np.float64).eps*len(graph)*32
    if values.min() < -tolerance or values.max()>2+tolerance:
        raise ValueError('STWave normalized Laplacian spectrum is outside [0,2]')
    values=np.clip(values,0.,2.)
    groups=[];start=0
    for end in range(1,len(values)+1):
        if end==len(values) or values[end]-values[start]>tolerance:
            groups.append((start,end));start=end
    selected_values,selected_vectors=[],[];remaining=min(width,len(graph))
    for start,end in reversed(groups):
        count=min(remaining,end-start)
        canonical=canonical_subspace(vectors[:,start:end],tolerance)
        selected_vectors.append(canonical[:,:count]);selected_values.append(np.full(count,float(values[start:end].mean())))
        remaining-=count
        if not remaining:break
    eigenvalues=np.zeros(width,dtype=np.float64);eigenvectors=np.zeros((len(graph),width),dtype=np.float64)
    used=min(width,len(graph));eigenvalues[:used]=np.concatenate(selected_values[::-1])
    eigenvectors[:,:used]=np.concatenate(selected_vectors[::-1],axis=1)
    residual=float(np.abs(laplacian@eigenvectors-eigenvectors*eigenvalues).max())
    orthogonal=float(np.abs(eigenvectors[:,:used].T@eigenvectors[:,:used]-np.eye(used)).max())
    return dict(eigenvalues=eigenvalues,eigenvectors=eigenvectors,diagnostics=dict(
        algorithm='largest_normalized_symmetric_laplacian_modes_v1',spectral_view='maximum_of_road_and_transpose',
        nodes=len(graph),width=width,effective_modes=used,padded_modes=width-used,
        max_eigen_residual=residual,max_orthogonality_error=orthogonal))
