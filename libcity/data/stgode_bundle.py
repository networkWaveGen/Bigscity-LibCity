"""Raw point windows and explicit Gaussian distance supports for STGODE."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from libcity.data.traffic_bundle import prepare_finite_traffic
from libcity.data.traffic_cache import prepare_arrays


def gaussian_support(distance,sigma,threshold,*,binary=False):
    distance=np.asarray(distance,dtype=np.float64)
    if distance.ndim!=2 or distance.shape[0]!=distance.shape[1] or not len(distance) or np.isnan(distance).any() or np.any(distance<0):
        raise ValueError('STGODE distances must be nonnegative square values or positive infinity for absent edges')
    if not np.isfinite(sigma) or sigma<=0 or not np.isfinite(threshold) or not 0<=threshold<1: raise ValueError('STGODE Gaussian sigma/threshold are invalid')
    finite=np.isfinite(distance);values=distance[finite];result=np.zeros_like(distance)
    mean,scale=(float(values.mean()),float(values.std())) if len(values) else (0.,0.)
    if not np.isfinite(mean) or not np.isfinite(scale): raise ValueError('STGODE distance statistics overflow')
    if len(values):
        with np.errstate(over='ignore'):
            affinity=np.exp(-np.square(((values-mean)/scale)/sigma)) if scale>0 else np.ones_like(values)
        result[finite]=(affinity>threshold) if binary else np.where(affinity>=threshold,affinity,0.)
    return result.astype(np.float32),dict(distance_mean=mean,distance_std=scale,observed_pairs=int(finite.sum()))


def spatial_support(folder,info,options,symmetric,self_loops):
    frame=pd.read_csv(folder/(info.get('rel_file',info['dataset'])+'.rel'))
    if not {'origin_id','destination_id'}<=set(frame): raise ValueError('STGODE road relations require origin_id/destination_id')
    column=options['weight_column'] or info.get('weight_col')
    if isinstance(column,(list,tuple)):
        if len(column)!=1: raise ValueError('STGODE requires one road distance column')
        column=column[0]
    if not column:
        candidates=[name for name in frame if name not in ('rel_id','type','origin_id','destination_id')]
        if len(candidates)>1: raise ValueError('STGODE multiple road properties require spatial.weight_column')
        column=candidates[0] if candidates else None
    if column is not None and column not in frame: raise ValueError('STGODE road distance column is missing')
    ids=info['node_ids'];mapping={value:index for index,value in enumerate(ids)};matrix=np.full((len(ids),len(ids)),np.inf)
    distances=pd.to_numeric(frame[column],errors='raise').to_numpy() if column else np.ones(len(frame))
    if not np.isfinite(distances).all() or np.any(distances<0): raise ValueError('STGODE road distances must be finite and nonnegative')
    for origin,destination,value in zip(frame['origin_id'],frame['destination_id'],distances):
        if origin not in mapping or destination not in mapping: raise ValueError('STGODE road relation has an unknown geo ID')
        i,j=mapping[origin],mapping[destination];matrix[i,j]=value
        if symmetric: matrix[j,i]=value
    graph,statistics=gaussian_support(matrix,options['sigma'],options['threshold'])
    if self_loops: np.fill_diagonal(graph,1.)
    return dict(graph=graph,diagnostics=np.asarray(json.dumps(dict(statistics,weight_column=column))))


def prepare_stgode(data,training,evaluation,seed,logger=None):
    plain={**data,'graph':dict(name='none',symmetric=False,self_loops=False)}
    bundle=prepare_finite_traffic(plain,training,evaluation,seed,logger);meta=bundle.metadata;options=data['graph']
    folder=Path(data['data_dir'])/data['dataset'];info={**meta.info,'dataset':data['dataset']}
    cache_data={**data,'features':{},'graph':dict(spatial=options['spatial'],symmetric=options['symmetric'],self_loops=options['self_loops'])}
    arrays,cache=prepare_arrays(cache_data,lambda:spatial_support(folder,info,options['spatial'],options['symmetric'],options['self_loops']),
        logger,namespace='stgode-spatial-v1',fields=('graph','diagnostics'))
    graph=arrays['graph'];edges=np.nonzero(graph)
    semantic=options['semantic']
    if semantic['channel']>=meta.output_dim: raise ValueError('STGODE semantic channel must select raw leading targets')
    descriptor=dict(spatial=dict(parameters=dict(options['spatial']),node_ids=list(meta.info['node_ids']),
        edges=np.stack(edges).tolist(),weights=graph[edges].tolist()),
        semantic=dict(semantic,period_kind='daily' if not semantic['period_steps'] else 'explicit',
            interval_seconds=meta.info.get('time_intervals',300),phase_anchor='UTC midnight'))
    bundle.metadata=replace(meta,adjacency=graph,input_layout={**meta.input_layout,'stgode_graphs':descriptor})
    bundle.split_summary['stgode_graphs']=descriptor
    bundle.split_summary['spatial_graph_preprocessing']=dict(cache=cache,**json.loads(str(arrays['diagnostics'].item())))
    return bundle
