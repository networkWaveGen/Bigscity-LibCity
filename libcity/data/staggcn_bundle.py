"""Finite point windows with road identity and deferred train-only DTW fitting."""
from dataclasses import replace

import numpy as np

from libcity.data.traffic_bundle import prepare_finite_traffic


def prepare_staggcn(data,training,evaluation,seed,logger=None):
    plain={**data,'graph':{key:value for key,value in data['graph'].items() if key!='semantic'}}
    bundle=prepare_finite_traffic(plain,training,evaluation,seed,logger);meta=bundle.metadata
    descriptor=dict(road=None,semantic=None)
    if data['graph']['name']=='binary':
        road=np.asarray(meta.adjacency,dtype=bool).copy();np.fill_diagonal(road,True)
        descriptor['road']=dict(node_ids=list(meta.info['node_ids']),edges=np.stack(np.nonzero(road)).tolist())
    options=data['graph']['semantic'];interval=meta.info.get('time_intervals',300)
    if options['channel']>=meta.output_dim: raise ValueError('STAGGCN semantic channel must select raw leading target observations')
    descriptor['semantic']=dict(algorithm='train_period_dtw_binary_v1',**options,interval_seconds=interval,
        phase_anchor='1970-01-05T00:00:00 UTC')
    bundle.metadata=replace(meta,input_layout={**meta.input_layout,'staggcn_graphs':descriptor})
    bundle.split_summary['staggcn_graphs']=dict(descriptor,semantic_fitting='training_initializer_or_loaded_model_graph_if_enabled')
    return bundle
