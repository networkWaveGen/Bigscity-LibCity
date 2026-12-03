"""Daily DTW graph fitting before neural training, with independent caches."""
import json

import numpy as np
import torch

from libcity.data.semantic_graph import periodic_training_profile,dtw_distance_matrix
from libcity.data.stgode_bundle import gaussian_support
from libcity.data.timeline import boundaries
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.executor.train import train_loop
from libcity.model.traffic_flow_prediction.runtime_stgode import require_ode_backend


def fit_semantic_graph(dataset,end,interval,options):
    period=options['period_steps']
    if not period:
        if 86400%interval: raise ValueError('STGODE daily period requires sampling interval dividing a day')
        period=86400//interval
    profile,counts=periodic_training_profile(dataset.targets[...,options['channel']],dataset.clock,end,interval,period)
    distances,backend=dtw_distance_matrix(profile,backend=options['backend'],radius=options['radius'])
    graph,statistics=gaussian_support(distances,options['sigma'],options['threshold'],binary=True)
    diagnostics=dict(statistics,fit_steps=end,fit_end_exclusive=str(dataset.clock[end]),profile_shape=list(profile.shape),
        min_phase_observations=int(counts.min()),max_phase_observations=int(counts.max()),edges=int(np.count_nonzero(graph)))
    return dict(graph=graph,backend=np.asarray(backend),diagnostics=np.asarray(json.dumps(diagnostics,allow_nan=False)))


def initialize_semantic_graph(context):
    require_ode_backend()
    if context.model.semantic_ready.item(): report=dict(status='checkpoint',fitting_performed=False)
    else:
        data=context.config['data'];options=data['graph']['semantic'];meta=context.bundle.metadata;dataset=context.bundle.train.dataset
        end=int(boundaries(len(dataset.clock),data['split'],dataset.clock)[0])
        cache_data={**data,'features':{},'graph':dict(semantic=options,training_end=end)}
        arrays,cache=cached_preprocessing(context,cache_data,namespace='stgode-semantic-v1',fields=('graph','backend','diagnostics'),
            build=lambda:fit_semantic_graph(dataset,end,meta.info.get('time_intervals',300),options))
        with torch.no_grad():
            context.model.A_se_hat.copy_(torch.as_tensor(arrays['graph'],device=context.model.A_se_hat.device));context.model.semantic_ready.fill_(True)
        report=dict(status=cache['status'],cache=cache,backend=str(arrays['backend'].item()),parameters=dict(options),
            fitting_performed=cache['status']!='hit',**json.loads(str(arrays['diagnostics'].item())))
    preprocessing_report(context,'semantic_graph_preprocessing',report,filename='semantic-graph.json')
    return report


def train(context,*,until_epoch=None):
    initialize_semantic_graph(context)
    return train_loop(context,until_epoch=until_epoch)
