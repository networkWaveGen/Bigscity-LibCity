"""Train-only semantic graph initialization with checkpoint-owned binary supports."""
import json

import numpy as np
import torch

from libcity.data.semantic_graph import periodic_training_profile,dtw_semantic_graph
from libcity.data.timeline import boundaries
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.executor.train import train_loop


def fit_semantic_graph(dataset,end,interval,options):
    profile,counts=periodic_training_profile(dataset.targets[...,options['channel']],dataset.clock,end,interval,options['period_steps'])
    graph=dtw_semantic_graph(profile,backend=options['backend'],radius=options['radius'],threshold=options['threshold'])
    adjacency=graph['weights']>0
    report=dict(fit_steps=end,fit_end_exclusive=str(dataset.clock[end]),profile_shape=list(profile.shape),
        min_phase_observations=int(counts.min()),max_phase_observations=int(counts.max()),
        edges=int(adjacency.sum()),distance_scale=graph['scale'])
    return dict(graph=adjacency,backend=np.asarray(graph['backend']),diagnostics=np.asarray(json.dumps(report,allow_nan=False)))


def initialize_semantic_graph(context):
    if not context.model.choice[2]: report=dict(status='disabled',fitting_performed=False)
    elif context.model.semantic_ready.item(): report=dict(status='checkpoint',fitting_performed=False)
    else:
        data=context.config['data'];options=data['graph']['semantic'];meta=context.bundle.metadata;dataset=context.bundle.train.dataset
        end=int(boundaries(len(dataset.clock),data['split'],dataset.clock)[0])
        cache_data={**data,'features':{},'graph':dict(semantic=options,training_end=end)}
        arrays,cache=cached_preprocessing(context,cache_data,namespace='staggcn-semantic-v1',fields=('graph','backend','diagnostics'),
            build=lambda:fit_semantic_graph(dataset,end,meta.info.get('time_intervals',300),options))
        with torch.no_grad():
            context.model.semantic_graph.copy_(torch.as_tensor(arrays['graph'],device=context.model.semantic_graph.device));context.model.semantic_ready.fill_(True)
            context.model.refresh_graphs()
        report=dict(status=cache['status'],cache=cache,backend=str(arrays['backend'].item()),parameters=dict(options),
            fitting_performed=cache['status']!='hit',**json.loads(str(arrays['diagnostics'].item())))
    preprocessing_report(context,'semantic_graph_preprocessing',report,filename='semantic-graph.json')
    return report


def train(context,*,until_epoch=None):
    initialize_semantic_graph(context)
    return train_loop(context,until_epoch=until_epoch)
