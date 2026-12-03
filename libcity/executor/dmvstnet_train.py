"""Fit semantic vectors before fresh training; inference/resume own their buffers."""
import json

import numpy as np
import torch

from libcity.data.semantic_graph import periodic_training_profile,dtw_semantic_graph
from libcity.data.timeline import boundaries
from libcity.executor.line_pretraining import fit_line_embeddings
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.executor.train import train_loop


def fit_semantic_vectors(arrays,end,interval,options,seed):
    profile,counts=periodic_training_profile(arrays['history'][...,options['channel']],arrays['clock'],end,interval,options['period_steps'])
    graph=dtw_semantic_graph(profile,backend=options['backend'],radius=options['radius'],threshold=options['threshold'])
    vectors,line=fit_line_embeddings(graph['weights'],seed=seed,**options['line'])
    diagnostics=dict(seed=seed,fit_steps=end,fit_end_exclusive=str(arrays['clock'][end]),profile_shape=list(profile.shape),
        min_phase_observations=int(counts.min()),max_phase_observations=int(counts.max()),
        positive_edges=int(np.count_nonzero(graph['weights'])),distance_scale=graph['scale'],line=line)
    return dict(vectors=vectors,backend=np.asarray(graph['backend']),diagnostics=np.asarray(json.dumps(diagnostics,allow_nan=False)))


def initialize_semantic_embedding(context):
    if context.model.semantic_ready.item(): report=dict(status='checkpoint',fitting_performed=False)
    else:
        data=context.config['data'];options=data['graph'];seed=context.config['runtime']['seed'];meta=context.bundle.metadata
        arrays=context.bundle.train.dataset.arrays;end=int(boundaries(len(arrays['clock']),data['split'],arrays['clock'])[0])

        cache_data={**data,'features':{},'graph':{**options,'training_end':end,'seed':seed}}
        values,cache=cached_preprocessing(context,cache_data,namespace='dmvstnet-semantic-v1',
            fields=('vectors','backend','diagnostics'),build=lambda:fit_semantic_vectors(arrays,end,meta.info['time_intervals'],options,seed))
        with torch.no_grad():
            context.model.semantic_embedding.copy_(torch.as_tensor(values['vectors'],device=context.model.semantic_embedding.device))
            context.model.semantic_ready.fill_(True)
        report=dict(status=cache['status'],cache=cache,backend=str(values['backend'].item()),parameters=dict(options),
            fitting_performed=cache['status']!='hit',**json.loads(str(values['diagnostics'].item())))
    preprocessing_report(context,'semantic_embedding_preprocessing',report,filename='semantic-embedding.json')
    return report


def train(context,*,until_epoch=None):
    initialize_semantic_embedding(context)
    return train_loop(context,until_epoch=until_epoch)
