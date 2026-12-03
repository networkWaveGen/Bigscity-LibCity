"""Fit the FOGS learned graph only for fresh training; persist it in model weights."""
import json

import numpy as np
import torch

from libcity.data.fogs_bundle import bind_baseline_profile
from libcity.data.fogs_graph import temporal_similarity,top_neighbours,learned_similarity,fused_adjacency,FOGSWalkCorpus
from libcity.data.walk_graph import walk_metadata_from_adjacency
from libcity.executor.gman_train import fit_spatial_vectors
from libcity.executor.preprocessing import cached_preprocessing,preprocessing_report
from libcity.executor.fogs_step import auxiliary_step
from libcity.executor.train import train_loop


def fit_graph(metadata,weekly,options,seed):
    temporal=top_neighbours(temporal_similarity(weekly[...,options['channel']]),options['temporal_neighbours'],directed=options['temporal_directed'])
    graph=walk_metadata_from_adjacency(metadata.adjacency,metadata.info['node_ids'],metadata.name)
    parameters=options['embedding']
    corpus=FOGSWalkCorpus(graph,temporal,retries=options['temporal_retries'],seed=seed,
        num_walks=parameters['num_walks'],walk_length=parameters['walk_length'],p=parameters['p'],q=parameters['q'])
    fitted=fit_spatial_vectors(graph,parameters,seed,corpus=corpus,label='FOGS')
    learned=learned_similarity(fitted['vectors'],options['learned_neighbours'],directed=options['learned_directed'])
    spatial=np.asarray(metadata.adjacency)>0;spatial=spatial|spatial.T
    fused=fused_adjacency(spatial,learned).astype(np.float32)
    diagnostics=dict(json.loads(str(fitted['diagnostics'].item())),temporal_edges=int(temporal.sum()),
        learned_edges=int(np.count_nonzero(learned)),spatial_edges=int(spatial.sum()),fused_edges=int(np.count_nonzero(fused)),
        weekly_profile_shape=list(weekly.shape))
    return dict(graph=fused,backend=fitted['backend'],diagnostics=np.asarray(json.dumps(diagnostics,allow_nan=False)))


def initialize_graph(context):
    if context.model.graph_ready.item(): report=dict(status='checkpoint',fitting_performed=False)
    else:
        data=context.config['data'];meta=context.bundle.metadata;dataset=context.bundle.train.dataset
        seed=context.config['runtime']['seed'];options=data['graph']
        cache_data={**data,'features':{},'graph':dict(parameters=options,seed=seed,training_end=context.bundle.split_summary['train_end'])}
        arrays,cache=cached_preprocessing(context,cache_data,namespace='fogs-temporal-node2vec-v1',
            fields=('graph','backend','diagnostics'),build=lambda:fit_graph(meta,dataset.weekly,options,seed))
        with torch.no_grad():
            context.model.local_graph.copy_(torch.as_tensor(arrays['graph'],device=context.model.local_graph.device))
            context.model.graph_ready.fill_(True)
        report=dict(status=cache['status'],cache=cache,backend='gensim',backend_version=str(arrays['backend'].item()),
            fitting_performed=cache['status']!='hit',parameters=dict(options),**json.loads(str(arrays['diagnostics'].item())))
    preprocessing_report(context,'fogs_graph_preprocessing',report)
    return report


def train(context,*,until_epoch=None):
    initialize_graph(context)
    bind_baseline_profile(context.model,(context.bundle.train,context.bundle.val,context.bundle.test))
    return train_loop(context,auxiliary_step(context.loss_fn),until_epoch=until_epoch)
