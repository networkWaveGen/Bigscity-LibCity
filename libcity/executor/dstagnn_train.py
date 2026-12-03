"""Fit exact transport graphs only for uncached fresh DSTAGNN training."""
import json

import numpy as np

from libcity.data.dstagnn_graph import transport_graph
from libcity.data.timeline import boundaries
from libcity.executor.preprocessing import cached_preprocessing, preprocessing_report
from libcity.executor.train import train_loop


def initialize_transport_graph(context):
    if context.model.graph_ready.item():
        report = dict(status='checkpoint', fitting_performed=False)
    else:
        data, meta = context.config['data'], context.bundle.metadata
        options, dataset = data['graph']['transport'], context.bundle.train.dataset
        end = int(boundaries(len(dataset.clock), data['split'], dataset.clock)[0])
        interval = meta.info.get('time_intervals', 300)
        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='dstagnn-transport-v1',
                      transport=dict(options), training_end=end, interval_seconds=interval)}
        count, nodes = int(meta.num_nodes*options['sparsity']), meta.num_nodes

        def build():
            result = transport_graph(dataset.targets[..., options['channel']], dataset.clock, end, interval,
                period_steps=options['period_steps'], sparsity=options['sparsity'],
                constraint_budget=options['constraint_budget'])
            result['diagnostics']['fit_end_exclusive'] = str(dataset.clock[end])
            return dict(adjacency=result['adjacency'], relevance=result['relevance'],
                        diagnostics=np.asarray(json.dumps(result['diagnostics'], allow_nan=False)))


        arrays, cache = cached_preprocessing(context, cache_data, namespace='dstagnn-transport-v1',
            fields=('adjacency', 'relevance', 'diagnostics'), build=build)
        context.model.bind_graphs(arrays['adjacency'], arrays['relevance'])
        report = dict(status=cache['status'], cache=cache, fitting_performed=cache['status'] != 'hit',
                      parameters=dict(options), **json.loads(str(arrays['diagnostics'].item())))
    preprocessing_report(context, 'transport_graph_preprocessing', report, filename='transport-graph.json')
    return report


def train(context, *, until_epoch=None):
    initialize_transport_graph(context)
    return train_loop(context, until_epoch=until_epoch)
