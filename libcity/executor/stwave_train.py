"""Cached train-only STWave fitting and the public shared training lifecycle."""
import json

import numpy as np

from libcity.data.stwave_graph import fit_temporal_graph, local_neighbors, graph_spectrum
from libcity.data.timeline import boundaries
from libcity.data.wavelet_operators import build_wavelet_operators
from libcity.executor.preprocessing import cached_preprocessing, preprocessing_report
from libcity.executor.stwave_loss import ObjectiveGroups, training_step
from libcity.executor.train import train_loop


def diagnostic(arrays):
    return json.loads(str(arrays['diagnostics'].item()))


def encoded(values):
    return np.asarray(json.dumps(values, allow_nan=False))


def initialize_static(context):
    model, bundle, data = context.model, context.bundle, context.config['data']
    if model.static_ready.item():
        report = dict(status='checkpoint', fitting_performed=False)
    else:
        meta, dataset = bundle.metadata, bundle.train.dataset.windows
        options = data['graph']['temporal']
        interval = meta.info.get('time_intervals', 300)
        end = int(boundaries(len(dataset.clock), data['split'], dataset.clock)[0])
        fit_options = dict(options, interval_seconds=interval, training_end=end)

        def build_temporal():
            result = fit_temporal_graph(dataset.targets[..., options['channel']], dataset.clock, end, interval,
                period_steps=options['period_steps'], backend=options['backend'], radius=options['radius'])
            result['diagnostics']['fit_end_exclusive'] = str(dataset.clock[end])
            return dict(graph=result['graph'], distance=result['distance'], diagnostics=encoded(result['diagnostics']))

        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='stwave-temporal-v1', **fit_options)}
        temporal, cache = cached_preprocessing(context, cache_data, namespace='stwave-temporal-v1',
            fields=('graph', 'distance', 'diagnostics'),
            build=build_temporal)
        stages = dict(temporal=dict(cache=cache, **diagnostic(temporal)))
        graphs = dict(spatial=np.asarray(meta.adjacency), temporal=temporal['graph'])
        road = {key: value for key, value in data['graph'].items() if key != 'temporal'}

        def build_spectra():
            result, information = {}, {}
            for name, graph in graphs.items():
                modes = graph_spectrum(graph, model.width)
                result[name+'_values'], result[name+'_vectors'] = modes['eigenvalues'], modes['eigenvectors']
                information[name] = modes['diagnostics']
            result['neighbors'], information['neighbors'] = local_neighbors(graphs['spatial'])
            result['diagnostics'] = encoded(information)
            return result

        cache_data = {**data, 'features': {}, 'graph': dict(algorithm='stwave-spectral-v1', road=road,
                      temporal=fit_options, width=model.width)}
        fields = ('spatial_values', 'spatial_vectors', 'temporal_values', 'temporal_vectors', 'neighbors', 'diagnostics')
        spectra, cache = cached_preprocessing(context, cache_data, namespace='stwave-spectral-v1',
            fields=fields, build=build_spectra)
        stages['spectra'] = dict(cache=cache, **diagnostic(spectra))
        transforms = []
        for name, steps in (('history', model.steps), ('target', model.horizon)):
            def build_wavelet():
                result = build_wavelet_operators(steps, model.wave, model.level)
                result['diagnostics'] = encoded(result['diagnostics'])
                return result
            cache_data = {**data, 'features': {}, 'graph': dict(algorithm='stwave-wavelet-v1',
                          steps=steps, wave=model.wave, level=model.level)}
            arrays, cache = cached_preprocessing(context, cache_data, namespace='stwave-wavelet-v1',
               fields=('low', 'high', 'low_dependency', 'high_dependency', 'diagnostics'), build=build_wavelet)
            transforms.append(arrays)
            stages[name+'_wavelet'] = dict(cache=cache, **diagnostic(arrays))
        model.bind_static(spectra, *transforms)
        report = dict(status='prepared', fitting_performed=any(stage['cache']['status'] != 'hit' for stage in stages.values()), **stages)
    context.loss_fn.bind(model)
    preprocessing_report(context, 'stwave_preprocessing', report, filename='stwave-static.json')
    return report


def train(context, *, until_epoch=None):
    initialize_static(context)
    original = context.bundle.train
    context.bundle.train = ObjectiveGroups(original, context.loss_fn, context.config['training']['accumulation_steps'])
    try:
        return train_loop(context, training_step(context.loss_fn), until_epoch=until_epoch)
    finally:
        context.bundle.train = original
