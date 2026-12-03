"""Grid windows with explicit covariates and a training-only semantic transform."""
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd

from libcity.data.grid_traffic import prepare_grid


def prepare_dmvstnet(data,training,evaluation,seed,logger=None):
    plain={**data,'graph':dict(name='none',symmetric=False,self_loops=False)}
    bundle=prepare_grid(plain,training,evaluation,seed,logger);meta=bundle.metadata
    folder=Path(data['data_dir'])/data['dataset'];raw=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    raw={**raw,**raw.get('info',{})};features=data['features'];columns=[]
    if features['time_in_day']: columns.append('time_in_day')
    if features['day_in_week']: columns += ['day_of_week_'+str(index) for index in range(7)]
    if features['load_external']:
        names=raw.get('ext_col')
        if not names:
            path=folder/(raw.get('ext_file',data['dataset'])+'.ext')
            names=[name for name in pd.read_csv(path,nrows=0) if name not in ('ext_id','time')]
        columns += [names] if isinstance(names,str) else names
    if len(set(columns))!=len(columns): raise ValueError('DMVSTNet calendar/external column names must be distinct')
    options=data['graph'];interval=meta.info['time_intervals']
    if not options['period_steps'] and 604800%interval: raise ValueError('DMVSTNet weekly period requires sampling interval dividing one week')
    if options['channel']>=meta.feature_dim: raise ValueError('DMVSTNet semantic channel is outside observation columns')
    descriptor=dict(algorithm='train_period_dtw_line_v1',period_steps=options['period_steps'] or 604800//interval,
        phase_anchor='1970-01-05T00:00:00 UTC',channel=options['channel'],backend=options['backend'],radius=options['radius'],
        threshold=options['threshold'],line=dict(options['line']))
    bundle.metadata=replace(meta,input_layout={**meta.input_layout,
        'history_features':dict(kind='global_covariates',columns=columns),'semantic_embedding':descriptor})
    bundle.split_summary['semantic_embedding']=dict(descriptor,fitting='training_initializer_or_loaded_model_weights')
    return bundle
