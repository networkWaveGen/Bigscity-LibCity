"""Missing point history is imputed without changing targets, caches or CDE controls."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from libcity.config.runtime import load_config
from libcity.data import traffic_bundle
from libcity.model.runtime_registry import model_spec,resolve
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import atomic_fixture
from runtime_helpers import tiny_config

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')


def configuration(root,model='GRU',scaler='standard',name='run',epochs=1):
    config=tiny_config(root,name,epochs=epochs,batch_size=16,shuffle=True)
    params={'GRU':dict(hidden_size=4),'STGCN':dict(Ks=2,Kt=2,blocks=[[1,4,4],[4,4,4]]),
        'DCRNN':dict(rnn_units=4,num_rnn_layers=1,max_diffusion_step=1)}[model]
    config['model']=dict(name=model,params=params)
    config['data'].update(input_window=12 if model=='STGCN' else 4,scaler=dict(name=scaler))
    return config


def missing_data(root):
    folder=atomic_fixture(root/'raw',steps=70)
    path=folder/'Tiny.dyna';frame=pd.read_csv(path);frame.loc[0,'speed']=np.nan
    frame.to_csv(path,index=False)
    return folder


def prepare(config):
    config=load_config(config=config)
    return traffic_bundle.prepare_traffic(config['data'],config['training'],config['evaluation'],17)


@pytest.mark.parametrize('model,scaler',[(name,scaler) for name in ('GRU','STGCN','DCRNN') for scaler in ('none','standard')]+[('GRU','log')])
def test_first_missing_observation_with_finite_targets_trains_evaluates_and_resumes(tmp_path,model,scaler):
    missing_data(tmp_path)
    config=configuration(tmp_path,model,scaler)
    bundle=prepare(config);sample=bundle.train.dataset[0]
    assert torch.isfinite(sample['y_raw']).all()
    assert np.isnan(bundle.train.dataset.history[0,0,0])
    expected=float(bundle.scaler.transform(np.array(0.)))
    assert sample['X'][0,0,0].item()==pytest.approx(expected,rel=1e-6,abs=1e-6)
    full=run_experiment('train',config=configuration(tmp_path,model,scaler,'full',2))
    first=run_experiment('train',config=configuration(tmp_path,model,scaler,'first'))
    resumed=run_experiment('train',config=configuration(tmp_path,model,scaler,'resumed',2),resume=first.artifacts['last'])
    evaluated=run_experiment('evaluate',config=configuration(tmp_path,model,scaler,'evaluated',2),checkpoint=full.artifacts['best'])
    assert evaluated.metrics=={key:value for key,value in full.metrics.items() if key!='best_validation'}
    expected,actual=[torch.load(value.artifacts['last'],weights_only=True) for value in (full,resumed)]
    assert actual['train_state']==expected['train_state'] and actual['train_state']['optimizer_steps']>0
    for name,value in expected['model'].items():
        other=actual['model'][name]
        torch.testing.assert_close(other.to_dense() if other.is_sparse else other,value.to_dense() if value.is_sparse else value,rtol=0,atol=0)


def test_targets_extra_observations_and_train_only_statistics_are_not_imputed(tmp_path):
    folder=missing_data(tmp_path);path=folder/'Tiny.dyna';frame=pd.read_csv(path)
    frame['congestion']=np.arange(len(frame),dtype=float);frame.loc[0,'congestion']=np.nan;frame.loc[20,'speed']=np.nan
    frame.to_csv(path,index=False)
    meta=json.loads((folder/'config.json').read_text());meta['data_col']=['speed','congestion'];(folder/'config.json').write_text(json.dumps(meta))
    config=configuration(tmp_path);bundle=prepare(config)
    samples=[bundle.train.dataset[i] for i in range(len(bundle.train.dataset))]
    assert all(torch.isfinite(sample['X']).all() for sample in samples)
    assert any(torch.isnan(sample['y_raw']).any() and torch.isnan(sample['y']).any() for sample in samples)
    assert any((sample['y_raw']==0).any() for sample in samples)
    assert bundle.train.dataset[0]['X'][0,0,1]==0
    end=int(bundle.split_summary['intervals']['val']['target_index_start'])
    positions=frame.groupby('entity_id',sort=False).cumcount()
    expected=np.nanmean(frame.loc[positions<end,'speed'])
    assert bundle.scaler.mean==pytest.approx(expected)
    first={key:value.clone() for key,value in bundle.train.dataset[0].items()}
    frame.loc[positions>=end,'speed']=1e8;frame.to_csv(path,index=False)
    changed=prepare(config)
    assert changed.scaler.mean==bundle.scaler.mean
    for name,value in first.items():torch.testing.assert_close(changed.train.dataset[0][name],value,equal_nan=True)


def test_warm_raw_cache_keeps_nan_and_reuses_identical_finite_window(tmp_path,monkeypatch):
    missing_data(tmp_path);config=configuration(tmp_path);config['data']['cache']=True
    first=prepare(config);expected=deepcopy(first.train.dataset[0])
    assert torch.isfinite(expected['X']).all()
    monkeypatch.setattr(traffic_bundle,'_read_atomic',lambda *_a,**_k:pytest.fail('Warm cache reread source observations'))
    second=prepare(config)
    assert second.split_summary['cache']['status']=='hit' and np.isnan(second.train.dataset.history[0,0,0])
    assert np.isnan(second.train.dataset.targets[0,0,0])
    for key,value in expected.items():torch.testing.assert_close(second.train.dataset[0][key],value,equal_nan=True)


@pytest.mark.parametrize('value',[float('inf'),float('-inf')])
def test_infinite_history_is_rejected_instead_of_becoming_a_large_number(tmp_path,value):
    folder=missing_data(tmp_path);path=folder/'Tiny.dyna';frame=pd.read_csv(path);frame.loc[0,'speed']=value;frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='infinities'):
        prepare(configuration(tmp_path)).train.dataset[0]


def test_stgncde_native_missing_controls_are_preserved_by_registered_adapter(tmp_path):
    missing_data(tmp_path)
    config=load_config(config=dict(model=dict(name='STGNCDE'),data=dict(dataset='Tiny',data_dir=str(tmp_path/'raw'),
        cache_dir=str(tmp_path/'cache'),input_window=5,output_window=2,scaler=dict(name='none'))))
    spec=model_spec('STGNCDE');adapter=resolve(spec.prepare_data) if spec.prepare_data else traffic_bundle.prepare_traffic
    bundle=adapter(config['data'],config['training'],config['evaluation'],17)
    assert torch.isnan(bundle.train.dataset[0]['X'][0,0,0])
    assert 'input_missing_observations' not in bundle.metadata.input_layout
