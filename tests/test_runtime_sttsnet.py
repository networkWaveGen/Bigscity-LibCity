"""Original grid network references, physical histories and runtime lifecycle."""
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from libcity.data.bundle import DatasetMetadata
from libcity.executor.components import build_scheduler
from libcity.model.traffic_flow_prediction.runtime_sttsnet import STTSNet, PatchTokens
from libcity.testing.fixtures import grid_fixture
from runtime_helpers import make_context

pytestmark = pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL = dict(patch_size=[1, 3], pre_conv=True, conv_channels=4, close_dim=8, trend_dim=12,
             close_head=2, trend_head=3, close_depth=2, trend_depth=2, close_mlp_dim=16, trend_mlp_dim=24)


def metadata(rows=2, columns=3, features=2, outputs=2, close=2, trend=1):
    positions = np.random.default_rng(17).permutation(rows*columns)
    return DatasetMetadata('GridTiny', rows*columns, features, outputs, input_layout=dict(
        kind='grid_cpt', grid_shape=[rows, columns], grid_order=positions.argsort(), node_positions=positions,
        historical_external_dim=0, future_external_dim=0,
        sampling=dict(closeness=close, period=0, trend=trend)))


def configuration(root, name='run'):
    return dict(model=dict(name='STTSNet', params=deepcopy(SMALL)),
        data=dict(dataset='GridTiny', data_dir=str(root/'raw'), cache_dir=str(root/'cache'),
            output_window=3, sampling=dict(closeness=2, trend=1)),
        training=dict(epochs=3, batch_size=15, accumulation_steps=2),
        evaluation=dict(batch_size=19),
        runtime=dict(device='cpu', seed=17, output_dir=str(root/'runs'), exp_id=name))


def same(left, right):
    if isinstance(left, torch.Tensor): torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left: same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True): same(a, b)
    else: assert left == right


def old_name(name):
    name = name.replace('close_transformer.', 'closeness_transformer.')
    name = name.replace('pre_close_conv.', 'pre_close_conv.0.').replace('pre_trend_conv.', 'pre_trend_conv.0.')
    return name.replace('close_shortcut.', 'Rc_Xc.ilayer.').replace('trend_shortcut.', 'Rc_Xt.ilayer.')


@pytest.mark.parametrize('case', ['default', 'conv', 'mean', 'single_head', 'unequal_heads', 'eval'])
def test_original_complete_network_all_gradients_and_batchnorm(case, monkeypatch):
    legacy = importlib.import_module('libcity.model.traffic_flow_prediction.STTSNet')
    params = dict(SMALL, pre_conv=case=='conv', drop_prob=0., seq_pool=case!='mean', shortcut=case!='single_head')
    rows, columns, close, trend = 2, 3, 2, 1
    if case=='default':
        preset=Path(__file__).resolve().parents[1]/'libcity/config/runtime/models/sttsnet.json'
        params=json.loads(preset.read_text())['model']['params'];params['drop_prob']=0.
        rows, columns, close, trend = 16, 8, 10, 4
    if case=='single_head': params.update(close_head=1, trend_head=1)
    native = STTSNet(metadata(rows, columns, close=close, trend=trend), 12, 1, **params).double()
    # Fix exactly the old trend-head typo; all other reference mathematics is unchanged.
    original_vit = legacy.ViT
    def corrected_vit(**kwargs):
        kwargs['dim_head'] = kwargs['dim']//kwargs['heads']
        return original_vit(**kwargs)
    monkeypatch.setattr(legacy, 'ViT', corrected_vit)
    config = dict(params, map_height=rows, map_width=columns, nb_flow=2, close_channels=2*close, trend_channels=2*trend)
    old = legacy.STTSNet(config, {}).double()
    copied = {}
    for name, value in native.state_dict().items():
        if name in ('grid_order', 'node_positions'): continue
        key = old_name(name)
        if name.endswith('pos_embedding'): value = torch.cat((value, torch.zeros_like(value[:, :1])), dim=1)
        copied[key] = value
    old.load_state_dict(copied, strict=True)
    if case=='eval': native.eval(); old.eval()
    values = torch.randn(2, close+trend, rows*columns, 2, dtype=torch.float64, requires_grad=True)
    reference = values.detach().clone().requires_grad_(True)
    actual = native(dict(X=values))
    grid = reference[:, :, native.grid_order].reshape(2, close+trend, rows, columns, 2).permute(0,4,1,2,3)
    expected = old(grid[:, :, :close], grid[:, :, close:]).permute(0,2,3,1).reshape(2,1,rows*columns,2)[:, :, native.node_positions]
    torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)
    actual.square().mean().backward(); expected.square().mean().backward()
    torch.testing.assert_close(values.grad, reference.grad, rtol=3e-8, atol=3e-9)
    original_parameters = dict(old.named_parameters())
    for name, value in native.named_parameters():
        assert value.grad is not None, name
        expected_grad = original_parameters[old_name(name)].grad
        if name.endswith('pos_embedding'):
            assert torch.count_nonzero(expected_grad[:, -1])==0
            expected_grad = expected_grad[:, :-1]
        torch.testing.assert_close(value.grad, expected_grad, rtol=3e-8, atol=3e-9)
    for name, value in native.named_buffers():
        if name not in ('grid_order','node_positions'):
            torch.testing.assert_close(value, old.state_dict()[old_name(name)], rtol=1e-12, atol=1e-12)


def test_patch_order_matches_independent_cell_channel_enumeration():
    source = torch.arange(2*3*4*6).reshape(2,3,4,6)
    expected = torch.tensor([[[source[b,c,row+dr,column+dc] for dr in range(2) for dc in range(3) for c in range(3)]
        for row in range(0,4,2) for column in range(0,6,3)] for b in range(2)])
    torch.testing.assert_close(PatchTokens((2,3))(source), expected, rtol=0, atol=0)


@pytest.mark.parametrize('pool', [True, False])
def test_independent_scaled_sequence_pool_or_mean(pool):
    from libcity.model.traffic_flow_prediction.runtime_sttsnet import GridTransformer
    model = GridTransformer((2,3),(1,1),2,4,8,1,2,16,0.,pool).double()
    source = torch.randn(2,2,2,3,dtype=torch.float64)
    hidden = model.transformer(model.to_patch_embedding(source)+model.pos_embedding)
    if pool:
        logits = model.attention_pool(hidden)/math.sqrt(8)
        weights = logits.exp()/logits.exp().sum(dim=1,keepdim=True)
        pooled = torch.stack([sum(weights[b,i]*hidden[b,i] for i in range(6)) for b in range(2)])
    else: pooled = sum(hidden[:, i] for i in range(6))/6
    torch.testing.assert_close(model(source), model.mlp_head(pooled), rtol=1e-12, atol=1e-12)


def test_multiple_targets_horizons_feature_major_shortcut_and_eval_relu():
    meta = metadata(features=3, outputs=2, close=2, trend=2)
    model = STTSNet(meta,12,3,**dict(SMALL,pre_conv=False,drop_prob=0.)).double()
    with torch.no_grad():
        for branch in (model.close_transformer,model.trend_transformer):
            branch.mlp_head[1].weight.zero_(); branch.mlp_head[1].bias.zero_()
        model.close_shortcut.weights.fill_(2.); model.trend_shortcut.weights.fill_(-3.)
    source = torch.randn(2,4,6,3,dtype=torch.float64,requires_grad=True)
    expected = (2*source[:, :2, :, :2].sum(1)-3*source[:, 2:, :, :2].sum(1))[:, None].expand(-1,3,-1,-1)
    torch.testing.assert_close(model(dict(X=source,y=torch.full((1,),float('nan')))),expected,rtol=1e-12,atol=1e-12)
    model(dict(X=source)).sum().backward()
    assert torch.count_nonzero(source.grad[...,2])==0
    model.eval()
    torch.testing.assert_close(model(dict(X=source)),expected.relu(),rtol=1e-12,atol=1e-12)


def test_label_free_batch_independent_deterministic_float64_and_live_extra_observations():
    model = STTSNet(metadata(features=3),12,3,**SMALL).double().eval()
    source = torch.randn(3,3,6,3,dtype=torch.float64,requires_grad=True)
    expected = model(dict(X=source))
    for index in range(3): torch.testing.assert_close(expected[index:index+1],model(dict(X=source[index:index+1])),rtol=1e-10,atol=1e-10)
    same(expected,model(dict(X=source,y=torch.tensor(float('nan')),y_raw=torch.ones(999))))
    expected.sum().backward(); assert torch.count_nonzero(source.grad[...,2])>0
    assert expected.shape==(3,3,6,2) and expected.dtype==torch.float64


def test_physical_default_histories_train_only_scaler_ids_and_disjoint_targets(tmp_path):
    grid_fixture(tmp_path/'raw',steps=1200)
    cfg=configuration(tmp_path);cfg['data']['sampling']={};cfg['data']['output_window']=2
    context=make_context(cfg)
    try:
        bundle=context.bundle;dataset=bundle.train.dataset;start=dataset.target_starts[0]
        assert dataset.offsets.tolist()==list(range(-1,-11,-1))+[-168,-336,-504,-672]
        assert start==672 and bundle.split_summary['scaler_fit_end_exclusive'].startswith('2024-01-31')
        sample=dataset[0];expected=dataset.arrays['history'][start+dataset.offsets].copy()
        expected[...,:2]=bundle.scaler.transform(expected[...,:2])
        np.testing.assert_allclose(sample['X'].numpy(),expected,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(sample['y_raw'],dataset.arrays['history'][start:start+2,:,:2],rtol=1e-6,atol=1e-6)
        train_values=dataset.arrays['history'][:720,:,:2]
        assert bundle.scaler.min==train_values.min() and bundle.scaler.max==train_values.max()
        targets=[set(int(start)+step for start in loader.dataset.target_starts for step in range(2)) for loader in (bundle.train,bundle.val,bundle.test)]
        assert all(not targets[i]&targets[j] for i in range(3) for j in range(i+1,3))
        geo=pd.read_csv(tmp_path/'raw/GridTiny/GridTiny.geo')
        positions=geo['row_id'].to_numpy()*3+geo['column_id'].to_numpy()
        np.testing.assert_array_equal(bundle.metadata.input_layout['node_positions'],positions)
        assert bundle.metadata.input_layout['sampling']['closeness']==10
        assert bundle.metadata.input_layout['sampling']['trend']==4
        assert context.model(next(iter(bundle.train))).shape[1:]==(2,6,2)
    finally: context.tracker.close()


def test_future_changes_do_not_change_training_scaler_or_samples_and_cache_reuses(tmp_path,monkeypatch):
    folder=grid_fixture(tmp_path/'raw',steps=360);cfg=configuration(tmp_path)
    context=make_context(cfg)
    try:
        source=context.bundle.train.dataset[0]['X'].clone();minimum=context.bundle.scaler.min;maximum=context.bundle.scaler.max
    finally: context.tracker.close()
    path=folder/'GridTiny.grid';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    frame.loc[frame['time']>=times[216],['value_0','value_1']]=1e6;frame.to_csv(path,index=False)
    cfg['runtime']['exp_id']='future';cfg['data']['cache']=False;second=make_context(cfg)
    try:
        same(source,second.bundle.train.dataset[0]['X'])
        assert second.bundle.scaler.min==minimum and second.bundle.scaler.max==maximum
        assert second.bundle.split_summary['cache']['status']=='disabled'
    finally: second.tracker.close()
    def denied(*args,**kwargs): raise AssertionError('Warm raw cache read CSV rows')
    original=pd.read_csv
    def headers_only(*args,**kwargs):
        if str(args[0]).endswith('.grid') and kwargs.get('nrows')!=0: return denied()
        return original(*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',headers_only)
    cfg['runtime']['exp_id']='warm';cfg['data']['output_window']=1;cfg['data']['cache']=True
    third=make_context(cfg)
    try: assert third.bundle.split_summary['cache']['status']=='hit'
    finally: third.tracker.close()


def test_normalized_mse_includes_raw_zero_excludes_nan_preserves_double_and_raw_metrics(tmp_path):
    grid_fixture(tmp_path/'raw',steps=360);context=make_context(configuration(tmp_path))
    try:
        loss=context.loss_fn
        raw=torch.tensor([[[[0.,float('nan')],[4.,8.]]]],dtype=torch.float64)
        target=context.bundle.scaler.transform(raw);prediction=(torch.nan_to_num(target)+.125).requires_grad_(True)
        result=loss(prediction,target,raw)
        assert result.weight==3 and result.loss.dtype==torch.float64
        torch.testing.assert_close(result.loss,torch.tensor(.125**2,dtype=torch.float64),rtol=1e-12,atol=1e-12)
        result.loss.backward();assert prediction.grad[0,0,0,0]!=0 and prediction.grad[0,0,0,1]==0
        restored,truth=loss.raw(prediction.detach(),target,raw)
        torch.testing.assert_close(truth,raw,rtol=0,atol=0,equal_nan=True)
        assert restored[0,0,0,0].item()!=pytest.approx(.125)
        empty=loss(torch.full_like(raw,float('nan'),requires_grad=True),torch.full_like(raw,float('nan')),torch.full_like(raw,float('nan')))
        assert empty.weight==0 and empty.loss==0;empty.loss.backward()
    finally: context.tracker.close()


@pytest.mark.parametrize('explicit', [True,False])
def test_original_cosine_factor_curve_parameter_groups_and_resume_horizon(tmp_path,explicit):
    model=nn.Sequential(nn.Linear(2,2),nn.Linear(2,1))
    optimizer=torch.optim.Adam([{'params':model[0].parameters(),'lr':.005},{'params':model[1].parameters(),'lr':.002}])
    options=dict(name='cosine_factor',interval='epoch',final_factor=.01)
    if explicit: options['T_max']=8
    schedule=build_scheduler(optimizer,options,epochs=8,steps_per_epoch=1)
    for epoch in range(9):
        factor=((1+math.cos(epoch*math.pi/8))/2)*.99+.01
        assert [group['lr'] for group in optimizer.param_groups]==pytest.approx([.005*factor,.002*factor])
        optimizer.step();schedule.step('epoch')


def test_nondivisible_actual_grid_has_explicit_error():
    with pytest.raises(ValueError,match='divisible by patch_size'): STTSNet(metadata(),12,1)


def test_subhour_weekly_history_uses_actual_minutes(tmp_path):
    folder=grid_fixture(tmp_path/'raw',steps=720)
    path=folder/'GridTiny.grid';frame=pd.read_csv(path);times=pd.to_datetime(frame['time'],utc=True)
    frame['time']=(times.min()+(times-times.min())/2).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    frame.to_csv(path,index=False)
    path=folder/'config.json';info=json.loads(path.read_text());info['time_intervals']=1800;path.write_text(json.dumps(info))
    context=make_context(configuration(tmp_path))
    try:
        dataset=context.bundle.train.dataset
        assert dataset.offsets.tolist()==[-1,-2,-336]
        assert np.diff(dataset.arrays['clock']).min()==np.timedelta64(30,'m')
        assert dataset.arrays['clock'][337]-dataset.arrays['clock'][1]==np.timedelta64(7,'D')
        assert len(dataset.target_starts)>0
    finally: context.tracker.close()


def test_native_cold_import_has_no_einops_or_other_optional_backend():
    script='''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('einops','torchtext','dgl','ray','optuna','fastdtw'): raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
from libcity.model.traffic_flow_prediction.runtime_sttsnet import STTSNet
from libcity.model.runtime_registry import model_spec,resolve
assert resolve(model_spec('STTSNet').factory) is STTSNet
from libcity.data.bundle import DatasetMetadata
import torch
meta=DatasetMetadata('tiny',1,2,2,input_layout=dict(kind='grid_cpt',grid_shape=[1,1],
    grid_order=[0],node_positions=[0],historical_external_dim=0,future_external_dim=0,
    sampling=dict(closeness=1,period=0,trend=1)))
model=STTSNet(meta,12,2,patch_size=1,pre_conv=True,conv_channels=2,
    close_dim=4,trend_dim=6,close_head=2,trend_head=3,close_mlp_dim=8,trend_mlp_dim=12)
value=model(dict(X=torch.ones(1,2,1,2)))
assert value.shape==(1,2,1,2)
value.sum().backward()
'''
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
