"""Four-frame references, raw trend objectives, fitted priors and lifecycle."""
from copy import deepcopy
import importlib

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.data.fogs_graph import fused_adjacency
from libcity.data.fogs_bundle import bind_baseline_profile
from libcity.executor.fogs_train import initialize_graph
from libcity.executor.fogs_step import auxiliary_step
from libcity.model.traffic_flow_prediction.runtime_fogs import FOGS,GraphOperation
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import fogs_fixture,atomic_fixture
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL=dict(hidden_dims=[[4,4,4],[4,4,4],[4,4,4]],first_layer_embedding_size=4,out_layer_dim=6)
EMBEDDING=dict(dimensions=4,num_walks=3,walk_length=8,window_size=3,epochs=2,workers=1,subsample=0.)


@pytest.fixture(autouse=True,scope='module')
def cpu_threads():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def metadata(nodes=3,features=2,outputs=1,mode='trend',slots=24):
    spatial=np.eye(nodes);learned=np.zeros((nodes,nodes))
    for node in range(nodes-1): spatial[node,node+1]=spatial[node+1,node]=1.;learned[node,node+1]=.75
    return DatasetMetadata('Tiny',nodes,features,outputs,adjacency=spatial,
        static_data=dict(local_graph=fused_adjacency(spatial,learned),baseline_profile=np.ones((nodes,slots,outputs))),
        input_layout=dict(kind='window',fogs=dict(target_mode=mode,slots_per_day=slots)))


def configuration(root,name='run',mode='trend',bias=False):
    return dict(model=dict(name='FOGS',params={**deepcopy(SMALL),'trend_embedding':bias}),
        data=dict(dataset='FogsTiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),input_window=12,output_window=3,
            target_mode=mode,graph=dict(temporal_neighbours=1,learned_neighbours=1,embedding=dict(EMBEDDING))),
        training=dict(epochs=3,batch_size=7,accumulation_steps=2,scheduler=dict(milestones=[1,2])),
        evaluation=dict(batch_size=4),runtime=dict(device='cpu',seed=17,output_dir=str(root/'runs'),exp_id=name))


def same(left,right):
    if isinstance(left,torch.Tensor): torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left: same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True): same(a,b)
    else: assert left==right


@pytest.mark.parametrize('case',['default','small','relu','no_mask','no_positions'])
def test_original_full_latent_network_all_gradients_with_corrected_conv2d(case):
    legacy=importlib.import_module('libcity.model.traffic_flow_prediction.FOGS')
    parameters={} if case=='default' else dict(SMALL)
    if case=='relu': parameters['activation']='relu'
    if case=='no_mask': parameters['use_mask']=False
    if case=='no_positions': parameters.update(temporal_emb=False,spatial_emb=False)
    meta=metadata();native=FOGS(meta,12,3,**parameters).double()
    # Use substantial controlled weights so the original tiny initializer cannot
    # make a wrong deep gradient look correct only because it is almost zero.
    with torch.no_grad():
        for name,value in native.named_parameters():
            if name=='mask': value.fill_(1.)
            elif value.ndim>1: value.normal_(0.,.08)
            else: value.uniform_(-.2,.2)
    old=legacy.FOGS(dict(parameters,input_window=12,output_window=3,strides=4,device='cpu'),
        dict(num_nodes=3,feature_dim=2,adj_mx=native.local_graph.detach().clone())).double()
    for layer in old.STSGCLS:
        for name in ('dilation_conv_1','dilation_conv_2'):
            setattr(layer,name,nn.Conv2d(layer.in_dim,layer.in_dim,(1,2),dilation=(1,3)).double())
    old.load_state_dict({name:value for name,value in native.state_dict().items() if name not in ('local_graph','graph_ready','baseline_profile')},strict=True)
    source=torch.randn(2,12,3,2,dtype=torch.float64,requires_grad=True)
    other=source.detach().clone().requires_grad_(True)
    actual=native.latent_prediction(source);expected=old(other).unsqueeze(-1)
    torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-11)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(source.grad,other.grad,rtol=1e-7,atol=1e-13)
    for name,value in native.named_parameters():
        assert value.grad is not None,name
        torch.testing.assert_close(value.grad,dict(old.named_parameters())[name].grad,rtol=1e-7,atol=1e-12)
    assert [name for name,_ in native.named_buffers()]==['baseline_profile','local_graph','graph_ready']


@pytest.mark.parametrize('activation',['GLU','relu'])
def test_graph_operation_independent_directed_neighbor_sum_and_gradients(activation):
    operation=GraphOperation(2,3,activation).double()
    source=torch.randn(8,2,2,dtype=torch.float64,requires_grad=True)
    graph=torch.randn(8,8,dtype=torch.float64,requires_grad=True)
    expected=torch.stack([sum(graph[row,column]*source[column] for column in range(8)) for row in range(8)])
    expected=F.linear(expected,operation.FC.weight,operation.FC.bias)
    if activation=='GLU': expected=expected[...,:3]*expected[...,3:].sigmoid()
    else: expected=expected.relu()
    actual=operation(source,graph)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    for left,right in zip(torch.autograd.grad(actual.square().sum(),(source,graph,*operation.parameters()),retain_graph=True),
                          torch.autograd.grad(expected.square().sum(),(source,graph,*operation.parameters())),strict=True):
        torch.testing.assert_close(left,right,rtol=1e-10,atol=1e-10)


@pytest.mark.parametrize('nodes,history,horizon',[(3,10,5),(1,4,1)])
def test_different_block_widths_multiple_outputs_batch_one_float64_and_no_labels(nodes,history,horizon):
    widths=[[3,3],[5,5],[2,2]] if history==10 else [[3,3]]
    model=FOGS(metadata(nodes,features=3,outputs=2),history,horizon,hidden_dims=widths,
        first_layer_embedding_size=4,out_layer_dim=5,trend_embedding=True).double()
    source=torch.randn(2,history,nodes,3,dtype=torch.float64,requires_grad=True)
    inputs=dict(X=source,history_features=torch.rand(2,nodes,2,dtype=torch.float64)+2,
        future_features=torch.arange(horizon).remainder(24).reshape(1,horizon,1).expand(2,-1,-1))
    prediction=model(inputs)
    assert prediction.shape==(2,horizon,nodes,2) and prediction.dtype==torch.float64
    same(prediction,model({**inputs,'y':torch.tensor(float('nan')),'y_raw':torch.ones(777)}))
    for index in range(2):
        one={name:value[index:index+1] for name,value in inputs.items()}
        torch.testing.assert_close(prediction[index:index+1],model(one),rtol=1e-10,atol=1e-10)
    prediction.sum().backward()
    assert torch.count_nonzero(source.grad[...,2])>0
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_bias_uses_first_actual_forecast_slot_and_one_optimizer_owned_parameter():
    model=FOGS(metadata(outputs=2,slots=48),4,3,hidden_dims=[[2,2]],first_layer_embedding_size=2,out_layer_dim=3,trend_embedding=True)
    with torch.no_grad():
        model.trend_bias_embeddings.weight.copy_(torch.arange(model.trend_bias_embeddings.weight.numel()).reshape_as(model.trend_bias_embeddings.weight))
    inputs=dict(X=torch.ones(1,4,3,2),history_features=torch.ones(1,3,2)*5,
        future_features=torch.tensor([[[47],[0],[1]]]))
    prediction,aux=model.forward_with_aux(inputs)
    expected=model.trend_bias_embeddings.weight[47].reshape(3,3,2).transpose(0,1)[None]
    same(aux['bias'],expected)
    torch.testing.assert_close(prediction,(1+aux['latent'])*5+expected)
    optimizer=torch.optim.Adam(model.parameters())
    assert sum(parameter is model.trend_bias_embeddings.weight for group in optimizer.param_groups for parameter in group['params'])==1


@pytest.mark.parametrize('mode,bias',[('trend',False),('trend',True),('level',False)])
def test_training_objective_independent_values_all_gradients_raw_zero_and_nan(tmp_path,mode,bias):
    fogs_fixture(tmp_path/'raw');context=make_context(configuration(tmp_path,mode=mode,bias=bias))
    try:
        initialize_graph(context);model=context.model.double()
        batch=next(iter(context.bundle.train))
        batch={name:value.double() if value.is_floating_point() else value for name,value in batch.items()}
        batch['y_raw'][0,0,0,0]=0.;batch['y_raw'][0,1,0,0]=float('nan')
        batch['y']=context.bundle.scaler.transform(batch['y_raw'])
        result=auxiliary_step(context.loss_fn)(model,batch,context.state)
        prediction,aux=model.forward_with_aux(context.loss_fn.inputs(batch));valid=torch.isfinite(batch['y_raw'])
        if mode=='trend':
            base=batch['history_features'][:,None].expand_as(batch['y_raw']);relative=(batch['y_raw'][valid]-base[valid])/base[valid]
            expected=F.l1_loss(aux['latent'][valid],relative)
            if bias:
                desired_bias=(relative-aux['latent'][valid])*base[valid]
                expected=expected+F.l1_loss(aux['bias'][valid],desired_bias)
        else:
            raw=context.bundle.scaler.inverse_transform(prediction)
            expected=F.smooth_l1_loss(raw[valid],batch['y_raw'][valid])
        assert result.weight==int(valid.sum()) and result.loss.dtype==torch.float64
        torch.testing.assert_close(result.loss,expected,rtol=1e-12,atol=1e-12)
        actual=torch.autograd.grad(result.loss,tuple(model.parameters()),retain_graph=True)
        reference=torch.autograd.grad(expected,tuple(model.parameters()))
        for left,right in zip(actual,reference,strict=True): torch.testing.assert_close(left,right,rtol=1e-10,atol=1e-10)
    finally: context.tracker.close()


def test_real_data_prefix_statistics_target_disjointness_zero_history_and_future_slots(tmp_path):
    folder=fogs_fixture(tmp_path/'raw');path=folder/'FogsTiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    columns=[name for name in frame if name.startswith('value_')]
    frame.loc[frame['time'].isin(times[0:12]),columns[0]]=0.;frame.to_csv(path,index=False)
    context=make_context(configuration(tmp_path,bias=True))
    try:
        bundle=context.bundle;wrapper=bundle.train.dataset;windows=wrapper.windows
        original=windows.history.copy();targets=windows.targets.copy();sample=wrapper[0]
        np.testing.assert_array_equal(windows.history,original);np.testing.assert_array_equal(windows.targets,targets)
        assert torch.all(sample['history_features']!=0) and torch.isfinite(sample['X']).all()
        same(sample['y'],sample['y_raw'])
        assert sample['future_features'][0,0].item()==12
        assert bundle.split_summary['fogs_profiles']['fit_steps']==36
        assert context.model.baseline_profile.dtype==torch.float32
        assert bundle.metadata.static_data['baseline_profile'].dtype==np.float32
        source=windows.targets[:36];valid=source[np.isfinite(source)]
        assert windows.scaler.mean==pytest.approx(valid.mean()) and windows.scaler.std==pytest.approx(valid.std())
        target_sets=[set(int(start)+step for start in loader.dataset.windows.target_starts for step in range(3)) for loader in (bundle.train,bundle.val,bundle.test)]
        assert all(not target_sets[i]&target_sets[j] for i in range(3) for j in range(i+1,3))
        assert set(bundle.metadata.info['node_ids'])=={71,3,108,400}
        assert sample['X'].shape==(12,4,3) and sample['y_raw'].shape==(3,4,2)
    finally: context.tracker.close()


def test_graph_cache_rng_source_parameters_and_future_training_isolation(tmp_path,monkeypatch):
    folder=fogs_fixture(tmp_path/'raw');cfg=configuration(tmp_path);first=make_context(cfg)
    try:
        before=rng_state();report=initialize_graph(first);same(before,rng_state())
        assert report['status']=='miss' and report['trained_words']>0 and report['isolated_nodes']==1
        graph=first.model.local_graph.clone();profile=first.model.baseline_profile.clone();sample=first.bundle.train.dataset[0]['X'].clone()
        cached=report['cache']['path']
    finally: first.tracker.close()
    module=importlib.import_module('libcity.executor.fogs_train');original=module.fit_graph
    def denied(*args,**kwargs): raise AssertionError('Graph refitted')
    monkeypatch.setattr(module,'fit_graph',denied)
    changed=deepcopy(cfg);changed['runtime']['exp_id']='warm';changed['data']['output_window']=2;changed['model']['params']['out_layer_dim']=7
    second=make_context(changed)
    try:
        assert initialize_graph(second)['status']=='hit';same(second.model.local_graph,graph)
        assert second.bundle.split_summary['cache']['status']=='hit'
    finally: second.tracker.close()
    monkeypatch.setattr(module,'fit_graph',original)
    path=folder/'FogsTiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    numeric=[name for name in frame if name.startswith('value_')]
    frame.loc[frame['time']>=times[36],numeric]+=10000;frame.to_csv(path,index=False)
    changed=deepcopy(cfg);changed['runtime']['exp_id']='future';changed['data']['cache']=False;third=make_context(changed)
    try:
        report=initialize_graph(third);assert report['status']=='disabled'
        same(third.model.local_graph,graph);same(third.model.baseline_profile,profile);same(third.bundle.train.dataset[0]['X'],sample)
    finally: third.tracker.close()


def test_loaded_checkpoint_prior_is_applied_before_independent_evaluation(tmp_path):
    folder=atomic_fixture(tmp_path/'raw',steps=60);path=folder/'Tiny.dyna';frame=pd.read_csv(path);frame['speed']=0.;frame.to_csv(path,index=False)
    cfg=configuration(tmp_path);cfg['data']['dataset']='Tiny'
    context=make_context(cfg)
    try:
        initialize_graph(context)
        with torch.no_grad(): context.model.baseline_profile.fill_(77.)
        best=context.checkpoints.save_best(context.model)
        bind_baseline_profile(context.model,context.bundle.test)
        batch=next(iter(context.bundle.test));assert torch.all(batch['history_features']==77.)
        expected=context.model(context.loss_fn.inputs(batch)).detach().numpy()
    finally: context.tracker.close()
    cfg['runtime']['exp_id']='evaluated';result=run_experiment('evaluate',config=cfg,checkpoint=best)
    with np.load(result.artifacts['predictions'],allow_pickle=False) as source:
        np.testing.assert_allclose(source['prediction'][:len(expected)],expected,rtol=1e-6,atol=1e-6)


def test_all_missing_target_batch_has_differentiable_zero_loss(tmp_path):
    fogs_fixture(tmp_path/'raw');context=make_context(configuration(tmp_path,bias=True))
    try:
        initialize_graph(context);batch=next(iter(context.bundle.train))
        batch['y_raw'].fill_(float('nan'));batch['y'].fill_(float('nan'))
        result=auxiliary_step(context.loss_fn)(context.model,batch,context.state)
        assert result.weight==0 and result.loss==0 and result.loss.requires_grad
        result.loss.backward()
        assert all(parameter.grad is None or torch.count_nonzero(parameter.grad)==0 for parameter in context.model.parameters())
    finally: context.tracker.close()


def test_samples_reuse_prepared_prior_instead_of_rescanning_full_days(tmp_path,monkeypatch):
    fogs_fixture(tmp_path/'raw');context=make_context(configuration(tmp_path))
    try:
        loaders=(context.bundle.train,context.bundle.val,context.bundle.test)
        bind_baseline_profile(context.model,loaders)
        assert len({id(loader.dataset.fallback) for loader in loaders})==1
        def denied(*args,**kwargs): raise AssertionError('Recomputed full daily lookup while slicing a sample')
        monkeypatch.setattr('libcity.data.fogs_bundle.daily_baseline_lookup',denied)
        for loader in loaders:
            assert torch.isfinite(loader.dataset[0]['history_features']).all()
    finally: context.tracker.close()
