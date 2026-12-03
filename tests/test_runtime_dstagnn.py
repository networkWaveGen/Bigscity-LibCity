"""DSTAGNN source mathematics, independent attention and full runtime lifecycle."""
from copy import deepcopy
import importlib
import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.executor.dstagnn_train import initialize_transport_graph
from libcity.model.traffic_flow_prediction.runtime_dstagnn import DSTAGNN, TemporalAttention, AttentiveChebyshev
from libcity.testing.fixtures import dstagnn_fixture
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context

pytestmark = pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL = dict(nb_block=4, K=3, nb_chev_filter=4, nb_time_filter=4, d_model=8, d_k=2, n_heads=2, head_width=8)


def metadata(nodes=4, features=1, outputs=1, source='AG'):
    graph = np.zeros((nodes, nodes), dtype=np.float32)
    for index in range(nodes-1): graph[index, index+1] = 1.
    return DatasetMetadata('Tiny', nodes, features, outputs, graph,
        input_layout=dict(kind='window', dstagnn=dict(basis_source=source)))


def ready(model):
    adjacency = np.roll(np.eye(model.nodes), 1, axis=1).astype(np.float32)
    model.bind_graphs(adjacency, np.eye(model.nodes, dtype=np.float32))
    return model


@pytest.mark.parametrize('case', ['default', 'small', 'K1', 'short', 'unit_width', 'multivariate'])
def test_original_full_network_prediction_and_every_active_gradient(case, monkeypatch):
    legacy = importlib.import_module('libcity.model.traffic_flow_prediction.DSTAGNN')
    parameters = {} if case == 'default' else dict(SMALL)
    steps, features = (7 if case == 'short' else 12), 1
    if case == 'K1': parameters['K'] = 1
    if case == 'unit_width': parameters.update(nb_chev_filter=1, nb_time_filter=1)
    if case == 'multivariate':
        features = 3
        parameters.update(nb_block=1, nb_chev_filter=3, nb_time_filter=3)
    model = ready(DSTAGNN(metadata(features=features), steps, 2, dropout=0., **parameters).double()).eval()
    # Substantial deterministic weights prevent tiny initial activations from
    # concealing attention/direction errors. LayerNorm scales remain positive.
    generator = torch.Generator().manual_seed(51)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)*.2)
            if name.endswith(('norm.weight', 'ln.weight')): parameter.add_(1.)
    # Correct only the separately tested matrix recurrence. Preserve all other
    # original math, including query-axis temporal and column spatial softmax.
    monkeypatch.setattr(legacy, 'scaled_Laplacian', lambda _: np.zeros((4,4)))
    monkeypatch.setattr(legacy, 'cheb_polynomial', lambda _, order: [value.detach().numpy() for value in model.cheb_support[:order]])
    original_attention = legacy.MultiHeadAttention.forward
    def double_attention(self, query, key, value, mask, previous):
        # The dynamically created original LayerNorm has no trained affine state.
        # Patch its dtype only, leaving its one/zero affine values unchanged.
        original = legacy.nn.LayerNorm
        class CompatibleLayerNorm(original):
            def forward(self, values):
                return F.layer_norm(values, self.normalized_shape, eps=self.eps)
        with monkeypatch.context() as scope:
            scope.setattr(legacy.nn, 'LayerNorm', CompatibleLayerNorm)
            return original_attention(self, query, key, value, mask, previous)
    monkeypatch.setattr(legacy.MultiHeadAttention, 'forward', double_attention)
    config = dict(parameters, in_channels=features, input_window=steps, output_window=2, device=torch.device('cpu'))
    original = legacy.DSTAGNN(config, dict(num_nodes=4, adj_TMD=np.eye(4), adj_pa=model.relevance.numpy())).double().eval()
    # Old head width is fixed to 128; use the same width for small references.
    if parameters.get('head_width',128) != 128:
        original.final_conv = torch.nn.Conv2d(steps*parameters['nb_block'], parameters['head_width'], (1, parameters['nb_time_filter'])).double()
        original.final_fc = torch.nn.Linear(parameters['head_width'], 2).double()
    copied = dict(model.named_parameters())
    old_parameters = dict(original.named_parameters())
    unused = set(old_parameters)-set(copied)
    expected_unused = {name for name in old_parameters if any(
        name.startswith(f'BlockList.{index}.{prefix}')
        for index, block in enumerate(model.BlockList) for prefix in
        (('EmbedT.',) if block.EmbedT is None else ()) +
        (('residual_conv.',) if isinstance(block.residual_conv, torch.nn.Identity) else ())) }
    assert unused == expected_unused
    with torch.no_grad():
        for name, parameter in copied.items(): old_parameters[name].copy_(parameter)
    for block in original.BlockList:
        block.cheb_conv_SAt.cheb_polynomials = list(model.cheb_support.unbind())
    source = torch.randn(2, steps, 4, features, dtype=torch.float64, requires_grad=True)
    reference = source.detach().clone().requires_grad_(True)
    actual, expected = model(dict(X=source)), original.predict(dict(X=reference))
    assert actual.abs().max() > .01
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
    multiplier = torch.randn(actual.shape, generator=generator, dtype=actual.dtype)
    (actual*multiplier).sum().backward(); (expected*multiplier).sum().backward()
    torch.testing.assert_close(source.grad, reference.grad, rtol=2e-8, atol=2e-9)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, old_parameters[name].grad, rtol=2e-8, atol=2e-9)
    assert all(old_parameters[name].grad is None for name in unused)


@pytest.mark.parametrize('previous_features', [0, 1, 2, 3])
def test_temporal_query_normalization_residual_feature_mean_and_all_gradients(previous_features):
    module = TemporalAttention(4, 2, 3).double()
    reference = deepcopy(module)
    source = torch.randn(2, 3, 7, 4, dtype=torch.float64, requires_grad=True)
    old_source = source.detach().clone().requires_grad_(True)
    previous = torch.randn(2, previous_features, 2, 7, 7, dtype=torch.float64, requires_grad=True) if previous_features else None
    old_previous = previous.detach().clone().requires_grad_(True) if previous is not None else None
    actual, actual_scores = module(source, previous)
    q, k, v = [layer(old_source).unflatten(-1,(2,3)).transpose(2,3) for layer in (reference.W_Q,reference.W_K,reference.W_V)]
    scores = torch.einsum('bfhtc,bfhsc->bfhts', q, k)/math.sqrt(3)
    if old_previous is not None:
        scores = scores + (old_previous if previous_features == 3 else sum(old_previous[:,i:i+1] for i in range(previous_features))/previous_features)
    shifted = scores-scores.amax(dim=-2,keepdim=True)
    weights = shifted.exp()/shifted.exp().sum(dim=-2,keepdim=True)
    hidden = torch.einsum('bfhts,bfhsc->bfhtc',weights,v).transpose(2,3).flatten(-2)
    values = reference.fc(hidden)+old_source
    centered = values-values.mean(-1,keepdim=True)
    expected = centered/(centered.square().mean(-1,keepdim=True)+1e-5).sqrt()
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(actual_scores,scores,rtol=1e-12,atol=1e-12)
    multiplier = torch.randn_like(actual)
    (actual*multiplier).sum().backward(); (expected*multiplier).sum().backward()
    torch.testing.assert_close(source.grad,old_source.grad,rtol=1e-10,atol=1e-10)
    if previous is not None: torch.testing.assert_close(previous.grad,old_previous.grad,rtol=1e-10,atol=1e-10)
    for value,old in zip(module.parameters(),reference.parameters(),strict=True):
        torch.testing.assert_close(value.grad,old.grad,rtol=1e-10,atol=1e-10)


def test_independent_source_to_destination_chebyshev_formula_and_all_gradients():
    module = AttentiveChebyshev(3,2,3,4).double()
    with torch.no_grad():
        for parameter in module.parameters(): parameter.normal_(.1,.3)
    old = deepcopy(module)
    source = torch.randn(2,4,2,7,dtype=torch.float64,requires_grad=True)
    scores = torch.randn(2,3,4,4,dtype=torch.float64,requires_grad=True)
    values, logits = source.detach().clone().requires_grad_(True), scores.detach().clone().requires_grad_(True)
    supports = torch.randn(3,4,4,dtype=torch.float64)
    relevance = torch.tensor([[1.,0.,1.,0.],[1.,1.,0.,0.],[0.,1.,1.,0.],[0.,0.,1.,1.]],dtype=torch.float64)
    actual = module(source,scores,supports,relevance)
    result=[]
    for step in range(7):
        output=values.new_zeros(2,4,3)
        for index in range(3):
            raw=logits[:,index]+relevance*old.mask[index]
            raw=raw-raw.amax(dim=1,keepdim=True);attention=raw.exp()/raw.exp().sum(dim=1,keepdim=True)
            output=output+(supports[index]*attention).transpose(1,2)@values[...,step]@old.Theta[index]
        result.append(output)
    expected=torch.stack(result,dim=-1).relu()
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    multiplier=torch.randn_like(actual)
    (actual*multiplier).sum().backward();(expected*multiplier).sum().backward()
    torch.testing.assert_close(source.grad,values.grad,rtol=1e-11,atol=1e-11)
    torch.testing.assert_close(scores.grad,logits.grad,rtol=1e-11,atol=1e-11)
    for parameter,reference in zip(module.parameters(),old.parameters(),strict=True):
        torch.testing.assert_close(parameter.grad,reference.grad,rtol=1e-11,atol=1e-11)


@pytest.mark.parametrize('nodes,features,outputs,chev,channels,steps',[(4,3,2,5,4,12),(1,3,2,3,5,7),(4,1,2,4,3,7),(4,1,1,1,1,12)])
def test_shapes_every_parameter_used_float64_and_label_free_batch_independence(nodes,features,outputs,chev,channels,steps):
    model=ready(DSTAGNN(metadata(nodes,features,outputs),steps,3,**dict(SMALL,nb_chev_filter=chev,nb_time_filter=channels)).double()).eval()
    source=torch.randn(2,steps,nodes,features,dtype=torch.float64,requires_grad=True)
    before=torch.get_rng_state().clone()
    actual=model(dict(X=source,y=torch.full((1,),torch.nan)))
    assert actual.shape==(2,3,nodes,outputs) and torch.isfinite(actual).all()
    torch.testing.assert_close(model(dict(X=source[:1])),actual[:1],rtol=1e-10,atol=1e-10)
    assert torch.equal(before,torch.get_rng_state())
    actual.square().sum().backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    for name,value in model.named_parameters(): assert value.grad is not None and torch.isfinite(value.grad).all(),name
    assert set(dict(model.named_buffers()))=={'basis_adjacency','transport_adjacency','relevance','cheb_support','graph_ready'}


def configuration(root, name='run'):
    return dict(model=dict(name='DSTAGNN',params=dict(SMALL)),
        data=dict(dataset='TransportTiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),output_window=3,
                  graph=dict(transport=dict(sparsity=.5))),
        training=dict(epochs=3,batch_size=19,scheduler=dict(name='step',interval='epoch',step_size=1,gamma=.7)),
        evaluation=dict(batch_size=7),runtime=dict(device='cpu',seed=17,output_dir=str(root/'runs'),exp_id=name))


def same(left,right):
    if isinstance(left,torch.Tensor):torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True):same(a,b)
    else:assert left==right


def test_physical_training_graph_real_ids_disjoint_targets_cache_rng_and_future_isolation(tmp_path):
    folder=dstagnn_fixture(tmp_path/'raw');(folder/'TransportTiny.rel').unlink()
    context=make_context(configuration(tmp_path))
    try:
        dataset=context.bundle.train.dataset;meta=context.bundle.metadata
        assert tuple(meta.info['node_ids'])==(3,71,108,400)
        assert (meta.feature_dim,meta.output_dim)==(3,2)
        report=initialize_transport_graph(context);assert report['status']=='miss'
        assert report['complete_periods']==3 and report['fit_steps']==72 and report['lp_solves']==6
        assert report['constraint_builds']==1 and report['constraint_cache_hits']==5
        assert torch.count_nonzero(context.model.transport_adjacency)==8
        original={key:value.clone() for key,value in context.model.named_buffers()}
        ends=[]
        for loader in (context.bundle.train,context.bundle.val,context.bundle.test):
            windows=loader.dataset;selected={i for start in windows.target_starts for i in range(start,start+3)}
            assert not any(selected&other for other in ends);ends.append(selected)
        assert dataset.targets[6,0,0]==0 and dataset[0]['y_raw'].shape==(3,4,2)
    finally:context.tracker.close()
    frame=pd.read_csv(folder/'TransportTiny.dyna');times=sorted(frame['time'].unique())
    frame.loc[frame['time'].isin(times[72:]),['value_0','value_1']]=np.nan;frame.to_csv(folder/'TransportTiny.dyna',index=False)
    cfg=configuration(tmp_path,'future');cfg['data']['cache']=False
    second=make_context(cfg)
    try:
        before=rng_state();report=initialize_transport_graph(second);same(before,rng_state())
        assert report['status']=='disabled'
        for key,value in second.model.named_buffers():torch.testing.assert_close(value,original[key],rtol=0,atol=0)
    finally:second.tracker.close()


@pytest.mark.parametrize('scaler',['standard','minmax01'])
def test_raw_smooth_l1_keeps_zeros_excludes_nan_and_matches_all_gradients(tmp_path,scaler):
    folder=dstagnn_fixture(tmp_path/'raw');path=folder/'TransportTiny.dyna';frame=pd.read_csv(path)
    times=sorted(frame['time'].unique())
    frame.loc[(frame['time']==times[25])&(frame['entity_id']==71),'value_0']=np.nan
    frame.to_csv(path,index=False);cfg=configuration(tmp_path);cfg['data']['scaler']=dict(name=scaler)
    context=make_context(cfg)
    try:
        report=initialize_transport_graph(context)
        assert sorted(report['finite_periods'])==[2,3,3,3]
        raw=torch.tensor([[[[0.,2.],[float('nan'),3.]]]],dtype=torch.float64)
        normalized=context.bundle.scaler.transform(raw)
        prediction=torch.tensor([[[[.2,-.3],[.4,-.5]]]],dtype=torch.float64,requires_grad=True)
        reference=prediction.detach().clone().requires_grad_(True)
        actual=context.loss_fn(prediction,normalized,raw)
        valid=torch.isfinite(raw);expected=F.smooth_l1_loss(context.bundle.scaler.inverse_transform(reference)[valid],raw[valid])
        assert actual.weight==3
        torch.testing.assert_close(actual.loss,expected,rtol=1e-12,atol=1e-12)
        actual.loss.backward();expected.backward();torch.testing.assert_close(prediction.grad,reference.grad,rtol=1e-12,atol=1e-12)
        empty=context.loss_fn(prediction,torch.full_like(raw,torch.nan),torch.full_like(raw,torch.nan))
        assert empty.weight==0 and empty.loss.item()==0
    finally:context.tracker.close()


def test_historical_calendar_and_external_covariates_do_not_read_future_inputs(tmp_path):
    folder=dstagnn_fixture(tmp_path/'raw');path=folder/'TransportTiny.dyna';frame=pd.read_csv(path)
    times=sorted(frame['time'].unique())
    pd.DataFrame(dict(ext_id=range(len(times)),time=times,weather=np.arange(len(times))*.1)).to_csv(folder/'TransportTiny.ext',index=False)
    cfg=configuration(tmp_path);cfg['data']['features']=dict(load_external=True,time_in_day=True,day_in_week=True)
    context=make_context(cfg)
    try:
        initialize_transport_graph(context);context.model.eval();batch=next(iter(context.bundle.train))
        assert context.bundle.metadata.feature_dim==12
        source=batch['X'].clone().requires_grad_(True)
        actual=context.model(dict(X=source))
        other=context.model(dict(X=source,y=torch.full_like(batch['y'],torch.nan),future_features=torch.full_like(batch['future_features'],torch.nan)))
        torch.testing.assert_close(actual,other,rtol=0,atol=0)
        actual.square().sum().backward();assert torch.isfinite(source.grad).all()
        assert torch.count_nonzero(source.grad[...,-1])>0
    finally:context.tracker.close()
