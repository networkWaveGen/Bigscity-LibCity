"""Independent attention, corrected original branches and train-only graph lifecycle."""
import builtins
from dataclasses import replace
import importlib
import inspect
import json
import re
import textwrap
from types import MethodType

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.executor.staggcn_train import initialize_semantic_graph
from libcity.model.traffic_speed_prediction.runtime_staggcn import STAGGCN,GATConv
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import atomic_fixture
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL=dict(graph_dim=3,tcn_dim=[2,3],atten_head=2,choice=[1,1,1],kernel_size=2,tcn_dropout=.2,adaptive_dropout=.1)


def metadata(nodes=3,features=2,outputs=1):
    road=np.zeros((nodes,nodes),dtype=np.float64)
    for node in range(nodes-1): road[node,node+1]=1.
    semantic=np.eye(nodes,dtype=bool)
    if nodes>1: semantic[0,-1]=semantic[-1,0]=True
    return DatasetMetadata('tiny',nodes,features,outputs,adjacency=road,
        static_data=dict(semantic_graph=semantic),input_layout=dict(kind='window'))


def same(left,right):
    if isinstance(left,torch.Tensor): torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left: same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True): same(a,b)
    else: assert left==right


def dense_attention(layer,values,edges):
    # Node/head loops independently implement incoming-neighbor softmax.
    projected=F.linear(values,layer.linear.weight).reshape(len(values),layer.heads,layer.outputs)
    rows=[]
    for node in range(len(values)):
        sources=edges[0,edges[1]==node];heads=[]
        for head in range(layer.heads):
            logits=F.leaky_relu((projected[sources,head]*layer.attn_j[0,head]).sum(-1)+
                (projected[node,head]*layer.attn_i[0,head]).sum(),.2)
            heads.append((logits.softmax(0)[:,None]*projected[sources,head]).sum(0))
        rows.append(torch.stack(heads).mean(0)+layer.bias)
    return torch.stack(rows)


@pytest.mark.parametrize('heads,nodes',[(1,1),(3,4),(2,3)])
def test_incoming_attention_output_input_parameter_gradients_and_sample_isolation(heads,nodes):
    torch.set_num_threads(1);torch.manual_seed(17);layer=GATConv(3,4,heads).double()
    graph=torch.eye(nodes,dtype=torch.bool)
    if nodes>1: graph[0,1]=True
    if nodes>2: graph[2,1]=True
    edges=graph.nonzero().T;source=torch.randn(2,nodes,3,dtype=torch.float64,requires_grad=True)
    actual=layer(source,edges);expected=torch.stack([dense_attention(layer,row,edges) for row in source])
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    parameters=(source,*layer.parameters())
    left=torch.autograd.grad(actual.square().sum(),parameters,retain_graph=True)
    right=torch.autograd.grad(expected.square().sum(),parameters,retain_graph=True)
    for a,b in zip(left,right,strict=True): torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-11)
    gradient=torch.autograd.grad(actual[0].sum(),source)[0];assert torch.count_nonzero(gradient[1])==0


def reference_model(meta,history,horizon,params,monkeypatch):
    module=importlib.import_module('libcity.model.traffic_speed_prediction.STAGGCN')
    source=textwrap.dedent(inspect.getsource(module.STCell.forward))
    assert source.count('sp_gout_0.detach().clone()')==1
    source=source.replace('sp_gout_0.detach().clone()','sp_gout_0')
    source,count=re.subn(r'F.dropout\((adp_input_\d+), p=0.1\)',r'F.dropout(\1, p=self.adaptive_dropout, training=self.training)',source)
    assert count==8
    namespace={};exec(compile(source,'<corrected-original-staggcn>','exec'),module.__dict__,namespace)
    monkeypatch.setattr(module.STCell,'forward',namespace['forward'])
    def gat(self,values,edges):
        keep=edges[0]!=edges[1];loops=torch.arange(len(values))
        edges=torch.cat((edges[:,keep],torch.stack((loops,loops))),1)
        self.heads,self.outputs=self.attn_heads,self.out_channels
        return dense_attention(self,values,edges)
    monkeypatch.setattr(module.GATConv,'forward',gat)
    monkeypatch.setattr(module.Chomp1d,'forward',lambda self,x:x[...,:-self.chomp_size].contiguous() if self.chomp_size else x)
    old=module.STAGGCN(dict(params,input_window=history,output_window=horizon,device='cpu'),
        dict(num_nodes=meta.num_nodes,feature_dim=meta.feature_dim,output_dim=meta.output_dim,
            edge_index=torch.tensor(np.stack(np.nonzero(meta.adjacency))),dtw_edge_index=torch.tensor(np.stack(np.nonzero(meta.static_data['semantic_graph'])))))
    cell=old.model.STCell;cell.adaptive_dropout=params['adaptive_dropout']
    if params['choice'][0]:
        cell.tcn=module.TemporalConvNet(meta.feature_dim,[width*meta.output_dim for width in params['tcn_dim']],
            kernel_size=params['kernel_size'],dropout=params['tcn_dropout'])
    def forward(self,inputs):
        batch=inputs['X'].shape[0]
        def expand(edges): return torch.cat([edges+index*self.num_nodes for index in range(batch)],1)
        return self.model(inputs['X'],expand(self.edge_index),expand(self.dtw_edge_index))
    old.forward=MethodType(forward,old)
    return old.double()


@pytest.mark.parametrize('case',[
    (2,3,2,1,4,3,{}),(2,3,2,2,12,2,dict(graph_dim=32,tcn_dim=[10],atten_head=3)),
    (1,1,1,1,1,5,dict(atten_head=1,kernel_size=1)),
    (2,3,2,2,3,2,dict(choice=[0,1,1])),
    (2,3,2,1,3,2,dict(choice=[1,0,0])),
    (2,3,1,1,3,2,dict(choice=[0,0,1]))],ids=['all','defaults','singletons','graphs','temporal','semantic'])
def test_corrected_original_complete_forecast_and_all_gradients(case,monkeypatch):
    batch,nodes,features,outputs,history,horizon,changes=case
    torch.set_num_threads(1);torch.manual_seed(17);params={**SMALL,**changes}
    meta=metadata(nodes,features,outputs);native=STAGGCN(metadata=meta,input_window=history,output_window=horizon,**params).double()
    old=reference_model(meta,history,horizon,params,monkeypatch)
    with torch.no_grad():
        for name,value in native.named_parameters():
            legacy=name.replace('.parametrizations.weight.original0','.weight_g').replace('.parametrizations.weight.original1','.weight_v')
            dict(old.named_parameters())[legacy].copy_(value)
    if changes.get('choice')==[0,0,1]: old.eval();native.eval()
    values=torch.randn(batch,history,nodes,features,dtype=torch.float64,requires_grad=True);other=values.detach().clone().requires_grad_(True)
    torch.manual_seed(23);expected=old(dict(X=other))
    torch.manual_seed(23);actual=native(dict(X=values))
    torch.testing.assert_close(actual,expected,rtol=1e-8,atol=1e-9)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(values.grad,other.grad,rtol=1e-6,atol=1e-8)
    for name,value in native.named_parameters():
        legacy=name.replace('.parametrizations.weight.original0','.weight_g').replace('.parametrizations.weight.original1','.weight_v')
        assert value.grad is not None,name
        torch.testing.assert_close(value.grad,dict(old.named_parameters())[legacy].grad,rtol=1e-6,atol=1e-8)


def configuration(root,name='run'):
    return dict(model=dict(name='STAGGCN',params=SMALL),data=dict(dataset='Tiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),
        input_window=4,output_window=3,pad_training=False,graph=dict(semantic=dict(period_steps=4,threshold=.2))),
        training=dict(epochs=3,batch_size=5,accumulation_steps=2,scheduler=dict(name='step',interval='epoch',step_size=1,gamma=.8)),
        evaluation=dict(batch_size=4),runtime=dict(device='cpu',seed=17,exp_id=name,output_dir=str(root/'runs')))


def test_training_prefix_graph_cache_rng_and_future_observations_are_isolated(tmp_path,monkeypatch):
    folder=atomic_fixture(tmp_path/'raw',steps=60);first=make_context(configuration(tmp_path,'first'))
    try:
        before=rng_state();report=initialize_semantic_graph(first);same(before,rng_state())
        graph=first.model.semantic_graph.clone();cache=report['cache']['path']
        assert report['status']=='miss' and report['fit_steps']==36 and report['profile_shape']==[3,4]
    finally: first.tracker.close()
    module=importlib.import_module('libcity.executor.staggcn_train');original=module.fit_semantic_graph
    def denied(*args,**kwargs): raise AssertionError('graph refit')
    monkeypatch.setattr(module,'fit_semantic_graph',denied)
    warm=make_context(configuration(tmp_path,'warm'))
    try: assert initialize_semantic_graph(warm)['status']=='hit'
    finally: warm.tracker.close()
    monkeypatch.setattr(module,'fit_semantic_graph',original)
    path=folder/'Tiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique());frame.loc[frame['time']>=times[36],'speed']+=1000;frame.to_csv(path,index=False)
    future_cfg=configuration(tmp_path,'future');future_cfg['data']['cache']=False
    changed=make_context(future_cfg)
    try:
        assert initialize_semantic_graph(changed)['status']=='disabled'
        torch.testing.assert_close(changed.model.semantic_graph,graph,rtol=0,atol=0)
    finally: changed.tracker.close()


@pytest.mark.parametrize('choice',[[1,0,0],[0,1,0]])
def test_disabled_semantic_branch_needs_no_backend_or_complete_week(tmp_path,choice,monkeypatch):
    folder=atomic_fixture(tmp_path/'raw',steps=30)
    if not choice[1]: (folder/'Tiny.rel').unlink()
    original=builtins.__import__
    def denied(name,*args,**kwargs):
        if name.split('.')[0] in ('fastdtw','torch_scatter','torch_geometric'): raise AssertionError('Optional graph backend imported')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',denied)
    cfg=configuration(tmp_path,'disabled');cfg['model']['params']={**SMALL,'choice':choice};cfg['data']['graph']['semantic']['period_steps']=0
    cfg['training']['epochs']=1
    result=run_experiment('train',config=cfg)
    info=json.loads(result.artifacts['runtime_info'].read_text());assert info['split']['semantic_graph_preprocessing']['status']=='disabled'
    weights=torch.load(result.artifacts['best'],weights_only=True);assert weights['semantic_graph'].shape==(0,0)
    assert np.isfinite(result.metrics['loss'])


def test_exact_cold_fit_without_optional_backends_preserves_raw_nan_and_zero_mae(tmp_path,monkeypatch):
    folder=atomic_fixture(tmp_path/'raw',steps=60);path=folder/'Tiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    frame.loc[(frame['time']==times[2])&(frame['entity_id']==0),'speed']=np.nan
    frame.loc[(frame['time']==times[50])&(frame['entity_id']==0),'speed']=np.nan
    frame.loc[(frame['time']==times[51])&(frame['entity_id']==1),'speed']=0.;frame.to_csv(path,index=False)
    original=builtins.__import__
    def denied(name,*args,**kwargs):
        if name.split('.')[0] in ('fastdtw','torch_scatter','torch_geometric'): raise AssertionError('Optional graph backend imported')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',denied)
    cfg=configuration(tmp_path,'exact');cfg['data']['graph']['semantic']['backend']='exact';cfg['training']['epochs']=1
    result=run_experiment('train',config=cfg)
    with np.load(result.artifacts['predictions'],allow_pickle=False) as source:
        prediction,truth=source['prediction'],source['truth'];valid=np.isfinite(truth)
        assert np.isnan(truth).any() and np.any(truth==0)
        assert result.metrics['loss']==pytest.approx(np.abs(prediction[valid]-truth[valid]).mean(),rel=2e-6)
    info=json.loads(result.artifacts['runtime_info'].read_text());report=info['split']['semantic_graph_preprocessing']
    assert report['min_phase_observations']==8 and report['max_phase_observations']==9 and report['backend']=='exact_numpy_antidiagonal_v1'


def test_pure_forward_sample_isolation_no_rng_labels_and_saved_graph_ownership():
    meta=metadata();model=STAGGCN(metadata=meta,input_window=3,output_window=5,**SMALL).double().eval()
    values=torch.randn(3,3,3,2,dtype=torch.float64,requires_grad=True);before=rng_state();actual=model(dict(X=values,y=torch.tensor(float('nan'))))
    same(before,rng_state())
    torch.testing.assert_close(actual,torch.cat([model(dict(X=row)) for row in values.split(1)]),rtol=1e-12,atol=1e-12)
    actual[0].sum().backward();assert torch.count_nonzero(values.grad[1:])==0
    assert 'semantic_graph' in model.state_dict() and 'semantic_edges' not in model.state_dict()
    other=STAGGCN(metadata=replace(meta,static_data={}),input_window=3,output_window=5,**SMALL).double().eval()
    with pytest.raises(ValueError,match='not fitted'): other({})
    other.load_state_dict(model.state_dict());torch.testing.assert_close(other(dict(X=values)),actual,rtol=0,atol=0)
