"""Independent matrix ODEs, corrected full STGODE and train-only dual graphs."""
import builtins
from dataclasses import replace
import importlib
import json
from types import MethodType

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from libcity.data.bundle import DatasetMetadata
from libcity.data.stgode_bundle import gaussian_support,spatial_support
from libcity.executor.stgode_train import initialize_semantic_graph
from libcity.model.traffic_flow_prediction.runtime_stgode import STGODE,ODEblock,TemporalConvNet,SOLVER,first_maximum
from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import atomic_fixture
from libcity.utils.runtime_checkpoint import rng_state
from runtime_helpers import make_context,tiny_config

pytestmark=pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL=dict(channels=[3,2,3],branches=2,blocks=2,head_width=3,kernel_size=2,dropout=.2)


def metadata(nodes=3,features=2,outputs=1):
    spatial=np.eye(nodes,dtype=np.float32)*.2;semantic=np.eye(nodes,dtype=np.float32)
    for node in range(nodes-1): spatial[node,node+1]=.4
    if nodes>1: semantic[0,-1]=semantic[-1,0]=1.
    return DatasetMetadata('tiny',nodes,features,outputs,adjacency=spatial,
        static_data=dict(semantic_graph=semantic),input_layout=dict(kind='window'))


def same(left,right):
    if isinstance(left,torch.Tensor): torch.testing.assert_close(left,right,rtol=0,atol=0)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left: same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True): same(a,b)
    else: assert left==right


@pytest.mark.parametrize('method,step',[('euler',None),('euler',.125),('rk4',.125),('dopri5',None)])
def test_ode_values_and_all_gradients_match_independent_augmented_matrix_solution(method,step):
    torch.set_num_threads(1);torch.manual_seed(17)
    module=ODEblock(2,2,2,dict(method=method,time=.25,step_size=step,rtol=1e-10,atol=1e-12)).double()
    with torch.no_grad():
        module.odefunc.w.copy_(torch.eye(2)*.4+torch.randn(2,2)*.03);module.odefunc.d.fill_(.6)
        module.odefunc.w2.copy_(torch.eye(2)*.5+torch.randn(2,2)*.02);module.odefunc.d2.fill_(.7)
    values=torch.randn(2,2,2,2,dtype=torch.float64,requires_grad=True)
    graph=torch.tensor([[.2,.4],[.1,.3]],dtype=torch.float64,requires_grad=True)
    actual=module(values,graph);function=module.odefunc
    # Column-vector node/time/feature operator, independently assembled by Kronecker products.
    feature=function.w@torch.diag(function.d)@function.w.T
    temporal=function.w2@torch.diag(function.d2)@function.w2.T
    operator=torch.kron(torch.diag(function.alpha.sigmoid())@graph/2,torch.eye(4,dtype=torch.float64))
    operator=operator+torch.kron(torch.eye(4,dtype=torch.float64),feature.T.contiguous())
    operator=operator+torch.kron(torch.eye(2,dtype=torch.float64),torch.kron(temporal.T.contiguous(),torch.eye(2,dtype=torch.float64)))-3*torch.eye(8,dtype=torch.float64)
    zero=torch.zeros_like(operator);identity=torch.eye(8,dtype=torch.float64)
    augmented=torch.cat((torch.cat((operator,identity),1),torch.cat((zero,zero),1)),0)
    state=torch.cat((values.flatten(1),values.detach().flatten(1)),1)
    if method=='dopri5': expected=state@torch.matrix_exp(augmented*.25).T
    else:
        size=step or .25
        for index in range(round(.25/size)):
            update=torch.eye(16,dtype=torch.float64);power=update;factorial=1
            for order in range(1,(1 if method=='euler' else 4)+1):
                power=power@(augmented*size);factorial*=order;update=update+power/factorial
            state=state@update.T
        expected=state
    expected=expected[:,:8].reshape_as(values)
    tolerance=2e-8 if method=='dopri5' else 1e-11
    torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)
    params=(values,graph,*module.parameters())
    left=torch.autograd.grad(actual.square().sum(),params,retain_graph=True)
    right=torch.autograd.grad(expected.square().sum(),params)
    for a,b in zip(left,right,strict=True): torch.testing.assert_close(a,b,rtol=tolerance*20,atol=tolerance*20)
    assert not any(hasattr(part,'x0') or hasattr(part,'adj') for part in module.modules())


def reference_model(meta,history,horizon,params,graphs,monkeypatch):
    legacy=importlib.import_module('libcity.model.traffic_flow_prediction.STGODE')
    def temporal(self,source):
        values=source.permute(0,3,1,2);residual=values if self.downsample is None else self.downsample(values)
        return F.relu(self.network(values)+residual).permute(0,2,3,1)
    monkeypatch.setattr(legacy.TemporalConvNet,'forward',temporal)
    monkeypatch.setattr(legacy.Chomp1d,'forward',lambda self,x:x[...,:-self.chomp_size].contiguous() if self.chomp_size else x)
    settings={**SOLVER,**params.get('solver',{})}
    def solve(self,values):
        options={} if settings['step_size'] is None else dict(step_size=settings['step_size'])
        return legacy.odeint(self.odefunc,values,values.new_tensor([0.,settings['time']]),method=settings['method'],
            rtol=settings['rtol'],atol=settings['atol'],options=options)[-1]
    monkeypatch.setattr(legacy.ODEblock,'forward',solve)
    class ReferenceBlock(nn.Module):
        def __init__(self,inputs,graph):
            super().__init__();channels=params['channels']
            self.temporal1=legacy.TemporalConvNet(inputs,channels,params['kernel_size'],params['dropout'])
            self.odeg=legacy.ODEG(channels[-1],history,graph,time=settings['time'])
            self.temporal2=legacy.TemporalConvNet(channels[-1],channels,params['kernel_size'],params['dropout'])
            self.batch_norm=nn.BatchNorm2d(meta.num_nodes)
        forward=legacy.STGCNBlock.forward
    model=nn.Module()
    for name,graph in zip(('sp_blocks','se_blocks'),graphs):
        arms=nn.ModuleList(nn.Sequential(*(ReferenceBlock(meta.feature_dim if index==0 else params['channels'][-1],graph)
            for index in range(params['blocks']))) for _ in range(params['branches']))
        setattr(model,name,arms)
    model.pred=nn.Sequential(nn.Linear(history*params['channels'][-1],horizon*params['head_width']),nn.ReLU(),
        nn.Linear(horizon*params['head_width'],horizon*meta.output_dim))
    def forward(self,inputs):
        result=legacy.STGODE.predict(self,inputs)[...,0]
        return result.reshape(len(result),horizon,meta.output_dim,meta.num_nodes).transpose(-1,-2)
    model.forward=MethodType(forward,model)
    return model.double()


@pytest.mark.parametrize('case',[
    (2,3,2,1,4,3,{}),
    (2,3,2,2,12,2,dict(channels=[64,32,64],branches=3,blocks=2,head_width=32)),
    (1,1,1,1,1,5,dict(channels=[2],branches=1,blocks=1,kernel_size=1)),
    (2,2,2,2,3,2,dict(channels=[2,3],branches=1,blocks=3,solver=dict(method='rk4',time=.5,step_size=.25)))],
    ids=['all','defaults','singletons','rk4-deep'])
def test_corrected_original_complete_forecast_all_gradients_and_bn(case,monkeypatch):
    batch,nodes,features,outputs,history,horizon,changes=case
    torch.set_num_threads(1);torch.manual_seed(17);params={**SMALL,**changes};meta=metadata(nodes,features,outputs)
    native=STGODE(metadata=meta,input_window=history,output_window=horizon,**params).double()
    reference=reference_model(meta,history,horizon,params,(native.A_sp_hat,native.A_se_hat),monkeypatch)
    with torch.no_grad():
        for name,value in native.named_parameters(): reference.get_parameter(name).copy_(value)
    source=torch.randn(batch,history,nodes,features,dtype=torch.float64,requires_grad=True);other=source.detach().clone().requires_grad_(True)
    torch.manual_seed(23);expected=reference(dict(X=other))
    torch.manual_seed(23);actual=native(dict(X=source))
    torch.testing.assert_close(actual,expected,rtol=2e-7,atol=2e-8)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(source.grad,other.grad,rtol=2e-5,atol=1e-7)
    for name,value in native.named_parameters():
        assert value.grad is not None,name
        torch.testing.assert_close(value.grad,reference.get_parameter(name).grad,rtol=2e-5,atol=1e-7)
    for name,value in native.named_buffers():
        if name.endswith(('running_mean','running_var','num_batches_tracked')):
            torch.testing.assert_close(value,reference.get_buffer(name),rtol=1e-10,atol=1e-10)


def test_equal_width_temporal_convolution_remains_active_and_causal():
    module=TemporalConvNet(1,[1],1,0.).double()
    with torch.no_grad(): module.network[0][0].weight.fill_(.5);module.network[0][0].bias.fill_(.1)
    source=torch.ones(1,2,4,1,dtype=torch.float64,requires_grad=True);actual=module(source)
    torch.testing.assert_close(actual,torch.full_like(source,1.6),rtol=0,atol=0)
    actual.sum().backward();assert torch.count_nonzero(module.network[0][0].weight.grad)>0
    causal=TemporalConvNet(1,[2,1],3,0.).double().eval();before=source.detach();after=before.clone();after[:,:,2:]+=100
    torch.testing.assert_close(causal(before)[:,:,:2],causal(after)[:,:,:2],rtol=0,atol=0)


def test_streamed_branch_max_retains_original_first_winner_tie_gradient():
    model=STGODE(metadata=metadata(1,1,1),input_window=1,output_window=1,channels=[1],branches=2,blocks=1,head_width=1,dropout=0.)
    class Arm(nn.Module):
        def __init__(self): super().__init__();self.value=nn.Parameter(torch.ones(()))
        def forward(self,source,graph): return torch.ones_like(source)*self.value
    model.sp_blocks=nn.ModuleList([nn.ModuleList([Arm()]) for _ in range(2)])
    model.se_blocks=nn.ModuleList([nn.ModuleList([Arm()]) for _ in range(2)])
    model.pred=nn.Linear(1,1,bias=False)
    with torch.no_grad(): model.pred.weight.fill_(1.)
    model(dict(X=torch.ones(1,1,1,1))).sum().backward()
    assert [float(arm[0].value.grad) for arm in [*model.sp_blocks,*model.se_blocks]]==[1.,0.,0.,0.]


def test_streamed_max_preserves_nan_infinity_and_first_winner_gradients():
    source=torch.tensor([[1.,float('nan'),float('inf'),-float('inf'),2.,0.,1.],
        [float('nan'),2.,float('inf'),-float('inf'),2.,2.,2.],
        [float('nan'),3.,-float('inf'),-float('inf'),1.,2.,3.]],dtype=torch.float64,requires_grad=True)
    expected=source.max(0).values;actual=first_maximum(first_maximum(source[0],source[1]),source[2])
    torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
    left=torch.autograd.grad(actual.sum(),source,retain_graph=True)[0]
    right=torch.autograd.grad(expected.sum(),source)[0]
    torch.testing.assert_close(left,right,rtol=0,atol=0)


@pytest.mark.parametrize('binary',[False,True])
def test_gaussian_support_matches_original_centered_formula_and_missing_edges(binary):
    values=np.array([[0.,2.,np.inf],[1.,0.,3.],[np.inf,4.,0.]])
    sigma=.8;threshold=.3;actual,report=gaussian_support(values,sigma,threshold,binary=binary)
    finite=np.isfinite(values);valid=values[finite];kernel=np.exp(-((valid-valid.mean())/valid.std())**2/sigma**2)
    expected=np.zeros((3,3));expected[finite]=(kernel>threshold) if binary else np.where(kernel>=threshold,kernel,0.)
    np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-8)
    assert report['observed_pairs']==7 and not actual[0,2] and not actual[2,0]
    constant,_=gaussian_support(np.array([[2.,np.inf],[np.inf,2.]]),sigma,threshold,binary=binary)
    np.testing.assert_equal(constant,np.eye(2));empty,_=gaussian_support(np.full((2,2),np.inf),sigma,threshold,binary=binary)
    assert not empty.any()


def test_road_graph_uses_actual_ids_last_duplicate_and_finite_constant_distance(tmp_path):
    folder=tmp_path/'road';folder.mkdir();options=dict(sigma=10.,threshold=.5,weight_column='distance')
    pd.DataFrame(dict(origin_id=[71,3,71],destination_id=[3,108,3],distance=[1.,2.,3.])).to_csv(folder/'road.rel',index=False)
    info=dict(dataset='road',node_ids=[108,71,3])
    actual=spatial_support(folder,info,options,True,False)['graph']
    distances=np.array([[np.inf,np.inf,2.],[np.inf,np.inf,3.],[2.,3.,np.inf]])
    expected=gaussian_support(distances,10.,.5)[0];np.testing.assert_equal(actual,expected)


def configuration(root,name='run'):
    return dict(model=dict(name='STGODE',params=SMALL),data=dict(dataset='Tiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),
        input_window=4,output_window=3,pad_training=False,graph=dict(semantic=dict(period_steps=4))),
        training=dict(epochs=3,batch_size=5,accumulation_steps=2,scheduler=dict(name='step',interval='epoch',step_size=1,gamma=.8)),
        evaluation=dict(batch_size=4),runtime=dict(device='cpu',seed=17,exp_id=name,output_dir=str(root/'runs')))


def test_training_prefix_graph_cache_rng_and_future_observations_are_isolated(tmp_path,monkeypatch):
    folder=atomic_fixture(tmp_path/'raw',steps=60);path=folder/'config.json';raw=json.loads(path.read_text())
    raw['weight_col']=['distance'];path.write_text(json.dumps(raw))
    first=make_context(configuration(tmp_path,'first'))
    try:
        before=rng_state();report=initialize_semantic_graph(first);same(before,rng_state())
        graph=first.model.A_se_hat.clone();cache=report['cache']['path']
        assert report['status']=='miss' and report['fit_steps']==36 and report['profile_shape']==[3,4]
        assert np.isfinite(first.bundle.metadata.adjacency).all()
    finally: first.tracker.close()
    module=importlib.import_module('libcity.executor.stgode_train');original=module.fit_semantic_graph
    def denied(*args,**kwargs): raise AssertionError('graph refit')
    monkeypatch.setattr(module,'fit_semantic_graph',denied)
    warm=make_context(configuration(tmp_path,'warm'))
    try:
        assert initialize_semantic_graph(warm)['status']=='hit'
        assert warm.bundle.split_summary['spatial_graph_preprocessing']['cache']['status']=='hit'
    finally: warm.tracker.close()
    monkeypatch.setattr(module,'fit_semantic_graph',original)
    path=folder/'Tiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique());frame.loc[frame['time']>=times[36],'speed']+=1000;frame.to_csv(path,index=False)
    future_cfg=configuration(tmp_path,'future');future_cfg['data']['cache']=False
    changed=make_context(future_cfg)
    try:
        assert initialize_semantic_graph(changed)['status']=='disabled'
        torch.testing.assert_close(changed.model.A_se_hat,graph,rtol=0,atol=0)
    finally: changed.tracker.close()


def test_default_daily_profile_uses_declared_interval_despite_an_initial_clock_gap(tmp_path):
    folder=atomic_fixture(tmp_path/'raw',steps=60,interval_minutes=60);path=folder/'Tiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    frame=frame[frame['time']!=times[1]];frame.to_csv(path,index=False)
    cfg=configuration(tmp_path,'daily');cfg['data']['graph']['semantic']['period_steps']=0;context=make_context(cfg)
    try:
        report=initialize_semantic_graph(context)
        assert report['fit_steps']==35 and report['profile_shape']==[3,24]
        assert report['min_phase_observations']==1 and report['max_phase_observations']==2
    finally: context.tracker.close()


def test_exact_cold_fit_preserves_raw_nan_and_zero_huber_targets(tmp_path,monkeypatch):
    folder=atomic_fixture(tmp_path/'raw',steps=60);path=folder/'Tiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    frame.loc[(frame['time']==times[2])&(frame['entity_id']==0),'speed']=np.nan
    frame.loc[(frame['time']==times[50])&(frame['entity_id']==0),'speed']=np.nan
    frame.loc[(frame['time']==times[51])&(frame['entity_id']==1),'speed']=0.;frame.to_csv(path,index=False)
    original=builtins.__import__
    def denied(name,*args,**kwargs):
        if name=='fastdtw' or name.startswith('fastdtw.'): raise AssertionError('FastDTW imported')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',denied)
    cfg=configuration(tmp_path,'exact');cfg['data']['graph']['semantic']['backend']='exact';cfg['training']['epochs']=1
    result=run_experiment('train',config=cfg)
    with np.load(result.artifacts['predictions'],allow_pickle=False) as source:
        prediction,truth=source['prediction'],source['truth'];valid=np.isfinite(truth);error=np.abs(prediction[valid]-truth[valid])
        assert np.isnan(truth).any() and np.any(truth==0)
        assert result.metrics['loss']==pytest.approx(np.where(error<=1.,.5*error**2,error-.5).mean(),rel=2e-6)
    info=json.loads(result.artifacts['runtime_info'].read_text());report=info['split']['semantic_graph_preprocessing']
    assert report['min_phase_observations']==8 and report['max_phase_observations']==9 and report['backend']=='exact_numpy_antidiagonal_v1'


def test_missing_ode_backend_fails_before_dtw_and_leaves_ordinary_models_independent(tmp_path,monkeypatch):
    atomic_fixture(tmp_path/'raw',steps=60);context=make_context(configuration(tmp_path,'missing'))
    original=builtins.__import__
    def denied(name,*args,**kwargs):
        if name=='torchdiffeq' or name.startswith('torchdiffeq.'): raise ImportError('not installed')
        if name=='fastdtw': raise AssertionError('DTW should not start without ODE backend')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',denied)
    try:
        with pytest.raises(ImportError,match='ode'): initialize_semantic_graph(context)
    finally: context.tracker.close()
    cfg=tiny_config(tmp_path,'ordinary',epochs=1);result=run_experiment('train',config=cfg)
    assert np.isfinite(result.metrics['loss'])


def test_ode_working_precision_and_call_local_forcing_under_cpu_amp():
    module=ODEblock(2,2,2,dict(time=.25)).float();seen=[]
    hook=module.odefunc.register_forward_pre_hook(lambda part,args:seen.append(args[1].dtype))
    first=torch.randn(2,2,2,2,dtype=torch.bfloat16,requires_grad=True);second=torch.randn_like(first,requires_grad=True)
    graph=torch.eye(2)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        a=module(first,graph);b=module(second,graph)
    hook.remove();assert seen and set(seen)=={torch.float32} and a.dtype==b.dtype==torch.bfloat16
    (a.float().square().sum()+b.float().square().sum()).backward()
    assert torch.isfinite(first.grad).all() and torch.isfinite(second.grad).all()
    assert not any(hasattr(part,'x0') for part in module.modules())


def test_pure_forward_no_labels_rng_batch_mixing_or_persistent_ode_inputs():
    model=STGODE(metadata=metadata(),input_window=3,output_window=5,**SMALL).double().eval()
    source=torch.randn(3,3,3,2,dtype=torch.float64,requires_grad=True);before=rng_state();actual=model(dict(X=source,y=torch.tensor(float('nan'))))
    same(before,rng_state())
    torch.testing.assert_close(actual,torch.cat([model(dict(X=row)) for row in source.split(1)]),rtol=1e-12,atol=1e-12)
    actual[0].sum().backward();assert torch.count_nonzero(source.grad[1:])==0
    assert set(name for name,_ in model.named_buffers() if name.startswith('A_'))=={'A_sp_hat','A_se_hat'}
    empty=STGODE(metadata=replace(metadata(),static_data={}),input_window=3,output_window=5,**SMALL).double().eval()
    with pytest.raises(ValueError,match='not fitted'): empty({})
    empty.load_state_dict(model.state_dict());torch.testing.assert_close(empty(dict(X=source)),actual,rtol=0,atol=0)
