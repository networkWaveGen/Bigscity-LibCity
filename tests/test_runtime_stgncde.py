"""Full source STGNCDE, genuine solvers and independent coupled dynamics."""
from copy import deepcopy
import logging
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
import torchdiffeq

from libcity.data.bundle import DatasetMetadata
from libcity.model.runtime_spline import NaturalCubicSpline, natural_cubic_coefficients
from libcity.model.traffic_flow_prediction.runtime_stgncde import STGNCDE, VectorField_g, integrate
from libcity.testing.fixtures import pdformer_fixture
from runtime_helpers import make_context
from test_runtime_spline import original_module

pytestmark = pytest.mark.filterwarnings('ignore:Explicit benchmark protocol changes')
SMALL = dict(hidden_dim=4,hid_hid_dim=5,num_layers=2,cheb_k=2,embed_dim=3)


def metadata(nodes=3, features=2, outputs=2):
    return DatasetMetadata('CDETiny',nodes,features,outputs,adjacency=np.zeros((nodes,nodes)),input_layout=dict(kind='window'))


@pytest.mark.parametrize('case', ['default_adjoint','float32_original','direct','deep','euler','dopri5','missing'])
def test_complete_original_dual_vector_field_forecast_and_all_active_gradients(case):
    params = {} if case in ('default_adjoint','float32_original') else dict(SMALL)
    solver = dict(adjoint=case in ('default_adjoint','float32_original','euler'),method='euler' if case=='euler' else 'dopri5' if case=='dopri5' else 'rk4')
    dtype = torch.float32 if case=='float32_original' else torch.float64
    if case=='deep':params.update(num_layers=3,cheb_k=4)
    params['solver'] = solver
    torch.set_num_threads(1)
    native = STGNCDE(metadata(),12,3,**params).to(dtype).eval()
    generator = torch.Generator().manual_seed(193)
    with torch.no_grad():
        for parameter in native.parameters():parameter.copy_(torch.randn(parameter.shape,generator=generator,dtype=parameter.dtype)*.08+.04)
    namespace = original_module(); namespace.update(torchdiffeq=torchdiffeq,getLogger=logging.getLogger)
    # The old predict hardcodes a Float32 clock even for a Float64 network.
    # Match clock precision for a same-settings double-precision reference;
    # leave its spline, solver and both neural fields unchanged.
    if dtype==torch.float64:
        namespace['torch'] = SimpleNamespace(**{**vars(torch),'linspace':lambda *args,**kwargs:torch.linspace(*args,**kwargs).double()})
    namespace['STGNCDE'].init_seed = lambda self:None
    source_solve = namespace['cdeint_gde_dev']
    def solve(**kwargs):return source_solve(**kwargs,adjoint=solver['adjoint'])
    namespace['cdeint_gde_dev'] = solve
    baseline=dict(hidden_dim=64,hid_hid_dim=64,num_layers=2,cheb_k=2,embed_dim=10)
    old = namespace['STGNCDE']({**baseline,**{key:value for key,value in params.items() if key!='solver'},'horizon':3},dict(num_nodes=3,feature_dim=2,output_dim=2)).to(dtype).eval()
    old.solver = solver['method']
    with torch.no_grad():
        for name,parameter in native.named_parameters():old.get_parameter(name).copy_(parameter)
    source = torch.randn(2,12,3,2,generator=generator,dtype=dtype)*.5
    if case=='missing':
        source[0,:3,1,0]=torch.nan;source[1,3:6,2,1]=torch.nan;source[0,:,0,1]=torch.nan
    source.requires_grad_(not solver['adjoint']); other = source.detach().clone().requires_grad_(not solver['adjoint'])
    actual,expected = native({'X':source}),old.predict({'X':other})
    torch.testing.assert_close(actual,expected,rtol=2e-5 if dtype==torch.float32 else 2e-7,atol=2e-6 if dtype==torch.float32 else 2e-8)
    assert actual.abs().max()>.02
    weight = torch.randn(actual.shape,generator=generator,dtype=actual.dtype)
    (actual*weight).sum().backward();(expected*weight).sum().backward()
    if source.requires_grad:torch.testing.assert_close(source.grad,other.grad,rtol=2e-6,atol=2e-8)
    for name,parameter in native.named_parameters():
        assert parameter.grad is not None,name
        torch.testing.assert_close(parameter.grad,old.get_parameter(name).grad,rtol=3e-4 if dtype==torch.float32 else 3e-6,atol=3e-5 if dtype==torch.float32 else 3e-8,msg=lambda message:name+'\n'+message)
    assert {name for name,p in old.named_parameters() if p.grad is None} == {'node_embeddings'}


@pytest.mark.parametrize('order', [1,2,4])
def test_adaptive_graph_chebyshev_propagation_matches_independent_node_loops_and_all_gradients(order):
    module = VectorField_g(3,2,3,order,2).double()
    with torch.no_grad():
        for parameter in module.parameters():parameter.uniform_(-.2,.2)
    reference = deepcopy(module)
    source = torch.randn(2,3,2,dtype=torch.float64,requires_grad=True);other = source.detach().clone().requires_grad_()
    actual = module(source)
    embeddings = reference.node_embeddings
    graph = torch.stack([torch.stack([(one*two).sum().relu() for two in embeddings]).softmax(0) for one in embeddings])
    supports = [torch.eye(3,dtype=torch.float64)]
    if order>1:supports.append(graph)
    for _ in range(2,order):supports.append(2*graph@supports[-1]-supports[-2])
    values = reference.linear_in(other).relu();batches=[]
    for batch in range(2):
        rows=[]
        for node in range(3):
            result = sum(embeddings[node,index]*reference.bias_pool[index] for index in range(2))
            for hop,support in enumerate(supports):
                gathered = sum(support[node,other_node]*values[batch,other_node] for other_node in range(3))
                weights = sum(embeddings[node,index]*reference.weights_pool[index,hop] for index in range(2))
                result = result+gathered@weights
            rows.append(reference.linear_out(result).reshape(2,2).tanh())
        batches.append(torch.stack(rows))
    expected = torch.stack(batches)
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(source.grad,other.grad,rtol=2e-11,atol=2e-11)
    for (name,one),(_,two) in zip(module.named_parameters(),reference.named_parameters(),strict=True):
        torch.testing.assert_close(one.grad,two.grad,rtol=2e-11,atol=2e-11,msg=name)


class LinearF(nn.Module):
    def __init__(self):
        super().__init__();self.matrix=nn.Parameter(torch.tensor([[.1,.2],[-.3,.05]],dtype=torch.float64))
    def forward(self,source):return (source@self.matrix.T).unsqueeze(-1)


class ConstantG(nn.Module):
    def __init__(self):
        super().__init__();self.matrix=nn.Parameter(torch.tensor([[.7,-.2],[.1,.8]],dtype=torch.float64))
    def forward(self,source):return self.matrix.expand(*source.shape[:-1],2,2)


@pytest.mark.parametrize('adjoint', [False,True])
@pytest.mark.parametrize('method', ['rk4','dopri5'])
def test_real_coupled_solver_matches_matrix_exponential_and_all_state_parameter_gradients(adjoint,method):
    f,g = LinearF(),ConstantG()
    times = torch.tensor([0.,.3,1.],dtype=torch.float64)
    control = NaturalCubicSpline(times,natural_cubic_coefficients(times,times[None,None,:,None]))
    h0=torch.tensor([[[.3,-.5]]],dtype=torch.float64,requires_grad=True);z0=torch.tensor([[[.4,.2]]],dtype=torch.float64,requires_grad=True)
    settings=dict(method=method,adjoint=adjoint,step_size=.025 if method=='rk4' else None,rtol=1e-11,atol=1e-13)
    h,z=integrate(control,h0,z0,f,g,times,settings)
    expected_h = torch.stack([h0@torch.matrix_exp(f.matrix*time).T for time in times])
    expected_z = z0+(expected_h-h0)@g.matrix.T
    torch.testing.assert_close(h,expected_h,rtol=2e-9,atol=2e-9)
    torch.testing.assert_close(z,expected_z,rtol=2e-9,atol=2e-9)
    parameters=(h0,z0,*f.parameters(),*g.parameters())
    left=torch.autograd.grad(h.square().sum()+z.square().sum(),parameters,retain_graph=True)
    right=torch.autograd.grad(expected_h.square().sum()+expected_z.square().sum(),parameters)
    for one,two in zip(left,right):torch.testing.assert_close(one,two,rtol=2e-7,atol=2e-8)


class ConstantF(nn.Module):
    def __init__(self):
        super().__init__();self.matrix=nn.Parameter(torch.tensor([[.2,.3],[-.1,.4]],dtype=torch.float64))
    def forward(self,source):return self.matrix.expand(*source.shape[:-1],2,2)


@pytest.mark.parametrize('adjoint', [False,True])
def test_actual_solver_control_gradients_reach_all_coefficients_and_match_endpoint_identity(adjoint):
    f,g=ConstantF(),ConstantG();times=torch.tensor([0.,.4,1.],dtype=torch.float64)
    values=torch.tensor([[[[1.,2.],[.3,1.],[2.,-.5]]]],dtype=torch.float64,requires_grad=True)
    control=NaturalCubicSpline(times,natural_cubic_coefficients(times,values))
    h0=torch.tensor([[[.3,-.5]]],dtype=torch.float64,requires_grad=True);z0=torch.tensor([[[.4,.2]]],dtype=torch.float64,requires_grad=True)
    h,z=integrate(control,h0,z0,f,g,times,dict(method='rk4',adjoint=adjoint))
    increment=(values[:,:,-1]-values[:,:,0])@f.matrix.T
    expected_h=h0+increment;expected_z=z0+increment@g.matrix.T
    torch.testing.assert_close(h[-1],expected_h,rtol=2e-12,atol=2e-12)
    torch.testing.assert_close(z[-1],expected_z,rtol=2e-12,atol=2e-12)
    parameters=(values,h0,z0,*f.parameters(),*g.parameters())
    actual=torch.autograd.grad(h[-1].square().sum()+z[-1].square().sum(),parameters,retain_graph=True)
    expected=torch.autograd.grad(expected_h.square().sum()+expected_z.square().sum(),parameters)
    for one,two in zip(actual,expected):torch.testing.assert_close(one,two,rtol=2e-11,atol=2e-11)


@pytest.mark.parametrize('nodes,steps,horizon,features,outputs,order', [(1,2,1,3,2,1),(3,5,7,4,2,3)])
@pytest.mark.parametrize('adjoint', [False,True])
def test_arbitrary_windows_single_nodes_and_missing_controls_are_label_free_rng_free_and_differentiable(nodes,steps,horizon,features,outputs,order,adjoint):
    model=STGNCDE(metadata(nodes,features,outputs),steps,horizon,**{**SMALL,'cheb_k':order},solver=dict(adjoint=adjoint)).double().eval()
    source=torch.randn(2,steps,nodes,features,dtype=torch.float64);source[0,:,0,0]=torch.nan
    source.requires_grad_();before=torch.get_rng_state().clone()
    actual=model(dict(X=source))
    assert actual.shape==(2,horizon,nodes,outputs) and torch.isfinite(actual).all()
    torch.testing.assert_close(before,torch.get_rng_state(),rtol=0,atol=0)
    torch.testing.assert_close(model(dict(X=source,y=torch.full_like(actual,torch.nan))),actual,rtol=0,atol=0)
    torch.testing.assert_close(model(dict(X=source[:1])),actual[:1],rtol=2e-10,atol=2e-10)
    actual.square().mean().backward()
    assert torch.isfinite(source.grad).all() and not source.grad[source.isnan()].any()
    if features>outputs:assert source.grad[...,outputs:].abs().sum()>0


def configuration(root,name='run',**training):
    return dict(data=dict(dataset='CDETiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),cache=True,
        input_window=5,output_window=3,pad_training=False),model=dict(name='STGNCDE',params=SMALL),
        training={'epochs':3,'batch_size':8,'shuffle':True,'accumulation_steps':2,
            'scheduler':dict(name='step',interval='epoch',step_size=1,gamma=.7),**training},
        evaluation=dict(batch_size=5,save_predictions=True),runtime=dict(device='cpu',seed=17,num_threads=1,
            output_dir=str(root/'runs'),exp_id=name))


def same(left,right):
    if isinstance(left,torch.Tensor):torch.testing.assert_close(left,right,rtol=0,atol=0,equal_nan=True)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        assert type(left) is type(right) and len(left)==len(right)
        for one,two in zip(left,right,strict=True):same(one,two)
    else:assert left==right


def test_constructor_does_not_reset_user_seed_numpy_python_or_cudnn_flags(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Constructor must not reset user seed')
    monkeypatch.setattr(torch,'manual_seed',forbidden)
    before_numpy=np.random.get_state();before_python=random.getstate();flags=(torch.backends.cudnn.enabled,torch.backends.cudnn.deterministic)
    model=STGNCDE(metadata(),5,3,**SMALL)
    after_numpy=np.random.get_state()
    assert before_numpy[0]==after_numpy[0] and before_numpy[2:]==after_numpy[2:]
    np.testing.assert_array_equal(before_numpy[1],after_numpy[1])
    assert before_python==random.getstate() and flags==(torch.backends.cudnn.enabled,torch.backends.cudnn.deterministic)
    assert 'node_embeddings' not in dict(model.named_parameters())


def test_actual_ext_real_ids_raw_missing_targets_and_future_changes_do_not_change_training_updates(tmp_path):
    folder=pdformer_fixture(tmp_path/'raw','CDETiny',steps=120);(folder/'CDETiny.rel').unlink()
    path=folder/'CDETiny.dyna';frame=pd.read_csv(path);times=sorted(frame['time'].unique())
    pd.DataFrame(dict(ext_id=range(120),time=times,temperature=np.arange(120)*.1)).to_csv(folder/'CDETiny.ext',index=False)
    config=configuration(tmp_path,epochs=1);config['data']['features']={'load_external':True}
    context=make_context(config)
    from libcity.executor.train import train_loop
    try:
        assert tuple(context.bundle.metadata.info['node_ids'])==(3,71,108,400)
        assert (context.model.features,context.model.outputs)==(4,2)
        seen=set()
        for loader in (context.bundle.train,context.bundle.val,context.bundle.test):
            indices={int(index) for start in loader.dataset.target_starts for index in range(start,start+3)}
            assert not seen&indices;seen.update(indices)
        train_loop(context)
        expected=deepcopy(torch.load(context.directory/'checkpoints/last.pt',weights_only=True)['model'])
        scaler=(context.bundle.scaler.mean,context.bundle.scaler.std)
    finally:context.tracker.close()
    frame.loc[frame['time']>=times[72],['value_0','value_1','value_2']]+=1000
    frame.to_csv(path,index=False)
    config['runtime']['exp_id']='changed'
    config['data']['cache']=False
    context=make_context(config)
    try:
        train_loop(context)
        same(expected,torch.load(context.directory/'checkpoints/last.pt',weights_only=True)['model'])
        assert scaler==(context.bundle.scaler.mean,context.bundle.scaler.std)
    finally:context.tracker.close()


def test_cold_import_and_constructor_need_no_solver_and_missing_forward_reports_extra():
    script='''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0]=='torchdiffeq':raise ImportError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import torch
from libcity.data.bundle import DatasetMetadata
from libcity.model.traffic_flow_prediction.runtime_stgncde import STGNCDE
model=STGNCDE(DatasetMetadata('tiny',1,1,1,input_layout={'kind':'window'}),2,1,hidden_dim=2,hid_hid_dim=2,num_layers=1,embed_dim=2,cheb_k=1)
try:model({'X':torch.ones(1,2,1,1)})
except ImportError as error:assert '[ode]' in str(error)
else:raise AssertionError('Actual integration must require its real optional solver')
'''
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
