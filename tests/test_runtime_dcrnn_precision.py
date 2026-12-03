"""Sparse diffusion precision is independent of AMP's dense projection policy."""
from copy import deepcopy

import pytest
import torch

from libcity.model.traffic_speed_prediction.runtime_dcrnn import DiffusionLinear


def layer(depth,dtype):
    graphs=[torch.tensor([[0.,.2,.8],[1.,0.,0.],[.5,.5,0.]],dtype=dtype).to_sparse(),
            torch.tensor([[.3,0.,.7],[0.,1.,0.],[.2,.8,0.]],dtype=dtype).to_sparse()]
    return DiffusionLinear(3,depth,graphs,2,2,3).to(dtype)


def dense_reference(module,inputs,hidden):
    count=len(inputs)
    values=torch.cat((inputs.reshape(count,3,-1),hidden.reshape(count,3,-1)),-1)
    x0=values.permute(1,2,0).reshape(3,-1);terms=[x0]
    def product(graph,source):
        return torch.stack([sum(graph[node,other]*source[other] for other in range(3)) for node in range(3)])
    if module.depth:
        for name in module.names:
            graph=getattr(module,name).to_dense()
            x1=product(graph,x0);terms.append(x1)
            for _ in range(2,module.depth+1):
                x2=2*product(graph,x1)-x0;terms.append(x2);x1,x0=x2,x1
    basis=torch.stack(terms).reshape(module.matrices,3,4,count).permute(3,1,2,0).reshape(count*3,-1)
    return (basis@module.weight+module.biases).reshape(count,-1)


@pytest.mark.parametrize('depth',[0,1,2])
def test_double_precision_sparse_diffusion_and_all_gradients_match_dense_node_formula(depth):
    native=layer(depth,torch.float64);reference=deepcopy(native)
    inputs=torch.randn(2,6,dtype=torch.float64,requires_grad=True);hidden=torch.randn_like(inputs,requires_grad=True)
    other_inputs=inputs.detach().clone().requires_grad_();other_hidden=hidden.detach().clone().requires_grad_()
    actual=native(inputs,hidden);expected=dense_reference(reference,other_inputs,other_hidden)
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12)
    actual.square().sum().backward();expected.square().sum().backward()
    for one,two in ((inputs,other_inputs),(hidden,other_hidden),*zip(native.parameters(),reference.parameters())):
        torch.testing.assert_close(one.grad,two.grad,rtol=2e-11,atol=2e-11)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('depth',[1,2])
def test_amp_sparse_kernels_receive_only_float32_with_autocast_disabled(monkeypatch,dtype,depth):
    native=layer(depth,torch.float32)
    inputs=torch.randn(2,6).to(dtype).requires_grad_();hidden=torch.randn(2,6).to(dtype).requires_grad_()
    original=torch.sparse.mm;calls=[]
    def checked(graph,values):
        assert not torch.is_autocast_enabled('cpu')
        assert graph.dtype==values.dtype==torch.float32
        calls.append(values.dtype)
        return original(graph,values)
    monkeypatch.setattr(torch.sparse,'mm',checked)
    with torch.autocast('cpu',dtype=torch.bfloat16):actual=native(inputs,hidden)
    actual.square().mean().backward()
    assert len(calls)==len(native.names)*depth
    assert torch.isfinite(actual).all() and torch.isfinite(inputs.grad).all() and torch.isfinite(hidden.grad).all()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in native.parameters())
