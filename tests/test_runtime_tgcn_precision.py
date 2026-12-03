"""TGCN shares CUDA's sparse AMP restriction, without changing dense AMP."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from libcity.model.traffic_speed_prediction.runtime_baselines import TGCNCell


def test_double_precision_graph_projection_and_all_gradients_match_dense_node_formula():
    module=TGCNCell(np.array([[0.,.2,.8],[1.,0.,0.],[.5,.5,0.]]),2,3).double()
    reference=deepcopy(module)
    inputs=torch.randn(2,3,2,dtype=torch.float64,requires_grad=True)
    state=torch.randn(2,3,3,dtype=torch.float64,requires_grad=True)
    other_inputs=inputs.detach().clone().requires_grad_();other_state=state.detach().clone().requires_grad_()
    actual=module.graph_project(inputs,state,module.weights_0,module.bias_0)
    features=torch.cat((other_inputs,other_state),-1);graph=reference.normalized_adj.to_dense()
    aggregate=torch.stack([sum(graph[node,other]*features[:,other] for other in range(3)) for node in range(3)],1)
    expected=aggregate@reference.weights_0+reference.bias_0
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12)
    actual.square().mean().backward();expected.square().mean().backward()
    for one,two in ((inputs,other_inputs),(state,other_state),(module.weights_0,reference.weights_0),(module.bias_0,reference.bias_0)):
        torch.testing.assert_close(one.grad,two.grad,rtol=2e-11,atol=2e-11)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_low_precision_inputs_and_cpu_autocast_never_enter_sparse_half_kernel(monkeypatch,dtype):
    module=TGCNCell(np.ones((3,3)),2,3)
    inputs=torch.randn(2,3,2).to(dtype).requires_grad_();state=torch.randn(2,3,3).to(dtype).requires_grad_()
    original=torch.sparse.mm;calls=[]
    def checked(graph,values):
        assert not torch.is_autocast_enabled('cpu') and graph.dtype==values.dtype==torch.float32
        calls.append(True);return original(graph,values)
    monkeypatch.setattr(torch.sparse,'mm',checked)
    with torch.autocast('cpu',dtype=torch.bfloat16):prediction=module(inputs,state)
    prediction.square().mean().backward()
    assert len(calls)==2 and torch.isfinite(prediction).all()
    assert torch.isfinite(inputs.grad).all() and torch.isfinite(state.grad).all()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in module.parameters())
