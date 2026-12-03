"""The shared ASTGNN attention mask must be representable in its logits dtype."""
import math

import pytest
import torch

from libcity.model.traffic_flow_prediction.ASTGNN import attention


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_causal_mask_values_probabilities_and_gradients_across_attention_dtypes(dtype):
    query=torch.tensor([[[[.25,-.5],[.75,.25],[-.2,.8]]]],dtype=dtype,requires_grad=True)
    key=torch.tensor([[[[.5,.1],[-.4,.3],[.7,-.2]]]],dtype=dtype,requires_grad=True)
    value=torch.tensor([[[[.2,.9],[.5,-.3],[.6,.1]]]],dtype=dtype,requires_grad=True)
    mask=torch.ones(3,3,dtype=torch.bool).tril()
    result,probability=attention(query,key,value,mask=mask)
    scores=torch.stack([torch.stack([(query.detach().double()[0,0,i]*key.detach().double()[0,0,j]).sum()/math.sqrt(2) for j in range(3)]) for i in range(3)])
    expected_probability=torch.softmax(scores.masked_fill(~mask,float('-inf')),dim=-1)
    expected=expected_probability@value.detach().double()[0,0]
    tolerance=5e-3 if dtype in (torch.float16,torch.bfloat16) else 2e-6 if dtype==torch.float32 else 2e-12
    torch.testing.assert_close(result[0,0].double(),expected,rtol=tolerance,atol=tolerance)
    torch.testing.assert_close(probability[0,0].double(),expected_probability,rtol=tolerance,atol=tolerance)
    assert torch.count_nonzero(probability[0,0][~mask])==0
    result.square().mean().backward()
    assert all(torch.isfinite(tensor.grad).all() for tensor in (query,key,value))
