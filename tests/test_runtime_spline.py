"""Independent SciPy splines and corrected original missing-control references."""
import ast
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model.runtime_spline import NaturalCubicSpline, natural_cubic_coefficients


def original_module():
    path = Path(__file__).resolve().parents[1]/'libcity/model/traffic_flow_prediction/STGNCDE.py'
    definitions = [node for node in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(node,(ast.ClassDef,ast.FunctionDef))]
    namespace = dict(math=math,np=np,torch=torch,nn=nn,F=F,AbstractTrafficStateModel=AbstractTrafficStateModel)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(path),'exec'),namespace)
    # The source has an unresolved misc.cheap_stack name on every NaN path.
    # Correct that name only; retain its scalar interpolation implementation.
    namespace['misc'] = SimpleNamespace(cheap_stack=namespace['cheap_stack'])
    return namespace


@pytest.mark.parametrize('steps', [2,3,7,12])
@pytest.mark.parametrize('missing', [False,True])
def test_complete_coefficients_values_derivatives_and_all_input_gradients_match_original(steps, missing):
    generator = torch.Generator().manual_seed(73)
    times = torch.cumsum(torch.rand(steps,generator=generator,dtype=torch.float64)+.3,0)
    source = torch.randn(2,3,steps,4,generator=generator,dtype=torch.float64)
    if missing:
        source[0,0,:,0] = torch.nan
        source[0,1,0,1] = torch.nan
        source[0,1,-1,2] = torch.nan
        if steps>2: source[1,0,1:-1,3] = torch.nan
    source.requires_grad_(); reference = source.detach().clone().requires_grad_()
    actual = natural_cubic_coefficients(times,source)
    legacy = original_module()
    expected = legacy['natural_cubic_spline_coeffs'](times,reference)
    for one,two in zip(actual,expected):torch.testing.assert_close(one,two,rtol=2e-11,atol=2e-11)
    native,old = NaturalCubicSpline(times,actual),legacy['NaturalCubicSpline'](times,expected)
    for time in [times[0]-.2,*times,(times[0]+times[-1])/2,times[-1]+.2]:
        torch.testing.assert_close(native.evaluate(time),old.evaluate(time),rtol=3e-11,atol=3e-11)
        torch.testing.assert_close(native.derivative(time),old.derivative(time),rtol=3e-11,atol=3e-11)
    sum(part.square().mean() for part in actual).backward()
    sum(part.square().mean() for part in expected).backward()
    torch.testing.assert_close(source.grad,reference.grad,rtol=3e-10,atol=3e-10)
    assert torch.isfinite(source.grad).all()
    if missing: assert not source.grad[source.isnan()].any()


@pytest.mark.parametrize('pattern', ['complete','internal','start','end','single','all'])
def test_scipy_independent_natural_spline_coefficients_missing_endpoint_policy_and_extrapolation(pattern):
    times = torch.tensor([-.7,0.,.2,.8,2.,5.],dtype=torch.float64)
    values = torch.tensor([3.,-1.,4.,2.,-2.,1.],dtype=torch.float64)
    if pattern=='internal':values[[1,3]]=torch.nan
    elif pattern=='start':values[:2]=torch.nan
    elif pattern=='end':values[-2:]=torch.nan
    elif pattern=='single':values[:]=torch.nan;values[3]=2.
    elif pattern=='all':values[:]=torch.nan
    before = values.clone()
    coefficients = natural_cubic_coefficients(times,values[:,None])
    spline = NaturalCubicSpline(times,coefficients)
    observed = np.isfinite(values.numpy())
    if not observed.any():
        for part in coefficients:assert not part.any()
        assert spline.derivative(1.).item()==spline.evaluate(1.).item()==0.
        return
    raw = values.numpy().copy()
    raw[0] = raw[np.flatnonzero(observed)[0]];raw[-1] = raw[np.flatnonzero(observed)[-1]]
    known = np.isfinite(raw)
    reference = CubicSpline(times.numpy()[known],raw[known],bc_type='natural')
    for query in np.linspace(-1.,5.5,17):
        np.testing.assert_allclose(spline.evaluate(float(query)).numpy(),reference(query),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(spline.derivative(float(query)).numpy(),reference(query,1),rtol=2e-12,atol=2e-12)
    # Coefficients at each dense-grid interval are derivatives of the same
    # sparse observed-knot spline, not a linearly imputed approximation.
    for index in range(len(times)-1):
        query = times[index].item()
        for part,expected in zip(coefficients,(reference(query),reference(query,1),reference(query,2),reference(query,3)/2)):
            np.testing.assert_allclose(part[index].numpy(),expected,rtol=3e-12,atol=3e-12)
    torch.testing.assert_close(values,before,rtol=0,atol=0,equal_nan=True)


def test_control_value_jacobian_matches_independent_scipy_finite_differences():
    times = torch.tensor([0.,.3,1.,2.,4.],dtype=torch.float64)
    values = torch.tensor([1.,-2.,.5,3.,2.],dtype=torch.float64,requires_grad=True)
    spline = NaturalCubicSpline(times,natural_cubic_coefficients(times,values[:,None]))
    objective = spline.evaluate(.7).sum()+.4*spline.derivative(1.6).sum()
    gradient, = torch.autograd.grad(objective,values)
    expected = []
    for index in range(len(values)):
        one,two = values.detach().numpy().copy(),values.detach().numpy().copy()
        one[index]+=1e-6;two[index]-=1e-6
        left,right = [CubicSpline(times.numpy(),part,bc_type='natural') for part in (one,two)]
        expected.append(((left(.7)+.4*left(1.6,1))-(right(.7)+.4*right(1.6,1)))/2e-6)
    np.testing.assert_allclose(gradient.numpy(),expected,rtol=2e-8,atol=2e-9)


def test_half_precision_autocast_uses_finite_float32_coefficients_and_gradients():
    times = torch.arange(5,dtype=torch.bfloat16)
    values = torch.tensor([[[1.,2.],[3.,1.],[2.,4.],[0.,3.],[1.,5.]]],dtype=torch.bfloat16,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16):coefficients = natural_cubic_coefficients(times,values)
    assert all(part.dtype==torch.float32 and torch.isfinite(part).all() for part in coefficients)
    reference = natural_cubic_coefficients(times.float(),values.detach().float())
    for one,two in zip(coefficients,reference):torch.testing.assert_close(one,two,rtol=0,atol=0)
    native,expected = NaturalCubicSpline(times,coefficients),NaturalCubicSpline(times.float(),reference)
    torch.testing.assert_close(native.derivative(.731),expected.derivative(.731),rtol=0,atol=0)
    sum(part.square().mean() for part in coefficients).backward()
    assert torch.isfinite(values.grad).all()


def test_nonuniform_control_and_time_gradients_pass_double_precision_gradcheck():
    times = torch.tensor([0.,.3,1.,2.],dtype=torch.float64,requires_grad=True)
    values = torch.tensor([[1.],[2.],[-1.],[3.]],dtype=torch.float64,requires_grad=True)
    def objective(clock,control):
        spline = NaturalCubicSpline(clock,natural_cubic_coefficients(clock,control))
        return spline.evaluate(.7)+spline.derivative(1.3)
    assert torch.autograd.gradcheck(objective,(times,values),eps=1e-6,atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('problem', ['huge_gap','tiny_gap','huge_values'])
def test_unrepresentable_time_units_or_control_coefficients_fail_explicitly(problem):
    times = torch.tensor([0.,1.,2.],dtype=torch.float64)
    values = torch.ones(3,1,dtype=torch.float64)
    if problem=='huge_gap':times*=1e200
    elif problem=='tiny_gap':times*=1e-200
    else:values[:,0]=torch.tensor([1e308,-1e308,1e308],dtype=torch.float64)
    with pytest.raises(ValueError):natural_cubic_coefficients(times,values)


def test_spline_component_has_no_optional_solver_import():
    script = '''import builtins
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name.split('.')[0] in ('torchdiffeq','torchcde'):raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__=blocked
import torch
from libcity.model.runtime_spline import natural_cubic_coefficients
assert all(torch.isfinite(part).all() for part in natural_cubic_coefficients(torch.arange(3.).float(),torch.ones(2,3,1)))
'''
    result = subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
