"""A CPU-backed restricted-device stand-in verifies transfer before Float64.

This exercises device-ordering code, not actual Metal kernels or MPS hardware.
"""
from types import SimpleNamespace

import pytest
import torch

from libcity.data.bundle import DatasetMetadata
from libcity.evaluator import runtime_metrics
from libcity.evaluator.runtime_risk import RiskMetrics
from libcity.executor.road_reconstruction import ReconstructionLoss,evaluate_reconstruction
from libcity.executor.task_evaluation import ETALoss,evaluate_task
from libcity.utils.normalization import NoneScaler


class RestrictedMpsTensor(torch.Tensor):
    transfers=[]

    @staticmethod
    def __new__(cls,values):return torch.Tensor._make_subclass(cls,values.detach().clone(),False)

    @property
    def device(self):return torch.device('mps')

    def cpu(self,*args,**kwargs):
        type(self).transfers.append('cpu')
        return self.as_subclass(torch.Tensor).cpu(*args,**kwargs)

    def double(self,*args,**kwargs):raise RuntimeError('Restricted MPS device cannot allocate Float64')

    def to(self,*args,**kwargs):
        if torch.float64 in args or kwargs.get('dtype')==torch.float64:
            raise RuntimeError('Restricted MPS device cannot allocate Float64')
        return super().to(*args,**kwargs)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_cpu_metric_tensor_preserves_values_and_detaches_gradients(dtype):
    source=torch.tensor([.25,2.,17.],dtype=dtype,requires_grad=True)
    result=runtime_metrics.metric_tensor(source)
    assert result.device.type=='cpu' and result.dtype==torch.float64 and not result.requires_grad
    torch.testing.assert_close(result,source.detach().double())


@pytest.mark.parametrize('mode',['single','average'])
@pytest.mark.parametrize('mask',[None,0.])
def test_forecast_metrics_move_restricted_inputs_to_cpu_before_double(mode,mask):
    target=torch.tensor([[[[0.],[2.]],[[3.],[float('nan')]]],[[[7.],[11.]],[[13.],[17.]]]])
    prediction=torch.nan_to_num(target,nan=0.)+.25
    names=['MAE','MSE','RMSE','MAPE','R2','EVAR']
    expected=runtime_metrics.ForecastMetrics(names,mask,mode);expected.update(prediction,target)
    RestrictedMpsTensor.transfers.clear()
    actual=runtime_metrics.ForecastMetrics(names,mask,mode)
    actual.update(RestrictedMpsTensor(prediction[:1]),RestrictedMpsTensor(target[:1]))
    actual.update(RestrictedMpsTensor(prediction[1:]),RestrictedMpsTensor(target[1:]))
    assert len(RestrictedMpsTensor.transfers)==4
    assert actual.statistics.device.type=='cpu' and actual.statistics.dtype==torch.float64
    assert actual.compute()==pytest.approx(expected.compute(),rel=2e-12,abs=2e-12)


@pytest.mark.parametrize('mode',['single','average'])
def test_risk_regression_and_rankings_use_same_safe_transfer(mode):
    target=torch.tensor([[[[0.],[2.],[3.]],[[1.],[float('nan')],[5.]]]])
    prediction=torch.tensor([[[[.2],[3.],[2.]],[[2.],[4.],[6.]]]])
    names=['MAE','Precision','Recall','F1-Score','MAP','PCC']
    expected=RiskMetrics(names,[1,1,0],topk=2,mode=mode);expected.update(prediction,target)
    actual=RiskMetrics(names,[1,1,0],topk=2,mode=mode)
    actual.update(RestrictedMpsTensor(prediction),RestrictedMpsTensor(target))
    assert actual.compute()==pytest.approx(expected.compute(),rel=2e-12,abs=2e-12)


class Fixed(torch.nn.Module):
    def __init__(self,prediction):super().__init__();self.prediction=prediction
    def forward(self,_batch):return self.prediction


@pytest.mark.parametrize('task',['eta','road'])
def test_eta_and_road_evaluators_use_safe_metric_transfer(task):
    target=torch.tensor([[10.],[20.]])
    prediction=RestrictedMpsTensor(torch.tensor([[12.],[18.]]))
    kind='planned_route' if task=='eta' else 'node_reconstruction'
    metadata=DatasetMetadata('device',input_layout=dict(kind=kind))
    bundle=SimpleNamespace(metadata=metadata,scaler=NoneScaler())
    loss=(ETALoss if task=='eta' else ReconstructionLoss)(bundle,dict(name='mae'))
    batch=dict(y=target,y_raw=target,node_features=torch.ones(2,1),node_indices=torch.tensor([0,1]))
    evaluation=dict(metrics=['MAE','MSE','RMSE'],save_predictions=False)
    result=(evaluate_task if task=='eta' else evaluate_reconstruction)(Fixed(prediction),[batch],
        device=torch.device('cpu'),loss_fn=loss,evaluation=evaluation)
    assert result.metrics==pytest.approx(dict(MAE=2.,MSE=4.,RMSE=2.,loss=2.))
