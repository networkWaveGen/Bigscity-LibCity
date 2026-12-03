"""Log normalization stays differentiable and preserves NumPy/Tensor semantics."""
import numpy as np
import pytest
import torch

from libcity.pipeline.experiment import run_experiment
from libcity.testing.fixtures import atomic_fixture
from libcity.utils.normalization import LogScaler
from runtime_helpers import tiny_config


@pytest.mark.parametrize('eps',[.999,.2])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_tensor_log_and_exp_preserve_dtype_device_values_and_analytic_gradients(eps,dtype):
    scaler=LogScaler(eps)
    values=torch.tensor([-.1,0.,.5,3.],dtype=dtype,requires_grad=True)
    normalized=scaler.transform(values)
    assert isinstance(normalized,torch.Tensor) and normalized.dtype==dtype and normalized.device==values.device
    torch.testing.assert_close(normalized,torch.tensor(np.log(values.detach().numpy()+eps),dtype=dtype))
    normalized.sum().backward()
    torch.testing.assert_close(values.grad,1/(values.detach()+eps))
    encoded=normalized.detach().requires_grad_();raw=scaler.inverse_transform(encoded)
    assert isinstance(raw,torch.Tensor) and raw.dtype==dtype and raw.device==encoded.device
    torch.testing.assert_close(raw,values.detach(),rtol=2e-6,atol=2e-6)
    raw.sum().backward();torch.testing.assert_close(encoded.grad,torch.exp(encoded.detach()))


@pytest.mark.parametrize('eps',[.999,.2])
def test_numpy_path_retains_original_formula_and_missing_values(eps):
    scaler=LogScaler(eps);values=np.array([-.1,0.,.5,3.,np.nan])
    normalized=scaler.transform(values)
    assert isinstance(normalized,np.ndarray)
    np.testing.assert_allclose(normalized,np.log(values+eps),equal_nan=True)
    np.testing.assert_allclose(scaler.inverse_transform(normalized),values,atol=1e-14,equal_nan=True)


def test_log_scaling_allows_gradient_based_training(tmp_path):
    atomic_fixture(tmp_path/'raw',steps=70)
    def config(name,epochs):
        value=tiny_config(tmp_path,name,epochs=epochs,batch_size=8,shuffle=True)
        value['data']['scaler']={'name':'log'}
        return value
    full=run_experiment('train',config=config('full',1))
    assert np.isfinite(list(full.metrics.values())).all()
