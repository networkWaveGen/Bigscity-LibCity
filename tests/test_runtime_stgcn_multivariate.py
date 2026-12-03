"""STGCN rolls targets, observed covariates and known-future channels separately."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from libcity.config.runtime import load_config
from libcity.data.bundle import DatasetMetadata,prepare_traffic
from libcity.executor.evaluate import model_inputs
from libcity.model.traffic_speed_prediction.runtime_stgcn import STGCN
from libcity.testing.fixtures import periodic_fixture

PARAMS=dict(Ks=2,Kt=2,blocks=[[1,4,4],[4,4,4]],dropout=0.)


def configuration(root,name='train',outputs=1,calendar=True,epochs=1):
    return dict(data=dict(dataset='Tiny',data_dir=str(root/'raw'),cache_dir=str(root/'cache'),
            input_window=12,output_window=3,pad_training=False,features=dict(time_in_day=calendar)),
        model=dict(name='STGCN',params=deepcopy(PARAMS)),training=dict(epochs=epochs,batch_size=8),
        runtime=dict(device='cpu',seed=17,exp_id=name,output_dir=str(root/'runs')))


@pytest.mark.parametrize('outputs',[1,2])
@pytest.mark.parametrize('calendar',[False,True])
def test_real_multivariate_rollout_retains_observations_and_updates_only_known_channels(tmp_path,outputs,calendar):
    periodic_fixture(tmp_path/'raw',name='Tiny',steps=70,features=3,outputs=outputs)
    config=load_config(config=configuration(tmp_path,outputs=outputs,calendar=calendar))
    bundle=prepare_traffic(config['data'],config['training'],config['evaluation'],17)
    batch=next(iter(bundle.val));inputs=model_inputs(batch,outputs)
    history=inputs['X'].clone()
    model=STGCN(metadata=bundle.metadata,input_window=12,output_window=3,**PARAMS).eval()
    seen=[]
    hook=model.st_conv1.register_forward_pre_hook(lambda _module,args:seen.append(args[0].detach().permute(0,2,3,1).clone()))
    try:prediction=model(inputs)
    finally:hook.remove()
    assert prediction.shape==(len(history),3,4,outputs) and torch.isfinite(prediction).all()
    torch.testing.assert_close(inputs['X'],history,rtol=0,atol=0)
    observed=list(range(outputs,3))
    for step in range(1,3):
        torch.testing.assert_close(seen[step][:,-1:,:,:outputs],prediction[:,step-1:step].detach())
        torch.testing.assert_close(seen[step][:,-1:,:,observed],history[:,-1:,:,observed],rtol=0,atol=0)
        if calendar:
            torch.testing.assert_close(seen[step][:,-1:,:,3:],inputs['future_features'][:,step-1:step],rtol=0,atol=0)
    poisoned={**inputs,'y':torch.full_like(batch['y'],float('nan')),'y_raw':torch.full_like(batch['y_raw'],1e9)}
    torch.testing.assert_close(model(poisoned),prediction,rtol=0,atol=0)
    prediction.square().mean().backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_noncontiguous_known_feature_order_and_unknown_observation_persistence():
    metadata=DatasetMetadata('ordered',3,5,2,np.ones((3,3)),input_layout={'future_feature_indices':[4,2]})
    model=STGCN(metadata=metadata,input_window=12,output_window=3,**PARAMS).eval()
    history=torch.randn(2,12,3,5);future=torch.randn(2,3,3,2)
    seen=[]
    handle=model.st_conv1.register_forward_pre_hook(lambda _module,args:seen.append(args[0].detach().permute(0,2,3,1).clone()))
    try:prediction=model(dict(X=history,future_features=future))
    finally:handle.remove()
    for step in range(1,3):
        torch.testing.assert_close(seen[step][:,-1,:,4],future[:,step-1,:,0])
        torch.testing.assert_close(seen[step][:,-1,:,2],future[:,step-1,:,1])
        torch.testing.assert_close(seen[step][:,-1,:,3],history[:,-1,:,3])
    assert prediction.shape==(2,3,3,2)
    with pytest.raises(ValueError,match='future_features'):model(dict(X=history))
