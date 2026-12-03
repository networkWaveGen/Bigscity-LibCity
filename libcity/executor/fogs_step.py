"""Original trend and optional bias objectives, separated from raw validation."""
import torch
from torch.nn import functional as F

from libcity.data.fogs_bundle import bind_baseline_profile
from libcity.executor.evaluate import ForecastLoss,StepResult,evaluate_loop


class FOGSLoss(ForecastLoss):
    def __init__(self,bundle,config):
        if config['name']!='fogs': raise ValueError('FOGS requires its explicit fogs objective')
        super().__init__(dict(name='masked_mae',mask_value=config.get('validation_mask_value',0.)),bundle.scaler,bundle.metadata.output_dim)


def auxiliary_step(loss_fn):
    def step(model,batch,state):
        inputs=loss_fn.inputs(batch);prediction,aux=model.forward_with_aux(inputs)
        target=batch['y_raw'];valid=torch.isfinite(target);count=int(valid.sum().item())
        if prediction.shape!=target.shape: raise ValueError('FOGS prediction and original targets must have matching axes')
        if not count: return StepResult(prediction[valid].sum(),0)
        if model.use_trend:
            baseline=inputs['history_features'][:,None].expand_as(target)
            relative=(target[valid]-baseline[valid])/baseline[valid]
            latent=aux['latent'][valid]
            if latent.dtype in (torch.float16,torch.bfloat16): latent=latent.float()
            if not torch.isfinite(latent).all() or not torch.isfinite(relative).all():
                raise ValueError('FOGS trend objective contains nonfinite valid values')
            objective=(latent-relative).abs().mean()
            if model.trend_embedding:
                bias=aux['bias'][valid]
                if bias.dtype in (torch.float16,torch.bfloat16): bias=bias.float()
                if not torch.isfinite(bias).all(): raise ValueError('FOGS bias contains nonfinite valid values')
                objective=objective+(bias-(relative-latent)*baseline[valid]).abs().mean()
        else:
            raw,truth=loss_fn.raw(prediction,batch['y'],target)
            if not torch.isfinite(raw[valid]).all(): raise ValueError('FOGS level forecast contains nonfinite valid values')
            objective=F.smooth_l1_loss(raw[valid],truth[valid])
        return StepResult(objective,count)
    return step


def evaluate(model,loader,**options):
    bind_baseline_profile(model,loader)
    return evaluate_loop(model,loader,**options)
