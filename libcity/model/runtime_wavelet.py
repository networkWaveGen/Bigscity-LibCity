"""Tensor-only application of prepared finite-window wavelet operators."""
import torch


def apply_time_operator(values,operator,dependency=None):
    if values.ndim!=4 or operator.ndim!=2 or operator.shape!=(values.shape[1],values.shape[1]):
        raise ValueError('Wavelet inputs require [B,T,N,F] and an aligned square time operator')
    if dependency is not None and (dependency.dtype!=torch.bool or dependency.shape!=operator.shape):
        raise ValueError('Wavelet missing-value dependency must be an aligned boolean matrix')
    with torch.autocast(values.device.type,enabled=False):
        source=values.float() if values.dtype in (torch.float16,torch.bfloat16) else values
        matrix=operator.to(device=source.device,dtype=source.dtype)
        if dependency is None:
            return torch.einsum('st,btnf->bsnf',matrix,source)
        finite=torch.isfinite(source)
        result=torch.einsum('st,btnf->bsnf',matrix,torch.where(finite,source,0.))
        affected=torch.einsum('st,btnf->bsnf',dependency.to(device=source.device,dtype=source.dtype),(~finite).to(source.dtype))>0
        return result.masked_fill(affected,torch.nan)
