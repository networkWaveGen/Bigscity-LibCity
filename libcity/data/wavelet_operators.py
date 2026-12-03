"""Actual PyWavelets finite-window operators, prepared outside neural forward."""
from importlib.metadata import version
import warnings

import numpy as np


def build_wavelet_operators(steps, wave='coif1', level=1):
    if type(steps) is not int or steps < 1 or type(level) is not int or level < 1 or not isinstance(wave,str) or not wave:
        raise ValueError('STWave requires positive window/level and a discrete wavelet name')
    try:
        import pywt
    except ImportError as error:
        raise ImportError('Uncached STWave wavelet preparation requires libcity[wavelet] (PyWavelets>=1.8,<2)') from error
    wavelet = pywt.Wavelet(wave)

    def reconstruct(values):
        with warnings.catch_warnings():
            # Short windows have a defined symmetric transform; record this
            # condition rather than repeating a warning for every sample.
            warnings.filterwarnings('ignore',message='Level value of .* is too high: all coefficients will experience boundary effects.*',category=UserWarning)
            coefficients = pywt.wavedec(values,wavelet,mode='symmetric',level=level,axis=-1)
            low = pywt.waverec([coefficients[0]]+[None]*level,wavelet,mode='symmetric',axis=-1)
            high = pywt.waverec([None]+coefficients[1:],wavelet,mode='symmetric',axis=-1)
        return low,high

    low,high = reconstruct(np.eye(steps,dtype=np.float64))
    low_steps,high_steps = low.shape[-1],high.shape[-1]
    low,high = low[:,:steps].T.copy(),high[:,:steps].T.copy()
    missing = np.zeros((steps,steps),dtype=np.float64)
    np.fill_diagonal(missing,np.nan)
    missing_low,missing_high = reconstruct(missing)
    # Computational NaN dependencies can survive coefficient cancellations.
    # They cannot be inferred solely from nonzero entries of the final matrix.
    low_dependency = ~np.isfinite(missing_low[:,:steps].T)
    high_dependency = ~np.isfinite(missing_high[:,:steps].T)
    if low.shape!=(steps,steps) or high.shape!=(steps,steps) or not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError('PyWavelets produced invalid finite-window operators')
    return dict(low=low,high=high,low_dependency=low_dependency,high_dependency=high_dependency,
        diagnostics=dict(algorithm='pywavelets_symmetric_finite_window_v1',wavelet=wave,level=level,
            steps=steps,low_reconstructed_steps=low_steps,high_reconstructed_steps=high_steps,
            low_cropped_steps=low_steps-steps,high_cropped_steps=high_steps-steps,
            filter_length=wavelet.dec_len,boundary_dominated=level>pywt.dwt_max_level(steps,wavelet.dec_len),
            backend_module_version=pywt.__version__,backend_distribution_version=version('PyWavelets'),
            reconstruction_error=float(np.abs(low+high-np.eye(steps)).max())))
