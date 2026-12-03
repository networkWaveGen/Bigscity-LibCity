"""Complete physical training periods and finite multivariate phase profiles."""
import numpy as np


def complete_period_indices(clock, end, interval, period_steps=0):
    clock = np.asarray(clock)
    if clock.ndim != 1 or clock.dtype.kind != 'M' or type(end) is not int or not 0 < end <= len(clock):
        raise ValueError('Physical periods require a datetime clock and a nonempty training prefix')
    if type(interval) is not int or interval < 1 or type(period_steps) is not int or period_steps < 0:
        raise ValueError('Physical period interval/length must be positive integer seconds/nonnegative steps')
    if not period_steps:
        if 86400 % interval:
            raise ValueError('Daily periods require an interval dividing one day')
        period_steps = 86400//interval
    observed = clock[:end].astype('datetime64[ns]')
    if np.isnat(observed).any() or np.any(np.diff(observed) <= np.timedelta64(0, 'ns')):
        raise ValueError('Physical period training clock must be finite and strictly increasing')
    ns = observed.astype(np.int64)
    quantum = interval*1_000_000_000
    offset = int(ns[0] % quantum)
    if np.any(ns % quantum != offset):
        raise ValueError('Physical period timestamps must follow one declared sampling grid')
    periods = ((ns-offset)//quantum)//period_steps
    _, starts, counts = np.unique(periods, return_index=True, return_counts=True)
    starts = starts[counts == period_steps]
    if not len(starts):
        raise ValueError('Training prefix has no complete physical period')
    indices = starts[:, None]+np.arange(period_steps)[None, :]
    return indices, dict(fit_steps=end, period_steps=period_steps, complete_periods=len(starts),
        selected_observations=int(indices.size), discarded_partial_or_missing_observations=end-int(indices.size),
        grid_offset_ns=offset, period_anchor='UTC epoch plus fixed sampling-grid offset')


def complete_period_profile(history, clock, end, interval, period_steps=0):
    """Return phase-first means/counts, preserving any node/feature dimensions."""
    history, clock = np.asarray(history, dtype=np.float64), np.asarray(clock)
    if history.ndim < 2 or not all(history.shape) or clock.ndim != 1 or len(history) != len(clock):
        raise ValueError('Physical profiles require aligned [time, ...observations] and a datetime clock')
    indices, report = complete_period_indices(clock, end, interval, period_steps)
    observed = history[indices]
    if np.isinf(observed).any():
        raise ValueError('Complete training periods cannot contain infinities')
    finite = np.isfinite(observed)
    counts = finite.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError('Period has phases/observations without finite complete training observations')
    values = np.where(finite, observed, 0.)
    peak = np.abs(values).max(axis=0)
    if np.any(peak > np.finfo(np.float64).max/len(indices)):
        scaled = np.divide(values, peak, out=np.zeros_like(values), where=peak > 0)
        mean = (scaled.sum(axis=0)/counts)*peak
    else:
        mean = values.sum(axis=0)/counts
    report.update(min_phase_observations=int(counts.min()), max_phase_observations=int(counts.max()),
                  policy='complete_physical_training_periods_finite_phase_mean')
    return mean, counts, report
