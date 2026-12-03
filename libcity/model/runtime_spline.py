"""Differentiable natural cubic controls, including per-channel missing knots."""
import torch


def _finite_coefficients(times, paths):
    """Parallel Thomas solve; paths have time in their last dimension."""
    inverse = (times[1:]-times[:-1]).reciprocal()
    differences = 3*(paths[..., 1:]-paths[..., :-1])
    scaled = differences*inverse.square()
    zero = torch.zeros_like(times[:1])
    diagonal = 2*(torch.cat((inverse, zero))+torch.cat((zero, inverse)))
    rhs = torch.cat((scaled, torch.zeros_like(scaled[..., :1])), -1)+torch.cat((torch.zeros_like(scaled[..., :1]), scaled), -1)
    pivots, reduced = [diagonal[0]], [rhs[..., 0]]
    for index in range(1, len(times)):
        ratio = inverse[index-1]/pivots[-1]
        pivots.append(diagonal[index]-ratio*inverse[index-1])
        reduced.append(rhs[..., index]-ratio*reduced[-1])
    solution = [reduced[-1]/pivots[-1]]
    for index in range(len(times)-2, -1, -1):
        solution.append((reduced[index]-inverse[index]*solution[-1])/pivots[index])
    derivatives = torch.stack(solution[::-1], -1)
    left, right = derivatives[..., :-1], derivatives[..., 1:]
    return (paths[..., :-1], left,
            (2*differences*inverse-4*left-2*right)*inverse,
            (-2*differences*inverse+3*(left+right))*inverse.square())


def natural_cubic_coefficients(times, values):
    """Return a,b,2c,3d for values [..., time, channels], without mutation.

    Missing endpoints copy the nearest observation before fitting, internal
    missing knots are interpolated by that spline, and entirely missing
    channels are zero. Channels sharing a missingness mask are solved together.
    """
    if (not isinstance(times, torch.Tensor) or not isinstance(values, torch.Tensor)
            or not times.is_floating_point() or not values.is_floating_point()
            or times.device != values.device or times.dtype != values.dtype):
        raise ValueError('Spline times/values must be floating tensors on the same device with the same dtype')
    if (times.ndim != 1 or len(times) < 2 or values.ndim < 2 or not all(values.shape)
            or values.shape[-2] != len(times)):
        raise ValueError('Spline needs at least two aligned time knots and nonempty [..., time, channels] values')
    with torch.autocast(values.device.type, enabled=False):
        if times.dtype in (torch.float16, torch.bfloat16):
            times, values = times.float(), values.float()
        gaps = times[1:]-times[:-1]
        squared_inverse = gaps.reciprocal().square()
        if (not torch.isfinite(times).all() or not torch.isfinite(gaps).all() or torch.any(gaps <= 0)
                or not torch.isfinite(squared_inverse).all() or torch.any(squared_inverse == 0) or torch.isinf(values).any()):
            raise ValueError('Spline times must be finite and strictly increasing; values may contain NaN but not infinity')
        shape = values.shape[:-2]+(values.shape[-1], len(times)-1)
        paths = values.transpose(-1, -2).reshape(-1, len(times))
        known = ~paths.isnan()
        if known.all():
            result = _finite_coefficients(times, paths)
        else:
            masks, inverse = torch.unique(known, dim=0, return_inverse=True)
            pieces, orders = [[], [], [], []], []
            for group, mask in enumerate(masks):
                rows = torch.nonzero(inverse == group, as_tuple=True)[0]
                selected = paths.index_select(0, rows)
                observed = torch.nonzero(mask, as_tuple=True)[0]
                if not len(observed):
                    zero = torch.nan_to_num(selected[..., :-1])*0
                    coefficients = (zero, zero, zero, zero)
                else:
                    endpoints = mask.clone(); endpoints[0] = True; endpoints[-1] = True
                    knots = torch.nonzero(endpoints, as_tuple=True)[0]
                    sources = knots.clone()
                    if not mask[0]: sources[0] = observed[0]
                    if not mask[-1]: sources[-1] = observed[-1]
                    knot_times = times.index_select(0, knots)
                    fitted = _finite_coefficients(knot_times, selected.index_select(1, sources))
                    index = (torch.searchsorted(knot_times, times[:-1], right=True)-1).clamp(0, len(knots)-2)
                    a, b, two_c, three_d = [part.index_select(1, index) for part in fitted]
                    delta = times[:-1]-knot_times[index]
                    coefficients = (a+delta*(b+delta*(two_c/2+delta*three_d/3)),
                                    b+delta*(two_c+delta*three_d), two_c+2*delta*three_d, three_d)
                orders.append(rows)
                for destination, part in zip(pieces, coefficients, strict=True): destination.append(part)
            order = torch.cat(orders).argsort()
            result = tuple(torch.cat(parts).index_select(0, order) for parts in pieces)
        if any(not torch.isfinite(part).all() for part in result):
            raise ValueError('Spline coefficients overflowed; rescale control values or time units')
        return tuple(part.reshape(shape).transpose(-1, -2) for part in result)


class NaturalCubicSpline:
    """A forward-local control; extrapolate endpoint polynomials like the source."""
    def __init__(self, times, coefficients):
        if times.dtype in (torch.float16, torch.bfloat16): times = times.float()
        self.times, self.coefficients = times, coefficients

    def _parts(self, time):
        time = torch.as_tensor(time, dtype=self.times.dtype, device=self.times.device)
        if time.ndim or not torch.isfinite(time):
            raise ValueError('Spline evaluation time must be a finite scalar')
        # At an exact knot select its left interval, matching the original.
        index = (torch.searchsorted(self.times, time)-1).clamp(0, len(self.times)-2)
        return time-self.times[index], tuple(part[..., index, :] for part in self.coefficients)

    def evaluate(self, time):
        delta, (a, b, two_c, three_d) = self._parts(time)
        return a+delta*(b+delta*(two_c/2+delta*three_d/3))

    def derivative(self, time):
        delta, (_, b, two_c, three_d) = self._parts(time)
        return b+delta*(two_c+delta*three_d)
