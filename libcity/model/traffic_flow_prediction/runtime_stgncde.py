"""Full STGNCDE with local spline controls and genuine coupled integration."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.runtime_spline import NaturalCubicSpline, natural_cubic_coefficients


SOLVER = dict(method='rk4', adjoint=True, step_size=None, rtol=1e-7, atol=1e-9)


def solver_settings(options=None):
    options = {**SOLVER, **(options or {})}
    if set(options)-set(SOLVER) or options['method'] not in ('euler', 'rk4', 'dopri5') or type(options['adjoint']) is not bool:
        raise ValueError('STGNCDE needs euler/rk4/dopri5, a boolean adjoint and known solver settings')
    for key in ('rtol', 'atol'):
        if type(options[key]) not in (int, float) or not math.isfinite(options[key]) or options[key] <= 0:
            raise ValueError('STGNCDE solver tolerances must be positive and finite')
    size = options['step_size']
    if size is not None and (type(size) not in (int, float) or not math.isfinite(size) or size <= 0 or options['method'] == 'dopri5'):
        raise ValueError('STGNCDE step_size must be positive and only used for fixed-grid solvers')
    return options


def require_solver(adjoint):
    try:
        from torchdiffeq import odeint, odeint_adjoint
    except ImportError as error:
        raise ImportError('STGNCDE integration needs pip install -e ".[ode]"; ordinary model imports need no solver') from error
    return odeint_adjoint if adjoint else odeint


class FinalTanh_f(nn.Module):
    def __init__(self, channels, hidden, width, layers):
        super().__init__()
        self.hidden, self.channels = hidden, channels
        self.linear_in = nn.Linear(hidden, width)
        self.linears = nn.ModuleList(nn.Linear(width, width) for _ in range(layers-1))
        self.linear_out = nn.Linear(width, hidden*channels)

    def forward(self, state):
        values = self.linear_in(state).relu()
        for layer in self.linears: values = layer(values).relu()
        return self.linear_out(values).reshape(*state.shape[:-1], self.hidden, self.channels).tanh()


class VectorField_g(nn.Module):
    def __init__(self, nodes, hidden, width, order, embedding):
        super().__init__()
        self.hidden, self.order = hidden, order
        self.linear_in, self.linear_out = nn.Linear(hidden, width), nn.Linear(width, hidden*hidden)
        self.node_embeddings = nn.Parameter(torch.empty(nodes, embedding))
        self.weights_pool = nn.Parameter(torch.empty(embedding, order, width, width))
        self.bias_pool = nn.Parameter(torch.empty(embedding, width))
        self.register_buffer('identity', torch.eye(nodes))

    def operators(self):
        embedding = self.node_embeddings
        adjacency = (embedding@embedding.T).relu().softmax(-1)
        supports = [self.identity]
        if self.order > 1: supports.append(adjacency)
        for _ in range(2, self.order): supports.append(2*adjacency@supports[-1]-supports[-2])
        weights = torch.einsum('nd,dkio->nkio', embedding, self.weights_pool)
        return torch.stack(supports), weights, embedding@self.bias_pool

    def forward(self, state, operators=None):
        supports, weights, bias = self.operators() if operators is None else operators
        values = self.linear_in(state).relu()
        propagated = torch.einsum('knm,bmi->bnki', supports, values)
        values = torch.einsum('bnki,nkio->bno', propagated, weights)+bias
        return self.linear_out(values).reshape(*state.shape[:-1], self.hidden, self.hidden).tanh()


class CoupledField(nn.Module):
    def __init__(self, func_f, func_g, control, operators=None):
        super().__init__()
        self.func_f, self.func_g, self.control, self.operators = func_f, func_g, control, operators

    def forward(self, time, state):
        h, z = state
        with torch.autocast(h.device.type, enabled=False):
            derivative = self.control.derivative(time)
            first = self.func_f(h)
            graph = self.func_g(z) if self.operators is None else self.func_g(z, self.operators)
            # Preserve both source vector fields: dh=f(h)dX, dz=g(z)f(h)dX.
            dh = (first@derivative.unsqueeze(-1)).squeeze(-1)
            dz = ((graph@first)@derivative.unsqueeze(-1)).squeeze(-1)
        return dh, dz


def integrate(control, h0, z0, func_f, func_g, times, settings):
    settings = solver_settings(settings)
    solve = require_solver(settings['adjoint'])
    # Ordinary autograd can share a differentiable graph across every RHS.
    # Adjoint backward must recompute it, avoiding a consumed autograd graph.
    operators = func_g.operators() if not settings['adjoint'] and isinstance(func_g, VectorField_g) else None
    field = CoupledField(func_f, func_g, control, operators)
    options = {} if settings['step_size'] is None else dict(step_size=settings['step_size'])
    extra = {}
    if settings['adjoint']:
        # The source rejected differentiable controls. Make every control
        # coefficient an explicit adjoint input so gradients reach X as well
        # as the vector-field parameters and the initial-state projections.
        extra['adjoint_params'] = tuple(field.parameters())+tuple(part for part in control.coefficients if part.requires_grad)
    result = solve(field, (h0, z0), times, method=settings['method'], options=options,
                   rtol=settings['rtol'], atol=settings['atol'], **extra)
    return result


class STGNCDE(nn.Module):
    def __init__(self, metadata, input_window, output_window, hidden_dim=64, hid_hid_dim=64,
                 num_layers=2, cheb_k=2, embed_dim=10, solver=None):
        super().__init__()
        if (any(type(value) is not int or value < 1 for value in
                (input_window, output_window, hidden_dim, hid_hid_dim, num_layers, cheb_k, embed_dim)) or input_window < 2):
            raise ValueError('STGNCDE requires positive dimensions and at least two history knots')
        if metadata.input_layout.get('kind') != 'window' or not 1 <= metadata.output_dim <= metadata.feature_dim or metadata.num_nodes < 1:
            raise ValueError('STGNCDE requires continuous node windows and aligned observed targets')
        self.steps, self.horizon = input_window, output_window
        self.nodes, self.features, self.outputs = metadata.num_nodes, metadata.feature_dim, metadata.output_dim
        self.solver = solver_settings(solver)
        self.func_f = FinalTanh_f(self.features+1, hidden_dim, hid_hid_dim, num_layers)
        self.func_g = VectorField_g(self.nodes, hidden_dim, hid_hid_dim, cheb_k, embed_dim)
        self.initial_h, self.initial_z = nn.Linear(self.features+1, hidden_dim), nn.Linear(self.features+1, hidden_dim)
        self.end_conv = nn.Conv2d(1, self.horizon*self.outputs, (1, hidden_dim))
        self.register_buffer('times', torch.arange(input_window).float())
        for parameter in self.parameters():
            if parameter.ndim > 1: nn.init.xavier_uniform_(parameter)
            else: nn.init.uniform_(parameter)

    def forward(self, batch):
        source = batch['X']
        if source.ndim != 4 or source.shape[1:] != (self.steps, self.nodes, self.features):
            raise ValueError('STGNCDE X must match [B, history, nodes, observed features]')
        with torch.autocast(source.device.type, enabled=False):
            values = source.float() if source.dtype in (torch.float16, torch.bfloat16) else source
            times = self.times.to(values)
            time_channel = times[None, :, None, None].expand(len(values), -1, self.nodes, 1)
            coefficients = natural_cubic_coefficients(times, torch.cat((time_channel, values), -1).transpose(1, 2))
            control = NaturalCubicSpline(times, coefficients)
            initial = control.evaluate(times[0])
            h0, z0 = self.initial_h(initial), self.initial_z(initial)
            _, z = integrate(control, h0, z0, self.func_f, self.func_g, times, self.solver)
        output = self.end_conv(z[-1, :, None])
        return output.squeeze(-1).reshape(len(source), self.horizon, self.outputs, self.nodes).transpose(-1, -2)
