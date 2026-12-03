"""DSTAGNN with explicit graph buffers and label-free multivariate forecasts."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PositionEmbedding(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        self.pos_embed = nn.Embedding(length, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, source):
        positions = torch.arange(source.shape[-2], device=source.device)
        return self.norm(source + self.pos_embed(positions))


class TemporalAttention(nn.Module):
    def __init__(self, nodes, heads, width):
        super().__init__()
        self.heads, self.width, self.nodes = heads, width, nodes
        self.W_Q = nn.Linear(nodes, heads*width, bias=False)
        self.W_K = nn.Linear(nodes, heads*width, bias=False)
        self.W_V = nn.Linear(nodes, heads*width, bias=False)
        self.fc = nn.Linear(heads*width, nodes, bias=False)

    def forward(self, source, previous=None):
        batch, features, steps, _ = source.shape
        query, key, value = (layer(source).reshape(batch, features, steps, self.heads, self.width).transpose(2, 3)
                             for layer in (self.W_Q, self.W_K, self.W_V))
        scores = query @ key.transpose(-1, -2) / math.sqrt(self.width)
        if previous is not None:
            # Original F=1 -> hidden-width broadcasting is unchanged. For
            # multivariate first blocks, aggregate the old feature axis explicitly.
            if previous.shape[1] != features:
                previous = previous.mean(dim=1, keepdim=True)
            scores = scores + previous
        # Preserve the source's query-axis (dim=3 on B,F,H,T,T) softmax.
        context = scores.softmax(dim=-2) @ value
        output = self.fc(context.transpose(2, 3).reshape(batch, features, steps, self.heads*self.width))
        # The source created a fresh, unregistered LayerNorm here each call.
        # Its effective affine values were always one/zero and never optimized.
        return F.layer_norm(output + source, (self.nodes,)), scores


class SpatialAttention(nn.Module):
    def __init__(self, channels, heads, width):
        super().__init__()
        self.heads, self.width = heads, width
        self.W_Q = nn.Linear(channels, heads*width, bias=False)
        self.W_K = nn.Linear(channels, heads*width, bias=False)

    def forward(self, source):
        query, key = (layer(source).reshape(len(source), source.shape[1], self.heads, self.width).transpose(1, 2)
                      for layer in (self.W_Q, self.W_K))
        return query @ key.transpose(-1, -2) / math.sqrt(self.width)


class AttentiveChebyshev(nn.Module):
    def __init__(self, order, features, channels, nodes):
        super().__init__()
        self.Theta = nn.ParameterList([nn.Parameter(torch.empty(features, channels)) for _ in range(order)])
        self.mask = nn.ParameterList([nn.Parameter(torch.empty(nodes, nodes)) for _ in range(order)])

    def forward(self, source, scores, supports, relevance):
        output = None
        for index, (theta, mask) in enumerate(zip(self.Theta, self.mask, strict=True)):
            # Columns receive a probability distribution over source nodes.
            attention = (scores[:, index] + relevance*mask).softmax(dim=-2)
            weighted = supports[index]*attention
            aggregated = torch.einsum('bsd,bsct->bdct', weighted, source)
            current = torch.einsum('bdct,co->bdot', aggregated, theta)
            output = current if output is None else output + current
        return output.relu()


class GatedTemporalUnit(nn.Module):
    def __init__(self, inputs, outputs, kernel):
        super().__init__()
        self.con2out = nn.Conv2d(inputs, 2*outputs, (1, kernel))

    def forward(self, source):
        signal, gate = self.con2out(source).chunk(2, dim=1)
        return signal.tanh()*gate.sigmoid()


class DSTAGNNBlock(nn.Module):
    def __init__(self, nodes, steps, features, order, chev, channels, embedding, key_width, heads, dropout):
        super().__init__()
        self.EmbedT = PositionEmbedding(steps, nodes) if features == 1 else None
        self.TAt = TemporalAttention(nodes, heads, key_width)
        self.pre_conv = nn.Conv2d(steps, embedding, (1, features))
        self.EmbedS = PositionEmbedding(nodes, embedding)
        self.dropout = nn.Dropout(dropout)
        self.SAt = SpatialAttention(embedding, order, key_width)
        self.cheb_conv_SAt = AttentiveChebyshev(order, features, chev, nodes)
        self.gtu3, self.gtu5, self.gtu7 = (GatedTemporalUnit(chev, channels, kernel) for kernel in (3, 5, 7))
        self.fcmy = nn.Sequential(nn.Linear(3*steps-12, steps), nn.Dropout(dropout))
        self.spatial_projection = nn.Conv2d(chev, channels, 1) if features != 1 and chev != channels else nn.Identity()
        self.residual_conv = nn.Conv2d(features, channels, 1) if features == 1 or features != channels else nn.Identity()
        self.ln = nn.LayerNorm(channels)

    def forward(self, source, previous, supports, relevance):
        temporal = source.permute(0, 2, 3, 1)
        if self.EmbedT is not None:
            temporal = self.EmbedT(temporal)
        temporal, previous = self.TAt(temporal, previous)
        spatial = self.pre_conv(temporal.permute(0, 2, 3, 1)).squeeze(-1).transpose(1, 2)
        scores = self.SAt(self.dropout(self.EmbedS(spatial)))
        graph = self.cheb_conv_SAt(source, scores, supports, relevance).transpose(1, 2)
        time = self.fcmy(torch.cat([unit(graph) for unit in (self.gtu3, self.gtu5, self.gtu7)], dim=-1))
        if source.shape[2] != 1:
            time = time + self.spatial_projection(graph)
        residual = self.residual_conv(source.transpose(1, 2))
        output = self.ln((residual + time.relu()).relu().permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
        return output, previous


class DSTAGNN(nn.Module):
    def __init__(self, metadata, input_window, output_window, nb_block=4, K=3,
                 nb_chev_filter=32, nb_time_filter=32, d_model=512, d_k=32, n_heads=3,
                 dropout=.05, head_width=128):
        super().__init__()
        values = dict(input_window=input_window, output_window=output_window, nb_block=nb_block, K=K,
                      nb_chev_filter=nb_chev_filter, nb_time_filter=nb_time_filter,
                      d_model=d_model, d_k=d_k, n_heads=n_heads, head_width=head_width)
        if any(type(value) is not int or value < 1 for value in values.values()):
            raise ValueError('DSTAGNN dimensions must be positive integers')
        if input_window < 7 or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('DSTAGNN requires history >= 7 and dropout in [0,1)')
        if metadata.input_layout.get('kind') != 'window' or min(metadata.num_nodes, metadata.feature_dim, metadata.output_dim) < 1:
            raise ValueError('DSTAGNN requires continuous point windows with positive dimensions')
        self.steps, self.horizon = input_window, output_window
        self.nodes, self.features, self.outputs = metadata.num_nodes, metadata.feature_dim, metadata.output_dim
        descriptor = metadata.input_layout.get('dstagnn', {})
        self.basis_source = descriptor.get('basis_source', 'AG')
        if self.basis_source not in ('AG', 'G'):
            raise ValueError('DSTAGNN basis_source must be AG or G')
        basis = np.array(metadata.adjacency, dtype=np.float32, copy=True) if self.basis_source == 'G' else np.zeros((self.nodes, self.nodes), dtype=np.float32)
        if basis.shape != (self.nodes, self.nodes) or not np.isfinite(basis).all() or np.any(basis < 0):
            raise ValueError('DSTAGNN requires an aligned finite nonnegative basis graph')
        self.register_buffer('basis_adjacency', torch.from_numpy(basis))
        self.register_buffer('transport_adjacency', torch.zeros(self.nodes, self.nodes))
        self.register_buffer('relevance', torch.zeros(self.nodes, self.nodes))
        self.register_buffer('cheb_support', torch.zeros(K, self.nodes, self.nodes))
        self.register_buffer('graph_ready', torch.tensor(False))
        self.BlockList = nn.ModuleList([DSTAGNNBlock(self.nodes, input_window,
            self.features if index == 0 else nb_time_filter, K, nb_chev_filter, nb_time_filter,
            d_model, d_k, n_heads, dropout) for index in range(nb_block)])
        self.final_conv = nn.Conv2d(input_window*nb_block, head_width, (1, nb_time_filter))
        self.final_fc = nn.Linear(head_width, output_window*self.outputs)
        for parameter in self.parameters():
            if parameter.ndim > 1: nn.init.xavier_uniform_(parameter)
            else: nn.init.uniform_(parameter)

    def bind_graphs(self, adjacency, relevance):
        from libcity.data.dstagnn_graph import chebyshev_basis
        adjacency, relevance = (np.asarray(value) for value in (adjacency, relevance))
        for value in (adjacency, relevance):
            if value.shape != (self.nodes, self.nodes) or not np.isfinite(value).all() or np.any((value != 0) & (value != 1)):
                raise ValueError('DSTAGNN fitted graphs must be aligned finite binary matrices')
        basis = adjacency if self.basis_source == 'AG' else self.basis_adjacency.detach().cpu().double().numpy()
        supports = chebyshev_basis(basis, len(self.cheb_support))
        with torch.no_grad():
            for target, value in ((self.basis_adjacency, basis), (self.transport_adjacency, adjacency),
                                  (self.relevance, relevance), (self.cheb_support, supports)):
                target.copy_(torch.as_tensor(value, device=target.device, dtype=target.dtype))
            self.graph_ready.fill_(True)

    def forward(self, batch):
        source = batch['X']
        if source.ndim != 4 or source.shape[1:] != (self.steps, self.nodes, self.features):
            raise ValueError('DSTAGNN X must match [B, history, nodes, features]')
        if not self.graph_ready.item():
            raise ValueError('DSTAGNN requires fitted training graphs or a ready model checkpoint')
        source, previous, outputs = source.permute(0, 2, 3, 1), None, []
        for block in self.BlockList:
            source, previous = block(source, previous, self.cheb_support, self.relevance)
            outputs.append(source)
        hidden = self.final_conv(torch.cat(outputs, dim=-1).permute(0, 3, 1, 2)).squeeze(-1).transpose(1, 2)
        return self.final_fc(hidden).reshape(len(source), self.nodes, self.horizon, self.outputs).transpose(1, 2)
