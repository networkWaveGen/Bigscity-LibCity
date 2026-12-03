"""STWave dual-frequency prediction with explicit calendar and fixed graph inputs."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.runtime_wavelet import apply_time_operator


class FeedForward(nn.Module):
    def __init__(self, widths, residual=False):
        super().__init__()
        self.linear = nn.ModuleList(nn.Linear(left, right) for left, right in zip(widths, widths[1:]))
        self.residual = residual
        self.ln = nn.LayerNorm(widths[-1], elementwise_affine=False) if residual else nn.Identity()

    def forward(self, source):
        values = source
        for index, layer in enumerate(self.linear):
            values = layer(values)
            if index+1 < len(self.linear):
                values = values.relu()
        return self.ln(values+source) if self.residual else values


def head_major(values, heads):
    batch, steps, nodes, features = values.shape
    return values.reshape(batch, steps, nodes, heads, features//heads).permute(3, 0, 1, 2, 4).reshape(
        heads*batch, steps, nodes, features//heads)


def merge_heads(values, heads):
    combined, steps, nodes, width = values.shape
    return values.reshape(heads, combined//heads, steps, nodes, width).permute(1, 2, 3, 0, 4).reshape(
        combined//heads, steps, nodes, heads*width)


def causal_attention(query, key, value, mask, *, mask_before_scale=False):
    # Keep the original finite mask constant and its differing placement in fusion.
    with torch.autocast(query.device.type, enabled=False):
        query, key, value = [part.float() if part.dtype in (torch.float16, torch.bfloat16) else part
                             for part in (query, key, value)]
        scores = query@key.transpose(-1, -2)
        if mask_before_scale:
            scores = scores.masked_fill(~mask, -32767.)
        scores = scores/math.sqrt(query.shape[-1])
        if not mask_before_scale:
            scores = scores.masked_fill(~mask, -32767.)
        return scores.softmax(-1)@value


class SparseSpatialAttention(nn.Module):
    def __init__(self, heads, dims, samples, neighbors):
        super().__init__()
        features = heads*dims
        self.heads, self.samples = heads, samples
        self.qfc, self.kfc, self.vfc, self.ofc = [FeedForward([features, features]) for _ in range(4)]
        self.ln = nn.LayerNorm(features)
        self.ff = FeedForward([features, features, features], True)
        # Selection uses topk indices only: the source projection has no gradient.
        projection = nn.Linear(neighbors, 1)
        self.register_buffer('ranking_weight', projection.weight.detach().clone())
        self.register_buffer('ranking_bias', projection.bias.detach().clone())

    def forward(self, source, embedding, neighbors):
        values = source+embedding
        query, key, value = [head_major(layer(values), self.heads) for layer in (self.qfc, self.kfc, self.vfc)]
        nodes = source.shape[2]
        count = max(1, min(nodes, int(self.samples*math.log2(nodes))))
        with torch.no_grad():
            local = key[:, :, neighbors, :]
            products = (query.unsqueeze(-2)@local.transpose(-1, -2)).squeeze(-2)
            ranking = F.linear(products, self.ranking_weight, self.ranking_bias).squeeze(-1)
            indices = ranking.topk(count, sorted=False).indices
        reduced = query.gather(2, indices[..., None].expand(-1, -1, -1, query.shape[-1]))
        with torch.autocast(source.device.type, enabled=False):
            reduced, key, value = [part.float() if part.dtype in (torch.float16, torch.bfloat16) else part
                                   for part in (reduced, key, value)]
            attention = ((reduced@key.transpose(-1, -2))/math.sqrt(query.shape[-1])).softmax(-1)
            pooled = attention@value
            # For every key node, copy the selected query most attentive to it.
            copies = attention.argmax(-2)
            output = pooled.gather(2, copies[..., None].expand(-1, -1, -1, value.shape[-1]))
        return self.ff(self.ln(self.ofc(merge_heads(output, self.heads))))


class TemporalAttention(nn.Module):
    def __init__(self, heads, dims):
        super().__init__()
        self.heads = heads
        features = heads*dims
        self.qfc, self.kfc, self.vfc, self.ofc = [FeedForward([features, features]) for _ in range(4)]
        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features, features, features], True)

    def forward(self, source, embedding, mask):
        source = source+embedding
        query, key, value = [head_major(layer(source), self.heads).transpose(1, 2)
                             for layer in (self.qfc, self.kfc, self.vfc)]
        output = causal_attention(query, key, value, mask).transpose(1, 2)
        return self.ff(self.ln(self.ofc(merge_heads(output, self.heads))+source))


class TemporalConvNet(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv = nn.Conv2d(features, features, (1, 2), padding=(0, 1))
        self.dropout = nn.Dropout(.2)

    def forward(self, source):
        values = self.conv(source.transpose(1, 3))[..., :-1].contiguous()
        return self.dropout(values.relu()).transpose(1, 3)


class DualEncoder(nn.Module):
    def __init__(self, heads, dims, samples, neighbors):
        super().__init__()
        self.temporal_conv = TemporalConvNet(heads*dims)
        self.temporal_att = TemporalAttention(heads, dims)
        self.spatial_att_l, self.spatial_att_h = [SparseSpatialAttention(heads, dims, samples, neighbors) for _ in range(2)]
        self.spa_eigvalue = nn.Parameter(torch.zeros(heads*dims))
        self.tem_eigvalue = nn.Parameter(torch.zeros(heads*dims))

    def forward(self, low, high, calendar, mask, spatial, temporal, neighbors):
        low = self.temporal_att(low, calendar, mask)
        high = self.temporal_conv(high)
        embedding = spatial*self.spa_eigvalue+temporal*self.tem_eigvalue
        return low+self.spatial_att_l(low, embedding, neighbors), high+self.spatial_att_h(high, embedding, neighbors)


class AdaptiveFusion(nn.Module):
    def __init__(self, heads, dims):
        super().__init__()
        self.heads = heads
        features = heads*dims
        self.qlfc, self.khfc, self.vhfc, self.ofc = [FeedForward([features, features]) for _ in range(4)]
        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features, features, features], True)

    def forward(self, low, high, mask):
        query = head_major(self.qlfc(low), self.heads).transpose(1, 2)
        key = head_major(self.khfc(high).relu(), self.heads).transpose(1, 2)
        value = head_major(self.vhfc(high).relu(), self.heads).transpose(1, 2)
        output = causal_attention(query, key, value, mask, mask_before_scale=True).transpose(1, 2)
        return self.ff(self.ln(self.ofc(merge_heads(output, self.heads))+low))


class TemporalEmbedding(nn.Module):
    def __init__(self, features, slots):
        super().__init__()
        self.slots = slots
        self.ff_te = FeedForward([slots+7, features, features])

    def forward(self, calendar):
        if calendar.dtype not in (torch.int32, torch.int64) or calendar.shape[-1] != 2:
            raise ValueError('STWave calendar requires integer weekday/time-slot pairs')
        if torch.any((calendar[..., 0] < 0) | (calendar[..., 0] >= 7)) or torch.any((calendar[..., 1] < 0) | (calendar[..., 1] >= self.slots)):
            raise ValueError('STWave weekday/time-slot tokens are outside their declared vocabulary')
        tokens = torch.cat((F.one_hot(calendar[..., 0].long(), 7),
                            F.one_hot(calendar[..., 1].long(), self.slots)), -1)
        return self.ff_te(tokens.to(self.ff_te.linear[0].weight.dtype)[:, :, None])


class STWave(nn.Module):
    def __init__(self, metadata, input_window, output_window, heads=8, dims=16, layers=2,
                 samples=1., wave='coif1', level=1):
        super().__init__()
        integers = (input_window, output_window, heads, dims, layers, level)
        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError('STWave dimensions, layers and wavelet level must be positive integers')
        if type(samples) not in (int, float) or not math.isfinite(samples) or samples <= 0 or not isinstance(wave, str) or not wave:
            raise ValueError('STWave needs a positive sampling factor and a discrete wavelet name')
        calendar = metadata.input_layout.get('history_features', {})
        if metadata.input_layout.get('kind') != 'window' or calendar.get('kind') != 'calendar_positions' or calendar != metadata.input_layout.get('future_features'):
            raise ValueError('STWave requires continuous history and explicit historical/future calendar tokens')
        self.steps, self.horizon = input_window, output_window
        self.nodes, self.features, self.outputs = metadata.num_nodes, metadata.feature_dim, metadata.output_dim
        if min(self.nodes, self.features, self.outputs) < 1:
            raise ValueError('STWave requires positive node, observed-feature and target dimensions')
        self.wave, self.level = wave, level
        width, neighbors = heads*dims, int(math.log2(self.nodes))
        self.width = width
        self.register_buffer('spatial_vectors', torch.zeros(self.nodes, width))
        self.register_buffer('temporal_vectors', torch.zeros(self.nodes, width))
        self.register_buffer('local_neighbors', torch.zeros(self.nodes, neighbors+1, dtype=torch.long))
        for name, length in (('input_low', input_window), ('input_high', input_window), ('target_low', output_window)):
            # Follow model dtype: default float32 can move to MPS; callers may
            # choose double before fitting for a full float64 reference.
            self.register_buffer(name, torch.zeros(length, length))
            self.register_buffer(name+'_dependency', torch.zeros(length, length, dtype=torch.bool))
        self.register_buffer('history_causal', torch.ones(input_window, input_window, dtype=torch.bool).tril())
        self.register_buffer('future_causal', torch.ones(output_window, output_window, dtype=torch.bool).tril())
        self.register_buffer('static_ready', torch.tensor(False))
        self.dual_enc = nn.ModuleList(DualEncoder(heads, dims, samples, neighbors+1) for _ in range(layers))
        self.adp_f = AdaptiveFusion(heads, dims)
        self.pre_l, self.pre_h = [nn.Conv2d(input_window, output_window, 1) for _ in range(2)]
        self.start_emb_l, self.start_emb_h = [FeedForward([self.features, width, width]) for _ in range(2)]
        self.end_emb, self.end_emb_l = [FeedForward([width, width, self.outputs]) for _ in range(2)]
        self.te_emb = TemporalEmbedding(width, calendar['steps_per_day'])

    def bind_static(self, spectra, history, target):
        neighbors = np.asarray(spectra['neighbors'])
        arrays = dict(spatial_vectors=spectra['spatial_vectors'], temporal_vectors=spectra['temporal_vectors'],
            local_neighbors=np.concatenate((np.arange(self.nodes)[:, None], neighbors), axis=1),
            input_low=history['low'], input_high=history['high'], target_low=target['low'],
            input_low_dependency=history['low_dependency'], input_high_dependency=history['high_dependency'],
            target_low_dependency=target['low_dependency'])
        with torch.no_grad():
            for name, values in arrays.items():
                destination = getattr(self, name)
                destination.copy_(torch.as_tensor(values, device=destination.device, dtype=destination.dtype))
            for encoder in self.dual_enc:
                for name, values in (('spa_eigvalue', spectra['spatial_values']), ('tem_eigvalue', spectra['temporal_values'])):
                    parameter = getattr(encoder, name)
                    values = np.asarray(values)
                    parameter.copy_(torch.as_tensor(values, device=parameter.device, dtype=parameter.dtype))
            self.static_ready.fill_(True)

    def _representations(self, batch):
        source = batch['X']
        if source.ndim != 4 or source.shape[1:] != (self.steps, self.nodes, self.features):
            raise ValueError('STWave X must match [B, history, nodes, observed features]')
        if not self.static_ready.item():
            raise ValueError('STWave requires fitted static inputs or a ready model checkpoint')
        history, future = batch['history_features'], batch['future_features']
        if history.shape != (len(source), self.steps, 2) or future.shape != (len(source), self.horizon, 2):
            raise ValueError('STWave history/future calendar lengths must match the prediction windows')
        calendar = self.te_emb(torch.cat((history, future), dim=1))
        low = self.start_emb_l(apply_time_operator(source, self.input_low, self.input_low_dependency))
        high = self.start_emb_h(apply_time_operator(source, self.input_high, self.input_high_dependency))
        for encoder in self.dual_enc:
            low, high = encoder(low, high, calendar[:, :self.steps], self.history_causal,
                                self.spatial_vectors, self.temporal_vectors, self.local_neighbors)
        # The source fusion mutates hat_low with future TE before its auxiliary head.
        low = self.pre_l(low)+calendar[:, self.steps:]
        high = self.pre_h(high)+calendar[:, self.steps:]
        return self.adp_f(low, high, self.future_causal), low

    def forward_with_aux(self, batch):
        fused, low = self._representations(batch)
        return self.end_emb(fused), self.end_emb_l(low)

    def forward(self, batch):
        fused, _ = self._representations(batch)
        return self.end_emb(fused)
