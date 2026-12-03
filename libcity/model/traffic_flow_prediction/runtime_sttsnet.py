"""Two physical-period grid Transformers with label-free Tensor predictions."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from libcity.model.runtime_norm import SingletonBatchNorm2d


class Elementwise(nn.Module):
    def __init__(self, shape):
        super().__init__()
        # Preserve the effective (second) iLayer definition in the old model.
        self.weights = nn.Parameter(torch.randn(*shape))

    def forward(self, value):
        return value * self.weights


class ResidualConv(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, width, 3, padding=1, bias=False)
        self.bn1 = SingletonBatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = SingletonBatchNorm2d(width)
        self.downsample = nn.Conv2d(channels, width, 1, bias=False)
        self.convback = nn.Conv2d(width, channels, 1, bias=False)

    def forward(self, value):
        hidden = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(value)))))
        return F.relu(self.convback(hidden + self.downsample(value)))


class PatchTokens(nn.Module):
    def __init__(self, patch):
        super().__init__()
        self.patch = patch

    def forward(self, value):
        batch, channels, height, width = value.shape
        ph, pw = self.patch
        # Token order is grid-row/grid-column; patch values are row/column/channel.
        return value.reshape(batch, channels, height//ph, ph, width//pw, pw).permute(
            0, 2, 4, 3, 5, 1).reshape(batch, height//ph*width//pw, ph*pw*channels)


class Attention(nn.Module):
    def __init__(self, dimension, heads, dropout):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dimension, 3*dimension, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dimension, dimension), nn.Dropout(dropout)) if heads != 1 else nn.Identity()

    def forward(self, value):
        batch, tokens, dimension = value.shape
        query, key, content = (part.reshape(batch, tokens, self.heads, dimension//self.heads).transpose(1, 2)
                              for part in self.to_qkv(value).chunk(3, dim=-1))
        # Original attention has no probability dropout; dropout follows projection.
        result = F.scaled_dot_product_attention(query, key, content, dropout_p=0.)
        return self.to_out(result.transpose(1, 2).reshape(batch, tokens, dimension))


class PreNorm(nn.Module):
    def __init__(self, dimension, fn):
        super().__init__()
        self.norm, self.fn = nn.LayerNorm(dimension), fn

    def forward(self, value):
        return self.fn(self.norm(value))


class FeedForward(nn.Module):
    def __init__(self, dimension, width, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dimension, width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(width, dimension), nn.Dropout(dropout))

    def forward(self, value):
        return self.net(value)


class Transformer(nn.Module):
    def __init__(self, dimension, depth, heads, width, dropout):
        super().__init__()
        self.layers = nn.ModuleList(nn.ModuleList((PreNorm(dimension, Attention(dimension, heads, dropout)),
            PreNorm(dimension, FeedForward(dimension, width, dropout)))) for _ in range(depth))

    def forward(self, value):
        for attention, feedforward in self.layers:
            value = value + attention(value)
            value = value + feedforward(value)
        return value


class GridTransformer(nn.Module):
    def __init__(self, shape, patch, channels, classes, dimension, depth, heads, width, dropout, seq_pool):
        super().__init__()
        patches = shape[0]//patch[0]*(shape[1]//patch[1])
        self.to_patch_embedding = nn.Sequential(PatchTokens(patch), nn.Linear(math.prod(patch)*channels, dimension))
        # There is no CLS token; the old extra position was never read.
        self.pos_embedding = nn.Parameter(torch.randn(1, patches, dimension))
        self.dropout = nn.Dropout(dropout)
        self.transformer = Transformer(dimension, depth, heads, width, dropout)
        self.seq_pool, self.dimension = seq_pool, dimension
        if seq_pool:
            self.attention_pool = nn.Linear(dimension, 1)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, classes))

    def forward(self, value):
        value = self.transformer(self.dropout(self.to_patch_embedding(value) + self.pos_embedding))
        if self.seq_pool:
            weights = (self.attention_pool(value)/math.sqrt(self.dimension)).softmax(dim=1)
            value = (weights*value).sum(dim=1)
        else:
            value = value.mean(dim=1)
        return self.mlp_head(value)


class STTSNet(nn.Module):
    def __init__(self, metadata, input_window, output_window, patch_size=(8, 8), drop_prob=.1,
                 conv_channels=64, pre_conv=False, seq_pool=True, shortcut=True,
                 close_dim=128, trend_dim=128, close_depth=2, trend_depth=2,
                 close_head=2, trend_head=2, close_mlp_dim=512, trend_mlp_dim=512):
        super().__init__()
        layout = metadata.input_layout
        if layout.get('kind') != 'grid_cpt':
            raise ValueError('STTSNet requires grid_cpt metadata')
        self.height, self.width = layout['grid_shape']
        self.features, self.outputs, self.horizon = metadata.feature_dim, metadata.output_dim, output_window
        self.closeness, period, self.trend = (layout['sampling'].get(key, 0) for key in ('closeness', 'period', 'trend'))
        if self.closeness < 1 or self.trend < 1 or period:
            raise ValueError('STTSNet requires positive closeness/trend and period=0')
        if layout['historical_external_dim'] or layout['future_external_dim']:
            raise ValueError('STTSNet has no external-feature branch; disable packed calendar/external features')
        patch = (patch_size, patch_size) if type(patch_size) is int else tuple(patch_size)
        if len(patch) != 2 or any(type(size) is not int or size < 1 for size in patch):
            raise ValueError('STTSNet patch_size must be a positive integer or pair')
        if self.height % patch[0] or self.width % patch[1]:
            raise ValueError('STTSNet grid dimensions must be divisible by patch_size')
        if close_dim % close_head or trend_dim % trend_head:
            raise ValueError('STTSNet each branch dimension must be divisible by its own heads')
        self.register_buffer('grid_order', torch.tensor(np.array(layout['grid_order'], copy=True), dtype=torch.long))
        self.register_buffer('node_positions', torch.tensor(np.array(layout['node_positions'], copy=True), dtype=torch.long))
        self.pre_conv, self.shortcut = pre_conv, shortcut
        shape = (self.horizon*self.outputs, self.height, self.width)
        if pre_conv:
            self.pre_close_conv = ResidualConv(self.features*self.closeness, conv_channels)
            self.pre_trend_conv = ResidualConv(self.features*self.trend, conv_channels)
        arguments = ((self.height, self.width), patch)
        self.close_transformer = GridTransformer(*arguments, self.features*self.closeness, math.prod(shape),
            close_dim, close_depth, close_head, close_mlp_dim, drop_prob, seq_pool)
        self.trend_transformer = GridTransformer(*arguments, self.features*self.trend, math.prod(shape),
            trend_dim, trend_depth, trend_head, trend_mlp_dim, drop_prob, seq_pool)
        self.close_ilayer, self.trend_ilayer = Elementwise(shape), Elementwise(shape)
        if shortcut:
            self.close_shortcut, self.trend_shortcut = Elementwise(shape), Elementwise(shape)

    def forward(self, inputs):
        source = inputs['X']
        length = self.closeness + self.trend
        if source.ndim != 4 or source.shape[1:] != (length, self.height*self.width, self.features):
            raise ValueError('STTSNet X must match [batch,closeness+trend,node,feature] metadata')
        batch = len(source)
        source = source[:, :, self.grid_order].reshape(batch, length, self.height, self.width, self.features)
        source = source.permute(0, 4, 1, 2, 3)  # flow-major, then newest-first time
        close, trend = source[:, :, :self.closeness], source[:, :, self.closeness:]
        xc, xt = close.flatten(1, 2), trend.flatten(1, 2)
        if self.pre_conv:
            xc, xt = self.pre_close_conv(xc), self.pre_trend_conv(xt)
        shape = (batch, self.horizon*self.outputs, self.height, self.width)
        prediction = self.close_ilayer(self.close_transformer(xc).reshape(shape))
        prediction = prediction + self.trend_ilayer(self.trend_transformer(xt).reshape(shape))
        if self.shortcut:
            # Additional observation features must never be summed into target flows.
            for value, fusion in ((close, self.close_shortcut), (trend, self.trend_shortcut)):
                baseline = value[:, :self.outputs].sum(dim=2).unsqueeze(1).expand(-1, self.horizon, -1, -1, -1)
                prediction = prediction + fusion(baseline.reshape(shape))
        if not self.training:
            prediction = prediction.relu()  # Preserve the original eval-only normalized-space ReLU.
        prediction = prediction.reshape(batch, self.horizon, self.outputs, self.height, self.width)
        prediction = prediction.permute(0, 1, 3, 4, 2).reshape(batch, self.horizon, self.height*self.width, self.outputs)
        return prediction[:, :, self.node_positions]
