"""Illumination Modulation Block (IMB) used by the WDG backbone."""

import torch
import torch.nn as nn


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        _, channels, _, _ = x.size()
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        normalized = (x - mean) / (var + eps).sqrt()
        ctx.save_for_backward(normalized, var, weight)
        return (
            weight.view(1, channels, 1, 1) * normalized
            + bias.view(1, channels, 1, 1)
        )

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps
        _, channels, _, _ = grad_output.size()
        normalized, var, weight = ctx.saved_tensors
        grad = grad_output * weight.view(1, channels, 1, 1)
        mean_grad = grad.mean(dim=1, keepdim=True)
        mean_grad_normalized = (grad * normalized).mean(dim=1, keepdim=True)
        grad_x = (grad - normalized * mean_grad_normalized - mean_grad) / (
            var + eps
        ).sqrt()
        grad_weight = (grad_output * normalized).sum(dim=(0, 2, 3))
        grad_bias = grad_output.sum(dim=(0, 2, 3))
        return grad_x, grad_weight, grad_bias, None


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class SimpleGate(nn.Module):
    def forward(self, x):
        first, second = x.chunk(2, dim=1)
        return first * second


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 2, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels // 2, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.body(x)


class IlluminationModulationBlock(nn.Module):
    """Fuse spatial and channel illumination modulation with a learned gate."""

    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Sequential(
            LayerNorm2d(channels),
            nn.Conv2d(channels, channels, 5, padding=2),
            SimpleGate(),
            nn.Conv2d(channels // 2, channels, 1),
        )
        self.channel_attn = nn.Sequential(
            LayerNorm2d(channels),
            ChannelAttention(channels),
            nn.Conv2d(channels, channels * 4, 1),
            SimpleGate(),
            nn.Conv2d(channels * 2, channels, 1),
        )
        self.guide = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels // 2, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        gate = self.guide(x)
        spatial_features = self.spatial(x)
        channel_features = self.channel_attn(x)
        return x + gate * spatial_features + (1.0 - gate) * channel_features

IMB = IlluminationModulationBlock
