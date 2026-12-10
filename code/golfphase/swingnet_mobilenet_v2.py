"""MobileNetV2 architecture used by the official SwingNet/GolfDB repository.

Source: https://github.com/wmcnally/golfdb/blob/master/MobileNetV2.py
The layer layout is intentionally kept compatible with SwingNet's
``mobilenet_v2.pth.tar`` state dict.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


SWINGNET_MOBILENET_WEIGHTS = (
    Path(__file__).resolve().parents[2] / "weights" / "mobilenet_v2.pth.tar"
)


def conv_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


def conv_1x1_bn(inp: int, oup: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int):
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    3,
                    stride,
                    1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    3,
                    stride,
                    1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(
        self,
        n_class: int = 1000,
        input_size: int = 224,
        width_mult: float = 1.0,
    ):
        super().__init__()
        min_depth = 16
        input_channel = 32
        last_channel = 1280
        inverted_residual_setting = [
            # expansion, output channels, repeats, first stride
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        if input_size % 32 != 0:
            raise ValueError("input_size must be divisible by 32")
        input_channel = (
            int(input_channel * width_mult)
            if width_mult >= 1.0
            else input_channel
        )
        self.last_channel = (
            int(last_channel * width_mult)
            if width_mult > 1.0
            else last_channel
        )

        features: list[nn.Module] = [conv_bn(3, input_channel, 2)]
        for expansion, channels, repeats, stride in inverted_residual_setting:
            output_channel = max(int(channels * width_mult), min_depth)
            for index in range(repeats):
                features.append(
                    InvertedResidual(
                        input_channel,
                        output_channel,
                        stride if index == 0 else 1,
                        expand_ratio=expansion,
                    )
                )
                input_channel = output_channel
        features.append(conv_1x1_bn(input_channel, self.last_channel))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, n_class),
        )
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = x.mean(3).mean(2)
        return self.classifier(x)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                n = (
                    module.kernel_size[0]
                    * module.kernel_size[1]
                    * module.out_channels
                )
                module.weight.data.normal_(0, math.sqrt(2.0 / n))
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()
            elif isinstance(module, nn.Linear):
                module.weight.data.normal_(0, 0.01)
                module.bias.data.zero_()


def build_swingnet_mobilenet_v2() -> MobileNetV2:
    """Build SwingNet's width-1.0 backbone with its official pretrained weights."""
    model = MobileNetV2(width_mult=1.0)
    if not SWINGNET_MOBILENET_WEIGHTS.is_file():
        raise FileNotFoundError(
            "Missing official SwingNet MobileNetV2 weights: "
            f"{SWINGNET_MOBILENET_WEIGHTS}"
        )
    state_dict = torch.load(
        SWINGNET_MOBILENET_WEIGHTS,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)
    return model
