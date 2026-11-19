
import torch
import torch.nn as nn


# =====================================================
# 1. MULTI-SCALE RESIDUAL BLOCK
# =====================================================

class MultiScaleResBlock(nn.Module):

    def __init__(self, channels=64):

        super().__init__()

        # Pointwise convolution 1x1
        self.pointwise1 = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )

        # Depthwise convolution 3x3
        self.depthwise3 = nn.Conv2d(
            channels, channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False
        )

        # Depthwise convolution 5x5
        self.depthwise5 = nn.Conv2d(
            channels, channels,
            kernel_size=5,
            padding=2,
            groups=channels,
            bias=False
        )

        self.bn_multi = nn.BatchNorm2d(channels)
        self.activation = nn.SiLU()

        # Pointwise convolution 1x1
        self.pointwise2 = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels)
        )

        # Learnable residual scaling factor
        self.lambda_res = nn.Parameter(
            torch.tensor(1.0)
        )

    def forward(self, x):

        identity = x

        # Step 1: Pointwise convolution
        f1 = self.pointwise1(x)

        # Step 2: Parallel depthwise convolutions
        f2 = self.depthwise3(f1) + self.depthwise5(f1)

        f2 = self.activation(
            self.bn_multi(f2)
        )

        # Step 3: Pointwise projection
        f3 = self.pointwise2(f2)

        # Step 4: Residual connection
        output = self.activation(
            identity + self.lambda_res * f3
        )

        return output


# =====================================================
# 2. SQUEEZE-AND-EXCITATION BLOCK
# =====================================================

class SEBlock(nn.Module):

    def __init__(self, channels=64, reduction=8):

        super().__init__()

        reduced_channels = channels // reduction

        self.squeeze = nn.AdaptiveAvgPool2d(1)

        self.excitation = nn.Sequential(
            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=1
            ),
            nn.SiLU(),

            nn.Conv2d(
                reduced_channels,
                channels,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):

        # Squeeze: summarize each channel
        z = self.squeeze(x)

        # Excitation: calculate channel weights
        weights = self.excitation(z)

        # Scale: recalibrate feature channels
        return x * weights


# =====================================================
# 3. WAPANET
# =====================================================

class WaPaNet(nn.Module):

    def __init__(self, channels=64, num_blocks=3):

        super().__init__()

        # Input Stem: 1 -> 64 channels
        self.stem = nn.Sequential(
            nn.Conv2d(
                1, channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )

        # Encoder: 3 ResBlocks + SE
        self.encoder_blocks = nn.Sequential(
            *[
                MultiScaleResBlock(channels)
                for _ in range(num_blocks)
            ]
        )

        self.encoder_se = SEBlock(channels)

        # Bottleneck: 1 ResBlock + SE
        self.bottleneck = nn.Sequential(
            MultiScaleResBlock(channels),
            SEBlock(channels)
        )

        # Decoder: 3 ResBlocks + SE
        self.decoder_blocks = nn.Sequential(
            *[
                MultiScaleResBlock(channels)
                for _ in range(num_blocks)
            ]
        )

        self.decoder_se = SEBlock(channels)

        # Output projection: 64 -> 1 channel
        self.output_conv = nn.Conv2d(
            channels, 1,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        # Save original noisy WPD coefficients
        noisy_input = x

        # Stem
        x = self.stem(x)

        # Encoder
        x = self.encoder_blocks(x)
        x = self.encoder_se(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        x = self.decoder_blocks(x)
        x = self.decoder_se(x)

        # Global residual learning
        residual = self.output_conv(x)

        output = noisy_input + residual

        return output
