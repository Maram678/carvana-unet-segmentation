"""U-Net for binary segmentation, built from basic PyTorch layers.

The layout follows Ronneberger et al. (2015) as implemented in Uygar Kurt's "UNet-PyTorch"
tutorial: padded 3x3 convolutions, no batch normalisation and transposed-convolution upsampling.
Layer names are kept from the original notebook so its saved state dict still loads.
"""

import torch
from torch import nn

# Four 2x2 poolings halve the input four times, so both sides must divide by 16.
SIZE_MULTIPLE = 16


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by ReLU. Padding keeps the spatial size."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv_op(x)


class DownSample(nn.Module):
    """Encoder step. Returns the features before pooling (for the skip) and after pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        return down, self.pool(down)


class UpSample(nn.Module):
    """Decoder step: upsample by 2, concatenate the skip features, then a double convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    """Four-level U-Net that returns one logit map per class at the input resolution."""

    def __init__(self, in_channels=3, num_classes=1, base_channels=64):
        super().__init__()
        c = base_channels
        self.down_conv1 = DownSample(in_channels, c)
        self.down_conv2 = DownSample(c, c * 2)
        self.down_conv3 = DownSample(c * 2, c * 4)
        self.down_conv4 = DownSample(c * 4, c * 8)

        self.bottle_neck = DoubleConv(c * 8, c * 16)

        self.up_conv1 = UpSample(c * 16, c * 8)
        self.up_conv2 = UpSample(c * 8, c * 4)
        self.up_conv3 = UpSample(c * 4, c * 2)
        self.up_conv4 = UpSample(c * 2, c)

        self.out = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x):
        height, width = x.shape[-2:]
        if height % SIZE_MULTIPLE or width % SIZE_MULTIPLE:
            raise ValueError(
                f"Input height and width must be multiples of {SIZE_MULTIPLE}, got {height}x{width}"
            )

        down_1, p1 = self.down_conv1(x)
        down_2, p2 = self.down_conv2(p1)
        down_3, p3 = self.down_conv3(p2)
        down_4, p4 = self.down_conv4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_conv1(b, down_4)
        up_2 = self.up_conv2(up_1, down_3)
        up_3 = self.up_conv3(up_2, down_2)
        up_4 = self.up_conv4(up_3, down_1)

        return self.out(up_4)
