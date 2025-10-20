## Borrowed from: https://github.com/isl-org/MiDaS/blob/master/midas/midas_net.py
"""MidashNet: Network for monocular depth estimation trained by mixing several datasets.
This file contains code that is adapted from
https://github.com/thomasjpfan/pytorch_refinenet/blob/master/pytorch_refinenet/refinenet/refinenet_4cascade.py
"""
import torch
import torch.nn as nn

from .backbone_generator import generate_backbone


class Interpolate(nn.Module):
    """Interpolation module.
    """

    def __init__(self, scale_factor, mode, align_corners=False):
        """Init.

        Args:
            scale_factor (float): scaling
            mode (str): interpolation mode
        """
        super(Interpolate, self).__init__()

        self.interp = nn.functional.interpolate
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        """Forward pass.

        Args:
            x (tensor): input

        Returns:
            tensor: interpolated data
        """

        x = self.interp(
            x, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners
        )

        return x


class ResidualConvUnit(nn.Module):
    """Residual convolution module.
    """

    def __init__(self, features):
        """Init.

        Args:
            features (int): number of features
        """
        super().__init__()

        self.conv1 = nn.Conv2d(
            features, features, kernel_size=3, stride=1, padding=1, bias=True
        )

        self.conv2 = nn.Conv2d(
            features, features, kernel_size=3, stride=1, padding=1, bias=True
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """Forward pass.

        Args:
            x (tensor): input

        Returns:
            tensor: output
        """
        out = self.relu(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)

        return out + x


class FeatureFusionBlock(nn.Module):
    """Feature fusion block.
    """

    def __init__(self, features):
        """Init.

        Args:
            features (int): number of features
        """
        super(FeatureFusionBlock, self).__init__()

        self.resConfUnit1 = ResidualConvUnit(features)
        self.resConfUnit2 = ResidualConvUnit(features)

    def forward(self, *xs):
        """Forward pass.

        Returns:
            tensor: output
        """
        output = xs[0]

        if len(xs) == 2:
            output += self.resConfUnit1(xs[1])

        output = self.resConfUnit2(output)

        output = nn.functional.interpolate(
            output, scale_factor=2, mode="bilinear", align_corners=True
        )

        return output


def _make_scratch(model_cfg):
    in_shape = model_cfg.backbone.feature_channels
    out_shape = model_cfg.head.out_shape
    scratch = nn.Module()

    scratch.layer1_rn = nn.Conv2d(
        in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer2_rn = nn.Conv2d(
        in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer3_rn = nn.Conv2d(
        in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer4_rn = nn.Conv2d(
        in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False)

    scratch.refinenet4 = FeatureFusionBlock(out_shape)
    scratch.refinenet3 = FeatureFusionBlock(out_shape)
    scratch.refinenet2 = FeatureFusionBlock(out_shape)
    scratch.refinenet1 = FeatureFusionBlock(out_shape)

    scratch.output_conv = nn.Sequential(
        nn.Conv2d(out_shape, out_shape // 2, kernel_size=3, stride=1, padding=1),
        Interpolate(scale_factor=2, mode="bilinear"),
        nn.Conv2d(out_shape // 2, out_shape // 8, kernel_size=3, stride=1, padding=1),
        nn.ReLU(True),
        nn.Conv2d(out_shape // 8, 1, kernel_size=1, stride=1, padding=0),
        nn.ReLU(True) if model_cfg.head.non_negative else nn.Identity(),
    )

    # scratch.output_conv = nn.Sequential(
    #     nn.Conv2d(out_shape, 128, kernel_size=3, stride=1, padding=1),
    #     Interpolate(scale_factor=2, mode="bilinear"),
    #     nn.Conv2d(128, 32, kernel_size=3, stride=1, padding=1),
    #     nn.ReLU(True),
    #     nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
        # nn.ReLU(True) if model_cfg.head.non_negative else nn.Identity(),
    # )

    return scratch

class MidasNet(nn.Module):
    """Network for monocular depth estimation.
    """

    def __init__(self, model_cfg):
        """Init.

        Args:
            path (str, optional): Path to saved model. Defaults to None.
            features (int, optional): Number of features. Defaults to 256.
            backbone (str, optional): Backbone network for encoder. Defaults to resnet50
        """
        ## TODO: features, non_negative
        
        super(MidasNet, self).__init__()

        self.backbone = generate_backbone(model_cfg.backbone)
        self.scratch = _make_scratch(model_cfg)


    def forward(self, x, prev_states):
        """Forward pass.

        Args:
            x (tensor): input data (image)

        Returns:
            tensor: depth
        """

        features, states = self.backbone(x, prev_states)

        ## TODO: process features
        ## ?!
        layer_1, layer_2, layer_3, layer_4 = features[0], features[1], features[2], features[3]
        
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        
        ## TODO: Each of these layers have different resolution, does that make any problem?
        path_4 = self.scratch.refinenet4(layer_4_rn)
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn)
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn)
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        
        out = self.scratch.output_conv(path_1).sigmoid()
                
        return out, states
    
