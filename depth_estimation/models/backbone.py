from omegaconf import DictConfig

from .backbones.swinv1 import create_swinv1 as SwinV1
from .layers.lstm import DWSConvLSTM2d
import torch
import torch.nn as nn

def generate_pure_backbone(backbone_cfg: DictConfig):
    name = backbone_cfg.name
    if name == 'SwinV1':
        return SwinV1(backbone_cfg)
    else:
        raise NotImplementedError

def nhwc2nchw(x, backbone_cfg):
    if backbone_cfg.name == 'MaxViT':
        return x
    elif backbone_cfg.name == 'SwinV1':
        return x.permute(0, 3, 1, 2)
    elif backbone_cfg.name == 'SwinV2':
        return x.permute(0, 3, 1, 2)
    elif backbone_cfg.name == 'official_SwinV2':
        return x
    elif backbone_cfg.name == 'ResNet':
        return x
    else:
        raise NotImplementedError

def nchw2nhwc(x, backbone_cfg):
    if backbone_cfg.name == 'MaxViT':
        return x
    elif backbone_cfg.name == 'SwinV1':
        return x.permute(0, 2, 3, 1)
    elif backbone_cfg.name == 'SwinV2':
        return x.permute(0, 2, 3, 1)
    elif backbone_cfg.name == 'official_SwinV2':
        return x
    elif backbone_cfg.name == 'ResNet':
        return x
    else:
        raise NotImplementedError

class Backbone(torch.nn.Module):
    def __init__(self, backbone_cfg):
        super(Backbone, self).__init__()
        self.backbone_cfg = backbone_cfg
        
        self.pure_backbone = generate_pure_backbone(backbone_cfg)

        self.lstm_blocks = None
        if backbone_cfg.lstm.use:
            self.create_lstm(backbone_cfg)

    def create_lstm(self, backbone_cfg):
        lstm_cfg = backbone_cfg.lstm
        self.lstm_blocks = []
        for feature in backbone_cfg.feature_channels:
            self.lstm_blocks.append(DWSConvLSTM2d(dim=feature,
                                                  dws_conv=lstm_cfg.dws_conv,
                                                  dws_conv_only_hidden=lstm_cfg.dws_conv_only_hidden,
                                                  dws_conv_kernel_size=lstm_cfg.dws_conv_kernel_size,
                                                  cell_update_dropout=lstm_cfg.drop_cell_update))
        self.lstm_blocks = nn.ModuleList(self.lstm_blocks)
        
    def forward(self, x, states=None):
        if self.lstm_blocks is None:
            features, new_states = self.pure_backbone(x), None
        else:
            features = []
            new_states = []
            if self.backbone_cfg.name == 'ResNet':
                initial_steps = 4
            else:
                initial_steps = 1
            for i, layer in enumerate(self.pure_backbone.children()):
                x = layer(x)
                                    
                if i >= initial_steps:
                    x = nhwc2nchw(x, self.backbone_cfg)

                    prev_state = None if states is None else states[i - initial_steps]
                    h_c_tuple = self.lstm_blocks[i - initial_steps](x, prev_state)
                    x = h_c_tuple[0]

                    new_states.append(h_c_tuple)
                    x = nchw2nhwc(x, self.backbone_cfg)

                features.append(x)        
    
        features = features[-4:]
        nchw_features = []
        for feature in features:
            nchw_features.append(nhwc2nchw(feature, self.backbone_cfg))

        return nchw_features, new_states
    