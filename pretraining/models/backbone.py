from omegaconf import DictConfig
from typing import Dict, Optional, Tuple

from data.utils.types import FeatureMap, BackboneFeatures, LstmState, LstmStates

from .backbones.swinv1 import create_swinv1 as SwinV1
from .layers.lstm import DWSConvLSTM2d
import torch as th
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
        return x.permute(0, 3, 1, 2).contiguous()
    elif backbone_cfg.name == 'SwinV2':
        return x.permute(0, 3, 1, 2).contiguous()
    elif backbone_cfg.name == 'official_SwinV2':
        return x
    else:
        raise NotImplementedError

def nchw2nhwc(x, backbone_cfg):
    if backbone_cfg.name == 'MaxViT':
        return x
    elif backbone_cfg.name == 'SwinV1':
        return x.permute(0, 2, 3, 1).contiguous()
    elif backbone_cfg.name == 'SwinV2':
        return x.permute(0, 2, 3, 1).contiguous()
    elif backbone_cfg.name == 'official_SwinV2':
        return x
    else:
        raise NotImplementedError

class Backbone(nn.Module):
    def __init__(self, backbone_cfg):
        super(Backbone, self).__init__()
        self.backbone_cfg = backbone_cfg
        
        self.pure_backbone = generate_pure_backbone(backbone_cfg)

        self.strides = backbone_cfg.strides
        self.stage_dims = backbone_cfg.stage_dims

        self.lstm_blocks = None
        if backbone_cfg.lstm.use:
            self.create_lstm(backbone_cfg)

    def create_lstm(self, backbone_cfg):
        lstm_cfg = backbone_cfg.lstm
        self.lstm_blocks = []
        for feature in backbone_cfg.stage_dims:
            self.lstm_blocks.append(DWSConvLSTM2d(dim=feature,
                                                  dws_conv=lstm_cfg.dws_conv,
                                                  dws_conv_only_hidden=lstm_cfg.dws_conv_only_hidden,
                                                  dws_conv_kernel_size=lstm_cfg.dws_conv_kernel_size,
                                                  cell_update_dropout=lstm_cfg.drop_cell_update))
        self.lstm_blocks = nn.ModuleList(self.lstm_blocks)

    def forward(self, x: th.Tensor, prev_states: Optional[LstmStates] = None, token_mask: Optional[th.Tensor] = None) \
        -> Tuple[BackboneFeatures, LstmStates]:
        if self.lstm_blocks is None:
            features, new_states = self.pure_backbone(x), None
        else:
            features = []
            new_states = []
            for i, layer in enumerate(self.pure_backbone.children()):
                x = layer(x)
                if i > 0:

                    x = nhwc2nchw(x, self.backbone_cfg)
                    prev_state = None if prev_states is None else prev_states[i - 1]
                    h_c_tuple = self.lstm_blocks[i - 1](x, prev_state)
                    x = h_c_tuple[0]
                    new_states.append(h_c_tuple)
                    x = nchw2nhwc(x, self.backbone_cfg)

                features.append(x)
    
        features = features[-4:]
        output: Dict[int, FeatureMap] = {}
        idx = 1
        for feature in features:
            output[idx] = (nhwc2nchw(feature, self.backbone_cfg))
            idx += 1
        
        return output, new_states


    def get_stage_dims(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        # assert min(stage_indices) >= 0, stage_indices
        # assert max(stage_indices) < len(self.stages), stage_indices
        return tuple(self.stage_dims[stage_idx] for stage_idx in stage_indices)

    def get_strides(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        # assert min(stage_indices) >= 0, stage_indices
        # assert max(stage_indices) < len(self.stages), stage_indices
        return tuple(self.strides[stage_idx] for stage_idx in stage_indices)