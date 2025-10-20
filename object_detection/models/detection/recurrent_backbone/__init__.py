from omegaconf import DictConfig

from .maxvit_rnn import RNNDetector as MaxViTRNNDetector
from .backbone import Backbone

def build_recurrent_backbone(backbone_cfg: DictConfig):
    return Backbone(backbone_cfg)
    name = backbone_cfg.name
    if name == 'MaxViTRNN':
        return MaxViTRNNDetector(backbone_cfg)
    else:
        raise NotImplementedError
