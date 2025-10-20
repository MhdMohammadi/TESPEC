from omegaconf import DictConfig
from .backbone import Backbone

def generate_backbone(backbone_cfg: DictConfig):
    return Backbone(backbone_cfg)

