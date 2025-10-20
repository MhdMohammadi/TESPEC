import pytorch_lightning as pl
from omegaconf import DictConfig
import torch
import collections
import os

def reload_backbone(module: pl.LightningModule, config: DictConfig) -> pl.LightningModule:
    pretraining_cfg = config.pretraining 
    assert os.path.exists(pretraining_cfg.path)
    
    ckpt = torch.load(pretraining_cfg.path, weights_only=False)
    mae_ckpt = ckpt['state_dict']
    prefix = 'model.encoder.'

    encoder_ckpt = collections.OrderedDict()

    for key in mae_ckpt.keys():
        if key.startswith(prefix):
            encoder_ckpt[key[len(prefix):]] = mae_ckpt[key]

    backbone_keys = set(module.model.backbone.state_dict().keys())
    state_dict_keys = set(encoder_ckpt.keys())

    missing_keys = backbone_keys - state_dict_keys
    unexpected_keys = state_dict_keys - backbone_keys

    if missing_keys:
        print("Missing keys:", missing_keys)
    if unexpected_keys:
        print("Unexpected keys:", unexpected_keys)

    module.model.backbone.load_state_dict(encoder_ckpt, strict=True)
            
    print('---- backbone has been loaded ----')
    print(pretraining_cfg.path)
        
    return module
    