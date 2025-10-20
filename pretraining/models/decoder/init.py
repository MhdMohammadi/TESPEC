from omegaconf import DictConfig
from .swinv1decoder import SwinV1Decoder

def build_decoder(mdl_config: DictConfig):
    name = mdl_config.decoder.name 
    if name == 'SwinV1Decoder':
        return SwinV1Decoder(mdl_config)
    else:
        raise NotImplementedError
