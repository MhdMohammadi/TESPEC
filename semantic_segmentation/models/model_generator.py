from .upernet import UperNet

def generate_model(model_cfg):
    if model_cfg.name == 'UperNet':
        return UperNet(model_cfg)
    else:
        raise NotImplementedError        