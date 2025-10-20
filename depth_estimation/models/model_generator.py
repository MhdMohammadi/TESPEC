from .midas import MidasNet

def generate_model(model_cfg):
    return MidasNet(model_cfg)
