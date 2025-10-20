import math

def set_dynamic_values(config):
    label_shape = config.dataset.label_shape
    backbone_div = config.model.backbone.divisible
    
    image_size = (math.ceil(label_shape[0] / backbone_div) * backbone_div, math.ceil(label_shape[1] / backbone_div) * backbone_div)
    config.model.backbone.image_size = image_size
    config.dataset.final_shape = image_size
    config.experiment.name = f'{config.dataset.name}-rnnX{config.model.backbone.lstm.use}-{config.pretraining.backbone_name}-bsX{config.batch_size.train}-gpuX{len(config.hardware.gpus)}'
