import math

def set_dynamic_values(config):
    input_raw_shape = config.dataset.shape
    backbone_div = config.model.backbone.divisible
    
    image_size = (math.ceil(input_raw_shape[0] / backbone_div) * backbone_div, math.ceil(input_raw_shape[1] / backbone_div) * backbone_div)
    config.model.backbone.image_size = image_size
    config.dataset.final_shape = image_size
    config.experiment.name = f'{config.dataset.name}-rnnX{config.model.backbone.lstm.use}-{config.pretraining.backbone_name}-bsX{config.batch_size.train}-gpuX{len(config.hardware.gpus)}'