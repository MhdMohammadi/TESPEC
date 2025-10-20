import os
from typing import Tuple

import math
from omegaconf import OmegaConf, DictConfig, open_dict

from data.utils.spatial import get_dataloading_hw

def set_dynamic_values(config):
    dataset_hw = config.dataset.resolution_hw
    if config.dataset.downsample_by_factor_2:
        dataset_hw = (dataset_hw[0] // 2, dataset_hw[1] // 2)

    backbone_div = config.model.backbone.divisible

    image_size = (math.ceil(dataset_hw[0] / backbone_div) * backbone_div, math.ceil(dataset_hw[1] / backbone_div) * backbone_div)
    config.model.backbone.image_size = image_size

    print(f'Set {config.model.backbone.name} backbone (height, width) to {image_size}')

    config.wandb.group_name = config.dataset.name
    config.experiment.name = f'{config.dataset.name}-rnnX{config.model.backbone.lstm.use}-bsX{config.batch_size.train}-gpuX{len(config.hardware.gpus)}'


def _get_modified_hw_multiple_of(hw: Tuple[int, int], multiple_of: int) -> Tuple[int, ...]:
    assert isinstance(hw, tuple), f'{type(hw)=}, {hw=}'
    assert len(hw) == 2
    assert isinstance(multiple_of, int)
    assert multiple_of >= 1
    if multiple_of == 1:
        return hw
    new_hw = tuple(math.ceil(x / multiple_of) * multiple_of for x in hw)
    return new_hw
