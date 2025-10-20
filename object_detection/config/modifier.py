import os
from typing import Tuple

import math
from omegaconf import DictConfig, open_dict
from omegaconf import OmegaConf

from data.utils.spatial import get_dataloading_hw


def dynamically_modify_train_config(config: DictConfig, mode='train'):
    with open_dict(config):
        slurm_job_id = os.environ.get("SLURM_JOB_ID")
        if slurm_job_id and slurm_job_id != '':
            config.slurm_job_id = int(slurm_job_id)

        dataset_cfg = config.dataset

        dataset_name = dataset_cfg.name
        assert dataset_name in {'gen1', 'gen4'}
        dataset_hw = get_dataloading_hw(dataset_config=dataset_cfg)

        mdl_cfg = config.model
        mdl_name = mdl_cfg.name
        if mdl_name == 'rnndet':
            backbone_cfg = mdl_cfg.backbone
            backbone_name = backbone_cfg.name
            # if backbone_name == 'MaxViTRNN':
            if backbone_name == 'SwinV1':
                partition_split_32 = backbone_cfg.partition_split_32
                assert partition_split_32 in (1, 2, 4)

                multiple_of = 32 * partition_split_32
                mdl_hw = _get_modified_hw_multiple_of(hw=dataset_hw, multiple_of=multiple_of)
                print(f'Set {backbone_name} backbone (height, width) to {mdl_hw}')
                # backbone_cfg.in_res_hw = mdl_hw
                backbone_cfg.image_size = mdl_hw

            else:
                print(f'{backbone_name=} not available')
                raise NotImplementedError
            num_classes = 2 if dataset_name == 'gen1' else 3
            mdl_cfg.head.num_classes = num_classes
            print(f'Set {num_classes=} for detection head')
        else:
            print(f'{mdl_name=} not available')
            raise NotImplementedError
    
        config.wandb.group_name = config.dataset.name

    config.experiment.name = f'{config.dataset.name}-rnnX{config.model.backbone.lstm.use}-{config.pretraining.backbone_name}-bsX{config.batch_size.train}-gpuX{len(config.hardware.gpus)}'


def _get_modified_hw_multiple_of(hw: Tuple[int, int], multiple_of: int) -> Tuple[int, ...]:
    assert isinstance(hw, tuple), f'{type(hw)=}, {hw=}'
    assert len(hw) == 2
    assert isinstance(multiple_of, int)
    assert multiple_of >= 1
    if multiple_of == 1:
        return hw
    new_hw = tuple(math.ceil(x / multiple_of) * multiple_of for x in hw)
    return new_hw
