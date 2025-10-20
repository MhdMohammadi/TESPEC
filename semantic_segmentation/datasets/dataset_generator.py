from .DDD17.DDD17_dataset import DDD17Events
from .DDD17.DDD17_stream_dataset import StreamDDD17Events
from .DSEC.dataset.provider import create_dataset

def generate_dataset(split, dataset_cfg):
    if dataset_cfg.name == 'DDD17':
        return DDD17Events(split, dataset_cfg)
    elif dataset_cfg.name == 'DSEC':
        return create_dataset(split, dataset_cfg)
    elif dataset_cfg.name == 'Stream DDD17':
        return StreamDDD17Events(split, dataset_cfg)
    else:
        raise NotImplementedError
