from .MVSEC.dataset import create_dataset as MVSEC

def generate_dataset(split, dataset_cfg):
    if dataset_cfg.name == 'MVSEC':
        return MVSEC(split, dataset_cfg)
    else:
        raise NotImplementedError
