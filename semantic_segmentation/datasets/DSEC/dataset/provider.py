from pathlib import Path
import torch

from .sequence import Sequence

def create_dataset(split, dataset_cfg):
    dataset_root = Path(dataset_cfg.dataset_path)
    dataset_path = dataset_root / split 
    assert dataset_root.is_dir(), str(dataset_root)
    assert dataset_path.is_dir(), str(dataset_path)

    seq = list()
    if split == 'train':
        seq_namelist = ['zurich_city_00_a', 'zurich_city_01_a', 'zurich_city_02_a',
                                    'zurich_city_04_a', 'zurich_city_05_a', 'zurich_city_06_a',
                                    'zurich_city_07_a', 'zurich_city_08_a']
    elif split == 'test':
        seq_namelist = ['zurich_city_13_a', 'zurich_city_14_c', 'zurich_city_15_a']
    else:
        raise NotImplementedError

    for child in dataset_path.iterdir():
        if any(k in str(child) for k in seq_namelist):
            seq.append(Sequence(child, split, dataset_cfg))

    dataset = torch.utils.data.ConcatDataset(seq)
    return dataset
        
