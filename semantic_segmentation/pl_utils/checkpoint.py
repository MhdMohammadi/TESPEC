import os
import pwd
import glob
import torch
import time

def glob_all(dir_path, only_dir=False, sort=True, strip=True):
    """Similar to `scandir`, but return the entire path cat with dir_path."""
    if only_dir:
        pattern = os.path.join(dir_path, '*/')
    else:
        pattern = os.path.join(dir_path, '*')
    results = glob.glob(pattern)
    if sort:
        results.sort()
    if strip:
        results = [res.rstrip('/') for res in results]
    return results

def sort_file_by_time(files):
    """Sort filenames by its created time."""
    # the first one is the oldest (earliest created)
    return sorted(files, key=lambda x: os.path.getmtime(x))


# This function creates a checkpoint directory, 
# ans specify WandB config
def create_ckpt_dir(config):
    exp_name = config.experiment.name
    ckpt_dir = os.path.join('./checkpoint/', exp_name)

    os.makedirs(ckpt_dir, exist_ok=True)

    wandb_name = exp_name

    config.wandb.name = wandb_name
    config.wandb.id = wandb_name
    config.wandb.runpath = ckpt_dir
    
    return ckpt_dir
    
def detect_ckpt(ckpt_path: str):
    last_ckpt = None

    ckp_files = glob_all(ckpt_path)
    ckp_files = [ckp for ckp in ckp_files if ckp.endswith('.ckpt')]
    if ckp_files:
        ckp_files = sort_file_by_time(ckp_files)  # 0-th is oldest
        last_ckpt = ckp_files[-1]
        try:
            _ = torch.load(last_ckpt, map_location='cpu')
        # in case the last ckpt is corrupted
        except:
            os.remove(last_ckpt)
            last_ckpt = None
            if len(ckp_files) > 1:
                last_ckpt = ckp_files[-2]
        print(f'INFO: automatically detect checkpoint {last_ckpt}')

    return last_ckpt