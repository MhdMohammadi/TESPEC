import torch
from omegaconf import DictConfig, OmegaConf
import hydra

import pytorch_lightning as pl
from lightning.pytorch.loggers import CSVLogger
from pl_modules.fetch import fetch_data_module, fetch_model_module
from config import set_dynamic_values
from config import set_dynamic_values

# # random seed
seed_value = 7
pl.seed_everything(seed_value, workers=True)

@hydra.main(config_path='config', config_name='train', version_base='1.2')
def main(config: DictConfig):
    set_dynamic_values(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)

    gpus = config.hardware.gpus
    
    # ---------------------
    # Data
    # ---------------------
    data_module = fetch_data_module(config)
    
    # ---------------------
    # Model
    # ---------------------
    module = fetch_model_module(config)
    # load the checkpoint
    module.load_state_dict(torch.load(config.checkpoint.path, weights_only=False)['state_dict'])

    # ---------------------
    # Logging and Checkpoints
    # ---------------------
    logger = CSVLogger(save_dir='./validation_logs')

    
    logger.log_hyperparams({'dataset': config.dataset.name, 
                            'ckpt': config.checkpoint.name,
                            'ckpt_path': config.checkpoint.path,
                            'seq_length': config.dataset.representation.seq_length})
    
    # ---------------------
    # Training
    # ---------------------
    trainer = pl.Trainer(
        accelerator='gpu',
        default_root_dir=None,
        devices=gpus,
        logger=logger,
        log_every_n_steps=100,
        precision=config.training.precision,
    )
    
    trainer.test(model=module, datamodule=data_module)
    
if __name__ == "__main__":
    main()