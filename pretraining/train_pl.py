import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl

from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary

from pl_modules.utils.fetch import fetch_data_module, fetch_model_module
from pl_utils.callbacks import get_ckpt_callback, GradFlowLogCallback
from pl_utils.checkpoint import create_ckpt_dir, detect_ckpt
from pl_utils.logger import create_wandb_logger
from config import set_dynamic_values

import torch, os, warnings
os.environ["HYDRA_FULL_ERROR"] = "1"
warnings.simplefilter("always")
torch.autograd.set_detect_anomaly(True)
# random seed
seed_value = 7
pl.seed_everything(seed_value, workers=True)

@hydra.main(config_path='config', config_name='train', version_base='1.3')
def main(config: DictConfig):
    set_dynamic_values(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    # ---------------------
    # DDP
    # ---------------------
    gpu_config = config.hardware.gpus
    gpus = OmegaConf.to_container(gpu_config) if OmegaConf.is_config(gpu_config) else gpu_config
    gpus = gpus if isinstance(gpus, list) else [gpus]
    config.hardware.gpus = gpus
    distributed_backend = config.hardware.dist_backend
    assert distributed_backend in ('nccl', 'gloo'), f'{distributed_backend=}'
    strategy = DDPStrategy(process_group_backend=distributed_backend,
                           find_unused_parameters=True,
                           gradient_as_bucket_view=True) if len(gpus) > 1 else 'auto'


    # ---------------------
    # Data
    # ---------------------
    data_module = fetch_data_module(config)
    
    # ---------------------
    # Model
    # ---------------------
    module = fetch_model_module(config)
    
    # ---------------------
    # Checkpoint
    # --------------------- 
    ckpt_dir = create_ckpt_dir(config)
    ckpt_path = detect_ckpt(ckpt_dir)

    # ---------------------
    # logger
    # ---------------------
    logger = create_wandb_logger(config)
    
    # ---------------------
    # Callbacks
    # ---------------------
    callbacks = []
    callbacks.append(get_ckpt_callback(config, ckpt_dir))
    callbacks.append(GradFlowLogCallback(config.logging.log_every_n_steps))
    callbacks.append(ModelSummary(max_depth=2))
    callbacks.append(LearningRateMonitor(logging_interval='step'))
    # callbacks.append(MAEVizCallback(config))

    val_check_interval = config.validation.val_check_interval
    check_val_every_n_epoch = config.validation.check_val_every_n_epoch
    assert val_check_interval is None or check_val_every_n_epoch is None


    # ---------------------
    # Training
    # ---------------------
    trainer = pl.Trainer(
        # accelerator='gpu',
        callbacks=callbacks,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=check_val_every_n_epoch,
    #  devices=gpus, 
        gradient_clip_val=config.training.gradient_clip_val,
    #  gradient_clip_algorithm='value',
        limit_train_batches=config.training.limit_train_batches, 
        limit_val_batches=config.validation.limit_val_batches,
        logger=logger,
        log_every_n_steps=config.logging.log_every_n_steps,
    #  precision=config.training.precision,                       
        max_steps=config.training.max_steps,
    #  strategy=strategy, 
        # sync_batchnorm=False if strategy == 'auto' else True,
        num_sanity_val_steps=0,
    )

    trainer.fit(model=module, datamodule=data_module, ckpt_path=ckpt_path)
    
if __name__ == "__main__":
    main()
