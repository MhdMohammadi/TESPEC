import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl

from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary

from pl_modules.fetch import fetch_data_module, fetch_model_module
from pl_utils.callbacks import get_ckpt_callback, GradFlowLogCallback
from pl_utils.checkpoint import create_ckpt_dir, detect_ckpt
from pl_utils.logger import create_wandb_logger
from utils.reload import reload_backbone
from config import set_dynamic_values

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

    if ckpt_path is None and config.pretraining.path:
        reload_backbone(module, config)

    # ---------------------
    # logger
    # ---------------------
    logger = create_wandb_logger(config)
    
    # ---------------------
    # Callbacks
    # ---------------------
    callbacks = []
    callbacks.append(get_ckpt_callback(config, ckpt_dir))
    callbacks.append(GradFlowLogCallback(config.logging.log_model_every_n_steps))
    callbacks.append(ModelSummary(max_depth=2))
    callbacks.append(LearningRateMonitor(logging_interval='step'))

    # ---------------------
    # Training
    # ---------------------
    trainer = pl.Trainer(accelerator='gpu',
                         callbacks=callbacks,
                         logger=logger,
                         gradient_clip_val=config.training.gradient_clip_val,
                         gradient_clip_algorithm='value',
                         devices=gpus, 
                         strategy=strategy, 
                         limit_train_batches=config.training.limit_train_batches, 
                         limit_val_batches=config.training.limit_val_batches,
                         max_steps=config.training.max_steps,
                         precision=config.training.precision,                       
                         num_sanity_val_steps=0,
                         accumulate_grad_batches=config.training.accumulate_grad_batches,
                         sync_batchnorm=config.training.sync_batchnorm
                        )

    trainer.fit(model=module, datamodule=data_module, ckpt_path=ckpt_path)
    
if __name__ == "__main__":
    main()
