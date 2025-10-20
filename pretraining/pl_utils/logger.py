from pytorch_lightning.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf

def create_wandb_logger(full_config: DictConfig) -> WandbLogger:
    wandb_config = full_config.wandb
    
    logger = WandbLogger(
        project=wandb_config.project_name,
        name=wandb_config.name,
        id=wandb_config.id,
        save_dir=wandb_config.runpath,
    )
    
    return logger