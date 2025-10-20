import pytorch_lightning as pl
from omegaconf import DictConfig
from pl_modules.data_module import DataModule
from pl_modules.model_module import ModelModule

def fetch_model_module(full_cfg: DictConfig) -> pl.LightningModule:
    return ModelModule(full_cfg)

def fetch_data_module(full_cfg: DictConfig) -> pl.LightningDataModule:
    return DataModule(full_cfg)
