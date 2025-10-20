from omegaconf import DictConfig
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from einops import rearrange
import pytorch_lightning as pl
import random
import wandb
from datetime import timedelta


def get_ckpt_callback(config: DictConfig, dir_path) -> ModelCheckpoint:
    cktp_callback = ModelCheckpoint(
        dirpath=dir_path,
        monitor='val/loss',
        filename='epoch={epoch:03d}-step={step}-loss={val/loss:.2f}',
        save_top_k=1,
        mode='min',
        auto_insert_metric_name=False,
        train_time_interval=timedelta(minutes=config.logging.ckpt_every_n_min),
        # every_n_epochs=config.logging.ckpt_every_n_epochs,
        save_last=True,
        verbose=True)
    cktp_callback.CHECKPOINT_NAME_LAST = 'last_epoch={epoch:03d}-step={step}'
    return cktp_callback


### Grad
from typing import Any

from pytorch_lightning.utilities.rank_zero import rank_zero_only

import pandas as pd
import plotly.express as px


def get_grad_flow_figure(named_params):
    """Creates figure to visualize gradients flowing through different layers in the net during training.
    Can be used for checking for possible gradient vanishing / exploding problems.
    Usage: Use this function after loss.backwards()
    """
    data_dict = {
        'name': list(),
        'grad_abs': list(),
    }
    for name, param in named_params:
        if param.requires_grad and param.grad is not None:
            grad_abs = param.grad.abs()
            data_dict['name'].append(name)
            data_dict['grad_abs'].append(grad_abs.mean().cpu().item())

    data_frame = pd.DataFrame.from_dict(data_dict)

    fig = px.bar(data_frame, x='name', y='grad_abs')
    return fig


class GradFlowLogCallback(Callback):
    def __init__(self, log_every_n_train_steps: int):
        super().__init__()
        assert log_every_n_train_steps > 0
        self.log_every_n_train_steps = log_every_n_train_steps

    @rank_zero_only
    def on_before_zero_grad(self, trainer: pl.Trainer, pl_module: pl.LightningModule, optimizer: Any) -> None:
        # NOTE: before we had this in the on_after_backward callback.
        # This was fine for fp32 but showed unscaled gradients for fp16.
        # That is why we move it to on_before_zero_grad where gradients are scaled.
        global_step = trainer.global_step
        if global_step % self.log_every_n_train_steps != 0:
            return
        named_parameters = pl_module.named_parameters()
        figure = get_grad_flow_figure(named_parameters)
        trainer.logger.log_metrics({'train/gradients': figure}, step=global_step)
