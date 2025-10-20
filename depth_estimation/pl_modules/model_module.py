import torch
from typing import Any, Optional, Tuple, Union, Dict
import pytorch_lightning as pl
import numpy as np
import matplotlib.pyplot as plt
import random
import wandb
import torchvision
import torch.nn as nn
from einops import rearrange

from models.model_generator import generate_model
from eval.loss_functions import TaskLoss
from eval.metrics import Metrics
from utils.padding import InputPadderFromShape
# from utils import radam
from eval.post_process import post_process, _Ndepth_to_depth

class ModelModule(pl.LightningModule):
    def __init__(self, full_cfg):
        super(ModelModule, self).__init__()

        self.full_cfg = full_cfg
        self.model = generate_model(full_cfg.model)
        self.loss = TaskLoss(full_cfg.loss).to(self.device)
        self.train_metric = Metrics(full_cfg.metrics)
        self.val_metric = Metrics(full_cfg.metrics)
        self.test_metric = Metrics(full_cfg.metrics)
        self.memorized_state = None
        
        self.input_padder = InputPadderFromShape(
            desired_hw=tuple(full_cfg.dataset.final_shape))
        print('desired hw:', full_cfg.dataset.final_shape)
        
        self.train_vis_step = 0
        self.val_vis_step = 0
        self.viz_labels = []
        self.loss_vals = []
        self.prev_state = None

    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        self.train_vis_step += 1
        output_dict = self.step(batch, batch_idx, self.train_metric)

        self.loss_vals.append(output_dict['loss'].item())
        self.log('loss', output_dict['loss'].item(), prog_bar=True, sync_dist=True)
        self.log('train/loss', output_dict['loss'].item(), on_epoch=True, on_step=False, sync_dist=True)
        self.visualize('train/prediction', output_dict, self.full_cfg.logging.vis.train_samples,
                       self.train_vis_step, self.full_cfg.logging.vis.train_steps)

        return output_dict

    def validation_step(self, batch, batch_idx):
        self.val_vis_step += 1
        output_dict = self.step(batch, batch_idx, self.val_metric, 'val')

        self.log('val/loss', output_dict['loss'].item(), on_epoch=True, on_step=False, sync_dist=True)
        self.visualize('val/prediction', output_dict, self.full_cfg.logging.vis.val_samples, 
                       self.val_vis_step, self.full_cfg.logging.vis.val_steps)

        return output_dict

    def test_step(self, batch, batch_idx):
        output_dict = self.step(batch, batch_idx, self.test_metric, 'test')

        self.log('test/loss', output_dict['loss'].item(), on_epoch=True, on_step=False)

        return output_dict

    def step(self, batch, batch_idx, metric, mode='train'):
        output_dict = {}
        data = rearrange(batch[0], 'b seq c h w -> seq b c h w')
        batch_size = data.shape[1]
        labels = rearrange(batch[1], 'b seq h w -> (seq b) h w')

        is_first = batch[2]
        h, w = self.full_cfg.dataset.label_shape

        if mode == 'test':
            if is_first:
                self.prev_state = None
            prev_state = self.prev_state
        else:
            prev_state = None

        outputs = []

        for j in range(data.shape[0]):
            ev_tensors = self.input_padder.pad_tensor_ev_repr(data[j]).to(torch.float16).to(self.device)
            output, state = self.model(ev_tensors, prev_state)
            prev_state = state

            outputs.append(output)
            
            
        self.prev_state = prev_state

        outputs = torch.stack(outputs[::-self.full_cfg.dataset.representation.label_freq])
        outputs = rearrange(outputs, 'seq b c h w -> (seq b) c h w')
        outputs = outputs[..., :h, :w]
        ## outputs are normalized between [0, 1]
                        
        labels = labels.to(self.device)                
        labels, normalized_labels = post_process(labels, self.full_cfg.metrics) 

        # Inputs must be in torch
        loss = self.loss(outputs, normalized_labels.unsqueeze(1))

        scaled_outputs = _Ndepth_to_depth(outputs, 
                                          self.full_cfg.metrics.min_depth, 
                                          self.full_cfg.metrics.max_depth)

        # Inputs must be in numpy
        metric.update_batch(scaled_outputs[:batch_size].detach().cpu().squeeze(1).numpy(), 
                            labels[:batch_size].detach().cpu().numpy())

        output_dict['loss'] = loss
                
        output_dict['pred_labels'] = scaled_outputs[:batch_size].detach().squeeze(1).cpu()
        output_dict['orig_labels'] = labels[:batch_size].detach().cpu()
        return output_dict
        
    def on_train_epoch_start(self):
        self.train_metric.reset()
        self.loss_vals = []

    def on_train_epoch_end(self):
        try:
            res = self.train_metric.get_metrics_summary()
            self.log('train/a1', res['a1'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('train/a2', res['a2'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('train/a3', res['a3'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('train/AbsRel', res['AbsRel'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('train/RMSE', res['RMSE'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('train/RMSElog', res['RMSElog'], on_epoch=True, on_step=False, sync_dist=True)
            self.loss_vals = []
        except:
            pass
 
    def on_validation_epoch_start(self):
        self.val_metric.reset()

    def on_validation_epoch_end(self):
        try:
            res = self.val_metric.get_metrics_summary()
            print(res)
            self.log('val/a1', res['a1'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('val/a2', res['a2'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('val/a3', res['a3'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('val/AbsRel', res['AbsRel'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('val/RMSE', res['RMSE'], on_epoch=True, on_step=False, sync_dist=True)
            self.log('val/RMSElog', res['RMSElog'], on_epoch=True, on_step=False, sync_dist=True)
        except:
            pass
 
    def on_test_epoch_start(self):
        self.test_metric.reset()
    

    def on_test_epoch_end(self):
        print(self.test_metric.get_metrics_summary())
        
            
    def configure_optimizers(self) -> Any:
        optim_cfg = self.full_cfg.optim


        optimizer = torch.optim.AdamW(self.model.parameters(), lr=optim_cfg.lr, weight_decay=optim_cfg.weight_decay)
    

        scheduler_cfg = optim_cfg.scheduler
        if not scheduler_cfg.use:
            return optimizer

        total_steps = scheduler_cfg.total_steps
        assert total_steps is not None
        assert total_steps > 0
        # Here we interpret the final lr as max_lr/final_div_factor.
        # Note that Pytorch OneCycleLR interprets it as initial_lr/final_div_factor:
        final_div_factor_pytorch = scheduler_cfg.final_div_factor / scheduler_cfg.div_factor
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            max_lr=optim_cfg.lr,
            div_factor=scheduler_cfg.div_factor,
            final_div_factor=final_div_factor_pytorch,
            total_steps=total_steps,
            pct_start=scheduler_cfg.pct_start,
            cycle_momentum=False,
            anneal_strategy='linear')
        lr_scheduler_config = {
            "scheduler": lr_scheduler,
            "interval": "step",
            "frequency": 1,
            "strict": True,
            "name": 'learning_rate',
        }

        return {'optimizer': optimizer, 'lr_scheduler': lr_scheduler_config}

    def normalize(self, arr, mask):
        masked_arr = arr[mask]
        mn = masked_arr.min()
        mx = masked_arr.max()

        res = (arr - mn) / (mx - mn) 
        res[~mask] = 0
        return res

    def visualize(self, key, outputs, log_n_samples, curr_step, vis_steps):
        if curr_step % vis_steps != 0:
            return

        num_samples = len(outputs['pred_labels'])
        assert num_samples > 0
        log_n_samples = min(num_samples, log_n_samples)

        merged_images = []
        captions = []
        
        indices = random.sample(range(0, num_samples), log_n_samples)
        for sample_idx in indices:
            mask = torch.isnan(outputs['orig_labels'][sample_idx].detach().cpu())
            pred_labels = (self.normalize(outputs['pred_labels'][sample_idx].detach().cpu(), ~mask))
            orig_labels = (self.normalize(outputs['orig_labels'][sample_idx].detach().cpu(), ~mask))
            merged_images.append(rearrange([pred_labels, orig_labels], 'pl H W-> (pl H) W', pl=2))            
            captions.append(f'original and precited labels of sample_{sample_idx}')

        grid = torch.hstack(merged_images)
        self.logger.log_image(key, [grid.float().unsqueeze(0),])
