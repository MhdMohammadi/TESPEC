import torch
from typing import Any, Optional, Tuple, Union, Dict
import pytorch_lightning as pl
import numpy as np
from models.model_generator import generate_model
from eval.loss_functions import TaskLoss
from eval.metrics import MetricsSemseg
from utils.padding import InputPadderFromShape
from einops import rearrange
import random
import csv

class ModelModule(pl.LightningModule):
    def __init__(self, full_cfg):
        super(ModelModule, self).__init__()

        self.full_cfg = full_cfg
        self.model = generate_model(full_cfg.model)
        self.loss = TaskLoss(full_cfg.loss).to(self.device)
        self.train_metric = MetricsSemseg(full_cfg.metric)
        self.val_metric = MetricsSemseg(full_cfg.metric)
        self.test_metric = MetricsSemseg(full_cfg.metric)
        self.memorized_state = None
        
        self.input_padder = InputPadderFromShape(
            desired_hw=tuple(full_cfg.dataset.final_shape))

        self.train_vis_step = 0
        self.val_vis_step = 0
        self.loss_vals = []
        
        self.file = open('output.csv', mode='w', newline='')
        self.writer = csv.writer(self.file)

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

        return output_dict

    def step(self, batch, batch_idx, metric, mode='train'):
        output_dict = {}
        data = rearrange(batch[0], 'b seq c h w -> seq b c h w')
        batch_size = data.shape[1]
        if batch[1].ndim > 2:
            sem_label = rearrange(batch[1], 'b seq h w -> (seq b) h w')
            valid_label = True
        else:
            valid_label = False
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

        if valid_label:
            outputs = outputs[-1]

            outputs = outputs[..., :h, :w]

            sem_label = sem_label.to(self.device).long()

            loss = self.full_cfg.loss.head_weight * self.loss(outputs, sem_label)
            
            metric.update_batch(outputs[:batch_size].argmax(dim=1), sem_label[:batch_size])

            output_dict['loss'] = loss
            output_dict['pred_labels'] = outputs[:batch_size].argmax(dim=1).to(torch.uint8)
            output_dict['orig_labels'] = sem_label[:batch_size].to(torch.uint8)

        return output_dict
        
    def on_train_epoch_start(self):
        self.train_metric.reset()
        self.loss_vals = []

    def on_train_epoch_end(self):
        try:
            res = self.train_metric.get_metrics_summary()
            self.log('train/mean_iou', res['mean_iou'].item(), on_epoch=True, on_step=False, sync_dist=True)
            self.log('train/acc', res['acc'].item(), on_epoch=True, on_step=False, sync_dist=True)
            self.loss_vals = []
        except:
            pass
 
    def on_validation_epoch_start(self):
        self.val_metric.reset()

    def on_validation_epoch_end(self):
        try:
            res = self.val_metric.get_metrics_summary()
            print(res)
            self.log('val/mean_iou', res['mean_iou'].item(), on_epoch=True, on_step=False, sync_dist=True)
            self.log('val/acc', res['acc'].item(), on_epoch=True, on_step=False, sync_dist=True)
        except:
            pass
 
    def on_test_epoch_start(self):
        self.test_metric.reset()

    def on_test_epoch_end(self):
        res = self.test_metric.get_metrics_summary()
        self.log('test/mean_iou', res['mean_iou'], on_epoch=True, on_step=False, sync_dist=True)
        self.log('test/acc', res['acc'], on_epoch=True, on_step=False, sync_dist=True)

        print(res)
        
    def configure_optimizers(self) -> Any:
        optim_cfg = self.full_cfg.optim
        backbone_lr_decay = optim_cfg.backbone_learning_rate_decay
        lr = optim_cfg.lr
        if backbone_lr_decay == 1.0:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=optim_cfg.weight_decay)
            max_lr = optim_cfg.lr
        else:
            optimizer = torch.optim.AdamW([
                {'params': self.model.backbone.parameters(), 'lr': lr / backbone_lr_decay},  # Backbone with lr=1e-5
                {'params': [p for n, p in self.model.named_parameters() if 'backbone' not in n], 'lr': lr}  # All other params with lr=1e-4
            ])
            max_lr = [lr / backbone_lr_decay, lr]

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
            max_lr=max_lr,
            div_factor=scheduler_cfg.div_factor,
            final_div_factor=final_div_factor_pytorch,
            total_steps=total_steps,
            pct_start=scheduler_cfg.pct_start,
            cycle_momentum=False,
            anneal_strategy=scheduler_cfg.anneal_strategy)
        lr_scheduler_config = {
            "scheduler": lr_scheduler,
            "interval": "step",
            "frequency": 1,
            "strict": True,
            "name": 'learning_rate',
        }

        return {'optimizer': optimizer, 'lr_scheduler': lr_scheduler_config}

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
            pred_labels = outputs['pred_labels'][sample_idx].detach().cpu() * (255 // self.full_cfg.metric.num_classes)
            orig_labels = outputs['orig_labels'][sample_idx].detach().cpu() * (255 // self.full_cfg.metric.num_classes)
            
            merged_images.append(rearrange([pred_labels, orig_labels], 'pl H W-> (pl H) W', pl=2))            
            captions.append(f'original and precited labels of sample_{sample_idx}')

        grid = torch.hstack(merged_images)
        self.logger.log_image(key, [grid.float().unsqueeze(0),])


