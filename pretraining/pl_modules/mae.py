import torch
import pytorch_lightning as pl
import numpy as np
from omegaconf import DictConfig
from einops.layers.torch import Rearrange
from einops import rearrange, reduce
from typing import Any, Dict
import random

from data.utils.types import DataType
from models.mae import MAE
from .utils.mae import merge_mixed_batches, RNNHisotry, Mode
from utils.padding import InputPadderFromShape
from utils.preprocessing import normalize_patch
from utils.dynamic_image import DynamicImage
import torch.nn as nn

class ModelModule(pl.LightningModule):
    def __init__(self, full_config: DictConfig):
        super().__init__()

        self.full_config = full_config
        self.mdl_config = full_config.model
        self.train_config = self.full_config.training
        self.dataset_config = self.full_config.dataset

        self.model = MAE(mdl_config=self.mdl_config)
    
        self.dynamic_image = DynamicImage(config=self.full_config.dataset.dynamic_image)
        
        self.input_padder = InputPadderFromShape(desired_hw=tuple(self.mdl_config.backbone.image_size))

        self.loss = torch.nn.MSELoss() if self.full_config.loss.type == 'mse' else torch.nn.CrossEntropyLoss()
                
        self.train_loss = []
        
        self.mode_2_rnn_states: Dict[Mode, RNNHisotry] = {
            Mode.TRAIN: RNNHisotry(),
            Mode.VAL: RNNHisotry(),
            Mode.TEST: RNNHisotry(),
        }

        ## TODO: redundant, remove for clean code
        patch_size = self.mdl_config.patch_size
        self.to_patch = Rearrange('b c (h p1) (w p2) -> b (h w) (c p1 p2)', p1 = patch_size[0], p2 = patch_size[1])
    

        self.train_vis_step = 0
        self.val_vis_step = 0

    def forward(self, inputs):
        return self.MAE(inputs)

    def get_worker_id_from_batch(self, batch: Any) -> int:
        return batch['worker_id']

    def get_data_from_batch(self, batch: Any):
        return batch['data']

    def generate_mask(self, N, mask_ratio):
        h, w = self.mdl_config.backbone.image_size[0] // self.mdl_config.patch_size[0], self.mdl_config.backbone.image_size[1] // self.mdl_config.patch_size[1] 
        L = h * w
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.randn(N, L)

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # generate the binary mask: 0 is keep 1 is remove
        mask = torch.ones([N, L])
        mask[:, :len_keep] = 0
 
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)
    
        return mask.reshape(N, 1, h, w)

    def forward_batch(self, mode: Mode, batch: Any):
        batch = merge_mixed_batches(batch)
        data = self.get_data_from_batch(batch)
        worker_id = self.get_worker_id_from_batch(batch)
        
        ev_tensor_sequence = data[DataType.EV_REPR]
        sparse_obj_labels = data[DataType.OBJLABELS_SEQ]
        is_first_sample = data[DataType.IS_FIRST_SAMPLE]
        token_mask_sequence = data.get(DataType.TOKEN_MASK, None)

        self.mode_2_rnn_states[mode].reset(worker_id=worker_id, indices_or_bool_tensor=is_first_sample)

        sequence_len = len(ev_tensor_sequence)
        assert sequence_len > 0
                
        outputs = {}
        outputs['backbone_features'] = []
        outputs['ev_tensors'] = []
        outputs['masked_ev_tensors'] = []
        outputs['target_outputs'] = []

        ## read the previous states and target image from previous stages, if exists
        prev_states, prev_target_image = self.mode_2_rnn_states[mode].get_states(worker_id=worker_id)

        self.dynamic_image.reset(prev_target_image)

        batch_size = ev_tensor_sequence[0].shape[0]
        encoder_mask = self.generate_mask(batch_size, self.mdl_config.encoder_masking_ratio)
        

        for tidx in range(sequence_len):
            ev_tensors = ev_tensor_sequence[tidx]
            ev_tensors = ev_tensors.to(dtype=self.dtype)
            ev_tensors = self.input_padder.pad_tensor_ev_repr(ev_tensors)


            self.dynamic_image.update(ev_tensors)

            encoder_outputs, states = self.model.encoder_forward(ev_tensors, prev_states, encoder_mask=encoder_mask)
            prev_states = states
            for k, v in encoder_outputs.items():
                outputs[k].append(v)

            outputs['ev_tensors'].append(ev_tensors)
            outputs['target_outputs'].append(self.dynamic_image.get())

        for k, v in outputs.items():
            outputs[k] = torch.vstack(v)

        outputs['encoder_mask'] = encoder_mask

        self.mode_2_rnn_states[mode].save_states_and_detach(worker_id=worker_id, states=prev_states, 
                                                            target_image=self.dynamic_image.get(normalization=False))

        decoded_images = self.model.decoder_forward(outputs['backbone_features'])
        outputs['decoded_outputs'] = decoded_images

        return outputs

    def compute_loss(self, outputs):
        target_outputs = outputs['target_outputs']
        decoded_outputs = outputs['decoded_outputs']

        c = 1.0
        if self.full_config.loss.domain == 'all':
            predicted, label = decoded_outputs, target_outputs
        elif self.full_config.loss.domain == 'masked':
            predicted, label = MAE.mask_tensor(decoded_outputs, 1 - outputs['encoder_mask'], None), MAE.mask_tensor(target_outputs, 1 - outputs['encoder_mask'], None)
            c = 1.0 / self.mdl_config.encoder_masking_ratio
        else:
            raise NotImplementedError

        label = self.to_patch(label)
        predicted = self.to_patch(predicted)
        if self.full_config.loss.normalize_target:
            label = normalize_patch(label)

        ## Note: when the loss is computed over masked patches, we should multiply the loss by 1/p, where p is the probability of masking
        return self.loss(label, predicted) * c


    def training_step(self, batch: Any, batch_idx: int):
        self.train_vis_step += 1

        mode = Mode.TRAIN

        # feed the model
        outputs = self.forward_batch(mode, batch)

        # compute the loss
        outputs['loss'] = self.compute_loss(outputs)

        # log the visualization (ideally we should define a callback)
        self.visualize('train/prediction', outputs, self.full_config.logging.vis.train_samples,
                            self.train_vis_step, self.full_config.logging.vis.train_steps)

        # save the loss
        self.train_loss.append(outputs['loss'].detach().item())
        if len(self.train_loss) > 0 and len(self.train_loss) % self.full_config.logging.log_every_n_steps == 0:
            self.log('train/loss', np.mean(self.train_loss), on_epoch=False, on_step=True, prog_bar=True)
            self.train_loss = []

        return outputs


    def validation_step(self, batch: Any, batch_idx: int):
        self.val_vis_step += 1
        mode = Mode.VAL        

        # feed the model
        outputs = self.forward_batch(mode, batch)
        
        # compute the loss
        outputs['loss'] = self.compute_loss(outputs)

        # log the visualization (ideally we should define a callback)
        self.visualize('val/prediction', outputs, self.full_config.logging.vis.val_samples, 
                self.val_vis_step, self.full_config.logging.vis.val_steps)

        # save the loss
        self.log('val/loss', outputs['loss'], on_epoch=True, sync_dist=True)

        return outputs


    def configure_optimizers(self) -> Any:
        lr = self.train_config.learning_rate
        weight_decay = self.train_config.weight_decay
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        scheduler_params = self.train_config.lr_scheduler
        if not scheduler_params.use:
            return optimizer

        total_steps = scheduler_params.total_steps
        assert total_steps is not None
        assert total_steps > 0
        # Here we interpret the final lr as max_lr/final_div_factor.
        # Note that Pytorch OneCycleLR interprets it as initial_lr/final_div_factor:
        final_div_factor_pytorch = scheduler_params.final_div_factor / scheduler_params.div_factor
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            max_lr=lr,
            div_factor=scheduler_params.div_factor,
            final_div_factor=final_div_factor_pytorch,
            total_steps=total_steps,
            pct_start=scheduler_params.pct_start,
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


    ### Visualization

    def visualize(self, key, outputs, log_n_samples, curr_step, vis_steps):
        if curr_step % vis_steps != 0:
            return

        target_outputs = outputs['target_outputs']
        num_samples = len(target_outputs)
        assert num_samples > 0
        log_n_samples = min(num_samples, log_n_samples)

        merged_images = []
        captions = []

        dynamic_image_config = self.full_config.dataset.dynamic_image
   
        indices = random.sample(range(0, num_samples), log_n_samples)
        for sample_idx in indices:
            ev_tensors = self.ev_repr_to_img(outputs['ev_tensors'][sample_idx].cpu().numpy())[:, :, 0]
            masked_ev_tensors = self.ev_repr_to_img(outputs['masked_ev_tensors'][sample_idx].detach().cpu().numpy())[:, :, 0]  
            if dynamic_image_config.mode in ['separated']:
                target_outputs = ev_tensors
                decoded_outputs = self.ev_repr_to_img(outputs['decoded_outputs'][sample_idx].detach().cpu().numpy())[:, :, 0]
            elif dynamic_image_config.mode in ['short_accumulated', 'long_accumulated', 'gray_scale']:
                target_outputs = self.scale_image_to_uint8(outputs['target_outputs'][sample_idx][0])
                decoded_outputs = self.scale_image_to_uint8(outputs['decoded_outputs'][sample_idx][0])
            
            merged_images.append(rearrange([ev_tensors, masked_ev_tensors, target_outputs, decoded_outputs], 'pl H W-> (pl H) W', pl=4))
            captions.append(f'First frame of sample_{sample_idx}')


        grid = np.array([np.hstack(merged_images)])
        self.logger.log_image(key, [grid.astype(np.float32),])


    @staticmethod
    def ev_repr_to_img(x: np.ndarray):
        ch, ht, wd = x.shape[-3:]
        assert ch > 1 and ch % 2 == 0
        ev_repr_reshaped = rearrange(x, '(posneg C) H W -> posneg C H W', posneg=2)
        img_neg = np.asarray(reduce(ev_repr_reshaped[0], 'C H W -> H W', 'sum'), dtype='int32')
        img_pos = np.asarray(reduce(ev_repr_reshaped[1], 'C H W -> H W', 'sum'), dtype='int32')
        img_diff = img_pos - img_neg
        img = 127 * np.ones((ht, wd, 3), dtype=np.uint8)
        img[img_diff > 0] = 255
        img[img_diff < 0] = 0
        return img

    @staticmethod
    def scale_image_to_uint8(image_float):
        image_float = image_float.detach().cpu().numpy()

        # Normalize the float values to the range [0.0, 1.0]
        image_normalized = (image_float - np.min(image_float)) / (np.max(image_float) - np.min(image_float) + 1e-4)

        # Scale the normalized values to uint8 range [0, 255]
        image_uint8 = (image_normalized * 255).astype(np.uint8)

        return image_uint8