import imp
import torch
from torch import nn
import torch.nn.functional as F
from einops import repeat
from einops.layers.torch import Rearrange
import matplotlib.pyplot as plt

from .backbone_generator import generate_backbone
from models.decoder.init import build_decoder
from omegaconf import DictConfig

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class MAE(nn.Module):
    def __init__(self, mdl_config: DictConfig):
        super().__init__()
            
        self.mdl_config = mdl_config
        self.backbone_cfg = self.mdl_config.backbone
        self.decoder_config = self.mdl_config.decoder
        
        image_height, image_width = self.mdl_config.backbone.image_size
        patch_height, patch_width = self.mdl_config.patch_size
        input_channels = self.mdl_config.input_channels
        
        self.encoder = generate_backbone(self.backbone_cfg) ## NCHW -> NCHW      
        self.decoder = build_decoder(self.mdl_config) ## NCHW -> NCHW
        
        ## Encoder mask
        if mdl_config.encoder_masking_type == 'parameter':
            self.encoder_mask_token = nn.Parameter(torch.zeros(1, patch_height, patch_width))
        else:
            self.encoder_mask_token = -1 * torch.ones(1, patch_height, patch_width).to(self.device)

        # Encoder to Decoder
        self.proj = nn.Conv2d(
            in_channels=mdl_config.backbone.stage_dims[-1], 
            out_channels=mdl_config.decoder.decoder_dim, 
            kernel_size=1)
            
    def mask_tensor(in_tensor, mask, token):
        """
            Inputs:
            - in_tensor: (N, C, H, W)
            - mask: (N, 1, h1, w1)
            - token: (c2, h2, w2)
            Output:
            - masked_tensor: (N, C, H, W)
        """
        N, C, H, W = in_tensor.shape
        n1, _, h1, w1 = mask.shape
                
        ## Up-Sample mask
        mask = mask.repeat(N // n1, 1, 1, 1).repeat_interleave(H // h1 ,axis=-2).repeat_interleave(W // w1, axis=-1).to(in_tensor.device)
        out_tensor = (1 - mask) * in_tensor
                
        ## Repeat token
        if token is not None:
            c2, h2, w2 = token.shape
            repeated_token = token.unsqueeze(0).repeat(N, C // c2, H // h2, W // w2).to(mask.device)
            out_tensor += mask * repeated_token

        return out_tensor

    def encoder_forward(self, ev_tensors, prev_states, encoder_mask):
        """
            Inputs:
            - ev_tensors: (N, c, h, w) tensor-image of events
            Outputs:
            - backbone_features: [(N, c_i, h_i, w_i)] feature maps 
        """
        masked_ev_tensors = MAE.mask_tensor(ev_tensors, encoder_mask, self.encoder_mask_token)

        backbone_features, states = self.encoder(masked_ev_tensors, prev_states=prev_states)

        output = {}
        output['masked_ev_tensors'] = masked_ev_tensors
        ## backbone_features is a dictionary
        output['backbone_features'] = backbone_features[len(backbone_features)] 
        
        return output, states
    
    def decoder_forward(self, backbone_features):
        ## x: (N, C, H, W)
        projected_features = self.proj(backbone_features)

        decoded_output = self.decoder(projected_features)

        return decoded_output
