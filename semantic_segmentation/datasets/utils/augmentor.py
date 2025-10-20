import torch
import random
from torch.nn.functional import interpolate
import matplotlib.pyplot as plt

def augmentate(seq_tensor, label_tensor, augmentation_cfg, ignore_index):
    h_flip = random.random()
    v_flip = random.random()
    zoom = random.random()    
    
    if h_flip < augmentation_cfg.h_flip:
        seq_tensor, label_tensor = flip(seq_tensor, label_tensor, -1)
    if v_flip < augmentation_cfg.v_flip:
        seq_tensor, label_tensor = flip(seq_tensor, label_tensor, -2)

    if zoom < augmentation_cfg.zoom.prob:
        tmp = random.random()
        if tmp < augmentation_cfg.zoom.zoom_in.weight:
            seq_tensor, label_tensor = zoom_in(seq_tensor, label_tensor, augmentation_cfg.zoom.zoom_in)
        else:
            seq_tensor, label_tensor = zoom_out(seq_tensor, label_tensor, augmentation_cfg.zoom.zoom_out, ignore_index)
    return seq_tensor, label_tensor
    
def flip(data, label, dim):
    data = torch.flip(data, dims=[dim])
    label = torch.flip(label, dims=[dim])
    return data, label

def zoom_in(data, label, zoom_in_cfg):
    scale_factor = random.uniform(zoom_in_cfg.min, zoom_in_cfg.max)
    h, w = data.shape[-2], data.shape[-1]
    new_h, new_w = int(h / scale_factor), int(w / scale_factor)
    delta_h, delta_w = h - new_h, w - new_w
    x0, y0 = random.randint(0, delta_h), random.randint(0, delta_w)
    data_, label_ = data[..., x0:x0+new_h, y0:y0+new_w], label[..., x0:x0+new_h, y0:y0+new_w]
    new_data = interpolate(data_, size=(h, w), mode='nearest-exact')
    new_label = interpolate(label_[None, ...], size=(h, w), mode='nearest-exact')[0]
    return new_data, new_label

def zoom_out(data, label, zoom_out_cfg, ignore_index):
    scale_factor = random.uniform(zoom_out_cfg.min, zoom_out_cfg.max)
    h, w = data.shape[-2], data.shape[-1]
    new_h, new_w = int(h / scale_factor), int(w / scale_factor)
    delta_h, delta_w = h - new_h, w - new_w
    x0, y0 = random.randint(0, delta_h), random.randint(0, delta_w)
    data_ = interpolate(data, size=(new_h, new_w), mode='nearest-exact')
    label_ = interpolate(label[None, ...], size=(new_h, new_w), mode='nearest-exact')[0]
    new_data, new_label = torch.zeros_like(data), torch.ones_like(label) * ignore_index
    new_data[..., x0:x0+new_h, y0:y0+new_w] = data_
    new_label[..., x0:x0+new_h, y0:y0+new_w] = label_
    return new_data, new_label 
    
def shiftUpId(imgin):
    imgout = imgin.copy() + 1
    return imgout


def shiftDownId(imgin):
    imgout = imgin.copy()
    imgout[imgin == 0] = 256  # ignore label + 1
    imgout -= 1
    return imgout