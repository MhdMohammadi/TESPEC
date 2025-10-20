## borrowed from https://github.com/hamarh/HMNet_pth/blob/main/hmnet/models/base/head/task_head/depth_reg_head.py

import torch
import math

def post_process(labels, metrics_cfg):
    min_depth = metrics_cfg.min_depth
    max_depth = metrics_cfg.max_depth

    if metrics_cfg.clip_gt:
        labels = torch.clip(labels, min_depth, max_depth)
        return labels, _depth_to_Ndepth(labels, min_depth, max_depth)
    else:
        mask_val = (labels >= min_depth) & (labels <= max_depth)
        labels[~mask_val] = torch.nan
        return labels, _depth_to_Ndepth(labels, min_depth, max_depth)

def _depth_to_Ndepth(depth, min_depth, max_depth):
    alpha = math.log(max_depth / min_depth)
    ndepth = (depth / max_depth).log() / alpha + 1
    return ndepth

def _Ndepth_to_depth(ndepth, min_depth, max_depth):
    alpha = math.log(max_depth / min_depth)
    depth = max_depth * (alpha * (ndepth - 1)).exp()
    return depth
    