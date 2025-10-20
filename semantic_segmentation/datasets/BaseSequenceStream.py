import torch
from torch.utils.data import Dataset
from datasets.utils.representation import StackedHistogram

class BaseSequenceStream(Dataset):
    def __init__(self, split='train', dataset_cfg=None):
        self.dataset_cfg = dataset_cfg
        self.split = split

        # Set dimensions
        self.height, self.width = dataset_cfg.shape
        self.label_height, self.label_width = dataset_cfg.label_shape

        rep_cfg = dataset_cfg.representation
        # Set event representation
        self.seq_length = rep_cfg.seq_length
        self.frames_per_tensor = rep_cfg.frames_per_tensor
        self.events_per_tensor = rep_cfg.events_per_tensor
        self.delta_t_per_tensor = rep_cfg.delta_t_per_tensor
        self.count_cutoff = rep_cfg.count_cutoff        
        self.event_representation = rep_cfg.event_representation
        self.normalize_event = rep_cfg.normalize_event

        # Save delta timestamp
        self.fixed_duration = rep_cfg.fixed_duration
        if self.fixed_duration:
            delta_t_ms = self.seq_length * self.delta_t_per_tensor
            self.delta_t_us = delta_t_ms * 1000

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.semseg_num_classes = dataset_cfg.semseg_num_classes
        self.ignore_index = dataset_cfg.ignore_index
        
        self.representation = StackedHistogram(bins=self.frames_per_tensor * self.seq_length, height=self.height, 
                                               width=self.width, count_cutoff=self.count_cutoff)

    
    