## https://github.com/hamarh/HMNet_pth/blob/main/hmnet/dataset/mvsec.py

# Hierarchical Neural Memory Network
# 
# Copyright (C) 2023 National Institute of Advanced Industrial Science and Technology
# 
# All rights reserved.
# 
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
# 
#     * Redistributions of source code must retain the above copyright notice,
#       this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright notice,
#       this list of conditions and the following disclaimer in the documentation
#       and/or other materials provided with the distribution.
#     * Neither the name of {{ project }} nor the names of its contributors
#       may be used to endorse or promote products derived from this software
#       without specific prior written permission.
# 
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import random
import torch
import h5py
from einops import rearrange

from datasets.utils.representation import StackedHistogram
from datasets.BaseSequenceStream import BaseSequenceStream
from datasets.utils.augmentor import augmentate

from .builder import build_eventrepr

dataset_address = {'train': {'outdoor_day': ['outdoor_day2']},
                   'test' : {'outdoor_night': ['outdoor_night1', 'outdoor_night2', 'outdoor_night3'], 'outdoor_day': ['outdoor_day1']}}


class MVSEC(BaseSequenceStream):
    def __init__(self, split, dataset_cfg, fpath):
        super().__init__(split, dataset_cfg)
        self.config = dataset_cfg

        fpath_data = f'{fpath}_data.hdf5'
        fpath_gt = f'{fpath}_gt.hdf5'
        fpath_x_matrix = f'{fpath[:-1]}_left_x_map.txt'
        fpath_y_matrix = f'{fpath[:-1]}_left_y_map.txt'

        print(fpath_data)
        
        self.data = h5py.File(fpath_data)
        self.gt = h5py.File(fpath_gt)

        self.events = self.data['davis']['left']['events'] # x, y, t, p (unit t: sec)
        self.imgs = self.data['davis']['left']['image_raw'] # x, y, t, p (unit t: sec)
        self.event_times = self.events[:, 2]
        self.time_offset = self.event_times[0]


        if self.config.calibrate == False:
            self.labels = self.gt['davis']['left']['depth_image_raw']
            self.label_times = self.gt['davis']['left']['depth_image_raw_ts']
        else:
            self.labels = self.gt['davis']['left']['depth_image_rect']
            self.label_times = self.gt['davis']['left']['depth_image_rect_ts']

        self.x_matrix = self.read_matrix(fpath_x_matrix)
        self.y_matrix = self.read_matrix(fpath_y_matrix)

        self.data_length = self.config.representation.delta_t_per_tensor * self.seq_length / 1000

        self.total_seq = len(self.labels)

        rep_cfg = dataset_cfg.representation
        self.representation = StackedHistogram(bins=rep_cfg.frames_per_tensor * rep_cfg.seq_length, 
                                               height=dataset_cfg.shape[0], 
                                               width=dataset_cfg.shape[1], 
                                               count_cutoff=rep_cfg.count_cutoff)
    def read_matrix(self, path):
        with open(path, 'r') as file:
            matrix = []
            
            for line in file:
                # Split each line into values (assuming they're separated by spaces)
                row = line.strip().split()
                    
                # Convert each value from string to integer (or float if needed)
                row = [float(value) for value in row]
                # Add the row to the matrix
                matrix.append(row)

        # Now matrix is a 2D list containing the matrix from the file
        matrix = np.array(matrix)
        return matrix    

    
    def __len__(self):
        return self.total_seq

    def _get_depth_label(self, index):
        return self.labels[index]
    
    def _get_events(self, index, data_length):
        end_t = self.label_times[index]
        start_t = end_t - data_length
        l_pointer = np.searchsorted(self.event_times, start_t, 'left')
        r_pointer =  np.searchsorted(self.event_times, end_t, 'left')        

        return self.events[l_pointer: r_pointer]

    def _preprocess_events(self, events):
        h, w = self.x_matrix.shape
        
        if self.config.calibrate:
            calibrated_x = self.x_matrix[events[:, 1].astype(np.int32), events[:, 0].astype(np.int32)]
            calibrated_y = self.y_matrix[events[:, 1].astype(np.int32), events[:, 0].astype(np.int32)]

            events[:, 0] = calibrated_x
            events[:, 1] = calibrated_y

        events[:, 2] -= self.time_offset
        events[:, 2] *= 1000
        events[:, 3] = (events[:, 3] + 1) // 2
        events = events.astype(np.int64)

        mask_x = np.logical_or(events[:, 0] < 0, events[:, 0] >= w)
        mask_y = np.logical_or(events[:, 1] < 0, events[:, 1] >= h)
        mask = np.logical_or(mask_x, mask_y)
        events = events[~mask]

        events = torch.from_numpy(events)
        return events
        

    def __getitem__(self, index):
        time_scaling = random.uniform(self.config.augmentation.min_time_scale, 
                                      self.config.augmentation.max_time_scale)
        data_length = self.data_length * time_scaling
        
        label = self._get_depth_label(index)
        labels_tensor = [torch.from_numpy(label)]
        labels_tensor = torch.stack(labels_tensor)
        events = self._get_events(index, data_length)

        events = self._preprocess_events(events)

        seq_tensor = self.representation.construct(x=events[:, 0], 
                                                   y=events[:, 1], 
                                                   pol=events[:, 3], 
                                                   time=events[:, 2])

        ## TODO: Should be edited for a cleaner code
        seq_tensor = rearrange(seq_tensor, 'c (sq fr) h w -> sq (c fr) h w', sq=self.seq_length)
        seq_tensor = seq_tensor[..., :self.label_height, :self.label_width]
        
        if self.split == 'train':
            seq_tensor, labels_tensor = augmentate(seq_tensor, labels_tensor, self.dataset_cfg.augmentation, 0)

        return seq_tensor, labels_tensor, index == 0

def create_dataset(split, dataset_cfg):
    # if split == 'test':
    #     if dataset_cfg.test.startswith('outdoor_night'):
    #         dataset_address[split] = {'outdoor_night': [dataset_cfg.test]}
    #     elif dataset_cfg.test.startswith('outdoor_day'):
    #         dataset_address[split] = {'outdoor_day': [dataset_cfg.test]}
    #     else:
    #         raise NotImplementedError

    dataset_directories = dataset_address[split]
    seq = list()
    for setting in dataset_directories.keys():
        for trajectory in dataset_directories[setting]:
            fpath = dataset_cfg.dataset_path + '/' + setting + '/' + trajectory
            seq.append(MVSEC(split,
                             dataset_cfg, 
                             fpath=fpath))
    return torch.utils.data.ConcatDataset(seq)
