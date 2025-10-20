"""
Adapted from https://github.com/uzh-rpg/DSEC/blob/main/scripts/dataset/sequence.py
"""
from pathlib import Path
import h5py
import numpy as np
import torch
from PIL import Image

from datasets.utils.augmentor import augmentate, shiftUpId, shiftDownId
from ..utils.eventslicer import EventSlicer
import random
from einops import rearrange
from datasets.BaseSequenceStream import BaseSequenceStream

class Sequence(BaseSequenceStream):

    def __init__(self, seq_path: Path, split: str='train', dataset_cfg=None):
        assert seq_path.is_dir()
        super().__init__(split, dataset_cfg)

        self.sequence_name = seq_path.name

        self.locations = ['left']

        scenario_name = seq_path.parts[-1]
        # load timestamps
        self.timestamps = np.loadtxt(str(seq_path / f'{scenario_name}_semantic_timestamps.txt'), dtype='int64')

        # load label paths
        if self.semseg_num_classes == 11:
            label_dir = seq_path / '11classes'
        elif self.semseg_num_classes == 19:
            label_dir = seq_path / '19classes'
        else:
            raise ValueError
        
        assert label_dir.is_dir()
        label_pathstrings = list()
        for entry in label_dir.iterdir():
            assert str(entry.name).endswith('.png')
            label_pathstrings.append(str(entry))
        label_pathstrings.sort()
        self.label_pathstrings = label_pathstrings

        assert len(self.label_pathstrings) == self.timestamps.size

        self.h5f = dict()
        self.rectify_ev_maps = dict()
        self.event_slicers = dict()

        ev_dir = seq_path / 'events'
        for location in self.locations:
            ev_dir_location = ev_dir / location
            ev_data_file = ev_dir_location / 'events.h5'
            ev_rect_file = ev_dir_location / 'rectify_map.h5'

            h5f_location = h5py.File(str(ev_data_file), 'r')
            self.h5f[location] = h5f_location
            self.event_slicers[location] = EventSlicer(h5f_location)
            with h5py.File(str(ev_rect_file), 'r') as h5_rect:
                self.rectify_ev_maps[location] = torch.from_numpy(h5_rect['rectify_map'][()]).clone()
        
            self.min_ts = self.event_slicers[location].t_offset

    def getHeightAndWidth(self):
        return self.height, self.width

    @staticmethod
    def get_label(filepath: Path):
        assert filepath.is_file()
        label = Image.open(str(filepath))
        label = np.array(label)
        return label

    @staticmethod
    def close_callback(h5f_dict):
        for k, h5f in h5f_dict.items():
            h5f.close()

    def __len__(self):
        return self.timestamps.size

    def prepare_events(self, event_data, location):
        p = torch.from_numpy(event_data['p'])
        t = torch.from_numpy(event_data['t'].astype(np.int64))
        x = event_data['x'].astype(np.int16)
        y = event_data['y'].astype(np.int16)

        xy_rect = self.rectify_events(x, y, location)
        x_rect = xy_rect[:, 0] 
        y_rect = xy_rect[:, 1]

        mask_x = torch.logical_and(x_rect >= 0, x_rect < self.width)
        mask_y = torch.logical_and(y_rect >= 0, y_rect < self.height)
        mask = torch.logical_and(mask_x, mask_y)

        return x_rect[mask].to(torch.int16), y_rect[mask].to(torch.int16), t[mask], p[mask]

    def rectify_events(self, x: np.ndarray, y: np.ndarray, location: str):
        assert location in self.locations
        # From distorted to undistorted
        rectify_map = self.rectify_ev_maps[location]
        return rectify_map[y, x]

    def __getitem__(self, index):
        ## NOTE: latest label is the first label
        ## If you need to load multiple labels, you can change this part
        labels = []
        labels.append(torch.from_numpy(self.get_label(Path(self.label_pathstrings[index]))))
        labels_tensor = torch.stack(labels)

        ts_end = self.timestamps[index]

        output = {}
        for location in self.locations:
            if self.fixed_duration:
                ts_start = max(ts_end - self.delta_t_us, self.min_ts)
                event_data = self.event_slicers[location].get_events(ts_start, ts_end)
                x, y, t, p = self.prepare_events(event_data, location)
                seq_tensor = self.representation.construct(x=x, y=y, pol=p, time=t)
              
                seq_tensor = rearrange(seq_tensor, 'c (sq fr) h w -> sq (c fr) h w', sq=self.seq_length)
                seq_tensor = seq_tensor[..., :self.label_height, :self.label_width]
            else:
                raise NotImplementedError
            
            if self.split == 'train':
                seq_tensor, labels_tensor = augmentate(seq_tensor, labels_tensor, self.dataset_cfg.augmentation, self.ignore_index)

            if 'representation' not in output:
                output['representation'] = dict()
            output['representation'][location] = seq_tensor
                
        return output['representation']['left'], labels_tensor, (index == 0)


