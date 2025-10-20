## This file must be used only for validation in stream mode!

import glob
from os.path import join, exists, dirname, basename
import os
import cv2
import torch
import numpy as np
import re
from torch.utils.data import Dataset
import torch.nn.functional as f
import torchvision.transforms as transforms

from .utils import load_files_in_directory_recurrent, extract_events_from_memmap
from einops import rearrange
from utils.labels import shiftUpId, shiftDownId
from datasets.BaseSequenceStream import BaseSequenceStream
from datasets.utils.augmentor import augmentate


def get_split(dirs, split):
    return {
        "train": [dirs[0], dirs[2], dirs[3], dirs[5], dirs[6]],
        "test": [dirs[1]],
        "val": [dirs[1]]
    }[split]


def unzip_segmentation_masks(dirs):
    for d in dirs:
        assert exists(join(d, "segmentation_masks.zip"))
        if not exists(join(d, "segmentation_masks")):
            print("Unzipping segmentation mask in %s" % d)
            os.system("unzip %s -d %s" % (join(d, "segmentation_masks"), d))


class StreamDDD17Events(BaseSequenceStream):
    ## This class asumes that images of each directory are listed from 1 to N, without a skip.
    def __init__(self, split, dataset_cfg):        
        super().__init__(split, dataset_cfg)

        data_dirs = sorted(glob.glob(join(dataset_cfg.dataset_path, "dir*")))
        assert len(data_dirs) > 0
        assert split in ["test"]

        self.dirs = get_split(data_dirs, split)

        self.mask_files = []
        self.img_files = []
        for d in self.dirs:
            self.mask_files += sorted(glob.glob(join(d, "segmentation_masks", "*.png")))
            self.img_files += sorted(glob.glob(join(d, "imgs", "*.png")))

        # Filter images
        # Example file lists

        # Extract IDs from segmentation files
        self.segmentation_ids = [int(re.search(r'_(\d+)\.png$', fname).group(1)) for fname in self.mask_files]
        max_segmentation_id = max(self.segmentation_ids)

        print('max segmentation mask id is', max_segmentation_id)

        # Filter image files based on the max ID in segmentation files
        filtered_images = [
            fname for fname in self.img_files
            if int(re.search(r'_(\d+)\.png$', fname).group(1)) <= max_segmentation_id
        ]
        self.img_files = filtered_images

        print("[DDD17Segmentation]: Found %s segmentation masks for split %s" % (len(self.mask_files), split))
        print("[DDD17Segmentation]: Found %s images for split %s" % (len(self.img_files), split))

        # load events and image_idx -> event index mapping
        self.img_event_idx = {}
        self.event_data = {}

        print("[DDD17Segmentation]: Loading real events.")
        self.event_dirs = self.dirs

        for d in self.event_dirs:
            img_event_idx, t_events, xyp_events = load_files_in_directory_recurrent(d, self.img_files)
            self.img_event_idx[d] = img_event_idx
            self.event_data[d] = [t_events, xyp_events]
        
        print('[DDD17Segmentation]: Dataset has been created.')

        self.counter = 0

    def __len__(self):
        return len(self.img_files)

    def apply_augmentation(self, transform_a, events, label):
        label = shiftUpId(label)
        A_data = transform_a(image=events[0, :, :].numpy(), mask=label)
        label = A_data['mask']
        label = shiftDownId(label)
        if self.random_crop and self.split == 'train':
            events_tensor = torch.zeros((events.shape[0], self.shape_crop[0], self.shape_crop[1]))
        else:
            events_tensor = events
        for k in range(events.shape[0]):
            events_tensor[k, :, :] = torch.from_numpy(
                A.ReplayCompose.replay(A_data['replay'], image=events[k, :, :].numpy())['image'])
        return events_tensor, label

    def __getitem__(self, idx):
        img_file = self.img_files[idx]
        img_idx = int(basename(img_file).split("_")[-1].split(".")[0]) - 1

        if img_idx + 1 in self.segmentation_ids:
            tmp = img_file.replace("imgs", "segmentation_masks")
            segmentation_mask_file = tmp.replace("img", "segmentation")
            segmentation_mask = cv2.imread(segmentation_mask_file, 0)
            label_original = np.array(segmentation_mask)
            labels_tensor = [torch.from_numpy(label_original)]
            labels_tensor = torch.stack(labels_tensor)
        else:
            labels_tensor = torch.tensor([])
            
        directory = dirname(dirname(img_file))

        curr_event_idx = self.img_event_idx[directory][img_idx]
        prev_event_idx = self.img_event_idx[directory][img_idx - 1] if img_idx > 0 else 0

        t_events, xyp_events = self.event_data[directory]
        
        # events has form x, y, t_ns, p (in [0,1])
        events_between_imgs = np.concatenate([
            np.array(t_events[prev_event_idx:curr_event_idx], dtype="int64"),
            np.array(xyp_events[prev_event_idx:curr_event_idx], dtype="int64")
        ], -1)
        events = events_between_imgs[:, [1, 2, 0, 3]]  # events have format xytp, and p is in [0,1]

        events = torch.from_numpy(events)
        seq_tensor = self.representation.construct(x=events[:, 0], y=events[:, 1], pol=events[:, 3], time=events[:, 2])


        seq_tensor = rearrange(seq_tensor, 'c (sq fr) h w -> sq (c fr) h w', sq=self.seq_length)
        seq_tensor = seq_tensor[..., :self.label_height, :self.label_width]


        return seq_tensor, labels_tensor, (img_idx == 0), 
