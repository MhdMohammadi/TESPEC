import glob
from os.path import join, exists, dirname, basename
import os
import cv2
import torch
import numpy as np

from .utils import load_files_in_directory, extract_events_from_memmap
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


class DDD17Events(BaseSequenceStream):
    def __init__(self, split, dataset_cfg):        
        super().__init__(split, dataset_cfg)

        data_dirs = sorted(glob.glob(join(dataset_cfg.dataset_path, "dir*")))
        assert len(data_dirs) > 0
        assert split in ["train", "val", "test"]

        self.dirs = get_split(data_dirs, split)

        self.files = []
        for d in self.dirs:
            self.files += glob.glob(join(d, "segmentation_masks", "*.png"))


        print("[DDD17Segmentation]: Found %s segmentation masks for split %s" % (len(self.files), split))

        # load events and image_idx -> event index mapping
        self.img_timestamp_event_idx = {}
        self.event_data = {}

        print("[DDD17Segmentation]: Loading real events.")
        self.event_dirs = self.dirs

        for d in self.event_dirs:
            img_timestamp_event_idx, t_events, xyp_events, _ = load_files_in_directory(d, self.delta_t_per_tensor * self.seq_length)
            self.img_timestamp_event_idx[d] = img_timestamp_event_idx
            self.event_data[d] = [t_events, xyp_events]
        
    def __len__(self):
        return len(self.files)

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
        segmentation_mask_file = self.files[idx]
        segmentation_mask = cv2.imread(segmentation_mask_file, 0)
        label_original = np.array(segmentation_mask)
        labels_tensor = [torch.from_numpy(label_original)]
        labels_tensor = torch.stack(labels_tensor)
        
        directory = dirname(dirname(segmentation_mask_file))
        img_idx = int(basename(segmentation_mask_file).split("_")[-1].split(".")[0]) - 1

        img_timestamp_event_idx = self.img_timestamp_event_idx[directory]
        t_events, xyp_events = self.event_data[directory]
        
        # events has form x, y, t_ns, p (in [0,1])
        events = extract_events_from_memmap(t_events, xyp_events, img_idx, img_timestamp_event_idx, self.fixed_duration,
                                            self.events_per_tensor)
        events = torch.from_numpy(events)
        seq_tensor = self.representation.construct(x=events[:, 0], y=events[:, 1], pol=events[:, 3], time=events[:, 2])


        seq_tensor = rearrange(seq_tensor, 'c (sq fr) h w -> sq (c fr) h w', sq=self.seq_length)
        seq_tensor = seq_tensor[..., :self.label_height, :self.label_width]

        if self.split == 'train':
            seq_tensor, labels_tensor = augmentate(seq_tensor, labels_tensor, self.dataset_cfg.augmentation, self.ignore_index)

        return seq_tensor, labels_tensor, False


