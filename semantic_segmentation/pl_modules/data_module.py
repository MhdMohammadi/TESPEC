from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from datasets.dataset_generator import generate_dataset
from torch.utils.data import DataLoader, random_split

class DataModule(pl.LightningDataModule):
    def __init__(self, full_cfg):
        super(DataModule, self).__init__()
        self.dataset_cfg = full_cfg.dataset
        self.batch_cfg = full_cfg.batch_size
        self.hardware_cfg = full_cfg.hardware
        self.training_cfg = full_cfg.training
        
    def setup(self, stage=None):
        # This method is called for both 'fit' and 'test', you can use it to split your data if needed
        if stage == 'fit' or stage is None:
            if self.dataset_cfg.name == 'DSEC':
                # self.train_dataset = generate_dataset('train', dataset_cfg=self.dataset_cfg)
                self.val_dataset = generate_dataset('test', dataset_cfg=self.dataset_cfg)                  
                print(f'train dataset size: {len(self.train_dataset)}')
                print(f'val dataset size: {len(self.val_dataset)}')
            
            elif self.dataset_cfg.name == 'DDD17':
                self.train_dataset = generate_dataset('train', dataset_cfg=self.dataset_cfg)
                self.val_dataset = generate_dataset('val', dataset_cfg=self.dataset_cfg)                  
            else:
                raise NotImplementedError

        if stage == 'test' or stage is None:
            self.test_dataset = generate_dataset('test', dataset_cfg=self.dataset_cfg)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_cfg.train,
                          shuffle=True, drop_last=True, pin_memory=False,
                          num_workers=self.hardware_cfg.num_workers.train)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_cfg.val, 
                          shuffle=False, drop_last=True, pin_memory=False,
                          num_workers=self.hardware_cfg.num_workers.val)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_cfg.test, 
                          shuffle=False, drop_last=True, pin_memory=False,
                          num_workers=self.hardware_cfg.num_workers.test)

