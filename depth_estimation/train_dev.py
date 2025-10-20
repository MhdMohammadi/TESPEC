import hydra
from omegaconf import DictConfig, OmegaConf

from config import set_dynamic_values
from datasets.dataset_generator import generate_dataset
from models.model_generator import generate_model
from eval.loss_functions import TaskLoss

@hydra.main(config_path='config', config_name='train', version_base='1.3')
def main(config: DictConfig):
    set_dynamic_values(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)

    dataset = generate_dataset('train', dataset_cfg=config.dataset)
    model = generate_model(config.model)
    criteria = TaskLoss(config.loss)

    ## give me a simple training loop, remember the dataset is for recurrent models
    for batch in dataset:
        data, label, is_first = batch ## is_first is a boolean to show if the data is the first frame of the sequence

        pred = None ## TODO

        assert pred != None, 'pred needs to be computed!'
        loss = criteria(pred, label)

    
    
if __name__ == "__main__":
    main()
