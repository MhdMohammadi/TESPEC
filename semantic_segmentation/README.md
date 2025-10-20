
# Semantic Segmentation

This module provides code for training **feed-forward** and **recurrent** models for event-based semantic segmentation on the **DSEC** and **DDD17** datasets.

---

## 🛠️ Installation
Please follow the installation instructions provided in the [main repository README](../README.md) to set up the Python environment and dependencies.

---

## 📦 Dataset
You will need to download the [**DSEC**](https://dsec.ifi.uzh.ch/dsec-semantic/) and [**DDD17**](https://github.com/uzh-rpg/ess?tab=readme-ov-file) datasets for semantic segmentation.  
After downloading, ensure the folder structures match those described in [`dsec_structure.txt`](dsec_structure.txt) and [`ddd17_structure.txt`](ddd17_structure.txt).

---

## 🧪 Evaluation

First, download the desired checkpoint from the [main page](../README.md).  
Then, run the following commands to evaluate our pretrained models:

```bash
# Evaluating on DSEC
python test_pl.py dataset=DSEC +experiment="DSEC_recurrent.yaml" \
  checkpoint.name=TESPEC \
  'checkpoint.path=<path to checkpoint>' \
  dataset.representation.seq_length=1 \
  dataset.dataset_path=/workspace/datasets/DSEC \
  hardware.gpus=[0]

# Evaluating on DDD17
python test_pl.py dataset=DDD17 +experiment="DDD17_recurrent.yaml" \
  checkpoint.name=TESPEC \
  'checkpoint.path=<path to checkpoint>' \
  dataset.representation.seq_length=1 \
  dataset.name='Stream DDD17' \
  dataset.dataset_path=<path to dataset> \
  hardware.gpus=[0]


````
you need to provide checkpoint and dataset paths. 

---

## 🚀 Training

You can train **feed-forward** models, and **recurrent** models with or without TESPEC pretraining.

```bash
# Train a feed-forward model from scratch
python train_pl.py dataset=DSEC +experiment="DSEC_feedforward.yaml" dataset.dataset_path=<path to dataset>
python train_pl.py dataset=DDD17 +experiment="DDD17_feedforward.yaml" dataset.dataset_path=<path to dataset>

# Train a recurrent model from scratch
python train_pl.py dataset=DSEC +experiment="DSEC_recurrent.yaml" dataset.dataset_path=<path to dataset>
python train_pl.py dataset=DDD17 +experiment="DDD17_recurrent.yaml" dataset.dataset_path=<path to dataset>

# Train a recurrent model initialized with TESPEC pretrained weights
python train_pl.py dataset=DSEC +experiment="DSEC_recurrent.yaml" \
  pretraining.backbone_name=TESPEC \
  'pretraining.path=<path to checkpoint>' \
  dataset.dataset_path=<path to dataset>

python train_pl.py dataset=DDD17 +experiment="DDD17_recurrent.yaml" \
  pretraining.backbone_name=TESPEC \
  'pretraining.path=<path to checkpoint>' \
  dataset.dataset_path=<path to dataset>
```

---

## ⚙️ Development Mode

For convenience, a lightweight development script `train_dev.py` is provided.
This script loads the dataset and model **without PyTorch Lightning**, allowing for quick experiments and debugging.

```bash
# Example: run a feed-forward model in development mode
python train_dev.py dataset=DSEC +experiment="DSEC_feedforward.yaml" dataset.dataset_path=<path to dataset>
```

---

## 📚 Notes

* All configurations are managed via **Hydra** under the `configs/` directory.

---

## Citation

If you use this code or trained model, please cite:

```bibtex
@article{mohammadi2025tespec,
  title={TESPEC: Temporally-Enhanced Self-Supervised Pretraining for Event Cameras},
  author={Mohammadi, Mohammad and Wu, Ziyi and Gilitschenski, Igor},
  journal={arXiv preprint arXiv:2508.00913},
  year={2025}
}
```


