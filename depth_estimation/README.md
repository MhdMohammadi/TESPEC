
# Depth Estimation

This module provides code for training **feed-forward** and **recurrent** models for event-based moncular depth estimation on the **MVSEC** dataset.

---

## 🛠️ Installation
Please follow the installation instructions provided in the [main repository README](../README.md) to set up the Python environment and dependencies.

---

## 📦 Dataset
You will need to download the [**MVSEC**](https://drive.google.com/drive/folders/1gDy2PwVOu_FPOsEZjojdWEB2ZHmpio8D) dataset for depth estimation.  
After downloading, ensure the folder structures match those described in [`mvsec_structure.txt`](mvsec_structure.txt).

---

## 🧪 Evaluation

First, download the desired checkpoint from the [main page](../README.md).  
Then, run the following commands to evaluate our pretrained models:

```bash
python test_pl.py dataset=MVSEC +experiment="MVSEC_recurrent.yaml" checkpoint.name=TESPEC 'checkpoint.path=<path to ckpt>' dataset.dataset_path=<path to dataset> dataset.representation.seq_length=1

````
you need to provide checkpoint and dataset paths. 

---

## 🚀 Training

You can train **feed-forward** models, and **recurrent** models with or without TESPEC pretraining.

```bash
# Train a model from scratch
python train_pl.py dataset=MVSEC +experiment="MVSEC_feedforward.yaml" dataset.dataset_path=<path to dataset>
python train_pl.py dataset=MVSEC +experiment="MVSEC_recurrent.yaml" dataset.dataset_path=<path to dataset>

# Train a model initialized by TESPEC weights
python train_pl.py dataset=MVSEC +experiment="MVSEC_recurrent.yaml" pretraining.backbone_name=TESPEC 'pretraining.path=<path to ckpt>' dataset.dataset_path=<path to dataset>
```

---

## ⚙️ Development Mode

For convenience, a lightweight development script `train_dev.py` is provided.
This script loads the dataset and model **without PyTorch Lightning**, allowing for quick experiments and debugging.

```bash
# Example: run a feed-forward model in development mode
python train_dev.py dataset=MVSEC +experiment="MVSEC_feedforward.yaml" dataset.dataset_path=<path to dataset>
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

