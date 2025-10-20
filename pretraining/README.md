
# Pretraining

This module provides code for pretraining **recurrent** models on the **Gen1** and **1Mpx** datasets. Note that following [RVT](https://github.com/uzh-rpg/RVT), 1Mpx dataset is called **Gen4** in this codebase.

---

## 🛠️ Installation
Please follow the installation instructions provided in the [main repository README](../README.md) to set up the Python environment and dependencies.

---

## 📦 Dataset
You will need to download the pre-processed version of [**Gen1**](https://github.com/uzh-rpg/RVT) and [**Gen4**](https://github.com/uzh-rpg/RVT) datasets for pretraining.  
After downloading, ensure the folder structures match those described in [`gen1_structure.txt`](gen1_structure.txt) and [`gen4_structure.txt`](gen4_structure.txt).

---


## 🚀 Training

You can pretrain **recurrent** models on Gen1 or Gen4 (recommended) datasets.

```bash
python train_pl.py dataset=gen1 dataset.path=<path to dataset>
python train_pl.py dataset=gen4 dataset.path=<path to dataset>
```

---

## 📚 Notes

* All configurations are managed via **Hydra** under the `configs/` directory.
---

## Citation

If you use this code or pretrained model, please cite:

```bibtex
@article{mohammadi2025tespec,
  title={TESPEC: Temporally-Enhanced Self-Supervised Pretraining for Event Cameras},
  author={Mohammadi, Mohammad and Wu, Ziyi and Gilitschenski, Igor},
  journal={arXiv preprint arXiv:2508.00913},
  year={2025}
}
```
