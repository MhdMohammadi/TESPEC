
# Object Detection

This code is borrowed from [RVT](https://github.com/uzh-rpg/RVT) and adjusted for our setup.  This module provides code for training **feed-forward** and **recurrent** models for event-based Object Detection on the **Gen1** and **1Mpx** dataset. Following RVT, 1Mpx dataset is called **Gen4** in this codebase.

---

## 🛠️ Installation
Please follow the installation instructions provided in the [main repository README](../README.md) to set up the Python environment and dependencies.

---

## 📦 Dataset
You will need to download the pre-processed version of [**Gen1**](https://github.com/uzh-rpg/RVT) and [**Gen4**](https://github.com/uzh-rpg/RVT) datasets for object detection.
After downloading, ensure the folder structures match those described in [`mvsec_structure.txt`](mvsec_structure.txt).

---

## 🧪 Evaluation

First, download the desired checkpoint from the [main page](../README.md).  
Then, run the following commands to evaluate our pretrained models:

```bash
python test_pl.py dataset=gen1 +experiment/gen1="recurrent.yaml" checkpoint.name=TESPEC 'checkpoint.path=<path to checkpoint>' model.postprocess.confidence_threshold=0.001 dataset.path=<path to dataset> hardware.gpus=[0]
python test_pl.py dataset=gen4 +experiment/gen4="recurrent.yaml" checkpoint.name=TESPEC 'checkpoint.path=<path to checkpoint>' model.postprocess.confidence_threshold=0.001 dataset.path=<path to dataset> hardware.gpus=[0]

````
you need to provide checkpoint and dataset paths. 

---

## 🚀 Training

You can train **feed-forward** models, and **recurrent** models with or without TESPEC pretraining.

```bash
## train models from scratch on gen1 and 1mpx (gen4)
python train_pl.py dataset=gen1 +experiment/gen1="feedforward.yaml" dataset.path=<path to dataset>
python train_pl.py dataset=gen1 +experiment/gen1="recurrent.yaml" dataset.path=<path to dataaset>
python train_pl.py dataset=gen4 +experiment/gen4="feedforward.yaml" dataset.path=<path to dataaset>
python train_pl.py dataset=gen4 +experiment/gen4="recurrent.yaml" dataset.path=<path to dataaset>

## train models initialized with TESPEC weights
python train_pl.py dataset=gen1 +experiment/gen1="recurrent.yaml" pretraining.backbone_name=TESPEC 'pretraining.path=<path to checkpoint' dataset.path=<path to dataset>
python train_pl.py dataset=gen4 +experiment/gen4="recurrent.yaml" pretraining.backbone_name=TESPEC 'pretraining.path=<path to checkpoint>' dataset.path=<path to dataset>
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

