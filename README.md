# COMP482 Project 2 - T1: Fine-Grained Classification with Transfer Learning (Oxford 102 Flowers)

Team: <Name Surname>, <Name Surname> | MEF University, Fall 2026

## Question
How much do ImageNet pretraining and architecture choice (CNN vs. ViT) matter when only about 10 labeled images per class are available?

## Repository structure
- `src/` - data loading, models, training (AMP, resume, CSV logging), evaluation, `run_all.sh`
- `notebooks/` - Colab notebooks (the Setup cell is always first)
- `docs/` - Git workflow, proposal draft
- `results/` - small summary tables (CSV); large files (weights, runs) stay on Google Drive

## Quick start (Colab, GPU runtime)
Open `notebooks/01_setup_and_sanity.ipynb` and run the cells in order.

Train one model:
```bash
python -m src.train --model resnet50 --mode finetune --aug standard --epochs 25 --seed 0 --name r50_ft_std_s0
```
Modes: `scratch`, `linear` (frozen backbone), `finetune`. Models: `small_cnn`, `resnet18`, `resnet50`, `efficientnet_b0`, `deit_small`, `vit_base`, `mobilenetv3`.

## Rules we follow
- Every number in the report comes from `runs/*/summary.json` or `log.csv` (traceability).
- Hyper-parameters are selected on the validation set only. The test set is used once, with `--final_test`.
- Main models are reported as mean +/- std over 3 seeds.
- Model weights are stored on Google Drive; the link is given in the report.
