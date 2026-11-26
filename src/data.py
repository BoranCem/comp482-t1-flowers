"""Flowers102 (resmi split: train=1020, val=1020, test=6149)."""
import random
from collections import defaultdict
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transforms(aug="standard", img_size=224):
    norm = T.Normalize(MEAN, STD)
    test_tf = T.Compose([T.Resize(256), T.CenterCrop(img_size), T.ToTensor(), norm])
    if aug == "none":
        train_tf = test_tf
    elif aug == "standard":
        train_tf = T.Compose([T.RandomResizedCrop(img_size), T.RandomHorizontalFlip(),
                              T.ToTensor(), norm])
    elif aug == "strong":  # Mixup/CutMix train.py icinde --mixup ile eklenir
        train_tf = T.Compose([T.RandomResizedCrop(img_size), T.RandomHorizontalFlip(),
                              T.RandAugment(num_ops=2, magnitude=9), T.ToTensor(), norm,
                              T.RandomErasing(p=0.25)])
    else:
        raise ValueError(aug)
    return train_tf, test_tf


def few_shot_subset(ds, shots, seed):
    """Her siniftan `shots` goruntu sec (few-shot egrisi uzantisi icin)."""
    labels = ds._labels
    by_cls = defaultdict(list)
    for i, y in enumerate(labels):
        by_cls[int(y)].append(i)
    rng = random.Random(seed)
    idx = []
    for y, ids in by_cls.items():
        idx += rng.sample(ids, min(shots, len(ids)))
    return Subset(ds, sorted(idx))


def get_loaders(root="/content/data", aug="standard", img_size=224, bs=32,
                workers=2, shots=None, seed=0):
    train_tf, test_tf = build_transforms(aug, img_size)
    tr = datasets.Flowers102(root, split="train", transform=train_tf, download=True)
    va = datasets.Flowers102(root, split="val", transform=test_tf, download=True)
    te = datasets.Flowers102(root, split="test", transform=test_tf, download=True)
    if shots:
        tr = few_shot_subset(tr, shots, seed)
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, pin_memory=True)
    return (DataLoader(tr, bs, shuffle=True, drop_last=True, generator=g, **kw),
            DataLoader(va, bs * 2, **kw),
            DataLoader(te, bs * 2, **kw))
