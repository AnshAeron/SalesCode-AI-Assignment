"""
Dataset Loader
SalesCode AI - Spot the Fake Photo

Optimized Version
-----------------
Features
--------
- Stratified Train / Validation Split
- Deterministic Split
- Camera-realistic Augmentations
- Better Hidden Dataset Generalization
- MobileNetV3 Small Optimized
"""

from copy import deepcopy

import numpy as np
from PIL import Image

from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit

from torchvision import datasets
from torchvision import transforms

from torch.utils.data import DataLoader
from torch.utils.data import Subset

from src.config import *


# ==========================================================
# Near-duplicate grouping (prevents train/val leakage)
# ==========================================================
#
# If you took several photos of the same object/screen from slightly
# different angles, a plain random split can put near-identical shots
# on BOTH sides of the split. The model then "memorizes" that scene and
# validation accuracy looks great without meaning the model generalizes.
# We compute a cheap perceptual hash per image and group near-duplicates
# together so they always land on the same side of the split.

def _phash(image_path, hash_size=8):
    """Cheap average-hash: resize small, grayscale, threshold vs mean."""
    img = Image.open(image_path).convert("L").resize(
        (hash_size, hash_size), Image.LANCZOS
    )
    pixels = np.asarray(img, dtype=np.float32)
    avg = pixels.mean()
    bits = (pixels > avg).flatten()
    return bits


def _hamming(a, b):
    return int(np.count_nonzero(a != b))


def build_duplicate_groups(image_paths, threshold=6):
    """
    Returns a group id (int) per image, where near-duplicate images
    (hamming distance <= threshold on their perceptual hash) share the
    same group id. Grouping is done greedily; fine for a few hundred
    images.
    """
    hashes = [_phash(p) for p in image_paths]
    group_ids = [-1] * len(image_paths)
    next_group = 0

    for i in range(len(image_paths)):
        if group_ids[i] != -1:
            continue
        group_ids[i] = next_group
        for j in range(i + 1, len(image_paths)):
            if group_ids[j] != -1:
                continue
            if _hamming(hashes[i], hashes[j]) <= threshold:
                group_ids[j] = next_group
        next_group += 1

    return group_ids


# ==========================================================
# Training Transform
# ==========================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=3
    ),

    transforms.RandomApply(
        [
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02
            )
        ],
        p=0.50
    ),

    transforms.RandomApply(
        [
            transforms.GaussianBlur(
                kernel_size=3,
                sigma=(0.1, 1.2)
            )
        ],
        p=0.20
    ),

    transforms.RandomAutocontrast(
        p=0.20
    ),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03),
        scale=(0.97, 1.03)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================================
# Validation Transform
# ==========================================================

val_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================================
# DataLoader
# ==========================================================

def get_dataloaders():

    base_dataset = datasets.ImageFolder(
        DATASET_DIR
    )

    labels = base_dataset.targets

    image_paths = [path for path, _ in base_dataset.samples]

    groups = build_duplicate_groups(image_paths)

    n_groups = len(set(groups))
    n_images = len(image_paths)

    if n_groups < n_images:
        print(
            f"[dataset] Found {n_images - n_groups} near-duplicate "
            f"image(s) grouped into {n_groups} unique scene groups "
            f"(out of {n_images} images). These will be kept on the "
            f"same side of the train/val split."
        )

    splitter = GroupShuffleSplit(

        n_splits=1,

        train_size=TRAIN_SPLIT,

        random_state=SEED

    )

    train_indices, val_indices = next(

        splitter.split(

            list(range(len(labels))),

            labels,

            groups=groups

        )

    )

    train_dataset = deepcopy(base_dataset)

    val_dataset = deepcopy(base_dataset)

    train_dataset.transform = train_transform

    val_dataset.transform = val_transform

    train_dataset = Subset(

        train_dataset,

        train_indices

    )

    val_dataset = Subset(

        val_dataset,

        val_indices

    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        pin_memory=True

    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True

    )

    return (

        train_loader,

        val_loader,

        base_dataset.classes

    )