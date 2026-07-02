"""
Project Configuration
SalesCode AI - Spot the Fake Photo

Optimized Configuration
-----------------------
- MobileNetV3 Small
- ImageNet Transfer Learning
- AdamW Optimized
- Hidden Dataset Generalization
- Deterministic Training
"""

from pathlib import Path
import random

import numpy as np
import torch

# ==========================================================
# Paths
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "dataset"

MODEL_DIR = ROOT_DIR / "models"

OUTPUT_DIR = ROOT_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)

OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================================
# Dataset
# ==========================================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

NUM_WORKERS = 0

TRAIN_SPLIT = 0.80

# ==========================================================
# Training
# ==========================================================

RANDOM_SEED = 42

SEED = RANDOM_SEED

EPOCHS = 25

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

EARLY_STOPPING = 7

# ==========================================================
# Evaluation
# ==========================================================

DEFAULT_THRESHOLD = 0.50

# ==========================================================
# Device
# ==========================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")

elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")

else:
    DEVICE = torch.device("cpu")

# ==========================================================
# Reproducibility
# ==========================================================

random.seed(RANDOM_SEED)

np.random.seed(RANDOM_SEED)

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

if torch.backends.cudnn.is_available():

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

if hasattr(torch, "mps") and torch.backends.mps.is_available():
    torch.mps.manual_seed(RANDOM_SEED)