"""
Model Definition
SalesCode AI - Spot the Fake Photo
"""

import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from src.config import DEVICE


def build_model(unfreeze_last_n_blocks=3):
    """
    Loads MobileNetV3-Small and fine-tunes the last `unfreeze_last_n_blocks`
    feature blocks (instead of freezing the whole backbone).

    Why: this task depends on subtle texture / frequency cues (moire,
    screen glare, pixel grid) that ImageNet-pretrained features are NOT
    tuned to preserve, since ImageNet training optimizes for object
    semantics. A fully frozen backbone forces the classifier to work with
    features that may have thrown away exactly the signal we need, which
    is what was causing the systematic "Real -> Screen" misclassification
    bias seen in validate_dataset.py.
    """

    # Load pretrained MobileNetV3
    model = mobilenet_v3_small(
        weights=MobileNet_V3_Small_Weights.DEFAULT
    )

    # Freeze the entire backbone first...
    for param in model.features.parameters():
        param.requires_grad = False

    # ...then unfreeze only the last N blocks so low-level ImageNet
    # features (edges, colors) stay fixed, but the deeper blocks can
    # adapt to screen-recapture texture patterns.
    total_blocks = len(model.features)
    unfreeze_from = max(0, total_blocks - unfreeze_last_n_blocks)

    for idx in range(unfreeze_from, total_blocks):
        for param in model.features[idx].parameters():
            param.requires_grad = True

    # Replace classifier with a small dropout for regularization
    # (important since the dataset is still fairly small, ~200 images)
    in_features = model.classifier[3].in_features

    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 2)
    )

    model = model.to(DEVICE)

    return model