"""
outputs:
Accuracy
Precision
Recall
F1 Score
ROC AUC

outputs-
    dataset_predictions.csv
"""

from pathlib import Path
import csv

import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.model import build_model
from src.config import *

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

print("Loading model...")

model = build_model()

model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=DEVICE
    )
)

model.eval()

real_dir = DATASET_DIR / "real"
screen_dir = DATASET_DIR / "screen"

y_true = []
y_pred = []
y_prob = []

rows = []


def predict(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(DEVICE)

    with torch.inference_mode():

        output = model(image)

        probability = F.softmax(output, dim=1)

        screen_probability = probability[0,1].item()

    prediction = 1 if screen_probability >= 0.5 else 0

    return prediction, screen_probability


print("Evaluating REAL images...")

for image_path in sorted(real_dir.iterdir()):

    if image_path.suffix.lower() not in [
        ".jpg",
        ".jpeg",
        ".png"
    ]:
        continue

    prediction, probability = predict(image_path)

    y_true.append(0)
    y_pred.append(prediction)
    y_prob.append(probability)

    rows.append([
        image_path.name,
        "Real",
        "Screen" if prediction else "Real",
        f"{probability:.4f}"
    ])

print("Evaluating SCREEN images...")

for image_path in sorted(screen_dir.iterdir()):

    if image_path.suffix.lower() not in [
        ".jpg",
        ".jpeg",
        ".png"
    ]:
        continue

    prediction, probability = predict(image_path)

    y_true.append(1)
    y_pred.append(prediction)
    y_prob.append(probability)

    rows.append([
        image_path.name,
        "Screen",
        "Screen" if prediction else "Real",
        f"{probability:.4f}"
    ])

accuracy = accuracy_score(y_true,y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_true,
    y_prob
)

cm = confusion_matrix(
    y_true,
    y_pred
)

csv_path = OUTPUT_DIR / "dataset_predictions.csv"

with open(csv_path,"w",newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Ground Truth",
        "Prediction",
        "Screen Probability"
    ])

    writer.writerows(rows)

print("\n")
print("="*60)

print("FULL DATASET EVALUATION")

print("="*60)

print(f"Images        : {len(y_true)}")

print(f"Accuracy      : {accuracy:.4f}")

print(f"Precision     : {precision:.4f}")

print(f"Recall        : {recall:.4f}")

print(f"F1 Score      : {f1:.4f}")

print(f"ROC AUC       : {roc_auc:.4f}")

print("\nConfusion Matrix\n")

print(cm)

print("\nClassification Report\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=[
        "Real",
        "Screen"
    ],
    zero_division=0
))

print(f"\nCSV Saved -> {csv_path}")