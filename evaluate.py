import time
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from src.dataset import get_dataloaders
from src.model import build_model
from src.config import *
model = build_model()

model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=DEVICE
    )
)

model.eval()

_, val_loader, classes = get_dataloaders()

y_true = []

y_prob = []

latencies = []

with torch.inference_mode():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        start = time.perf_counter()

        outputs = model(images)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        elif DEVICE.type == "mps":
            torch.mps.synchronize()

        end = time.perf_counter()

        latency = (end - start) * 1000

        latencies.append(
            latency / images.size(0)
        )

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        screen_probability = probabilities[:, 1]

        y_prob.extend(
            screen_probability.cpu().numpy()
        )

        y_true.extend(
            labels.numpy()
        )


average_latency = np.mean(latencies)

print("=" * 60)
print("Average Latency")
print(f"{average_latency:.2f} ms/image")
print("=" * 60)

thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

results = []

best_threshold = 0.50
best_f1 = -1

best_predictions = None

print("\n" + "=" * 60)
print("Threshold Optimization")
print("=" * 60)

for threshold in thresholds:

    predictions = [
        1 if probability >= threshold else 0
        for probability in y_prob
    ]

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    results.append([
        threshold,
        accuracy,
        precision,
        recall,
        f1
    ])

    print(
        f"Threshold = {threshold:.2f} | "
        f"Accuracy = {accuracy:.4f} | "
        f"Precision = {precision:.4f} | "
        f"Recall = {recall:.4f} | "
        f"F1 = {f1:.4f}"
    )

    if f1 > best_f1:

        best_f1 = f1

        best_threshold = threshold

        best_predictions = predictions


print("\n" + "=" * 60)
print(f"Best Threshold : {best_threshold:.2f}")
print(f"Best F1 Score  : {best_f1:.4f}")
print("=" * 60)
accuracy = accuracy_score(
    y_true,
    best_predictions
)

precision = precision_score(
    y_true,
    best_predictions,
    zero_division=0
)

recall = recall_score(
    y_true,
    best_predictions,
    zero_division=0
)

f1 = f1_score(
    y_true,
    best_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_true,
    y_prob
)

cm = confusion_matrix(
    y_true,
    best_predictions
)

print("\n")
print("=" * 60)
print("FINAL EVALUATION")
print("=" * 60)

print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1 Score      : {f1:.4f}")
print(f"ROC AUC       : {roc_auc:.4f}")
print(f"Latency       : {average_latency:.2f} ms/image")

print("\nConfusion Matrix\n")

print(cm)

print("\nClassification Report\n")

print(
    classification_report(
        y_true,
        best_predictions,
        target_names=classes,
        zero_division=0
    )
)

threshold_csv = OUTPUT_DIR / "threshold_results.csv"

with open(threshold_csv, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ])

    writer.writerows(results)

best_threshold_file = OUTPUT_DIR / "best_threshold.txt"

with open(best_threshold_file, "w") as file:

    file.write(f"{best_threshold:.2f}")

report_file = OUTPUT_DIR / "evaluation_results.txt"

with open(report_file, "w") as file:

    file.write("SalesCode AI Evaluation\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Accuracy      : {accuracy:.4f}\n")
    file.write(f"Precision     : {precision:.4f}\n")
    file.write(f"Recall        : {recall:.4f}\n")
    file.write(f"F1 Score      : {f1:.4f}\n")
    file.write(f"ROC AUC       : {roc_auc:.4f}\n")
    file.write(f"Best Threshold: {best_threshold:.2f}\n")
    file.write(f"Latency       : {average_latency:.2f} ms/image\n\n")

    file.write("Confusion Matrix\n")
    file.write(str(cm))
    file.write("\n\n")

    file.write("Classification Report\n\n")
    file.write(
        classification_report(
            y_true,
            best_predictions,
            target_names=classes,
            zero_division=0
        )
    )

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

RocCurveDisplay.from_predictions(
    y_true,
    y_prob
)

plt.title("ROC Curve")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=300
)

plt.close()

threshold_values = [row[0] for row in results]
f1_values = [row[4] for row in results]

plt.figure(figsize=(6,4))

plt.plot(
    threshold_values,
    f1_values,
    marker="o",
    linewidth=2
)

plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.title("Threshold vs F1 Score")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "threshold_vs_f1.png",
    dpi=300
)

plt.close()

print("\n" + "=" * 60)
print("Evaluation Complete")
print("=" * 60)

print(f"Best Threshold      : {best_threshold:.2f}")
print(f"Accuracy            : {accuracy:.4f}")
print(f"Precision           : {precision:.4f}")
print(f"Recall              : {recall:.4f}")
print(f"F1 Score            : {f1:.4f}")
print(f"ROC AUC             : {roc_auc:.4f}")
print(f"Latency             : {average_latency:.2f} ms/image")

print("\nFiles Generated")

print("------------------------------")
print("evaluation_results.txt")
print("threshold_results.csv")
print("best_threshold.txt")
print("confusion_matrix.png")
print("roc_curve.png")
print("threshold_vs_f1.png")
print("------------------------------")

