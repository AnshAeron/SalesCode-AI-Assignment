import copy
import csv
import random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from src.config import *
from src.dataset import get_dataloaders
from src.model import build_model

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(RANDOM_SEED)

elif DEVICE.type == "mps":
    torch.mps.manual_seed(RANDOM_SEED)


train_loader, val_loader, classes = get_dataloaders()

print("=" * 60)
print("SalesCode AI - Spot the Fake Photo")
print("=" * 60)
print(f"Device              : {DEVICE}")
print(f"Classes             : {classes}")
print(f"Training Images     : {len(train_loader.dataset)}")
print(f"Validation Images   : {len(val_loader.dataset)}")
print("=" * 60)

model = build_model()

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

backbone_params = [
    p for n, p in model.named_parameters()
    if p.requires_grad and n.startswith("features")
]

classifier_params = [
    p for n, p in model.named_parameters()
    if p.requires_grad and n.startswith("classifier")
]

optimizer = optim.AdamW(
    [
        {"params": backbone_params, "lr": LEARNING_RATE * 0.1},
        {"params": classifier_params, "lr": LEARNING_RATE},
    ],
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


best_accuracy = 0.0

best_weights = copy.deepcopy(model.state_dict())

early_stop_counter = 0

train_loss_history = []
val_loss_history = []

train_acc_history = []
val_acc_history = []

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print("-" * 60)

    model.train()

    running_train_loss = 0.0
    train_correct = 0
    train_total = 0

    progress_bar = tqdm(
        train_loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress_bar:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_train_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        train_total += labels.size(0)

        train_correct += (predicted == labels).sum().item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100 * train_correct / train_total:.2f}%"
        )

    epoch_train_loss = running_train_loss / train_total
    epoch_train_acc = 100.0 * train_correct / train_total

    model.eval()

    running_val_loss = 0.0

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_val_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)

            val_correct += (predicted == labels).sum().item()

    epoch_val_loss = running_val_loss / val_total
    epoch_val_acc = 100.0 * val_correct / val_total

    scheduler.step(epoch_val_acc)

    train_loss_history.append(epoch_train_loss)
    val_loss_history.append(epoch_val_loss)

    train_acc_history.append(epoch_train_acc)
    val_acc_history.append(epoch_val_acc)

    print(f"Train Loss : {epoch_train_loss:.4f}")
    print(f"Train Acc  : {epoch_train_acc:.2f}%")
    print(f"Val Loss   : {epoch_val_loss:.4f}")
    print(f"Val Acc    : {epoch_val_acc:.2f}%")
    print(f"LR         : {optimizer.param_groups[0]['lr']:.6f}")
   
    if epoch_val_acc > best_accuracy:

        best_accuracy = epoch_val_acc

        best_weights = copy.deepcopy(model.state_dict())

        torch.save(
            best_weights,
            MODEL_DIR / "best_model.pth"
        )

        print("\n✓ Best Model Saved")

        early_stop_counter = 0

    else:

        early_stop_counter += 1

        print(
            f"\nNo Improvement "
            f"({early_stop_counter}/{EARLY_STOPPING})"
        )

    torch.save(
        model.state_dict(),
        MODEL_DIR / "last_model.pth"
    )

    if early_stop_counter >= EARLY_STOPPING:

        print("\nEarly Stopping Triggered")
        break


model.load_state_dict(best_weights)
history_file = OUTPUT_DIR / "training_history.csv"

with open(history_file, "w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "Epoch",
        "Train Loss",
        "Validation Loss",
        "Train Accuracy",
        "Validation Accuracy"
    ])

    for epoch in range(len(train_loss_history)):

        writer.writerow([
            epoch + 1,
            train_loss_history[epoch],
            val_loss_history[epoch],
            train_acc_history[epoch],
            val_acc_history[epoch]
        ])


print(f"\nTraining history saved to {history_file}")
epochs = range(1, len(train_loss_history) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    epochs,
    train_loss_history,
    label="Train Loss"
)

plt.plot(
    epochs,
    val_loss_history,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(
    epochs,
    train_acc_history,
    label="Train Accuracy"
)

plt.plot(
    epochs,
    val_acc_history,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Curve")
plt.legend()

plt.tight_layout()

plot_file = OUTPUT_DIR / "training_curve.png"

plt.savefig(
    plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Training curve saved to {plot_file}")
print("\n" + "=" * 60)
print("Training Completed Successfully")
print("=" * 60)
print(f"Best Validation Accuracy : {best_accuracy:.2f}%")
print(f"Best Model               : {MODEL_DIR / 'best_model.pth'}")
print(f"Last Model               : {MODEL_DIR / 'last_model.pth'}")
print(f"Training History         : {history_file}")
print(f"Training Curve           : {plot_file}")
print("=" * 60)