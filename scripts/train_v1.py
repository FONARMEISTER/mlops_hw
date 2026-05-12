import json
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.dataset import make_loaders
from scripts.engine import train_epoch, validate
from scripts.s3_utils import upload_model

# ── Paths ────────────────────────────────────────────────────────────────────
DATASET_ROOT   = "ai-vs-human-generated-dataset-hw"
TRAIN1_CSV     = f"{DATASET_ROOT}/Train_1/train.csv"
TRAIN1_DIR     = f"{DATASET_ROOT}/Train_1"
TEST1_CSV      = f"{DATASET_ROOT}/Test_1/test.csv"
TEST1_DIR      = f"{DATASET_ROOT}/Test_1"
MODEL_V1_LOCAL = "saved_models/resnet18_v1.pth"
S3_KEY_V1      = "resnet18_v1.pth"
METRICS_PATH   = "metrics/test_metrics_v1.json"
TB_LOG_DIR     = "my_logs/run_v1"

# ── Hyperparameters ──────────────────────────────────────────────────────────
NUM_EPOCHS = 10
BATCH_SIZE = 32
LR         = 1e-3

HPARAMS = {
    "model":      "resnet18",
    "pretrained": True,
    "num_epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr":         LR,
    "optimizer":  "Adam",
    "scheduler":  "StepLR(step=5, gamma=0.1)",
    "dataset":    "Train_1",
}


def main():
    # ── Device ───────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, test_loader, train_ds, test_ds = make_loaders(
        TRAIN1_CSV, TRAIN1_DIR,
        TEST1_CSV,  TEST1_DIR,
        batch_size=BATCH_SIZE,
    )
    print(f"Train_1: {len(train_ds)} samples  |  Test_1: {len(test_ds)} samples")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)  # binary: AI vs Human
    model = model.to(device)

    # ── Loss / optimiser / scheduler ─────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=TB_LOG_DIR)
    # Save hyperparameters as text before training starts
    writer.add_text("hyperparameters", json.dumps(HPARAMS, indent=2), global_step=0)

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\nTraining for {NUM_EPOCHS} epochs...")
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}  {'-' * 40}")

        loss, acc, f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        # Log per-epoch training metrics to TensorBoard
        writer.add_scalar("Train/Loss",     loss, epoch)
        writer.add_scalar("Train/Accuracy", acc,  epoch)
        writer.add_scalar("Train/F1",       f1,   epoch)

        print(f"  Loss={loss:.4f}  Acc={acc:.4f}  F1={f1:.4f}")

    print("\nTraining complete.")

    # ── Evaluation on Test_1 ──────────────────────────────────────────────────
    print("\nEvaluating on Test_1...")
    t_loss, t_acc, t_f1, t_prec, t_rec = validate(model, test_loader, criterion, device)

    print(f"\n=== Test_1 Results (v1) ===")
    print(f"  Loss      : {t_loss:.4f}")
    print(f"  Accuracy  : {t_acc:.4f}")
    print(f"  F1 (macro): {t_f1:.4f}")
    print(f"  Precision : {t_prec:.4f}")
    print(f"  Recall    : {t_rec:.4f}")

    # Log test metrics to TensorBoard (step = last epoch)
    writer.add_scalar("Test/Loss",      t_loss, NUM_EPOCHS - 1)
    writer.add_scalar("Test/Accuracy",  t_acc,  NUM_EPOCHS - 1)
    writer.add_scalar("Test/F1",        t_f1,   NUM_EPOCHS - 1)
    writer.add_scalar("Test/Precision", t_prec, NUM_EPOCHS - 1)
    writer.add_scalar("Test/Recall",    t_rec,  NUM_EPOCHS - 1)
    writer.flush()
    writer.close()

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    os.makedirs("metrics", exist_ok=True)
    metrics = dict(loss=t_loss, accuracy=t_acc, f1=t_f1, precision=t_prec, recall=t_rec)
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\nMetrics saved → {METRICS_PATH}")

    # ── Save model locally and upload to S3 ───────────────────────────────────
    os.makedirs("saved_models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_V1_LOCAL)
    print(f"Model saved locally → {MODEL_V1_LOCAL}")

    upload_model(MODEL_V1_LOCAL, S3_KEY_V1)
    print(f"Model uploaded → s3://models/{S3_KEY_V1}")


if __name__ == "__main__":
    main()
