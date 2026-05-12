"""
Script 2: Fine-tune v2 model
-----------------------------
1. Download model v1 weights from S3/MinIO.
2. Fine-tune on Train_2 with a lower learning rate (preserves features from v1).
3. Log hyperparameters + per-epoch metrics (loss, accuracy, F1) to TensorBoard.
4. Evaluate on Test_2, log test metrics (loss, accuracy, F1, precision, recall).
5. Upload fine-tuned model v2 to S3/MinIO as resnet18_v2.pth.
6. Save test metrics to metrics/test_metrics_v2.json.

Usage:
    python scripts/train_v2.py
"""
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
from scripts.s3_utils import download_model, upload_model

# ── Paths ────────────────────────────────────────────────────────────────────
DATASET_ROOT   = "ai-vs-human-generated-dataset-hw"
TRAIN2_CSV     = f"{DATASET_ROOT}/Train_2/train.csv"
TRAIN2_DIR     = f"{DATASET_ROOT}/Train_2"
TEST2_CSV      = f"{DATASET_ROOT}/Test_2/test.csv"
TEST2_DIR      = f"{DATASET_ROOT}/Test_2"
MODEL_V1_LOCAL = "saved_models/resnet18_v1.pth"
MODEL_V2_LOCAL = "saved_models/resnet18_v2.pth"
S3_KEY_V1      = "resnet18_v1.pth"
S3_KEY_V2      = "resnet18_v2.pth"
METRICS_PATH   = "metrics/test_metrics_v2.json"
TB_LOG_DIR     = "my_logs/run_v2"

# ── Hyperparameters ──────────────────────────────────────────────────────────
NUM_EPOCHS = 5
BATCH_SIZE = 32
LR         = 1e-4   # lower LR to avoid overwriting features learned in v1

HPARAMS = {
    "model":      "resnet18",
    "stage":      "finetune",
    "base_model": "resnet18_v1.pth",
    "num_epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "lr":         LR,
    "optimizer":  "Adam",
    "scheduler":  "StepLR(step=3, gamma=0.1)",
    "dataset":    "Train_2",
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

    # ── Download v1 weights from S3 ───────────────────────────────────────────
    os.makedirs("saved_models", exist_ok=True)
    download_model(S3_KEY_V1, MODEL_V1_LOCAL)

    # ── Load model with v1 weights ────────────────────────────────────────────
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(MODEL_V1_LOCAL, map_location=device))
    model = model.to(device)
    print("Model v1 loaded from S3.")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, test_loader, train_ds, test_ds = make_loaders(
        TRAIN2_CSV, TRAIN2_DIR,
        TEST2_CSV,  TEST2_DIR,
        batch_size=BATCH_SIZE,
    )
    print(f"Train_2: {len(train_ds)} samples  |  Test_2: {len(test_ds)} samples")

    # ── Loss / optimiser / scheduler ─────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=TB_LOG_DIR)
    # Save hyperparameters as text before fine-tuning starts
    writer.add_text("hyperparameters", json.dumps(HPARAMS, indent=2), global_step=0)

    # ── Fine-tune loop ────────────────────────────────────────────────────────
    print(f"\nFine-tuning for {NUM_EPOCHS} epochs...")
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}  {'-' * 40}")

        loss, acc, f1 = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        # Log per-epoch fine-tune metrics to TensorBoard
        writer.add_scalar("Finetune/Loss",     loss, epoch)
        writer.add_scalar("Finetune/Accuracy", acc,  epoch)
        writer.add_scalar("Finetune/F1",       f1,   epoch)

        print(f"  Loss={loss:.4f}  Acc={acc:.4f}  F1={f1:.4f}")

    print("\nFine-tuning complete.")

    # ── Evaluation on Test_2 ──────────────────────────────────────────────────
    print("\nEvaluating on Test_2...")
    t_loss, t_acc, t_f1, t_prec, t_rec = validate(model, test_loader, criterion, device)

    print(f"\n=== Test_2 Results (v2) ===")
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
    torch.save(model.state_dict(), MODEL_V2_LOCAL)
    print(f"Model saved locally → {MODEL_V2_LOCAL}")

    upload_model(MODEL_V2_LOCAL, S3_KEY_V2)
    print(f"Model uploaded → s3://models/{S3_KEY_V2}")


if __name__ == "__main__":
    main()
