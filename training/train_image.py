"""
AURA — Model 2: Eye-image severity classifier
==============================================
EfficientNet-B4 + Transformer encoder, 4 classes (Low / Mild / Medium / High).

Protocol: stratified train / validation / test split (70 / 15 / 15).
The best checkpoint and LR schedule are chosen on VALIDATION; the test set
is evaluated once at the end.

Run from the project root:
    python -m training.train_image [--epochs 120 --patience 15]
"""
import argparse
import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from aura_core import config
from aura_core.models import ImageModel

SEED = config.RANDOM_STATE
CLASSES = config.IMAGE_CLASSES
IMG_EXT = (".png", ".jpg", ".jpeg")

train_tf = T.Compose([
    T.Resize((config.IMAGE_SIZE + 20, config.IMAGE_SIZE + 20)),
    T.RandomCrop(config.IMAGE_SIZE),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3),
    T.ToTensor(),
    T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
])
eval_tf = T.Compose([
    T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
])


def list_images(root: Path):
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        folder = root / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                paths.append(p)
                labels.append(idx)
    return paths, labels


class ImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def evaluate(model, loader, criterion, device):
    model.eval()
    preds, labels, loss = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss += criterion(out, y).item() * len(y)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())
    preds, labels = np.array(preds), np.array(labels)
    return loss / len(labels), (preds == labels).mean() * 100, preds, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.EYE_IMAGES_DIR))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = config.device()
    print(f"Device: {device}")

    paths, labels = list_images(Path(args.data))
    tr_p, tmp_p, tr_y, tmp_y = train_test_split(paths, labels, test_size=0.30,
                                                random_state=SEED, stratify=labels)
    va_p, te_p, va_y, te_y = train_test_split(tmp_p, tmp_y, test_size=0.50,
                                              random_state=SEED, stratify=tmp_y)
    print(f"Train: {len(tr_p)} | Val: {len(va_p)} | Test: {len(te_p)}")

    loader = lambda p, y, tf, shuffle: DataLoader(  # noqa: E731
        ImageDataset(p, y, tf), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.workers)
    train_dl = loader(tr_p, tr_y, train_tf, True)
    val_dl   = loader(va_p, va_y, eval_tf, False)
    test_dl  = loader(te_p, te_y, eval_tf, False)

    model = ImageModel(num_classes=len(CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=0.5, patience=5)

    out = config.IMAGE_DIR
    out.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, wait = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            run_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        val_loss, val_acc, _, _ = evaluate(model, val_dl, criterion, device)
        scheduler.step(val_loss)
        history["train_loss"].append(run_loss / seen)
        history["train_acc"].append(correct / seen * 100)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch:03d}/{args.epochs} | loss {run_loss / seen:.4f} | "
              f"train {correct / seen * 100:.2f}% | val {val_acc:.2f}%")

        if val_acc > best_val:
            best_val, wait = val_acc, 0
            torch.save(model.state_dict(), config.IMAGE_WEIGHTS_PATH)
            print(f"  saved best checkpoint (val={val_acc:.2f}%)")
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Final evaluation of the best checkpoint on the held-out test set ──
    model.load_state_dict(torch.load(config.IMAGE_WEIGHTS_PATH, map_location=device, weights_only=True))
    _, test_acc, preds, true = evaluate(model, test_dl, criterion, device)
    report = classification_report(true, preds, target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    print(classification_report(true, preds, target_names=CLASSES, zero_division=0))
    metrics = {"test_accuracy": round(test_acc, 2), "best_val_accuracy": round(best_val, 2),
               "macro_f1": round(report["macro avg"]["f1-score"], 4),
               "n_train": len(tr_p), "n_val": len(va_p), "n_test": len(te_p)}
    with open(out / "model_info.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(history["train_acc"], label="Train"); ax[0].plot(history["val_acc"], label="Val")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history["train_loss"], label="Train"); ax[1].plot(history["val_loss"], label="Val")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    sns.heatmap(confusion_matrix(true, preds), annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[2])
    ax[2].set_title(f"Test confusion matrix (acc {test_acc:.2f}%)")
    ax[2].set_xlabel("Predicted"); ax[2].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(out / "image_model_results.png", dpi=150)
    print(f"Saved weights, model_info.json and chart -> {out}")


if __name__ == "__main__":
    main()
