"""
AURA — Model 3: Eye-tracking time-series classifier
====================================================
BiLSTM + Pre-LN Transformer encoder, binary (TD / ASD).

Protocol:
  * Data is split BY PARTICIPANT (StratifiedGroupKFold), so windows from the
    same child never appear in more than one of train / validation / test.
  * The MinMaxScaler is fitted on the training windows and saved
    (results/eyetracking_model/scaler.pkl) for use at inference time.
  * Early stopping / checkpoint selection on validation F1; test is used once.

Run from the project root:
    python -m training.train_eye_tracking [--rebuild-cache]
"""
import argparse
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from aura_core import config
from aura_core.models import EyeTrackingModel
from aura_core.preprocessing import eye_tracking_features, scale_windows, sliding_windows

SEED = config.RANDOM_STATE
CACHE = config.EYETRACKING_DIR / "data" / "windows_cache.npz"


def build_windows(csv_dir, meta_path):
    meta = pd.read_csv(meta_path)
    labels = dict(zip(meta["ParticipantID"].astype(str).str.strip(),
                      meta["Class"].map({"ASD": 1, "TD": 0})))
    X, y, groups = [], [], []
    files = sorted(csv_dir.glob("[0-9]*.csv"))
    print(f"Found {len(files)} CSV files")
    for path in files:
        print(f"  processing {path.name}")
        df = pd.read_csv(path, low_memory=False)
        df["Participant"] = df["Participant"].astype(str).str.strip()
        df = df[~df["Participant"].str.contains("Unidentified", na=False)]
        for pid, rows in df.groupby("Participant"):
            label = labels.get(pid)
            if label is None or pd.isna(label):
                continue
            w = sliding_windows(eye_tracking_features(rows))
            X.append(w)
            y += [int(label)] * len(w)
            groups += [pid] * len(w)
    X = np.concatenate([w for w in X if len(w)])
    return X, np.array(y), np.array(groups)


def group_split(y, groups, n_splits=5):
    """One stratified, participant-grouped fold -> (train_idx, held_out_idx)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return next(sgkf.split(np.zeros(len(y)), y, groups))


def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, yb in loader:
            probs.extend(model(x.to(device)).cpu().numpy().ravel())
            labels.extend(yb.numpy().ravel())
    probs, labels = np.array(probs), np.array(labels)
    return (probs > 0.5).astype(int), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default=str(config.EYE_TRACKING_CSV_DIR))
    ap.add_argument("--meta", default=str(config.EYE_TRACKING_META))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = config.device()
    print(f"Device: {device}")

    if CACHE.exists() and not args.rebuild_cache:
        d = np.load(CACHE, allow_pickle=False)
        X, y, groups = d["X"], d["y"], d["groups"]
        print(f"Loaded cached windows from {CACHE} (use --rebuild-cache to refresh)")
    else:
        from pathlib import Path
        X, y, groups = build_windows(Path(args.csv_dir), Path(args.meta))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, X=X, y=y, groups=groups)
    print(f"Windows: {X.shape} | ASD {int((y == 1).sum())} | TD {int((y == 0).sum())} "
          f"| participants {len(set(groups))}")

    # ── Participant-level splits: test, then validation from the rest ──
    trval_idx, test_idx = group_split(y, groups)
    tr_rel, val_rel = group_split(y[trval_idx], groups[trval_idx])
    train_idx, val_idx = trval_idx[tr_rel], trval_idx[val_rel]
    for a, b in [(train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)]:
        assert not set(groups[a]) & set(groups[b]), "participant leakage between splits"
    print(f"Participants — train {len(set(groups[train_idx]))} | "
          f"val {len(set(groups[val_idx]))} | test {len(set(groups[test_idx]))}")

    scaler = MinMaxScaler().fit(X[train_idx].reshape(-1, X.shape[2]))

    def make_loader(idx, shuffle):
        xs = torch.tensor(scale_windows(X[idx], scaler), dtype=torch.float32)
        ys = torch.tensor(y[idx], dtype=torch.float32).view(-1, 1)
        return DataLoader(TensorDataset(xs, ys), batch_size=32, shuffle=shuffle)

    train_dl, val_dl, test_dl = (make_loader(train_idx, True), make_loader(val_idx, False),
                                 make_loader(test_idx, False))

    model = EyeTrackingModel().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    out = config.EYETRACKING_DIR
    out.mkdir(parents=True, exist_ok=True)
    history = {"loss": [], "val_acc": [], "val_f1": []}
    best_f1, wait = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item()
        scheduler.step()

        preds, labels = predict(model, val_dl, device)
        val_acc = accuracy_score(labels, preds) * 100
        val_f1 = f1_score(labels, preds, zero_division=0)
        history["loss"].append(total / len(train_dl))
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        print(f"Epoch {epoch:03d}/{args.epochs} | loss {total / len(train_dl):.4f} | "
              f"val acc {val_acc:.2f}% | val F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, wait = val_f1, 0
            torch.save(model.state_dict(), config.EYETRACKING_WEIGHTS_PATH)
            print(f"  saved best checkpoint (val F1={val_f1:.4f})")
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    with open(config.EYETRACKING_SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    # ── Final evaluation on held-out participants ──
    model.load_state_dict(torch.load(config.EYETRACKING_WEIGHTS_PATH, map_location=device,
                                     weights_only=True))
    preds, labels = predict(model, test_dl, device)
    metrics = {
        "test_accuracy": round(accuracy_score(labels, preds) * 100, 2),
        "test_f1": round(f1_score(labels, preds, zero_division=0), 4),
        "best_val_f1": round(best_f1, 4),
        "level": "window",
        "n_participants": {"train": len(set(groups[train_idx])), "val": len(set(groups[val_idx])),
                           "test": len(set(groups[test_idx]))},
        "n_windows": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
    }
    print(classification_report(labels, preds, target_names=["TD", "ASD"], zero_division=0))
    print(json.dumps(metrics, indent=2))
    with open(out / "model_info.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(history["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("Epoch")
    ax[1].plot(history["val_acc"], label="Val acc %"); ax[1].plot(np.array(history["val_f1"]) * 100,
                                                                 label="Val F1 x100")
    ax[1].set_title("Validation"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    sns.heatmap(confusion_matrix(labels, preds), annot=True, fmt="d", cmap="Blues",
                xticklabels=["TD", "ASD"], yticklabels=["TD", "ASD"], ax=ax[2])
    ax[2].set_title(f"Test confusion matrix (acc {metrics['test_accuracy']}%)")
    fig.tight_layout()
    fig.savefig(out / "eyetracking_model_results.png", dpi=150)
    print(f"Saved weights, scaler.pkl, model_info.json and chart -> {out}")


if __name__ == "__main__":
    main()
