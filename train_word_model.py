"""
train_word_model.py -- Step 4 of the WLASL word-model pipeline.

Trains a small GRU sequence classifier on the (WLASL_SEQ_LEN, 63) landmark
sequences produced by wlasl_extract_sequences.py. This is a separate model
from train_model.py's RandomForest -- word-level ASL signs are motion, so a
sequence model (which sees the whole clip, in order) is what actually
distinguishes them, unlike the single-frame static poses the RandomForest
pipeline was built for.

Run:
    python train_word_model.py
"""

import argparse
import logging
import os

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.train_word_model")


class SignGRU(nn.Module):
    def __init__(self, input_size=63, hidden_size=128, num_classes=300):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, num_layers=2, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, x):
        _, h_n = self.gru(x)          # h_n: (num_layers, batch, hidden)
        last_hidden = h_n[-1]          # (batch, hidden) -- final layer's last step
        return self.head(last_hidden)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default=config.WLASL_SEQUENCES_NPZ,
        help="Path to the .npz sequences file to train on. Defaults to the WLASL-only "
             "dataset; pass config.WLASL_COMBINED_SEQUENCES_NPZ (or its path) to train "
             "on WLASL + your own recorded clips together."
    )
    args = parser.parse_args()

    # Which model/labels files to write to is derived from --data, so
    # training on your own recordings can NEVER overwrite the WLASL300
    # model, and vice versa, even if you forget to think about it.
    if os.path.abspath(args.data) == os.path.abspath(config.OWN_SEQUENCES_NPZ):
        model_file, labels_file = config.OWN_MODEL_FILE, config.OWN_LABELS_FILE
        logger.info("Training on your own recorded data -- saving as the SEPARATE own-words model.")
    else:
        model_file, labels_file = config.WLASL_MODEL_FILE, config.WLASL_LABELS_FILE
        logger.info("Training on WLASL (or combined) data -- saving as the WLASL model.")

    try:
        data = np.load(args.data, allow_pickle=True)
    except FileNotFoundError:
        logger.error("Run wlasl_extract_sequences.py first -- %s not found.", args.data)
        return

    X, y_raw = data["X"], data["y"]
    logger.info("Loaded %d sequences, shape %s, %d classes",
                len(X), X.shape, len(set(y_raw.tolist())))

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    num_classes = len(encoder.classes_)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if min(np.bincount(y)) >= 2 else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                              torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                            torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=config.WLASL_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.WLASL_BATCH_SIZE)

    model = SignGRU(hidden_size=config.WLASL_HIDDEN_SIZE, num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.WLASL_LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, config.WLASL_NUM_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_ds)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        val_acc = correct / total if total else 0.0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_file)

        logger.info("Epoch %2d/%d  train_loss=%.4f  val_acc=%.1f%%",
                    epoch, config.WLASL_NUM_EPOCHS, train_loss, val_acc * 100)

    joblib.dump(list(encoder.classes_), labels_file)
    logger.info("Best val accuracy: %.1f%%", best_val_acc * 100)
    logger.info("Saved best model to %s", model_file)
    logger.info("Saved label list to %s", labels_file)
    if model_file == config.OWN_MODEL_FILE:
        logger.info("Next: python recognize_own_words_gru.py")
    else:
        logger.info("Next: python recognize_words_gru.py")


if __name__ == "__main__":
    main()