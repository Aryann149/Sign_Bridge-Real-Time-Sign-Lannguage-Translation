"""
train_model.py -- trains a RandomForest classifier on a landmark dataset,
evaluates it, and saves it to models/.

By default trains on the word-sign dataset collected by collect_data.py.
Pass --alphabet to instead train on the fingerspelling dataset produced by
preprocess_asl_alphabet.py -- same code, same feature format, just a
different CSV in and model out.

Run:
    python train_model.py              # word signs (hello, thanks, ...)
    python train_model.py --alphabet   # ASL alphabet (A-Z, del, nothing, space)
"""

import argparse
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.train_model")


def train(csv_path, model_path, labels_path, expected_vocab=None, label_name="classes"):
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d samples across %d %s: %s",
                len(df), df["label"].nunique(), label_name, sorted(df["label"].unique()))

    if expected_vocab:
        missing = set(expected_vocab) - set(df["label"].unique())
        if missing:
            logger.warning("No samples yet for: %s", missing)

    # Force plain numpy arrays -- on newer pandas, CSV columns can load as
    # Arrow-backed extension arrays, which scikit-learn's fancy indexing
    # doesn't handle (TypeError: only integer scalar arrays...). .values
    # alone doesn't always convert these; to_numpy() with an explicit dtype does.
    X = df.drop(columns=["label"]).to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()

    # stratify keeps class proportions balanced between train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info("Test accuracy: %.1f%%", acc * 100)

    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred))

    print("=== Confusion matrix ===")
    labels = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    header = "          " + " ".join(f"{l[:8]:>8}" for l in labels)
    print(header)
    for label, row in zip(labels, cm):
        print(f"{label[:9]:>9} " + " ".join(f"{v:>8}" for v in row))

    if acc < 0.85:
        logger.warning(
            "Accuracy is below 85%% -- consider collecting/sampling more "
            "data, or more varied angles/lighting, before relying on this "
            "for a live demo."
        )

    joblib.dump(clf, model_path)
    joblib.dump(labels, labels_path)
    logger.info("Saved model to %s", model_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alphabet", action="store_true",
        help="Train the ASL alphabet (fingerspelling) classifier instead of word signs."
    )
    args = parser.parse_args()

    if args.alphabet:
        train(
            csv_path=config.ALPHABET_CSV,
            model_path=config.ALPHABET_MODEL_FILE,
            labels_path=config.ALPHABET_LABELS_FILE,
            label_name="letters",
        )
        logger.info("Run 'python recognize.py --alphabet' to test it live.")
    else:
        train(
            csv_path=config.DATASET_CSV,
            model_path=config.MODEL_FILE,
            labels_path=config.LABELS_FILE,
            expected_vocab=config.VOCAB,
            label_name="signs",
        )
        logger.info("Run 'python recognize.py' to test it live.")


if __name__ == "__main__":
    main()
