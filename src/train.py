# src/train.py
import argparse
import json
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from .modeling import build_model

# paths
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

def main(epochs: int, batch_size: int):
    # --- load arrays ---
    X_train = np.load(ARTIFACTS / "X_train.npy")
    y_train = np.load(ARTIFACTS / "y_train.npy")
    X_val   = np.load(ARTIFACTS / "X_val.npy")
    y_val   = np.load(ARTIFACTS / "y_val.npy")
    X_test  = np.load(ARTIFACTS / "X_test.npy")
    y_test  = np.load(ARTIFACTS / "y_test.npy")

    # --- config ---
    cfg = json.load(open(ARTIFACTS / "preprocess_config.json"))
    vocab_size = int(cfg["vocab_size"])
    seq_len    = int(cfg["seq_len"])

    # --- model ---
    model = build_model(vocab_size=vocab_size, seq_len=seq_len)
    model.summary()

    # --- callbacks (monitor correct metric!) ---
    # --- callbacks: optimize for validation accuracy ---
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_sparse_categorical_accuracy", mode="max",
            patience=8, min_delta=1e-4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_sparse_categorical_accuracy", mode="max",
            factor=0.5, patience=3, min_lr=5e-5, min_delta=1e-4
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ARTIFACTS / "model.best"),   # <-- NO extension => TF checkpoint
            monitor="val_sparse_categorical_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]



    # --- (optional) faster pipeline ---
    def make_ds(X, y, bs, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
        if shuffle:
            ds = ds.shuffle(min(len(X), 20000), seed=42, reshuffle_each_iteration=True)
        return ds.batch(bs).prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(X_train, y_train, batch_size, shuffle=True)
    val_ds   = make_ds(X_val,   y_val,   batch_size)

    # --- train ---
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
        callbacks=callbacks,
    )

    # persist history (optional)
    json.dump({k: [float(x) for x in v] for k, v in hist.history.items()},
              open(ARTIFACTS / "history.json", "w"))

    # --- evaluate (fix: return_dict to avoid unpack errors) ---
    best = ARTIFACTS / "model.best.keras"
    if best.exists():
        model.load_weights(best)

    results = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
    results["perplexity"] = float(np.exp(results["loss"]))
    print(results)

    # write metrics.json for the report
    with open(ARTIFACTS / "metrics.json", "w") as f:
        json.dump({k: float(v) for k, v in results.items()}, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    main(args.epochs, args.batch_size)