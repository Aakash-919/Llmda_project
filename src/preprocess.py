# src/preprocess.py
"""
Character-level preprocessing with a tiny alphabet (a–z + space).
All punctuation, digits, and symbols are mapped to space, then whitespace collapsed.
This drastically lowers target entropy and boosts top-1 accuracy.
"""

from pathlib import Path
import json, re, unicodedata
import numpy as np
from sklearn.model_selection import train_test_split

ROOT       = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / "data"
ARTIFACTS  = ROOT / "artifacts"
CLEAN_PATH = DATA_DIR / "sherlock_clean.txt"

# Tiny, fixed alphabet -> 27 or 28 tokens (include newline only if you want it predicted)
ALPHABET = "abcdefghijklmnopqrstuvwxyz "  # 27 tokens (no newline)
# If you want newline as a separate token, use: "abcdefghijklmnopqrstuvwxyz \n"

def normalize_text(s: str) -> str:
    # Lowercase + fold unicode to ASCII
    s = s.lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii", "ignore")
    # Normalize line endings then replace all whitespace (incl. newlines) with single spaces
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\s+", " ", s)  # collapse all whitespace to spaces
    # Map everything not in ALPHABET to space
    allowed = set(ALPHABET)
    s = "".join(c if c in allowed else " " for c in s)
    # Collapse multiple spaces again and strip
    s = re.sub(r" {2,}", " ", s).strip()
    return s

def main(seq_len=192, test_size=0.1, val_size=0.1, seed=42):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    txt = CLEAN_PATH.read_text(encoding="utf-8")
    txt = normalize_text(txt)

    # Build vocab from fixed alphabet (stable order)
    chars = list(ALPHABET)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    vocab_size = len(stoi)  # should be 27

    # Encode
    ids = np.fromiter((stoi[c] for c in txt), dtype=np.int32, count=len(txt))

    # Sliding windows
    X, y = [], []
    for i in range(seq_len, len(ids)):
        X.append(ids[i - seq_len : i])
        y.append(ids[i])
    X = np.asarray(X, dtype=np.int32)
    y = np.asarray(y, dtype=np.int32)

    # 80/10/10 split
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=seed, shuffle=True
    )
    rel_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=(1 - rel_val), random_state=seed, shuffle=True
    )

    # Save
    np.save(ARTIFACTS / "X_train.npy", X_train)
    np.save(ARTIFACTS / "y_train.npy", y_train)
    np.save(ARTIFACTS / "X_val.npy",   X_val)
    np.save(ARTIFACTS / "y_val.npy",   y_val)
    np.save(ARTIFACTS / "X_test.npy",  X_test)
    np.save(ARTIFACTS / "y_test.npy",  y_test)
    json.dump({"stoi": stoi, "itos": itos}, open(ARTIFACTS / "tokenizer.json", "w"), indent=2)
    json.dump({"seq_len": int(seq_len), "vocab_size": int(vocab_size), "mode": "char_tiny"},
              open(ARTIFACTS / "preprocess_config.json", "w"), indent=2)

    print(f"[ok] Preprocess done. Vocab={vocab_size} (expected 27), X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

if __name__ == "__main__":
    main()