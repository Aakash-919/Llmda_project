import json, math
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from .modeling import build_model


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def perplexity_from_cross_entropy(ce: float):
    # Perplexity = exp(cross-entropy)
    return float(math.exp(ce))


def main():
    cfg = json.load(open(ARTIFACTS / "preprocess_config.json"))
    tok = json.load(open(ARTIFACTS / "tokenizer.json"))
    seq_len = cfg["seq_len"]
    vocab_size = len(tok["stoi"])


    X_test = np.load(ARTIFACTS / "X_test.npy")
    y_test = np.load(ARTIFACTS / "y_test.npy")


    model = build_model(vocab_size=vocab_size, seq_len=seq_len)
    model.load_weights(ARTIFACTS / "model.best.keras")


    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    ppl = perplexity_from_cross_entropy(loss)
    metrics = {"test_loss": float(loss), "test_accuracy": float(acc), "perplexity": ppl}
    with open(ARTIFACTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()