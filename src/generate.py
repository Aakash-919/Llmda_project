# src/generate.py
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # optional: quiet logs

# Force float32 for inference to avoid Metal/Grappler warnings
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("float32")

import argparse, json, math
from pathlib import Path
import numpy as np

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

# IMPORTANT: import after setting policy
from .modeling import build_model_infer

def load_artifacts():
    tok = json.load(open(ARTIFACTS / "tokenizer.json"))
    stoi, itos = tok["stoi"], {int(i): w for i, w in tok["itos"].items()}
    cfg = json.load(open(ARTIFACTS / "preprocess_config.json"))
    return stoi, itos, cfg

def tokenize_seed(seed: str, stoi, seq_len: int):
    ids = [stoi.get(c, stoi.get(" ", 0)) for c in seed.lower()]
    ids = ([0] * max(0, seq_len - len(ids))) + ids[-seq_len:]
    return np.array([ids], dtype=np.int32)

def topk_softmax(probs, k=5):
    k = min(k, probs.shape[0])
    idx = np.argpartition(-probs, k)[:k]
    idx = idx[np.argsort(-probs[idx])]
    return [(int(i), float(probs[i])) for i in idx]

def apply_temperature(p, temperature: float):
    if abs(temperature - 1.0) < 1e-8:  # no-op
        return p
    x = np.log(p + 1e-12) / max(1e-6, temperature)
    x = np.exp(x - x.max())
    return x / x.sum()

def nucleus_filter(p, top_p: float):
    """Return probabilities truncated to smallest set whose cumulative mass >= top_p."""
    if top_p >= 0.9999:
        return p
    idx = np.argsort(-p)
    cumsum = np.cumsum(p[idx])
    keep = cumsum <= top_p
    # ensure we keep at least one token
    if not keep.any():
        keep = np.zeros_like(keep, dtype=bool)
    keep[np.argmax(keep == False)] = True if keep.sum() == 0 else keep[np.argmax(keep == False)]
    mask = np.zeros_like(p, dtype=bool)
    mask[idx[keep]] = True
    q = np.where(mask, p, 0.0)
    s = q.sum()
    return q / s if s > 0 else p

def apply_repetition_penalty(p, generated_ids, penalty: float):
    """Lower prob of tokens already generated to reduce loops."""
    if penalty <= 1.0 or len(generated_ids) == 0:
        return p
    q = p.copy()
    unique = set(generated_ids)
    # scale down by sqrt(penalty) to be gentle
    scale = 1.0 / math.sqrt(penalty)
    q[list(unique)] *= scale
    s = q.sum()
    return q / s if s > 0 else p

def violates_no_repeat_ngram(history_ids, next_id, n: int):
    """Block repeating any n-gram that already occurred in the last (seq_len) window."""
    if n <= 1 or len(history_ids) < (n - 1):
        return False
    gram = tuple(history_ids[-(n - 1):] + [next_id])
    # naive check in recent window
    recent = history_ids[-512:]  # window cap for speed
    for i in range(len(recent) - n + 1):
        if tuple(recent[i:i+n]) == gram:
            return True
    return False

def words_reached(text: str, target: int | None) -> bool:
    if target is None: return False
    return len([w for w in text.strip().split(" ") if w]) >= target

def pick_token(probs, generated_ids, topk, top_p, temperature, rep_penalty, no_repeat_ngram, itos):
    # temperature first
    p = apply_temperature(probs, temperature)
    # repetition penalty
    p = apply_repetition_penalty(p, generated_ids, rep_penalty)
    # nucleus (top-p) truncation
    p = nucleus_filter(p, top_p)
    # optional top-k on top (keeps API consistent with assignment’s “top-5 next tokens”)
    if topk and topk < len(p):
        idx = np.argpartition(-p, topk)[:topk]
        mask = np.zeros_like(p, dtype=bool)
        mask[idx] = True
        q = np.where(mask, p, 0.0)
        s = q.sum()
        p = q / s if s > 0 else p

    # sample from the final p
    next_id = int(np.random.choice(np.arange(len(p)), p=p))
    # n-gram block: if blocked, sample again up to a few tries
    if no_repeat_ngram and no_repeat_ngram > 1:
        trials = 0
        while violates_no_repeat_ngram(generated_ids, next_id, no_repeat_ngram) and trials < 10:
            next_id = int(np.random.choice(np.arange(len(p)), p=p))
            trials += 1
    return next_id

def generate_text(seed_text: str,
                  max_chars: int | None,
                  max_words: int | None,
                  model, stoi, itos, seq_len: int,
                  topk: int, top_p: float, temperature: float,
                  greedy: bool, repetition_penalty: float, no_repeat_ngram: int):
    x = tokenize_seed(seed_text, stoi, seq_len)
    generated, trail = [], []
    text = ""
    hard_cap = max_chars if max_chars is not None else (seq_len * 200)

    for _ in range(hard_cap):
        probs = model.predict(x, verbose=0)[0]  # (V,)
        if greedy:
            cand = topk_softmax(probs, k=max(1, topk))
            nxt = cand[0][0]
            trail.append([(itos.get(i, "?"), float(p)) for i, p in cand])
        else:
            nxt = pick_token(
                probs, generated, topk=topk, top_p=top_p, temperature=temperature,
                rep_penalty=repetition_penalty, no_repeat_ngram=no_repeat_ngram, itos=itos
            )
            # log the top-5 under the *pre-sampling* distribution for the assignment
            cand = topk_softmax(probs, k=5)
            trail.append([(itos.get(i, "?"), float(p)) for i, p in cand])

        generated.append(nxt)
        x = np.concatenate([x[:, 1:], np.array([[nxt]], dtype=np.int32)], axis=1)
        ch = itos.get(nxt, "?")
        text += ch

        if words_reached(text, max_words): break
        if max_chars is not None and len(generated) >= max_chars: break

    (ARTIFACTS / "samples").mkdir(parents=True, exist_ok=True)
    json.dump({"seed": seed_text, "generated": text, "top5_per_step": trail},
              open(ARTIFACTS / "samples" / "sample.json", "w"), indent=2)
    return text

def main(seed: str, chars: int | None, words: int | None,
         topk: int, top_p: float, temperature: float,
         greedy: bool, repetition_penalty: float, no_repeat_ngram: int):
    stoi, itos, cfg = load_artifacts()
    vocab_size = len(stoi)
    seq_len = int(cfg["seq_len"])

    # Build uncompiled inference model (no optimizer)
    model = build_model_infer(vocab_size=vocab_size, seq_len=seq_len)

    # Load TF checkpoint; silence optimizer-slot warnings
    status = model.load_weights(ARTIFACTS / "model.best")
    status.expect_partial()

    out = generate_text(
        seed_text=seed, max_chars=chars, max_words=words,
        model=model, stoi=stoi, itos=itos, seq_len=seq_len,
        topk=topk, top_p=top_p, temperature=temperature,
        greedy=greedy, repetition_penalty=repetition_penalty,
        no_repeat_ngram=no_repeat_ngram
    )
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=str, default="it was a cold morning")
    ap.add_argument("--chars", type=int, default=None)
    ap.add_argument("--words", type=int, default=None)
    ap.add_argument("--topk", type=int, default=50, help="limit to top-k after nucleus (sampling mode)")
    ap.add_argument("--top_p", type=float, default=0.9, help="nucleus sampling mass (sampling mode)")
    ap.add_argument("--temperature", type=float, default=0.9, help="sampling temperature (sampling mode)")
    ap.add_argument("--greedy", action="store_true", help="use argmax decoding (logs top-5)")
    ap.add_argument("--repetition-penalty", type=float, default=1.1, help=">1.0 reduces loops")
    ap.add_argument("--no-repeat-ngram", type=int, default=4, help="block repeating n-grams (<=1 disables)")
    args = ap.parse_args()
    if args.chars is None and args.words is None:
        raise SystemExit("Please provide --chars N or --words N")
    main(args.seed, args.chars, args.words, args.topk, args.top_p, args.temperature,
         args.greedy, args.repetition_penalty, args.no_repeat_ngram)