# src/modeling.py
import tensorflow as tf
from tensorflow.keras import layers, models
# from tensorflow.keras import mixed_precision
from pathlib import Path

from .attention import LuongAttention

# Keep mixed precision for TRAINING speed; we'll override to float32 in src.generate
# mixed_precision.set_global_policy("mixed_float16")

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

class LastTimestep(layers.Layer):
    """Return the last time step from a [B, T, D] sequence (no Lambda)."""
    def call(self, x):
        b = tf.shape(x)[0]
        t = tf.shape(x)[1]
        d = x.shape[-1] or tf.shape(x)[-1]
        last = tf.slice(x, [0, t - 1, 0], [b, 1, d])
        return tf.squeeze(last, axis=1)

def _build_core(vocab_size: int, seq_len: int, embed_dim=96, lstm_units=384, dropout=0.2):
    inp = layers.Input(shape=(seq_len,), dtype="int32")
    x = layers.Embedding(vocab_size, embed_dim, mask_zero=False, name="embedding")(inp)

    h1 = layers.LSTM(lstm_units, return_sequences=True, name="lstm1")(x)
    h1 = layers.Dropout(dropout)(h1)
    h2 = layers.LSTM(lstm_units, return_sequences=True, name="lstm2")(h1)

    query = LastTimestep(name="last_timestep")(h2)
    context, _ = LuongAttention(name="attention")([h2, query])

    z = layers.Concatenate()([query, context])
    z = layers.Dropout(dropout)(z)
    z = layers.Dense(lstm_units, activation="relu")(z)
    out = layers.Dense(vocab_size, activation="softmax", dtype="float32")(z)  # logits in fp32

    return models.Model(inputs=inp, outputs=out, name="Char_LSTMx2_Attn")

def build_model(vocab_size: int, seq_len: int, embed_dim=96, lstm_units=384, dropout=0.2):
    """Training model (compiled)."""
    model = _build_core(vocab_size, seq_len, embed_dim, lstm_units, dropout)
    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "sparse_categorical_accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5,  name="top5_acc"),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=10, name="top10_acc"),
        ],
    )
    return model

def build_model_infer(vocab_size: int, seq_len: int, embed_dim=96, lstm_units=384, dropout=0.2):
    """Inference model (uncompiled; no optimizer created)."""
    return _build_core(vocab_size, seq_len, embed_dim, lstm_units, dropout)
