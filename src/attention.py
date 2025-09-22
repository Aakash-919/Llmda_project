from typing import Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Layer

class LuongAttention(Layer):
    """
    Luong Dot-Product Attention.
    Given encoder outputs H (batch, T, D) and a query vector q (batch, D),
    scores_t = q · h_t, weights = softmax(scores), context = Σ weights_t * h_t.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


    def call(self, inputs, mask: Optional[tf.Tensor] = None):
        # inputs: [encoder_outputs, query]
        encoder_outputs, query = inputs # (B,T,D), (B,D)
        # expand query to (B,1,D) for batch matmul with (B,T,D)-> (B,1,T)
        q = tf.expand_dims(query, axis=1)
        scores = tf.matmul(q, encoder_outputs, transpose_b=True) # (B,1,T)
        weights = tf.nn.softmax(scores, axis=-1) # (B,1,T)
        context = tf.matmul(weights, encoder_outputs) # (B,1,D)
        context = tf.squeeze(context, axis=1) # (B,D)
        return context, tf.squeeze(weights, axis=1) # (B,D), (B,T)