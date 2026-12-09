"""Shared Core ML decoder dimensions and inputs for the Cohere Transcribe 2.0 checkpoint."""

import numpy as np


WINDOW_FRAMES = 3500
ENCODER_FRAMES = (WINDOW_FRAMES + 7) // 8
HIDDEN_SIZE = 1024
LAYERS = 8
KV_HEADS = 4
HEAD_SIZE = 128
CACHE_SLOTS = 512  # The published generation limit includes the decoder prompt.
CACHE_SHAPE = (LAYERS, 1, KV_HEADS, CACHE_SLOTS, HEAD_SIZE)
UPDATE_SHAPE = (LAYERS, 1, KV_HEADS, 1, HEAD_SIZE)
OUTPUTS = ("logits", "key_update", "value_update")


def step_inputs(token, position, encoder_states, valid_frames, keys, values):
    if not 0 <= position < CACHE_SLOTS:
        raise ValueError(f"Position outside the decoder cache: {position}")
    if not 1 <= valid_frames <= ENCODER_FRAMES:
        raise ValueError(f"Invalid encoder frame count: {valid_frames}")
    return {
        "token_id": np.array([[token]], dtype=np.int32),
        "position_id": np.array([position], dtype=np.int32),
        "encoder_hidden_states": encoder_states,
        "encoder_length": np.array([valid_frames], dtype=np.int32),
        "key_cache": keys,
        "value_cache": values,
    }
