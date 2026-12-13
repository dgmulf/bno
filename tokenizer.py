"""Shared vocabulary for color observations and local edge selections."""

import numpy as np


class Tokenizer:
    def __init__(self, n_colors: int, n_slots: int):
        if n_colors < 1 or n_slots < 0:
            raise ValueError("expected at least one color and a nonnegative slot count")
        self.vocab_size = n_colors + n_slots
        self.color_tokens = np.arange(n_colors)
        self.edge_tokens = np.arange(n_colors, self.vocab_size)

    def encode(self, colors: np.ndarray, slots: np.ndarray) -> np.ndarray:
        """Interleave raw observations and local slots from a completed walk."""
        if len(colors) != len(slots) + 1:
            raise ValueError("expected one more color than edge selection")
        if np.any(colors < 0) or np.any(slots < 0):
            raise ValueError("colors and slots must be nonnegative")
        history = np.empty(len(colors) + len(slots), dtype=int)
        history[::2] = self.color_tokens[colors]
        history[1::2] = self.edge_tokens[slots]
        return history
