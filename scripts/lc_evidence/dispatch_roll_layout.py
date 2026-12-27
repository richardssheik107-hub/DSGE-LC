"""Slice and assemble the eight-branch depth-four and depth-five dispatch trees."""

import numpy as np


BRANCHES = 8
STATE_WIDTH = 27
CONTROL_WIDTH = 32
D4_LAYERS = 5
D5_LAYERS = 6


def _require_layers(layers, count, width, label):
    if not isinstance(layers, (list, tuple)) or len(layers) != count:
        raise ValueError(f"{label} must contain exactly {count} layers")
    for level, layer in enumerate(layers):
        expected = (BRANCHES**level, width)
        if not isinstance(layer, np.ndarray) or layer.shape != expected or layer.dtype != np.float64:
            raise ValueError(f"{label}[{level}] must be a float64 array of shape {expected}")
        if not np.isfinite(layer).all():
            raise ValueError(f"{label}[{level}] must be finite")


def split(v5, k):
    """Copy the controls for successor k, preserving each layer's branch order."""
    if (isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or not 0 <= k < BRANCHES):
        raise ValueError("Successor index must be an integer from 0 to 7")
    _require_layers(v5, D5_LAYERS, CONTROL_WIDTH, "v5")
    return [
        layer[k * nodes:(k + 1) * nodes].copy()
        for layer, nodes in zip(v5[1:], (BRANCHES**i for i in range(D4_LAYERS)), strict=True)
    ]


def join(x4, v4, children):
    """Keep the signed parent root and assemble the separately resolved successors in order."""
    _require_layers(x4, D4_LAYERS, STATE_WIDTH, "x4")
    _require_layers(v4, D4_LAYERS, CONTROL_WIDTH, "v4")
    if not isinstance(children, (list, tuple)) or len(children) != BRANCHES:
        raise ValueError("children must contain exactly eight (X, V) pairs")
    for k, child in enumerate(children):
        if not isinstance(child, (list, tuple)) or len(child) != 2:
            raise ValueError(f"children[{k}] must be an (X, V) pair")
        states, controls = child
        _require_layers(states, D4_LAYERS, STATE_WIDTH, f"children[{k}].X")
        _require_layers(controls, D4_LAYERS, CONTROL_WIDTH, f"children[{k}].V")
        if not np.array_equal(states[0][0], x4[1][k]):
            raise ValueError(f"children[{k}].X[0][0] must exactly equal x4[1][{k}]")

    states = [x4[0].copy()]
    controls = [v4[0].copy()]
    for level in range(D4_LAYERS):
        states.append(np.concatenate([x[level] for x, _ in children], axis=0))
        controls.append(np.concatenate([v[level] for _, v in children], axis=0))
    return states, controls
