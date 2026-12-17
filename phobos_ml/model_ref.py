"""A plain-Python forward pass over a ``.pbhm`` model.

Slow and dependency-free on purpose: it is the second, independent implementation
the Mojo one is checked against, and the shape the client's Kotlin port will have.
"""

from __future__ import annotations

import math

from .formats import Model


def probability(model: Model, features: list[float]) -> float:
    if len(features) != model.sizes[0]:
        raise ValueError(f"{len(features)} features, model wants {model.sizes[0]}")
    a = [(x - m) / s for x, m, s in zip(features, model.mean, model.std)]
    layers = len(model.weights)
    for l in range(layers):
        n_in, n_out = model.sizes[l], model.sizes[l + 1]
        w, b = model.weights[l], model.biases[l]
        z = [b[o] + sum(w[o * n_in + i] * a[i] for i in range(n_in)) for o in range(n_out)]
        a = z if l == layers - 1 else [max(0.0, v) for v in z]
    logit = a[0]
    # numerically stable sigmoid
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    e = math.exp(logit)
    return e / (1.0 + e)
