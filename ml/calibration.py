"""Small validation-only temperature scaling helpers for multiclass scores."""

import numpy as np


def apply_temperature(probabilities, temperature: float) -> np.ndarray:
    """Temperature-scale probability vectors while preserving their ranking."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(1, -1)
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive number")
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probabilities, labels, candidate_count: int = 301) -> float:
    """Choose temperature minimizing validation negative log likelihood."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.ndim != 2 or len(probabilities) != len(labels) or len(labels) == 0:
        raise ValueError("probabilities must be a non-empty 2D array aligned with labels")
    if np.any(labels < 0) or np.any(labels >= probabilities.shape[1]):
        raise ValueError("labels are outside the probability class range")
    best_temperature, best_loss = 1.0, float("inf")
    for temperature in np.geomspace(0.05, 20.0, candidate_count):
        scaled = apply_temperature(probabilities, temperature)
        loss = -np.log(np.clip(scaled[np.arange(len(labels)), labels], 1e-12, 1.0)).mean()
        if loss < best_loss:
            best_temperature, best_loss = float(temperature), float(loss)
    return best_temperature
