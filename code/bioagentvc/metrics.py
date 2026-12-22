from __future__ import annotations

import numpy as np


def mae(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(truth - prediction)))


def pearsonr_flat(truth: np.ndarray, prediction: np.ndarray) -> float:
    return _corrcoef(truth.reshape(-1), prediction.reshape(-1))


def perturbation_delta_corr(
    control: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> float:
    true_delta = truth.mean(axis=0) - control.mean(axis=0)
    pred_delta = prediction.mean(axis=0) - control.mean(axis=0)
    return _corrcoef(true_delta, pred_delta)


def de_overlap(
    control: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    top_k: int = 20,
) -> float:
    top_k = max(1, min(top_k, truth.shape[1]))
    true_delta = np.abs(truth.mean(axis=0) - control.mean(axis=0))
    pred_delta = np.abs(prediction.mean(axis=0) - control.mean(axis=0))
    true_top = set(np.argsort(true_delta)[-top_k:].tolist())
    pred_top = set(np.argsort(pred_delta)[-top_k:].tolist())
    return float(len(true_top & pred_top) / top_k)


def de_direction_accuracy(
    control: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    top_k: int = 20,
) -> float:
    top_k = max(1, min(top_k, truth.shape[1]))
    true_delta = truth.mean(axis=0) - control.mean(axis=0)
    pred_delta = prediction.mean(axis=0) - control.mean(axis=0)
    true_top = np.argsort(np.abs(true_delta))[-top_k:]
    return float(np.mean(np.sign(true_delta[true_top]) == np.sign(pred_delta[true_top])))


def r2_score(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    residual = float(np.sum((truth - prediction) ** 2))
    total = float(np.sum((truth - truth.mean(axis=0, keepdims=True)) ** 2))
    if total == 0.0:
        return 0.0
    return 1.0 - residual / total


def evaluate_predictions(
    control: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    perturbations: np.ndarray | None = None,
    top_k: int = 20,
) -> dict[str, float]:
    metrics = {
        "mae": mae(truth, prediction),
        "pearsonr_flat": pearsonr_flat(truth, prediction),
        "pdcorr": perturbation_delta_corr(control, truth, prediction),
        "de_overlap": de_overlap(control, truth, prediction, top_k=top_k),
        "de_direction_accuracy": de_direction_accuracy(control, truth, prediction, top_k=top_k),
        "r2": r2_score(truth, prediction),
    }
    if perturbations is not None:
        per_perturbation = evaluate_by_perturbation(
            control,
            truth,
            prediction,
            perturbations=perturbations,
            top_k=top_k,
        )
        for key in ("mae", "pearsonr_flat", "pdcorr", "de_overlap", "de_direction_accuracy", "r2"):
            metrics[f"macro_{key}"] = _mean_metric(per_perturbation, key)
        metrics["n_perturbations"] = float(len(per_perturbation))
    return metrics


def evaluate_prediction_report(
    control: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    perturbations: np.ndarray,
    top_k: int = 20,
) -> dict[str, object]:
    per_perturbation = evaluate_by_perturbation(
        control,
        truth,
        prediction,
        perturbations=perturbations,
        top_k=top_k,
    )
    micro = {
        "mae": mae(truth, prediction),
        "pearsonr_flat": pearsonr_flat(truth, prediction),
        "pdcorr": perturbation_delta_corr(control, truth, prediction),
        "de_overlap": de_overlap(control, truth, prediction, top_k=top_k),
        "de_direction_accuracy": de_direction_accuracy(control, truth, prediction, top_k=top_k),
        "r2": r2_score(truth, prediction),
        "n_cells": float(truth.shape[0]),
    }
    macro = {
        "mae": _mean_metric(per_perturbation, "mae"),
        "pearsonr_flat": _mean_metric(per_perturbation, "pearsonr_flat"),
        "pdcorr": _mean_metric(per_perturbation, "pdcorr"),
        "de_overlap": _mean_metric(per_perturbation, "de_overlap"),
        "de_direction_accuracy": _mean_metric(per_perturbation, "de_direction_accuracy"),
        "r2": _mean_metric(per_perturbation, "r2"),
        "n_perturbations": float(len(per_perturbation)),
    }
    return {
        "micro": micro,
        "macro": macro,
        "per_perturbation": per_perturbation,
    }


def evaluate_by_perturbation(
    control: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    perturbations: np.ndarray,
    top_k: int = 20,
) -> dict[str, dict[str, float]]:
    if len(perturbations) != truth.shape[0]:
        raise ValueError(f"perturbations length {len(perturbations)} != rows {truth.shape[0]}")
    out: dict[str, dict[str, float]] = {}
    for perturbation in sorted(set(perturbations.astype(str))):
        mask = perturbations.astype(str) == perturbation
        out[perturbation] = {
            "n_cells": float(mask.sum()),
            "mae": mae(truth[mask], prediction[mask]),
            "pearsonr_flat": pearsonr_flat(truth[mask], prediction[mask]),
            "pdcorr": perturbation_delta_corr(control[mask], truth[mask], prediction[mask]),
            "de_overlap": de_overlap(control[mask], truth[mask], prediction[mask], top_k=top_k),
            "de_direction_accuracy": de_direction_accuracy(
                control[mask],
                truth[mask],
                prediction[mask],
                top_k=top_k,
            ),
            "r2": r2_score(truth[mask], prediction[mask]),
        }
    return out


def _corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch for correlation: {x.shape} vs {y.shape}")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if denom == 0:
        return 0.0
    return float(np.dot(x_centered, y_centered) / denom)


def _mean_metric(per_perturbation: dict[str, dict[str, float]], key: str) -> float:
    if not per_perturbation:
        return 0.0
    return float(np.mean([metrics[key] for metrics in per_perturbation.values()]))
