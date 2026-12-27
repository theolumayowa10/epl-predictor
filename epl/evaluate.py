"""Metrics. Lower is better for log loss, Brier score, RPS and ECE."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def log_loss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(p, y):
    """Multi-class Brier score: 0 is perfect, 0.667 is a uniform guess."""
    return float(((p - np.eye(3)[y]) ** 2).sum(axis=1).mean())


def rps(p, y):
    """Ranked probability score: like Brier, but knows a draw is closer to a home win than an away win is."""
    d = np.cumsum(p - np.eye(3)[y], axis=1)[:, :2]
    return float((d ** 2).sum(axis=1).mean() / 2)


def calibration(p, y, bins=10) -> pd.DataFrame:
    """Reliability table pooled over the three outcomes."""
    f, hit = p.ravel(), np.eye(3)[y].ravel()
    b = np.clip((f * bins).astype(int), 0, bins - 1)
    d = pd.DataFrame({"bin": b, "forecast": f, "observed": hit}).groupby("bin").agg(forecast=("forecast", "mean"), observed=("observed", "mean"), n=("observed", "size"))
    d["se"] = np.sqrt(d.observed * (1 - d.observed) / d.n)
    return d.reset_index()


def ece(p, y, bins=10):
    c = calibration(p, y, bins)
    return float((c.n * (c.forecast - c.observed).abs()).sum() / c.n.sum())


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(axis=1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
    return {"matches": len(y), "accuracy": float((pred == y).mean()), "precision": float(pr), "recall": float(rc), "f1": float(f1), "log_loss": log_loss(p, y),
            "brier": brier(p, y), "rps": rps(p, y), "ece": ece(p, y)}


def confusion(p, y) -> np.ndarray:
    return confusion_matrix(y, p.argmax(axis=1), labels=[0, 1, 2])


def binary_summary(p, hit) -> dict:
    p, hit = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9), np.asarray(hit, float)
    base = hit.mean()
    return {"matches": len(hit), "accuracy": float(((p > .5) == hit).mean()), "log_loss": float(-(hit * np.log(p) + (1 - hit) * np.log(1 - p)).mean()),
            "brier": float(((p - hit) ** 2).mean()), "base_rate": float(base), "base_log_loss": float(-(base * np.log(base) + (1 - base) * np.log(1 - base)))}


def paired_bootstrap(p, q, y, n=4000, seed=42) -> dict:
    """Mean log-loss gap p minus q with a 95% interval. Negative favours p."""
    r = np.arange(len(y))
    d = -np.log(np.clip(p[r, y], 1e-12, 1)) + np.log(np.clip(q[r, y], 1e-12, 1))
    means = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(axis=1)
    return {"gap": float(d.mean()), "low": float(np.quantile(means, .025)), "high": float(np.quantile(means, .975))}
