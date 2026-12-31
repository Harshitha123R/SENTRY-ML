"""Fit thresholds on validation data, then evaluate once on the test sets.
Usage: python -m src.evaluate
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_curve)

from . import config
from .dataset import get_mnist_loaders, get_ood_test_loader
from .decision_engine import ACCEPT, REJECT, UNCERTAIN, decide_batch, fit_thresholds
from .ood_detection import energy_score, msp_ood_score, ood_metrics
from .uncertainty import expected_calibration_error, max_softmax, predictive_entropy
from .utils import collect_logits, load_model, set_seed


def classification_metrics(y, pred):
    if len(y) == 0:
        return dict(accuracy=None, precision=None, recall=None, f1=None)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f)


def system_metrics(accepted_id, accepted_ood, y, pred):
    """Coverage and selective risk. On the mixed stream any accepted OOD input
    is an error, because no digit label can be right for it."""
    wrong_id = int(((pred != y) & accepted_id).sum())
    n_id, n_ood = int(accepted_id.sum()), int(accepted_ood.sum())
    return {
        **classification_metrics(y[accepted_id], pred[accepted_id]),
        "id_coverage": float(accepted_id.mean()),
        "id_selective_risk": wrong_id / n_id if n_id else None,
        "ood_accepted_rate": float(accepted_ood.mean()),
        "mixed_coverage": (n_id + n_ood) / (len(accepted_id) + len(accepted_ood)),
        "mixed_selective_risk": (wrong_id + n_ood) / (n_id + n_ood) if n_id + n_ood else None,
    }


def risk_coverage(score, error):
    """Lower score = accepted first. Returns (coverage, selective risk)."""
    order = np.argsort(score, kind="stable")
    n = np.arange(1, len(order) + 1)
    return n / len(order), np.cumsum(error[order]) / n


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / name, dpi=130)
    plt.close(fig)


def plot_history():
    if not config.HISTORY_PATH.exists():
        return
    h = pd.read_csv(config.HISTORY_PATH)
    for key, label in (("loss", "Loss"), ("acc", "Accuracy")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(h.epoch, h[f"train_{key}"], marker="o", label="Training")
        ax.plot(h.epoch, h[f"val_{key}"], marker="o", label="Validation")
        ax.set(xlabel="Epoch", ylabel=label, title=f"Training and validation {label.lower()}")
        ax.legend()
        save(fig, f"training_{key}.png")


def plot_distribution(id_s, ood_s, xlabel, name, threshold):
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(min(id_s.min(), ood_s.min()), max(id_s.max(), ood_s.max()), 60)
    ax.hist(id_s, bins, alpha=0.6, label="MNIST (in-distribution)")
    ax.hist(ood_s, bins, alpha=0.6, label="Fashion-MNIST (OOD)")
    ax.axvline(threshold, color="black", ls="--", label="Threshold")
    ax.set(xlabel=xlabel, ylabel="Images (log scale)", yscale="log")
    ax.legend()
    save(fig, name)


def evaluate():
    set_seed()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    model = load_model()
    _, val_loader, test_loader = get_mnist_loaders()

    val_logits, _ = collect_logits(model, val_loader)
    thresholds = fit_thresholds(val_logits)      # validation data only
    thresholds.save()

    logits, y_t = collect_logits(model, test_loader)
    ood_logits, _ = collect_logits(model, get_ood_test_loader())
    y = y_t.numpy()

    outcomes, pred = decide_batch(logits, thresholds)
    ood_outcomes, _ = decide_batch(ood_logits, thresholds)
    conf = max_softmax(logits)[0].numpy()
    ood_conf = max_softmax(ood_logits)[0].numpy()
    ent, ood_ent = predictive_entropy(logits).numpy(), predictive_entropy(ood_logits).numpy()
    eng = energy_score(logits, thresholds.temperature).numpy()
    ood_eng = energy_score(ood_logits, thresholds.temperature).numpy()
    msp, ood_msp = msp_ood_score(logits).numpy(), msp_ood_score(ood_logits).numpy()

    all_id, all_ood = np.ones(len(y), bool), np.ones(len(ood_conf), bool)
    comparison = {
        "A: ordinary CNN": system_metrics(all_id, all_ood, y, pred),
        "Ablation: confidence threshold only": system_metrics(
            conf >= thresholds.confidence, ood_conf >= thresholds.confidence, y, pred),
        "B: SENTRY": system_metrics(outcomes == ACCEPT, ood_outcomes == ACCEPT, y, pred),
    }
    report = {
        "thresholds": thresholds.__dict__,
        "ece_id_test": expected_calibration_error(logits, y_t),
        "comparison": comparison,
        "ood_detection": {"msp": ood_metrics(msp, ood_msp), "energy": ood_metrics(eng, ood_eng)},
        "outcome_rates": {
            name: {k: float(np.mean(o == k)) for k in (ACCEPT, UNCERTAIN, REJECT)}
            for name, o in (("mnist_test", outcomes), ("fashion_test", ood_outcomes))},
    }
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(comparison).T.to_csv(config.RESULTS_DIR / "comparison.csv")

    plot_history()
    accepted = outcomes == ACCEPT
    for mask, title, name in ((all_id, "Ordinary CNN, all test images", "confusion_matrix.png"),
                              (accepted, "SENTRY, accepted only", "confusion_matrix_accepted.png")):
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(confusion_matrix(y[mask], pred[mask], labels=range(10)),
                    annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set(xlabel="Predicted", ylabel="True", title=title)
        save(fig, name)

    plot_distribution(conf, ood_conf, "Confidence (MSP)", "confidence_distribution.png",
                      thresholds.confidence)
    plot_distribution(ent, ood_ent, "Normalised entropy", "entropy_distribution.png",
                      thresholds.entropy)
    plot_distribution(eng, ood_eng, "Energy (higher = more OOD)", "energy_distribution.png",
                      thresholds.energy)

    truth = np.r_[np.zeros(len(y)), np.ones(len(ood_conf))]
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, s in (("MSP", np.r_[msp, ood_msp]), ("Energy", np.r_[eng, ood_eng])):
        fpr, tpr, _ = roc_curve(truth, s)
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k:")
    ax.set(xlabel="False positive rate (ID flagged)", ylabel="True positive rate (OOD caught)",
           title="OOD detection ROC")
    ax.legend()
    save(fig, "roc_curve.png")

    error = np.r_[(pred != y).astype(float), np.ones(len(ood_conf))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, a, b in (("MSP", msp, ood_msp), ("Energy", eng, ood_eng)):
        axes[0].plot(*risk_coverage(a, error[:len(y)]), label=label)
        axes[1].plot(*risk_coverage(np.r_[a, b], error), label=label)
    for ax, title in zip(axes, ("MNIST test only", "Mixed MNIST + Fashion-MNIST")):
        ax.set(xlabel="Coverage", ylabel="Selective risk", title=title)
        ax.legend()
    save(fig, "risk_coverage.png")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    evaluate()
