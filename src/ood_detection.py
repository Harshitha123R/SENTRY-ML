"""OOD scores and metrics. Convention: a HIGHER score means MORE likely OOD."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config
from .uncertainty import max_softmax


def msp_ood_score(logits: torch.Tensor) -> torch.Tensor:
    return 1.0 - max_softmax(logits)[0]


def energy_score(logits: torch.Tensor, temperature: float = config.ENERGY_TEMPERATURE):
    """E(x) = -T * logsumexp(logits / T). Familiar inputs tend to have lower energy."""
    return -temperature * torch.logsumexp(logits.double() / temperature, dim=-1)


def fpr_at_95_tpr(id_scores, ood_scores) -> float:
    """Fraction of OOD inputs let through when 95% of ID inputs are let through
    (ID is treated as the positive class, the usual convention in OOD papers)."""
    threshold = np.quantile(np.asarray(id_scores), 0.95)
    return float(np.mean(np.asarray(ood_scores) <= threshold))


def ood_metrics(id_scores, ood_scores) -> dict:
    """AUROC and AUPR with OOD as the positive class, plus FPR@95TPR."""
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    s = np.r_[np.asarray(id_scores), np.asarray(ood_scores)]
    return {
        "auroc": float(roc_auc_score(y, s)),
        "aupr_ood": float(average_precision_score(y, s)),
        "fpr_at_95tpr": fpr_at_95_tpr(id_scores, ood_scores),
    }
