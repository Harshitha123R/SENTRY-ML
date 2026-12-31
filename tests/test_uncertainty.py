import torch

from src.ood_detection import energy_score, fpr_at_95_tpr, ood_metrics
from src.uncertainty import max_softmax, predictive_entropy


def test_uniform_logits():
    logits = torch.zeros(1, 10)
    assert abs(max_softmax(logits)[0].item() - 0.1) < 1e-9
    assert abs(predictive_entropy(logits).item() - 1.0) < 1e-6


def test_extreme_logits_stay_finite():
    logits = torch.tensor([[1000.0] + [-1000.0] * 9])
    assert predictive_entropy(logits).item() == 0.0
    assert torch.isfinite(energy_score(logits)).all()


def test_energy_lower_for_larger_logits():
    assert energy_score(torch.tensor([[10.0, 0.0]])) < energy_score(torch.zeros(1, 2))


def test_perfect_separation():
    m = ood_metrics([0.0, 0.1, 0.2], [0.8, 0.9, 1.0])
    assert m["auroc"] == 1.0 and m["fpr_at_95tpr"] == 0.0
    assert fpr_at_95_tpr([1, 2, 3], [0, 0]) == 1.0
