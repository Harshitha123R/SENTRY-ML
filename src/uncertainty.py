"""Confidence (MSP), predictive entropy and calibration error."""
import torch
import torch.nn.functional as F


def probabilities(logits: torch.Tensor) -> torch.Tensor:
    # float64 reduces the number of confidences that round to exactly 1.0
    return F.softmax(logits.double(), dim=-1)


def max_softmax(logits: torch.Tensor):
    """Return (confidence, predicted class)."""
    return probabilities(logits).max(dim=-1)


def predictive_entropy(logits: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """H(p) = -sum p log p. log_softmax avoids log(0).
    Normalised by log(K) so the result lies in [0, 1]."""
    log_p = F.log_softmax(logits.double(), dim=-1)
    h = -(log_p.exp() * log_p).sum(dim=-1)
    if normalize:
        h = h / torch.log(torch.tensor(float(logits.shape[-1]), dtype=torch.float64))
    return h.clamp(min=0.0)


def expected_calibration_error(logits, labels, n_bins: int = 15) -> float:
    """Weighted gap between confidence and accuracy across confidence bins."""
    conf, pred = max_softmax(logits)
    correct = (pred == labels).double()
    bins = torch.clamp((conf * n_bins).long(), max=n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.double().mean().item() * abs(
                conf[mask].mean().item() - correct[mask].mean().item())
    return ece
