"""ACCEPT / UNCERTAIN / REJECT logic.

1. Familiarity: energy above its threshold (or non-finite) -> REJECT.
2. Reliability: low confidence OR high entropy             -> UNCERTAIN.
3. Otherwise                                               -> ACCEPT.
"""
import json
from dataclasses import asdict, dataclass

import numpy as np

from . import config
from .ood_detection import energy_score
from .uncertainty import max_softmax, predictive_entropy

ACCEPT, UNCERTAIN, REJECT = "ACCEPT", "UNCERTAIN", "REJECT"


@dataclass
class Thresholds:
    energy: float                 # reject above this
    confidence: float             # uncertain below this
    entropy: float                # uncertain above this (normalised, 0-1)
    temperature: float = config.ENERGY_TEMPERATURE

    def save(self, path=config.THRESHOLDS_PATH):
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path=config.THRESHOLDS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"No thresholds at {path}. Run: python -m src.evaluate")
        return cls(**json.loads(path.read_text()))


def fit_thresholds(val_logits, energy_q=config.ENERGY_QUANTILE,
                   confidence_q=config.CONFIDENCE_QUANTILE,
                   entropy_q=config.ENTROPY_QUANTILE,
                   temperature=config.ENERGY_TEMPERATURE) -> Thresholds:
    """Choose thresholds from in-distribution VALIDATION logits only."""
    return Thresholds(
        energy=float(np.quantile(energy_score(val_logits, temperature).numpy(), energy_q)),
        confidence=float(np.quantile(max_softmax(val_logits)[0].numpy(), confidence_q)),
        entropy=float(np.quantile(predictive_entropy(val_logits).numpy(), entropy_q)),
        temperature=temperature,
    )


@dataclass
class Decision:
    outcome: str
    reasons: list


def decide(confidence: float, entropy: float, energy: float, t: Thresholds) -> Decision:
    if not all(np.isfinite([confidence, entropy, energy])):
        return Decision(REJECT, ["A score was not a finite number, so no prediction is safe."])
    if energy > t.energy:
        return Decision(REJECT, [
            f"Energy {energy:.2f} is above the limit {t.energy:.2f}: "
            "the input looks unlike the training digits."])
    reasons = []
    if confidence < t.confidence:
        reasons.append(f"Confidence {confidence:.4f} is below the minimum {t.confidence:.4f}.")
    if entropy > t.entropy:
        reasons.append(f"Entropy {entropy:.4f} is above the maximum {t.entropy:.4f}.")
    if reasons:
        return Decision(UNCERTAIN, reasons)
    return Decision(ACCEPT, [
        f"Energy {energy:.2f} is within the familiar range (limit {t.energy:.2f}).",
        f"Confidence {confidence:.4f} meets the minimum {t.confidence:.4f}.",
        f"Entropy {entropy:.4f} is within the maximum {t.entropy:.4f}."])


def decide_batch(logits, t: Thresholds):
    """Apply decide() to every row. Returns (outcomes, predictions)."""
    conf, pred = max_softmax(logits)
    ent = predictive_entropy(logits)
    eng = energy_score(logits, t.temperature)
    outcomes = np.array([decide(c, h, e, t).outcome
                         for c, h, e in zip(conf.tolist(), ent.tolist(), eng.tolist())])
    return outcomes, pred.numpy()
