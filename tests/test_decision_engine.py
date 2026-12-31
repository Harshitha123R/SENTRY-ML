import pytest
from PIL import Image

from src.decision_engine import ACCEPT, REJECT, UNCERTAIN, Thresholds, decide
from src.utils import preprocess_image

T = Thresholds(energy=-5.0, confidence=0.9, entropy=0.2)


@pytest.mark.parametrize("conf, ent, energy, expected", [
    (0.99, 0.01, -10.0, ACCEPT),
    (0.50, 0.01, -10.0, UNCERTAIN),
    (0.99, 0.50, -10.0, UNCERTAIN),
    (0.99, 0.01, -1.0, REJECT),          # high confidence cannot override OOD
    (float("nan"), 0.01, -10.0, REJECT),
    (0.90, 0.20, -5.0, ACCEPT),          # boundaries are inclusive
])
def test_decide(conf, ent, energy, expected):
    result = decide(conf, ent, energy, T)
    assert result.outcome == expected and result.reasons


def test_thresholds_round_trip(tmp_path):
    T.save(tmp_path / "t.json")
    assert Thresholds.load(tmp_path / "t.json") == T


@pytest.mark.parametrize("colour", [0, 255])
def test_preprocess_blank_images(colour):
    x, seen = preprocess_image(Image.new("L", (100, 60), colour))
    assert x.shape == (1, 1, 28, 28) and seen.size == (28, 28)
