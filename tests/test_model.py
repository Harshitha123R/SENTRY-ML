import torch

from src.dataset import split_indices
from src.model import SentryCNN


def test_output_shape():
    assert SentryCNN()(torch.randn(4, 1, 28, 28)).shape == (4, 10)


def test_eval_mode_is_deterministic():
    model, x = SentryCNN().eval(), torch.randn(2, 1, 28, 28)
    assert torch.equal(model(x), model(x))


def test_split_is_disjoint_and_reproducible():
    train, val = split_indices(100, 20, seed=1)
    assert not set(train) & set(val) and len(train) == 80 and len(val) == 20
    assert (train, val) == split_indices(100, 20, seed=1)
