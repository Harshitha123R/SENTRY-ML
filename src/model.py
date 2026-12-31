"""A small CNN for 28x28 grayscale images."""
from torch import nn

from . import config


class SentryCNN(nn.Module):
    def __init__(self, num_classes: int = config.NUM_CLASSES, dropout: float = config.DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32x14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64x7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """Return raw logits (softmax is applied where needed)."""
        return self.classifier(self.features(x))
