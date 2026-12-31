"""Central configuration. Change values here, not inside the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_PATH = MODELS_DIR / "sentry_cnn.pt"
THRESHOLDS_PATH = MODELS_DIR / "thresholds.json"
HISTORY_PATH = RESULTS_DIR / "history.csv"

SEED = 42
NUM_CLASSES = 10
VAL_SIZE = 10_000          # carved from the 60,000 MNIST training images
BATCH_SIZE = 128
EPOCHS = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.5
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

# Decision thresholds are quantiles of CLEAN MNIST VALIDATION scores.
# No test data and no Fashion-MNIST data is used to choose them.
ENERGY_TEMPERATURE = 1.0
ENERGY_QUANTILE = 0.95       # keep 95% of in-distribution inputs as "familiar"
CONFIDENCE_QUANTILE = 0.05   # flag the least confident 5%
ENTROPY_QUANTILE = 0.95      # flag the most uncertain 5%
