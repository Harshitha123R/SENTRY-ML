"""Shared helpers: seeding, device choice, checkpoints and image preprocessing."""
import random

import numpy as np
import torch
from PIL import Image, ImageOps

from . import config
from .model import SentryCNN


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path=config.CHECKPOINT_PATH, device=None) -> SentryCNN:
    device = device or get_device()
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Run: python -m src.train")
    model = SentryCNN()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def collect_logits(model, loader, device=None):
    """Return (logits, labels) for a whole loader, on the CPU."""
    device = device or next(model.parameters()).device
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def preprocess_image(image: Image.Image, invert: str = "auto", center: bool = True):
    """Convert an arbitrary picture to MNIST style.

    Returns (tensor of shape 1x1x28x28, the 28x28 PIL image the model sees).
    invert: "auto" (invert if the border is light), "yes" or "no".
    center: crop to the foreground, fit into 20x20, centre by mass (as MNIST does).
    Note: this can make a non-digit look more digit-like, so it is optional.
    """
    image = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")   # flatten transparency
    gray = Image.alpha_composite(background, image).convert("L")

    arr = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if invert == "yes" or (invert == "auto" and np.median(border) > 127):
        gray = ImageOps.invert(gray)

    canvas = None
    if center:
        box = gray.point(lambda p: 255 if p > 50 else 0).getbbox()
        if box:
            crop = gray.crop(box)
            scale = 20 / max(crop.size)
            size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
            crop = np.asarray(crop.resize(size, Image.LANCZOS), dtype=np.float32)
            total = crop.sum()
            if total > 0:
                ys, xs = np.indices(crop.shape)
                left = int(np.clip(round(14 - (xs * crop).sum() / total), 0, 28 - size[0]))
                top = int(np.clip(round(14 - (ys * crop).sum() / total), 0, 28 - size[1]))
                canvas = Image.new("L", (28, 28), 0)
                canvas.paste(Image.fromarray(crop.astype(np.uint8)), (left, top))
    if canvas is None:
        canvas = gray.resize((28, 28), Image.LANCZOS)

    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0)
    x = (x - config.MNIST_MEAN) / config.MNIST_STD
    return x[None, None], canvas
