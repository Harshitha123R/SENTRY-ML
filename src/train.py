"""Train the CNN. Usage: python -m src.train --epochs 8"""
import argparse

import pandas as pd
import torch
from torch import nn

from . import config
from .dataset import get_mnist_loaders
from .model import SentryCNN
from .utils import get_device, set_seed


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def train(epochs: int = config.EPOCHS):
    set_seed()
    device = get_device()
    train_loader, val_loader, _ = get_mnist_loaders()
    model = SentryCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)

    best, history = float("inf"), []
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss,
                            train_acc=tr_acc, val_acc=va_acc))
        print(f"epoch {epoch}: train {tr_loss:.4f}/{tr_acc:.4f}  val {va_loss:.4f}/{va_acc:.4f}",
              flush=True)
        if va_loss < best:  # checkpoint the best validation model
            best = va_loss
            torch.save(model.state_dict(), config.CHECKPOINT_PATH)
    pd.DataFrame(history).to_csv(config.HISTORY_PATH, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    train(parser.parse_args().epochs)
