"""Train the model: python -m carvana_unet.train --config configs/default.yaml"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from carvana_unet.data import SPLIT_NAMES, build_dataloaders, car_id
from carvana_unet.metrics import dice_per_image, iou_per_image, logits_to_mask
from carvana_unet.utils import build_model, get_device, load_config, save_checkpoint, set_seed


def run_epoch(model, loader, criterion, device, threshold=0.5, optimizer=None):
    """Run one pass over a loader; trains when an optimizer is given.

    Returns the mean loss per image and, when not training, Dice and IoU averaged over images.
    """
    training = optimizer is not None
    model.train(training)
    loss_sum, dice_sum, iou_sum, count = 0.0, 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                predictions = logits_to_mask(logits, threshold)
                dice_sum += dice_per_image(predictions, masks).sum().item()
                iou_sum += iou_per_image(predictions, masks).sum().item()
            # Weight by batch size so a short last batch does not count as much as a full one.
            loss_sum += loss.item() * images.size(0)
            count += images.size(0)
    if count == 0:
        raise ValueError("The data loader produced no images")
    stats = {"loss": loss_sum / count}
    if not training:
        stats.update(dice=dice_sum / count, iou=iou_sum / count)
    return stats


def train(config):
    """Train and keep the checkpoint with the lowest validation loss. Returns the history."""
    set_seed(config["seed"])
    device = get_device()
    loaders, split = build_dataloaders(config["data"], config["seed"])
    settings = config["training"]

    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    for name in SPLIT_NAMES:
        cars = len({car_id(stem) for stem in split[name]})
        print(f"{name}: {len(split[name])} images from {cars} cars")

    model = build_model(config).to(device)
    # The original run used both of Kaggle's T4 GPUs this way. The wrapper shares its weights
    # with `model`, so the checkpoint is saved from the plain module and loads on one device.
    runner = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    criterion = nn.BCEWithLogitsLoss()
    threshold = settings["threshold"]

    history, best_loss = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        train_stats = run_epoch(runner, loaders["train"], criterion, device, threshold, optimizer)
        val_stats = run_epoch(runner, loaders["val"], criterion, device, threshold)
        record = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "val_dice": val_stats["dice"],
            "val_iou": val_stats["iou"],
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{settings['epochs']} | train loss {record['train_loss']:.4f}"
            f" | val loss {record['val_loss']:.4f} dice {record['val_dice']:.4f}"
            f" iou {record['val_iou']:.4f}"
        )
        if record["val_loss"] < best_loss:
            best_loss = record["val_loss"]
            save_checkpoint(output_dir / "best.pt", model, config, split, record)
            print(f"Saved best checkpoint to {output_dir / 'best.pt'}")

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
