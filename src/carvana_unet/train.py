"""Train the model: python -m carvana_unet.train --config configs/default.yaml"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from carvana_unet.data import SPLIT_NAMES, build_dataloaders, car_id
from carvana_unet.metrics import build_loss, dice_per_image, iou_per_image, logits_to_mask
from carvana_unet.utils import build_model, get_device, load_config, save_checkpoint, set_seed


def run_epoch(
    model,
    loader,
    criterion,
    device,
    threshold=0.5,
    optimizer=None,
    scaler=None,
    log_every=0,
    per_image=False,
):
    """Run one pass over a loader; trains when an optimizer is given.

    Returns the mean loss per image and, when not training, Dice and IoU averaged over images.
    With `per_image=True` the evaluation result also holds the Dice and IoU of every image, in
    loader order. A `scaler` turns on mixed precision for the training pass (GPU only).
    """
    training = optimizer is not None
    model.train(training)
    loss_sum, dice_sum, iou_sum, count = 0.0, 0.0, 0.0, 0
    dice_list, iou_list = [], []
    started = time.time()
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if training and scaler is not None
        else nullcontext()
    )
    with torch.set_grad_enabled(training):
        for batch, (images, masks) in enumerate(loader, start=1):
            images, masks = images.to(device), masks.to(device)
            with autocast:
                logits = model(images)
                loss = criterion(logits.float(), masks)
            if training:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            else:
                predictions = logits_to_mask(logits, threshold)
                dice = dice_per_image(predictions, masks)
                iou = iou_per_image(predictions, masks)
                dice_sum += dice.sum().item()
                iou_sum += iou.sum().item()
                if per_image:
                    dice_list += dice.tolist()
                    iou_list += iou.tolist()
            # Weight by batch size so a short last batch does not count as much as a full one.
            loss_sum += loss.item() * images.size(0)
            count += images.size(0)
            if log_every and batch % log_every == 0:
                elapsed = time.time() - started
                print(
                    f"  batch {batch}/{len(loader)} | loss {loss_sum / count:.4f}"
                    f" | {elapsed / batch:.2f} s per batch",
                    flush=True,
                )
    if count == 0:
        raise ValueError("The data loader produced no images")
    stats = {"loss": loss_sum / count}
    if not training:
        stats.update(dice=dice_sum / count, iou=iou_sum / count)
        if per_image:
            stats.update(per_image_dice=dice_list, per_image_iou=iou_list)
    return stats


def build_scheduler(optimizer, settings):
    """Learning-rate schedule from the config: none (default) or cosine decay over the epochs."""
    name = settings.get("lr_schedule", "none")
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=settings["epochs"], eta_min=settings.get("min_learning_rate", 0.0)
        )
    raise ValueError(f"Unknown lr_schedule '{name}'; expected 'none' or 'cosine'")


def train(config):
    """Train and keep the checkpoint with the lowest validation loss. Returns the history.

    Optional `training` settings (all off by default, so the documented recipe is unchanged):
    `loss`, `lr_schedule`, `early_stopping_patience` (epochs without a lower validation loss),
    `time_limit_minutes` (stop after the epoch that passes it), `mixed_precision` and `log_every`.
    """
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
    scheduler = build_scheduler(optimizer, settings)
    use_amp = bool(settings.get("mixed_precision")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    criterion = build_loss(settings.get("loss", "bce"))
    threshold = settings["threshold"]
    patience = settings.get("early_stopping_patience")
    time_limit = settings.get("time_limit_minutes")
    log_every = settings.get("log_every", 0)

    history, best_loss, since_best = [], float("inf"), 0
    started = time.time()
    for epoch in range(1, settings["epochs"] + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_stats = run_epoch(
            runner, loaders["train"], criterion, device, threshold, optimizer, scaler, log_every
        )
        val_stats = run_epoch(runner, loaders["val"], criterion, device, threshold)
        if scheduler is not None:
            scheduler.step()
        record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "val_dice": val_stats["dice"],
            "val_iou": val_stats["iou"],
            "elapsed_minutes": (time.time() - started) / 60,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{settings['epochs']} | lr {learning_rate:.2e}"
            f" | train loss {record['train_loss']:.4f}"
            f" | val loss {record['val_loss']:.4f} dice {record['val_dice']:.4f}"
            f" iou {record['val_iou']:.4f} | {record['elapsed_minutes']:.1f} min",
            flush=True,
        )
        if record["val_loss"] < best_loss:
            best_loss, since_best = record["val_loss"], 0
            save_checkpoint(output_dir / "best.pt", model, config, split, record)
            print(f"Saved best checkpoint to {output_dir / 'best.pt'}")
        else:
            since_best += 1
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if patience is not None and since_best >= patience:
            print(f"Early stopping: no lower validation loss for {patience} epochs")
            break
        if time_limit is not None and record["elapsed_minutes"] >= time_limit:
            print(f"Stopping: time limit of {time_limit} minutes reached")
            break

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
