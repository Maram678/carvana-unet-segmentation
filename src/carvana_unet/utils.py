"""Configuration, seeding and checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from carvana_unet.model import UNet


def load_config(path):
    """Read a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Use a GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(config):
    """Create the model described by a configuration."""
    return UNet(**config["model"])


def save_checkpoint(path, model, config, split, metrics):
    """Save weights with the config and data split needed to rebuild and evaluate the model."""
    torch.save(
        {"state_dict": model.state_dict(), "config": config, "split": split, "metrics": metrics},
        path,
    )


def load_checkpoint(path, device):
    """Rebuild a model from a checkpoint. Returns (model in eval mode, config, split)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Train first with: python -m carvana_unet.train --config configs/default.yaml"
        )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["config"], checkpoint["split"]


def override_data_dirs(config, image_dir=None, mask_dir=None):
    """Point a stored config at dataset folders that have moved since training."""
    if image_dir:
        config["data"]["image_dir"] = image_dir
    if mask_dir:
        config["data"]["mask_dir"] = mask_dir
    return config
