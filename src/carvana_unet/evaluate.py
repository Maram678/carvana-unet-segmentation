"""Evaluate on held-out test cars: python -m carvana_unet.evaluate --checkpoint outputs/best.pt"""

import argparse
import json
from pathlib import Path

from carvana_unet.data import build_dataloaders
from carvana_unet.metrics import build_loss
from carvana_unet.train import run_epoch
from carvana_unet.utils import get_device, load_checkpoint, override_data_dirs


def evaluate(checkpoint_path, split_name="test", image_dir=None, mask_dir=None):
    """Return loss, Dice and IoU on one subset of the split stored in the checkpoint.

    The loss is the one the model was trained with. `per_image` lists the file stem, Dice and IoU
    of every image in the subset.
    """
    device = get_device()
    model, config, split = load_checkpoint(checkpoint_path, device)
    override_data_dirs(config, image_dir, mask_dir)
    loaders, _ = build_dataloaders(config["data"], config["seed"], split)
    criterion = build_loss(config["training"].get("loss", "bce"))
    stats = run_epoch(
        model,
        loaders[split_name],
        criterion,
        device,
        config["training"]["threshold"],
        per_image=True,
    )
    stems = [pair.stem for pair in loaders[split_name].dataset.pairs]
    per_image = [
        {"stem": stem, "dice": dice, "iou": iou}
        for stem, dice, iou in zip(stems, stats.pop("per_image_dice"), stats.pop("per_image_iou"))
    ]
    report = {"split": split_name, "num_images": len(split[split_name]), **stats}
    report["per_image"] = per_image
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--image-dir", help="Override the image folder stored in the checkpoint")
    parser.add_argument("--mask-dir", help="Override the mask folder stored in the checkpoint")
    parser.add_argument("--output", help="Default: <split>_metrics.json beside the checkpoint")
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.split, args.image_dir, args.mask_dir)
    default_output = Path(args.checkpoint).parent / f"{args.split}_metrics.json"
    output = Path(args.output) if args.output else default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['split']} images: {report['num_images']}")
    print(f"Loss: {report['loss']:.4f}")
    print(f"Dice: {report['dice']:.4f}")
    print(f"IoU:  {report['iou']:.4f}")
    print(f"Saved metrics to {output}")
