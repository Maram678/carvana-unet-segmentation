"""Plot example predictions: python -m carvana_unet.visualize --checkpoint outputs/best.pt"""

import argparse
from pathlib import Path

import torch
from matplotlib.figure import Figure

from carvana_unet.data import build_dataloaders
from carvana_unet.metrics import dice_per_image, iou_per_image, logits_to_mask
from carvana_unet.utils import get_device, load_checkpoint, override_data_dirs


def save_examples(
    checkpoint_path, output_path, split_name="test", num_examples=5, image_dir=None, mask_dir=None
):
    """Save a figure of image, ground truth and prediction rows for a few held-out images.

    The model is loaded from the saved best checkpoint, so the figure shows the same weights that
    `evaluate` scores. Returns the stem, Dice and IoU of every image shown.
    """
    device = get_device()
    model, config, split = load_checkpoint(checkpoint_path, device)
    override_data_dirs(config, image_dir, mask_dir)
    loaders, _ = build_dataloaders(config["data"], config["seed"], split)
    dataset = loaders[split_name].dataset
    # Files are sorted by car, so spread the picks out to show different cars.
    count = min(num_examples, len(dataset))
    indices = torch.linspace(0, len(dataset) - 1, count).round().long().tolist()

    figure = Figure(figsize=(12, 4 * count))
    axes = figure.subplots(count, 3, squeeze=False)
    shown = []
    for row, index in zip(axes, indices):
        image, mask = dataset[index]
        with torch.no_grad():
            logits = model(image.unsqueeze(0).to(device))
        prediction = logits_to_mask(logits, config["training"]["threshold"]).cpu()
        dice = dice_per_image(prediction, mask.unsqueeze(0)).item()
        iou = iou_per_image(prediction, mask.unsqueeze(0)).item()
        stem = dataset.pairs[index].stem
        shown.append({"stem": stem, "dice": dice, "iou": iou})

        row[0].imshow(image.permute(1, 2, 0).numpy())
        row[0].set_title(f"Image {stem}")
        row[1].imshow(mask[0].numpy(), cmap="gray")
        row[1].set_title("Ground truth mask")
        row[2].imshow(prediction[0, 0].numpy(), cmap="gray")
        row[2].set_title(f"Prediction\nDice: {dice:.3f} | IoU: {iou:.3f}")
        for axis in row:
            axis.axis("off")

    figure.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=100)
    return shown


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-examples", type=int, default=5)
    parser.add_argument("--image-dir", help="Override the image folder stored in the checkpoint")
    parser.add_argument("--mask-dir", help="Override the mask folder stored in the checkpoint")
    parser.add_argument("--output", default="outputs/examples.png")
    args = parser.parse_args()
    examples = save_examples(
        args.checkpoint, args.output, args.split, args.num_examples, args.image_dir, args.mask_dir
    )
    for example in examples:
        print(f"{example['stem']}: Dice {example['dice']:.3f} | IoU {example['iou']:.3f}")
    print(f"Saved figure to {args.output}")
