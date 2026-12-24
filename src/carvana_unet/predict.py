"""Segment one image: python -m carvana_unet.predict car.jpg --checkpoint outputs/best.pt"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from carvana_unet.data import image_to_tensor
from carvana_unet.metrics import logits_to_mask
from carvana_unet.utils import get_device, load_checkpoint


class Predictor:
    """Load a checkpoint once and segment images with it."""

    def __init__(self, checkpoint_path):
        self.device = get_device()
        self.model, config, _ = load_checkpoint(checkpoint_path, self.device)
        self.image_size = config["data"]["image_size"]
        self.threshold = config["training"]["threshold"]

    def predict(self, image):
        """Return the car mask as a PIL image (mode "L", 0 or 255) at the input image's size.

        The model works at its training resolution; the mask is scaled back with nearest-neighbour
        interpolation, so its edges are only as fine as that resolution allows.
        """
        tensor = image_to_tensor(image, self.image_size).unsqueeze(0).to(self.device)
        with torch.no_grad():
            mask = logits_to_mask(self.model(tensor), self.threshold)[0, 0]
        small = Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255)
        return small.resize(image.size, Image.Resampling.NEAREST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--output", help="Where to save the mask (default: <image>_mask.png)")
    args = parser.parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    output = (
        Path(args.output) if args.output else image_path.with_name(image_path.stem + "_mask.png")
    )
    with Image.open(image_path) as car:
        result = Predictor(args.checkpoint).predict(car)
    result.save(output)
    car_share = np.asarray(result).mean() / 255
    print(f"Saved mask to {output} ({car_share:.1%} of pixels labelled as car)")
