"""Pairing images with masks, splitting by car and turning files into tensors."""

import random
from pathlib import Path
from typing import NamedTuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

SPLIT_NAMES = ("train", "val", "test")


class Pair(NamedTuple):
    """One image and its mask, identified by the image file stem (`<car id>_<view>`)."""

    stem: str
    image: Path
    mask: Path


def _index_by_stem(folder, pattern, suffix=""):
    """Map file stem (without the optional suffix) to path for every match in a folder."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}. See 'Dataset' in README.md.")
    files = {}
    for path in folder.glob(pattern):
        stem = path.stem
        if suffix:
            if not stem.endswith(suffix):
                raise ValueError(
                    f"Expected '{path.name}' to end with '{suffix}' before its extension"
                )
            stem = stem[: -len(suffix)]
        files[stem] = path
    return files


def pair_images_and_masks(data_cfg):
    """Match every image to the mask with the same file stem. Returns pairs sorted by stem.

    Raises ValueError when any image has no mask or any mask has no image, because training on
    a shifted pairing would silently teach the model wrong masks.
    """
    images = _index_by_stem(data_cfg["image_dir"], data_cfg["image_glob"])
    masks = _index_by_stem(
        data_cfg["mask_dir"], data_cfg["mask_glob"], data_cfg.get("mask_suffix", "")
    )
    if not images:
        raise ValueError(f"No files matching '{data_cfg['image_glob']}' in {data_cfg['image_dir']}")
    without_mask = sorted(images.keys() - masks.keys())
    without_image = sorted(masks.keys() - images.keys())
    if without_mask or without_image:
        raise ValueError(
            "Images and masks do not pair up by file name: "
            f"{len(without_mask)} image(s) without a mask {without_mask[:3]}, "
            f"{len(without_image)} mask(s) without an image {without_image[:3]}"
        )
    return [Pair(stem, images[stem], masks[stem]) for stem in sorted(images)]


def car_id(stem):
    """Return the car ID from a `<car id>_<view>` file stem."""
    car, _, view = stem.rpartition("_")
    if not car or not view:
        raise ValueError(f"Cannot read a car ID from '{stem}'; expected '<car id>_<view>'")
    return car


def split_by_car(stems, val_fraction, test_fraction, seed):
    """Assign whole cars to train, validation and test. Returns {split name: sorted stems}.

    Every car is photographed from several angles, so splitting by image would put near-identical
    views of the same car on both sides of the split.
    """
    cars = sorted({car_id(stem) for stem in stems})
    n_val = max(1, round(len(cars) * val_fraction))
    n_test = max(1, round(len(cars) * test_fraction))
    if len(cars) - n_val - n_test < 1:
        raise ValueError(
            f"Found {len(cars)} car(s); at least one each is needed for train, val and test"
        )
    random.Random(seed).shuffle(cars)
    held_out = {car: "val" for car in cars[:n_val]}
    held_out.update({car: "test" for car in cars[n_val : n_val + n_test]})

    split = {name: [] for name in SPLIT_NAMES}
    for stem in sorted(stems):
        split[held_out.get(car_id(stem), "train")].append(stem)
    return split


def check_split(split):
    """Raise ValueError if any car appears in more than one subset."""
    owner = {}
    for name in SPLIT_NAMES:
        for stem in split[name]:
            car = car_id(stem)
            if owner.setdefault(car, name) != name:
                raise ValueError(f"Car {car} is in both the {owner[car]} and {name} subsets")


def image_to_tensor(image, image_size):
    """Resize an image with bilinear interpolation and scale it to [0, 1], shape [3, S, S]."""
    image = image.convert("RGB")
    return TF.to_tensor(TF.resize(image, [image_size, image_size], InterpolationMode.BILINEAR))


def mask_to_tensor(mask, image_size):
    """Resize a mask and binarise it to {0, 1}, shape [1, S, S].

    Nearest-neighbour interpolation keeps the mask binary; bilinear would blend the edges into
    grey values that are neither class.
    """
    mask = mask.convert("L")
    mask = TF.resize(mask, [image_size, image_size], InterpolationMode.NEAREST)
    return (TF.to_tensor(mask) > 0).float()


def augment_pair(image, mask, hflip_prob=0.0, scale_range=None):
    """Apply the same random horizontal flip and zoom to an image tensor and its mask tensor.

    The zoom keeps the image size: a scale above 1 crops the centre, below 1 adds a black border
    that the mask labels as background. The mask uses nearest-neighbour interpolation so it stays
    binary. Random numbers come from torch, which the data loader seeds in every worker.
    """
    if hflip_prob and torch.rand(1).item() < hflip_prob:
        image, mask = TF.hflip(image), TF.hflip(mask)
    if scale_range:
        low, high = scale_range
        scale = low + (high - low) * torch.rand(1).item()
        image = TF.affine(
            image, angle=0.0, translate=[0, 0], scale=scale, shear=[0.0],
            interpolation=InterpolationMode.BILINEAR,
        )
        mask = TF.affine(
            mask, angle=0.0, translate=[0, 0], scale=scale, shear=[0.0],
            interpolation=InterpolationMode.NEAREST,
        )
    return image, mask


class CarvanaDataset(Dataset):
    """Image and binary mask tensors for a list of pairs.

    `augment` is an optional dict with `hflip_prob` and `scale_range`; it is only used for the
    training subset.
    """

    def __init__(self, pairs, image_size, augment=None):
        self.pairs = list(pairs)
        self.image_size = image_size
        self.augment = augment or {}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        with Image.open(pair.image) as image, Image.open(pair.mask) as mask:
            image = image_to_tensor(image, self.image_size)
            mask = mask_to_tensor(mask, self.image_size)
        if self.augment:
            image, mask = augment_pair(
                image, mask, self.augment.get("hflip_prob", 0.0), self.augment.get("scale_range")
            )
        return image, mask


def build_dataloaders(data_cfg, seed, split=None):
    """Create train, val and test loaders. Returns (loaders, split).

    Pass the split stored in a checkpoint to evaluate on exactly the images held out at training
    time; without one, a new split by car is drawn from the seed. Augmentation, when the config
    has an `augment` section, is applied to the training subset only.
    """
    pairs = {pair.stem: pair for pair in pair_images_and_masks(data_cfg)}
    if split is None:
        split = split_by_car(list(pairs), data_cfg["val_fraction"], data_cfg["test_fraction"], seed)
    check_split(split)
    missing = [stem for name in SPLIT_NAMES for stem in split[name] if stem not in pairs]
    if missing:
        raise ValueError(
            f"{len(missing)} file(s) listed in the saved split are not in the dataset folders, "
            f"for example {missing[:3]}"
        )

    loaders = {}
    for name in SPLIT_NAMES:
        is_train = name == "train"
        loaders[name] = DataLoader(
            CarvanaDataset(
                [pairs[stem] for stem in split[name]],
                data_cfg["image_size"],
                augment=data_cfg.get("augment") if is_train else None,
            ),
            batch_size=data_cfg["batch_size"],
            shuffle=is_train,
            num_workers=data_cfg["num_workers"],
            generator=torch.Generator().manual_seed(seed) if is_train else None,
        )
    return loaders, split
