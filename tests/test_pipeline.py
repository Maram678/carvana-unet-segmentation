"""Tests run on small synthetic images written to a temporary folder, so no download is needed."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from carvana_unet.data import (
    CarvanaDataset,
    augment_pair,
    build_dataloaders,
    car_id,
    check_split,
    pair_images_and_masks,
    split_by_car,
)
from carvana_unet.evaluate import evaluate
from carvana_unet.metrics import (
    DiceBCELoss,
    build_loss,
    dice_per_image,
    iou_per_image,
    logits_to_mask,
)
from carvana_unet.model import UNet
from carvana_unet.predict import Predictor
from carvana_unet.train import train
from carvana_unet.utils import load_checkpoint, load_config
from carvana_unet.visualize import save_examples

NUM_CARS, NUM_VIEWS = 8, 4
WIDTH, HEIGHT = 48, 40


def write_dataset(root, mask_suffix="", mask_extension=".png"):
    """Write bright rectangles ("cars") on dark noise, with matching masks. Returns data config."""
    rng = np.random.default_rng(0)
    image_dir, mask_dir = root / "train_images", root / "train_masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for car in range(NUM_CARS):
        for view in range(1, NUM_VIEWS + 1):
            top, left = rng.integers(2, 12, size=2)
            height, width = rng.integers(14, 24, size=2)
            mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            mask[top : top + height, left : left + width] = 255
            pixels = rng.integers(0, 50, (HEIGHT, WIDTH, 3), dtype=np.uint8)
            pixels[mask > 0] += 180
            stem = f"car{car:02d}abc_{view:02d}"
            Image.fromarray(pixels).save(image_dir / f"{stem}.jpg")
            Image.fromarray(mask).save(mask_dir / f"{stem}{mask_suffix}{mask_extension}")
    return {
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir),
        "image_glob": "*.jpg",
        "mask_glob": f"*{mask_extension}",
        "mask_suffix": mask_suffix,
        "image_size": 32,
        "batch_size": 4,
        "num_workers": 0,
        "val_fraction": 0.25,
        "test_fraction": 0.25,
    }


def make_config(data_cfg, output_dir, epochs=1):
    return {
        "seed": 42,
        "data": data_cfg,
        "model": {"in_channels": 3, "num_classes": 1, "base_channels": 4},
        "training": {
            "epochs": epochs,
            "learning_rate": 0.003,
            "threshold": 0.5,
            "output_dir": str(output_dir),
        },
    }


@pytest.fixture
def data_cfg(tmp_path):
    return write_dataset(tmp_path / "data")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train a tiny U-Net until it segments the rectangles. Returns (history, config, folder)."""
    root = tmp_path_factory.mktemp("run")
    config = make_config(write_dataset(root / "data"), root / "out", epochs=30)
    return train(config), config, root / "out"


def test_model_output_matches_input_size():
    model = UNet(in_channels=3, num_classes=1, base_channels=4)
    assert model(torch.randn(2, 3, 64, 48)).shape == (2, 1, 64, 48)


def test_model_default_widths_and_layer_names():
    model = UNet()
    assert model.down_conv1.conv.conv_op[0].out_channels == 64
    assert model.bottle_neck.conv_op[0].out_channels == 1024
    assert model.out.in_channels == 64
    # The notebook's saved state dict uses these names, so they must not drift.
    keys = set(model.state_dict())
    assert {"down_conv1.conv.conv_op.0.weight", "bottle_neck.conv_op.2.bias"} <= keys
    assert {"up_conv4.up.weight", "up_conv4.conv.conv_op.0.weight", "out.weight"} <= keys


def test_model_rejects_size_not_divisible_by_16():
    with pytest.raises(ValueError, match="multiples of 16"):
        UNet(base_channels=4)(torch.randn(1, 3, 40, 48))


def test_pairs_match_by_stem(data_cfg):
    pairs = pair_images_and_masks(data_cfg)
    assert len(pairs) == NUM_CARS * NUM_VIEWS
    assert [pair.stem for pair in pairs] == sorted(pair.stem for pair in pairs)
    assert all(pair.image.stem == pair.mask.stem == pair.stem for pair in pairs)


def test_pairs_handle_competition_mask_names(tmp_path):
    cfg = write_dataset(tmp_path / "data", mask_suffix="_mask", mask_extension=".gif")
    pairs = pair_images_and_masks(cfg)
    assert len(pairs) == NUM_CARS * NUM_VIEWS
    assert all(pair.mask.name == f"{pair.stem}_mask.gif" for pair in pairs)
    _, mask = CarvanaDataset(pairs, 32)[0]
    assert set(mask.unique().tolist()) == {0.0, 1.0}


def test_missing_mask_is_an_error(data_cfg, tmp_path):
    (tmp_path / "data" / "train_masks" / "car03abc_02.png").unlink()
    with pytest.raises(ValueError, match=r"1 image\(s\) without a mask \['car03abc_02'\]"):
        pair_images_and_masks(data_cfg)


def test_extra_mask_is_an_error(data_cfg, tmp_path):
    (tmp_path / "data" / "train_images" / "car05abc_01.jpg").unlink()
    with pytest.raises(ValueError, match=r"1 mask\(s\) without an image \['car05abc_01'\]"):
        pair_images_and_masks(data_cfg)


def test_missing_data_folder_is_an_error(data_cfg, tmp_path):
    data_cfg["image_dir"] = str(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="Folder not found"):
        pair_images_and_masks(data_cfg)


def test_split_keeps_every_car_in_one_subset():
    stems = [f"{car:012x}_{view:02d}" for car in range(40) for view in range(1, 17)]
    split = split_by_car(stems, val_fraction=0.1, test_fraction=0.1, seed=42)

    cars = {name: {car_id(stem) for stem in part} for name, part in split.items()}
    assert not cars["train"] & cars["val"]
    assert not cars["train"] & cars["test"]
    assert not cars["val"] & cars["test"]
    assert {name: len(found) for name, found in cars.items()} == {"train": 32, "val": 4, "test": 4}
    assert sorted(split["train"] + split["val"] + split["test"]) == sorted(stems)
    assert all(len(part) == 16 * len(cars[name]) for name, part in split.items())
    check_split(split)

    assert split == split_by_car(stems[::-1], 0.1, 0.1, seed=42)
    assert split != split_by_car(stems, 0.1, 0.1, seed=7)


def test_check_split_catches_a_shared_car():
    split = {"train": ["aaa_01", "bbb_01"], "val": ["aaa_02"], "test": ["ccc_01"]}
    with pytest.raises(ValueError, match="Car aaa is in both the train and val subsets"):
        check_split(split)


def test_split_needs_three_cars():
    with pytest.raises(ValueError, match="at least one each"):
        split_by_car(["aaa_01", "aaa_02", "bbb_01"], 0.1, 0.1, seed=0)


def test_dataset_returns_binary_masks(data_cfg):
    image, mask = CarvanaDataset(pair_images_and_masks(data_cfg), 32)[0]
    assert image.shape == (3, 32, 32)
    assert mask.shape == (1, 32, 32)
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert set(mask.unique().tolist()) == {0.0, 1.0}


def test_loaders_follow_a_saved_split(data_cfg):
    loaders, split = build_dataloaders(data_cfg, seed=42)
    assert {name: len(loader.dataset) for name, loader in loaders.items()} == {
        "train": 16,
        "val": 8,
        "test": 8,
    }
    reloaded, same = build_dataloaders(data_cfg, seed=0, split=split)
    assert same == split
    assert [pair.stem for pair in reloaded["test"].dataset.pairs] == split["test"]

    split["test"].append("car99abc_01")
    with pytest.raises(ValueError, match="not in the dataset folders"):
        build_dataloaders(data_cfg, seed=0, split=split)


def test_dice_and_iou_on_known_masks():
    target = torch.zeros(4, 1, 4, 4)
    prediction = torch.zeros(4, 1, 4, 4)
    target[0, 0, :2] = 1  # image 0: identical masks
    prediction[0, 0, :2] = 1
    target[1, 0, 0] = 1  # image 1: 4 px each, 2 px shared
    prediction[1, 0, 0, :2] = 1
    prediction[1, 0, 1, :2] = 1
    target[2, 0, 0] = 1  # image 2: no overlap
    prediction[2, 0, 3] = 1
    # image 3: both empty, defined as a perfect match

    dice = dice_per_image(prediction, target).tolist()
    iou = iou_per_image(prediction, target).tolist()
    assert dice == pytest.approx([1.0, 0.5, 0.0, 1.0], abs=1e-6)
    assert iou == pytest.approx([1.0, 1 / 3, 0.0, 1.0], abs=1e-6)


def test_metrics_are_per_image_not_pooled_over_the_batch():
    target = torch.zeros(2, 1, 10, 10)
    prediction = torch.zeros(2, 1, 10, 10)
    target[0] = 1  # a large mask predicted perfectly
    prediction[0] = 1
    target[1, 0, 0, 0] = 1  # a one-pixel mask missed entirely
    scores = dice_per_image(prediction, target)
    assert scores.mean().item() == pytest.approx(0.5)  # pooling the pixels would give 0.995


def test_logits_to_mask_thresholds_probabilities():
    logits = torch.tensor([[-2.0, -0.1, 0.1, 2.0]])
    assert logits_to_mask(logits).tolist() == [[False, False, True, True]]
    assert logits_to_mask(logits, threshold=0.8).tolist() == [[False, False, False, True]]


def test_training_writes_checkpoint_history_and_split(trained):
    history, config, output_dir = trained
    assert len(history) == config["training"]["epochs"]
    assert all(np.isfinite(record["train_loss"]) for record in history)
    assert all(0.0 <= record["val_dice"] <= 1.0 for record in history)
    assert all(0.0 <= record["val_iou"] <= record["val_dice"] for record in history)
    assert json.loads((output_dir / "history.json").read_text(encoding="utf-8")) == history

    model, saved_config, split = load_checkpoint(output_dir / "best.pt", torch.device("cpu"))
    assert saved_config == config
    assert not model.training
    assert split == json.loads((output_dir / "split.json").read_text(encoding="utf-8"))
    check_split(split)
    assert {name: len(part) for name, part in split.items()} == {"train": 16, "val": 8, "test": 8}


def test_best_checkpoint_has_the_lowest_validation_loss(trained):
    history, _, output_dir = trained
    checkpoint = torch.load(output_dir / "best.pt", weights_only=True)
    best = min(history, key=lambda record: record["val_loss"])
    assert checkpoint["metrics"]["epoch"] == best["epoch"]
    # The stored weights reproduce the validation scores logged for that epoch.
    report = evaluate(output_dir / "best.pt", split_name="val")
    assert report["loss"] == pytest.approx(best["val_loss"], rel=1e-4)
    assert report["dice"] == pytest.approx(best["val_dice"], rel=1e-4)


def test_evaluate_uses_the_held_out_test_cars(trained):
    _, _, output_dir = trained
    report = evaluate(output_dir / "best.pt")
    assert report["split"] == "test"
    assert report["num_images"] == 8
    assert 0.0 <= report["iou"] <= report["dice"] <= 1.0
    # The rectangles are easy, so a pipeline that pairs, trains and scores correctly gets far
    # above this on cars it never saw (about 0.98 here); a shifted pairing would not.
    assert report["dice"] > 0.7


def test_missing_checkpoint_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        evaluate(tmp_path / "best.pt")


def test_predict_returns_a_mask_at_the_input_size(trained):
    _, _, output_dir = trained
    image_path = next(iter(sorted((output_dir.parent / "data" / "train_images").glob("*.jpg"))))
    with Image.open(image_path) as image:
        mask = Predictor(output_dir / "best.pt").predict(image)
    assert mask.mode == "L"
    assert mask.size == (WIDTH, HEIGHT)
    assert set(np.unique(np.asarray(mask)).tolist()) <= {0, 255}


def test_visualize_saves_a_figure_from_the_checkpoint(trained):
    _, _, output_dir = trained
    figure_path = output_dir / "figures" / "examples.png"
    shown = save_examples(output_dir / "best.pt", figure_path, num_examples=3)
    assert figure_path.stat().st_size > 0
    assert len(shown) == 3
    _, _, split = load_checkpoint(output_dir / "best.pt", torch.device("cpu"))
    assert all(example["stem"] in split["test"] for example in shown)


def test_augmentation_moves_image_and_mask_together():
    torch.manual_seed(0)
    mask = torch.zeros(1, 32, 32)
    mask[:, 8:24, 2:12] = 1  # a block on the left
    image = mask.repeat(3, 1, 1)
    for _ in range(20):
        new_image, new_mask = augment_pair(image, mask, hflip_prob=0.5, scale_range=(0.9, 1.1))
        assert new_image.shape == image.shape and new_mask.shape == mask.shape
        assert set(new_mask.unique().tolist()) <= {0.0, 1.0}
        # The image is a copy of the mask, so both must still line up after the transform.
        mismatch = ((new_image[0] > 0.5) != (new_mask[0] > 0.5)).float().mean()
        assert mismatch < 0.02
    flipped_image, flipped_mask = augment_pair(image, mask, hflip_prob=1.0)
    assert torch.equal(flipped_mask, mask.flip(-1))
    assert torch.equal(flipped_image, image.flip(-1))


def test_augmentation_only_applies_to_training_loader(data_cfg):
    data_cfg["augment"] = {"hflip_prob": 1.0}
    loaders, _ = build_dataloaders(data_cfg, seed=42)
    assert loaders["train"].dataset.augment == {"hflip_prob": 1.0}
    assert loaders["val"].dataset.augment == {}
    assert loaders["test"].dataset.augment == {}


def test_dice_bce_loss_is_lower_for_better_predictions():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1
    good = (target * 2 - 1) * 6
    assert DiceBCELoss()(good, target) < DiceBCELoss()(-good, target)
    assert DiceBCELoss()(good, target) < 0.05
    assert isinstance(build_loss("bce"), torch.nn.BCEWithLogitsLoss)
    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss("focal")


def test_improved_recipe_options_run_and_stop_early(tmp_path):
    config = make_config(write_dataset(tmp_path / "data"), tmp_path / "out", epochs=6)
    config["data"]["augment"] = {"hflip_prob": 0.5, "scale_range": [0.9, 1.1]}
    config["training"].update(
        loss="dice_bce", lr_schedule="cosine", early_stopping_patience=1, learning_rate=0.0
    )
    history = train(config)
    # With a learning rate of 0 the validation loss never improves after epoch 1.
    assert len(history) == 2
    assert all(record["learning_rate"] == 0.0 for record in history)
    report = evaluate(tmp_path / "out" / "best.pt", split_name="val")
    assert report["loss"] == pytest.approx(history[0]["val_loss"], rel=1e-4)


def test_cosine_schedule_lowers_the_learning_rate(tmp_path):
    config = make_config(write_dataset(tmp_path / "data"), tmp_path / "out", epochs=3)
    config["training"]["lr_schedule"] = "cosine"
    history = train(config)
    rates = [record["learning_rate"] for record in history]
    assert rates[0] == pytest.approx(0.003)
    assert rates[0] > rates[1] > rates[2] > 0


def test_evaluate_reports_every_test_image(trained):
    _, _, output_dir = trained
    report = evaluate(output_dir / "best.pt")
    _, _, split = load_checkpoint(output_dir / "best.pt", torch.device("cpu"))
    assert [row["stem"] for row in report["per_image"]] == split["test"]
    mean_dice = sum(row["dice"] for row in report["per_image"]) / len(report["per_image"])
    assert mean_dice == pytest.approx(report["dice"], rel=1e-6)


def test_visualize_masks_only(trained):
    _, _, output_dir = trained
    figure_path = output_dir / "figures" / "masks.png"
    shown = save_examples(output_dir / "best.pt", figure_path, num_examples=2, masks_only=True)
    assert figure_path.stat().st_size > 0
    assert len(shown) == 2
    # No panel may show the photo itself.
    for example in shown:
        assert not any(title.startswith("Image") for title in example["titles"])
        assert example["titles"][2].startswith("Difference")
    with_photo = save_examples(output_dir / "best.pt", figure_path, num_examples=1)
    assert with_photo[0]["titles"][0].startswith("Image")


@pytest.mark.parametrize("name", ["improved.yaml", "improved_dice_bce.yaml"])
def test_improved_configs_keep_model_and_split(name):
    configs = Path(__file__).resolve().parent.parent / "configs"
    default = load_config(configs / "default.yaml")
    improved = load_config(configs / name)
    assert improved["model"] == default["model"]
    assert improved["seed"] == default["seed"]
    for key in ("image_dir", "mask_dir", "image_size", "val_fraction", "test_fraction"):
        assert improved["data"][key] == default["data"][key]
    assert improved["training"]["threshold"] == default["training"]["threshold"]
