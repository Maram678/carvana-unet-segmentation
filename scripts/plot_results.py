"""Draw the README charts from the result files in results/.

python scripts/plot_results.py   (needs matplotlib only; writes PNG files to assets/)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
RUNS = {
    "baseline": ("Documented config (2 epochs)", "#4c72b0"),
    "improved": ("Improved, BCE loss", "#dd8452"),
    "improved_dice_bce": ("Improved, Dice + BCE loss", "#55a868"),
    "improved_cpu": ("Improved, 3 epochs on CPU", "#c44e52"),
}


def load(run, name):
    path = RESULTS / run / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def training_curves():
    histories = {run: load(run, "history.json") for run in RUNS}
    histories = {run: h for run, h in histories.items() if h}
    figure, (loss_axis, dice_axis) = plt.subplots(1, 2, figsize=(11, 4.2))
    for run, history in histories.items():
        label, color = RUNS[run]
        epochs = [row["epoch"] for row in history]
        style = {"color": color, "marker": "o", "markersize": 3}
        if run != "improved_dice_bce":  # its loss is on a different scale
            loss_axis.plot(epochs, [r["train_loss"] for r in history], "--", **style,
                           label=f"{label}: train")
            loss_axis.plot(epochs, [r["val_loss"] for r in history], "-", **style,
                           label=f"{label}: validation")
        dice_axis.plot(epochs, [r["val_dice"] for r in history], "-", **style, label=label)
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Binary cross-entropy per image")
    loss_axis.set_yscale("log")
    loss_axis.set_title("Loss (runs trained with BCE)")
    loss_axis.legend(fontsize=8)
    dice_axis.set_xlabel("Epoch")
    dice_axis.set_ylabel("Validation Dice (mean over images)")
    dice_axis.set_title("Validation Dice")
    dice_axis.legend(fontsize=8, loc="lower right")
    for axis in (loss_axis, dice_axis):
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(ASSETS / "training_curves.png", dpi=110)
    plt.close(figure)


def dice_histogram():
    figure, axis = plt.subplots(figsize=(8, 4))
    bins = [0.80 + 0.005 * i for i in range(41)]
    lowest = 1.0
    for run, (label, color) in RUNS.items():
        metrics = load(run, "test_metrics.json")
        if not metrics:
            continue
        scores = [row["dice"] for row in metrics["per_image"]]
        lowest = min(lowest, min(scores))
        axis.hist(
            [max(score, bins[0]) for score in scores], bins=bins, alpha=0.55, color=color,
            label=f"{label}: mean {metrics['dice']:.4f}",
        )
    axis.set_xlabel(f"Dice per test image (values below {bins[0]:.2f} counted in the first bin;"
                    f" lowest {lowest:.3f})")
    axis.set_ylabel("Number of test images")
    axis.set_title("Per-image Dice on the 512 held-out test images")
    axis.legend(fontsize=8, loc="upper left")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(ASSETS / "test_dice_histogram.png", dpi=110)
    plt.close(figure)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    training_curves()
    dice_histogram()
    print("Saved charts to", ASSETS)
