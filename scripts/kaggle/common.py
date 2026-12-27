"""Shared setup for the Kaggle runs: clone the branch, install, link the data, record hardware."""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/Maram678/carvana-unet-segmentation"
BRANCH = "results-update"
WORK = Path("/kaggle/working")
CODE = Path("/kaggle/tmp/code")


def sh(command, check=True):
    print(f"$ {command}", flush=True)
    started = time.time()
    result = subprocess.run(
        f"set -o pipefail; {command}",
        shell=True,
        executable="/bin/bash",
        cwd=CODE if CODE.exists() else None,
        check=False,
    )
    print(f"[exit {result.returncode}, {time.time() - started:.0f} s]", flush=True)
    if check and result.returncode != 0:
        raise SystemExit(f"Command failed: {command}")
    return result.returncode


def setup():
    """Clone, install, link the dataset to data/carvana and return a hardware record."""
    CODE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"git clone -q -b {BRANCH} {REPO} {CODE}", shell=True, check=True)
    commit = subprocess.run(
        "git rev-parse HEAD", shell=True, cwd=CODE, capture_output=True, text=True, check=True
    ).stdout.strip()
    print("commit", commit, flush=True)
    sh(f"{sys.executable} -m pip install -q -e '.[dev]'")
    images = next(Path("/kaggle/input").rglob("train_images"))
    masks = images.parent / "train_masks"
    print("images:", images, len(list(images.glob("*.jpg"))), "jpg")
    print("masks:", masks, len(list(masks.glob("*.png"))), "png")
    print("dataset folder:", sorted(p.name for p in images.parent.iterdir()))
    (CODE / "data" / "carvana").mkdir(parents=True, exist_ok=True)
    for link, target in (("train_images", images), ("train_masks", masks)):
        path = CODE / "data" / "carvana" / link
        if not path.exists():
            path.symlink_to(target)
    import torch

    info = {
        "commit": commit,
        "date_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "platform": "Kaggle kernel",
    }
    print(json.dumps(info), flush=True)
    return info


def keep(source, destination):
    """Copy a result file into /kaggle/working."""
    destination = WORK / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((CODE / source).read_bytes())


def run_recipe(config, name, info):
    """Train with a config, evaluate on val and test, draw mask examples and run predict once.

    Everything small goes to /kaggle/working/results/<name>; the checkpoint stays in the clone
    until `keep_checkpoint` copies it.
    """
    import yaml

    out = yaml.safe_load((CODE / config).read_text())["training"]["output_dir"]
    results = f"results/{name}"
    (WORK / results).mkdir(parents=True, exist_ok=True)
    python = sys.executable
    started = time.time()
    sh(f"{python} -m carvana_unet.train --config {config} 2>&1 | tee {WORK / results}/train.log")
    train_minutes = (time.time() - started) / 60
    for split in ("val", "test"):
        sh(
            f"{python} -m carvana_unet.evaluate --checkpoint {out}/best.pt --split {split}"
            f" 2>&1 | tee {WORK / results}/evaluate_{split}.log"
        )
    sh(
        f"{python} -m carvana_unet.visualize --checkpoint {out}/best.pt --masks-only"
        f" --output {WORK / results}/test_mask_examples.png 2>&1 | tee {WORK / results}/visualize.log"
    )
    split = json.loads((CODE / out / "split.json").read_text())
    image = CODE / "data" / "carvana" / "train_images" / f"{split['test'][0]}.jpg"
    sh(
        f"{python} -m carvana_unet.predict {image} --checkpoint {out}/best.pt"
        f" --output /kaggle/tmp/predict_check.png 2>&1 | tee {WORK / results}/predict.log"
    )
    for file in ("history.json", "split.json", "val_metrics.json", "test_metrics.json"):
        keep(f"{out}/{file}", f"{results}/{file}")
    keep(config, f"{results}/config.yaml")
    import torch

    best = torch.load(CODE / out / "best.pt", map_location="cpu", weights_only=True)["metrics"]
    run = {
        **info,
        "command": f"python -m carvana_unet.train --config {config}",
        "evaluate_command": f"python -m carvana_unet.evaluate --checkpoint {out}/best.pt",
        "train_wall_minutes": train_minutes,
        "best_checkpoint_epoch": best["epoch"],
    }
    (WORK / results / "run_info.json").write_text(json.dumps(run, indent=2))
    return out, best


def keep_checkpoint(out, name):
    keep(f"{out}/best.pt", f"checkpoints/{name}_best.pt")
