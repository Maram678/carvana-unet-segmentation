"""Improved training of the same U-Net: configs/improved.yaml, then the Dice + BCE variant."""
# ruff: noqa: F821  (setup, sh, CODE, WORK and run_recipe come from common.py, see build.sh)

import shutil

JOB_STARTED = time.time()
subprocess.run("nvidia-smi", shell=True, check=False)
import torch

print("torch.cuda.is_available():", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available; this job must run on a GPU")
info = setup()
sh(f"{sys.executable} -m pytest -q")
info["device"] = "cuda"
info["gpu_name"] = torch.cuda.get_device_name(0)
print("Training on", info["gpus"], flush=True)
runs = {}
runs["improved"] = run_recipe("configs/improved.yaml", "improved", info)
elapsed = (time.time() - JOB_STARTED) / 60
print(f"Elapsed after first run: {elapsed:.0f} min", flush=True)
if elapsed < 60:
    runs["improved_dice_bce"] = run_recipe(
        "configs/improved_dice_bce.yaml", "improved_dice_bce", info
    )
# The checkpoint kept is the one with the higher validation Dice (the two losses differ).
chosen = max(runs, key=lambda name: runs[name][1]["val_dice"])
print("Keeping checkpoint of", chosen, runs[chosen][1], flush=True)
keep_checkpoint(runs[chosen][0], chosen)
shutil.rmtree(CODE, ignore_errors=True)
