"""CPU check: tests, data layout and the time of a few training batches at the default config."""
# ruff: noqa: F821  (setup, sh, CODE, WORK and run_recipe come from common.py, see build.sh)

import json
import os
import sys
import time

info = setup()
sh(f"{sys.executable} -m pytest -q", check=False)
sh(f"{sys.executable} -m ruff check .", check=False)

# The package is installed by setup(), so it can only be imported from here on.
import torch

sys.path.insert(0, str(CODE / "src"))
from carvana_unet.data import build_dataloaders
from carvana_unet.utils import build_model, load_config, set_seed

os.chdir(CODE)
config = load_config("configs/default.yaml")
set_seed(config["seed"])
loaders, split = build_dataloaders(config["data"], config["seed"])
print({name: len(part) for name, part in split.items()})
model = build_model(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
criterion = torch.nn.BCEWithLogitsLoss()
print("threads", torch.get_num_threads())
# Wall time per batch, including waiting for the data loader.
times = []
model.train()
started = time.time()
for batch, (images, masks) in enumerate(loaders["train"], start=1):
    loss = criterion(model(images), masks)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    times.append(time.time() - started)
    started = time.time()
    print(f"train batch {batch}: {times[-1]:.1f} s, loss {loss.item():.4f}", flush=True)
    if batch == 5:
        break
model.eval()
eval_times = []
with torch.no_grad():
    for batch, (images, masks) in enumerate(loaders["val"], start=1):
        started = time.time()
        model(images)
        eval_times.append(time.time() - started)
        if batch == 2:
            break
per_train = sum(times[1:]) / len(times[1:])
per_eval = sum(eval_times) / len(eval_times)
n_train = len(loaders["train"])
n_val = len(loaders["val"])
estimate = 2 * (n_train * per_train + n_val * per_eval) / 3600
result = {**info, "train_batch_seconds": times, "eval_batch_seconds": eval_times,
          "train_batches": n_train, "val_batches": n_val, "estimated_hours_2_epochs": estimate}
print(json.dumps(result, indent=2))
(WORK / "timing.json").write_text(json.dumps(result, indent=2))
