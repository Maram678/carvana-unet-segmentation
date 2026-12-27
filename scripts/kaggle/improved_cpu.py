"""Improved training of the same U-Net on CPU: configs/improved_cpu.yaml (about 8 hours)."""
# ruff: noqa: F821  (setup and run_recipe come from common.py, see build.sh)

info = setup()
info["device"] = "cpu"
out, best = run_recipe("configs/improved_cpu.yaml", "improved_cpu", info)
keep_checkpoint(out, "improved_cpu")
