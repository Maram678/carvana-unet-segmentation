"""Documented configuration on CPU: configs/default.yaml, two epochs."""
# ruff: noqa: F821  (setup, sh, CODE, WORK and run_recipe come from common.py, see build.sh)

info = setup()
info["device"] = "cpu"
out, best = run_recipe("configs/default.yaml", "baseline", info)
keep_checkpoint(out, "baseline")
