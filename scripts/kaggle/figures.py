"""Mask-only example figures from the saved checkpoints of earlier runs (CPU, a few minutes).

The baseline and GPU kernels are attached through kernel_sources; their checkpoints appear under
/kaggle/input.
"""
# ruff: noqa: F821  (setup, sh and WORK come from common.py, see build.sh)

info = setup()
(WORK / "figures").mkdir(parents=True, exist_ok=True)
for checkpoint in sorted(Path("/kaggle/input").rglob("*_best.pt")):
    name = checkpoint.stem.removesuffix("_best")
    print("checkpoint", checkpoint, flush=True)
    sh(
        f"{sys.executable} -m carvana_unet.visualize --checkpoint {checkpoint} --masks-only"
        f" --output {WORK}/figures/test_masks_{name}.png 2>&1"
        f" | tee {WORK}/figures/visualize_{name}.log"
    )
(WORK / "figures" / "run_info.json").write_text(json.dumps(info, indent=2))
