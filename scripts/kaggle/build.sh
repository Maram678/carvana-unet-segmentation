#!/bin/sh
# Build a Kaggle kernel folder: build.sh <job> <kernel slug> <out dir> [gpu] [kernel sources]
# The kernel script is common.py followed by <job>.py.
job=$1; slug=$2; out=$3; gpu=${4:-false}; ksrc=${5:-}
here=$(dirname "$0")
mkdir -p "$out"
cat "$here/common.py" "$here/$job.py" > "$out/$job.py"
cat > "$out/kernel-metadata.json" <<META
{
  "id": "maramkhalid67/$slug",
  "title": "$slug",
  "code_file": "$job.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": $gpu,
  "enable_internet": true,
  "dataset_sources": ["ipythonx/carvana-image-masking-png"],
  "kernel_sources": [$ksrc],
  "competition_sources": []
}
META
