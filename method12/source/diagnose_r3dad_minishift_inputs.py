"""Inspect the exact sampled MiniShift inputs that triggered R3D-AD NaNs."""

import hashlib
from pathlib import Path

import numpy as np


ROOT = Path("/home/test/data/MiniShift")
FILES = [
    ROOT / "toothbrush/test/good/0.txt",
    ROOT / "toothbrush/test/gradual/easy/100_1_areal.txt",
]

for path in FILES:
    if not path.exists():
        if "good" in path.parts:
            path = sorted((ROOT / "toothbrush/test/good").glob("*.txt"))[0]
        else:
            raise FileNotFoundError(path)
    digest = hashlib.sha256(str(path.relative_to(ROOT)).encode()).digest()
    ids = np.random.default_rng(42 ^ int.from_bytes(digest[:8], "little")).choice(500000, 8192, replace=False)
    full = np.loadtxt(path, dtype=np.float32)
    cloud = full[ids]
    shifted = cloud - cloud.mean(axis=0)
    scaled = shifted / cloud.flatten().std()
    full_centered = cloud - full.mean(axis=0)
    centered_scale = full_centered.flatten().std()
    centered_scaled = (full_centered - full_centered.mean(axis=0)) / centered_scale
    print(path)
    print("finite", np.isfinite(cloud).all(), "axis_std", cloud.std(axis=0).tolist())
    print("global_std", float(cloud.flatten().std()), "scaled_max_abs", float(np.abs(scaled).max()))
    print("scaled_abs_percentiles", np.percentile(np.abs(scaled), [50, 90, 99, 99.9, 100]).tolist())
    print("centered_global_std", float(centered_scale),
          "centered_scaled_max_abs", float(np.abs(centered_scaled).max()))
