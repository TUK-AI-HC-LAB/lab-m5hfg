"""Register a MiniShift dataset with the unmodified R3D-AD train_ae.py runner.

The R3D-AD repository only ships an Anomaly-ShapeNet loader. This adapter
preserves its Dataset interface, normal augmentation, model, loss and training
loop while reading MiniShift txt/gt files. Results must be labelled a port,
not a reproduction of the Simple3D paper's unspecified R3D-AD settings.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch


UPSTREAM = Path("/mnt/c/Users/test/Desktop/Codex/Project/r3d-ad")
sys.path.insert(0, str(UPSTREAM))

from utils import dataset as upstream_data  # noqa: E402
from utils.util import random_rorate  # noqa: E402


def deterministic_ids(path: Path, root: Path, n: int, seed: int = 42):
    digest = hashlib.sha256(str(path.relative_to(root)).encode()).digest()
    return np.random.default_rng(seed ^ int.from_bytes(digest[:8], "little")).choice(
        500000, n, replace=False)


class MiniShiftAD(upstream_data.ShapeNetAD):
    def load(self):
        root = Path(self.path)
        n = self.num_points
        smoke = os.environ.get("MINISHIFT_R3D_SMOKE") == "1"
        center = os.environ.get("MINISHIFT_R3D_CENTER") == "1"
        for category in self.cates:
            base = root / category / self.split
            if self.split == "train":
                paths = sorted((base / "good").glob("*.txt"))
                assert paths
                if smoke:
                    paths = paths[:2]
                normal = []
                for path in paths:
                    xyz = np.loadtxt(path, dtype=np.float32)
                    ids = deterministic_ids(path, root, n)
                    sampled = xyz[ids]
                    if center:
                        sampled = sampled - xyz.mean(axis=0)
                    normal.append(sampled)
                for index in range(self.num_aug):
                    xyz = normal[index % len(normal)] if self.num_aug == len(normal) else random.choice(normal)
                    xyz = random_rorate(xyz.copy())
                    points = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32))
                    self.append(points, category, index, torch.zeros(n), 0)
            else:
                good = sorted((base / "good").glob("*.txt"))
                abnormal = sorted(p for p in base.rglob("*.txt") if "good" not in p.parts)
                paths = good + abnormal
                if smoke:
                    paths = good[:1] + abnormal[:1]
                for index, path in enumerate(paths):
                    xyz = np.loadtxt(path, dtype=np.float32)
                    ids = deterministic_ids(path, root, n)
                    sampled = xyz[ids]
                    if center:
                        sampled = sampled - xyz.mean(axis=0)
                    points = torch.from_numpy(np.ascontiguousarray(sampled, dtype=np.float32))
                    if path in abnormal:
                        rel = list(path.relative_to(root).parts)
                        rel[1] = "gt"
                        mask = (np.loadtxt(root.joinpath(*rel), dtype=np.float32)[ids] > 0.5).astype(np.float32)
                        self.append(points, category, index, torch.from_numpy(mask), 1)
                    else:
                        self.append(points, category, index, torch.zeros(n), 0)
        self.pointclouds.sort(key=lambda data: data["id"])


upstream_data.MiniShiftAD = MiniShiftAD
import evaluation  # noqa: E402
from evaluation import evaluation_metrics as eval_metrics  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402


def _zero_range_safe_scores(scores):
    """A constant upstream score vector becomes all-NaN after min-max scaling."""
    scores = np.asarray(scores)
    if np.isnan(scores).all():
        warnings.warn("R3D-AD produced constant scores; report a tied ranking", stacklevel=2)
        return np.zeros_like(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("R3D-AD produced mixed finite/non-finite anomaly scores")
    return scores


def _roc_auc_safe(labels, scores):
    return roc_auc_score(labels, _zero_range_safe_scores(scores))


def _average_precision_safe(labels, scores):
    return average_precision_score(labels, _zero_range_safe_scores(scores))


# Only guard a zero-range min-max normalization in the unchanged upstream
# evaluator. A tied ranking has AUROC 0.5; mixed NaN scores remain an error.
eval_metrics.roc_auc_score = _roc_auc_safe
eval_metrics.average_precision_score = _average_precision_safe

if os.environ.get("MINISHIFT_R3D_DIAGNOSE") == "1":
    from models.autoencoder import AutoEncoder  # noqa: E402

    _original_decode = AutoEncoder.decode
    _validation_index = 0

    def _diagnostic_decode(self, code, num_points, flexibility=0.0, ret_traj=False):
        global _validation_index
        output = _original_decode(self, code, num_points, flexibility, ret_traj)
        if not self.training and isinstance(output, torch.Tensor):
            index = _validation_index
            _validation_index += code.shape[0]
            if not torch.isfinite(output).all():
                finite_code = code[torch.isfinite(code)]
                code_range = (float(finite_code.min()), float(finite_code.max())) if finite_code.numel() else None
                raise RuntimeError(
                    f"R3D-AD first invalid decode: validation index={index}, "
                    f"code_finite={bool(torch.isfinite(code).all())}, code_range={code_range}, "
                    f"bad_output={int((~torch.isfinite(output)).sum().item())}"
                )
        return output

    AutoEncoder.decode = _diagnostic_decode

_original_roc_ap = evaluation.ROC_AP


def _roc_ap_compat(*args, **kwargs):
    # Upstream train_ae.py calls .item() on every metric, but its evaluation
    # returns Python floats with current sklearn. Wrap scalars without changing
    # their values or editing the upstream source.
    for name, value in zip(("reference", "reconstruction", "label", "mask"), args):
        if not torch.isfinite(value).all():
            count = int((~torch.isfinite(value)).sum().item())
            raise RuntimeError(f"R3D-AD validation {name} has {count} non-finite values")
    metrics = _original_roc_ap(*args, **kwargs)
    return {key: np.asarray(value) for key, value in metrics.items()}


evaluation.ROC_AP = _roc_ap_compat
import train_ae  # noqa: E402,F401  The upstream script parses CLI args and runs unchanged.
