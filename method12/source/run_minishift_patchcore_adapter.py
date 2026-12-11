"""Run the Real3D-AD PatchCore-FPFH implementation on MiniShift.

This is a documented port, not a claimed bitwise reproduction of the Simple3D
paper's PatchCore-FP row: MiniShift's 8k sampling and baseline hyperparameters
are not fully specified there. The upstream PatchCore model, registration,
FPFH, approximate-greedy coreset and anomaly scorer are left unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset


UPSTREAM = Path("/mnt/c/Users/test/Desktop/Codex/Project/Real3D-AD")
sys.path.insert(0, str(UPSTREAM))

import patchcore.common  # noqa: E402
import patchcore.patchcore  # noqa: E402
import patchcore.sampler  # noqa: E402


class MiniShift8K(Dataset):
    def __init__(self, root: Path, category: str, split: str, seed: int,
                 points: int, limit: int | None = None):
        self.root, self.category, self.split = root, category, split
        self.seed, self.points = seed, points
        base = root / category / split
        self.paths = sorted((base / "good").glob("*.txt"))
        if split == "test":
            self.paths += sorted(p for p in base.rglob("*.txt") if "good" not in p.parts)
        if limit is not None:
            if split == "test" and limit >= 2:
                self.paths = self.paths[: limit - 1] + [self.paths[len(list((base / "good").glob("*.txt")))]]
            else:
                self.paths = self.paths[:limit]
        assert self.paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        xyz = np.loadtxt(path, dtype=np.float32)
        assert xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) >= self.points
        digest = hashlib.sha256(str(path.relative_to(self.root)).encode()).digest()
        rng = np.random.default_rng(self.seed ^ int.from_bytes(digest[:8], "little"))
        indices = rng.choice(len(xyz), self.points, replace=False)
        xyz -= xyz.mean(axis=0, keepdims=True)
        sample = np.ascontiguousarray(xyz[indices])
        abnormal = "good" not in path.parts
        if abnormal:
            relative = list(path.relative_to(self.root).parts)
            relative[1] = "gt"
            gt_path = self.root.joinpath(*relative)
            mask = (np.loadtxt(gt_path, dtype=np.float32)[indices] > 0.5).astype(np.int32)
        else:
            mask = np.zeros(self.points, dtype=np.int32)
        return torch.from_numpy(sample), torch.from_numpy(mask), int(abnormal), str(path)


def auc(labels, scores):
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/home/test/data/MiniShift"))
    parser.add_argument("--category", default="capsule")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-size", type=int, default=10000)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    assert not args.out.exists(), "Previous output is preserved"
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train = MiniShift8K(args.data, args.category, "train", args.seed, args.points, args.train_limit)
    test = MiniShift8K(args.data, args.category, "test", args.seed, args.points, args.test_limit)
    train_loader = DataLoader(train, batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=1, shuffle=False, num_workers=0)
    template = train[0][0].numpy()
    scorer = patchcore.patchcore.PatchCore(torch.device("cuda:0"))
    scorer.load(backbone=None, layers_to_extract_from=None, device=torch.device("cuda:0"),
        input_shape=None, pretrain_embed_dimension=1024, target_embed_dimension=1024,
        patchsize=16, anomaly_score_num_nn=5,
        featuresampler=patchcore.sampler.ApproximateGreedyCoresetSampler(0.1, torch.device("cuda:0")),
        nn_method=patchcore.common.FaissNN(False, 4), basic_template=template)
    protocol = dict(method="PatchCore-FPFH Real3D-AD upstream port", category=args.category,
        points=args.points, seed=args.seed, train_count=len(train), test_count=len(test),
        memory_size=args.memory_size, template=str(train.paths[0]),
        sampling="seeded uniform random 8192 points after whole-cloud mean centering",
        registration="upstream Real3D-AD RANSAC", fpfh="upstream Open3D radius 1.0/2.5; 30/100 NN",
        coreset="upstream approximate-greedy, 10 starting points", nn="upstream FaissNN CPU, k=5",
        upstream="https://github.com/M-3LAB/Real3D-AD/tree/9a9cd04d39e32ba83c2d5f89e01c57cba2b663c7",
        caveat="MiniShift 8k sampling and all baseline parameters are not specified by Simple3D paper")
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    started = time.perf_counter()
    scorer.fit_with_limit_size_fpfh(train_loader, args.memory_size)
    fit_s = time.perf_counter() - started
    rows = []
    points_gt, points_score = [], []
    for i, (cloud, mask, label, path) in enumerate(test_loader, 1):
        started = time.perf_counter()
        score, point = scorer.predict_fpfh(cloud)
        infer_s = time.perf_counter() - started
        point = np.asarray(point, dtype=np.float32).reshape(-1)
        mask = mask.numpy().reshape(-1)
        assert len(point) == len(mask) == args.points
        rel = str(Path(path[0]).relative_to(args.data))
        level = next((part for part in Path(rel).parts if part in ("easy", "medium", "hard")), "good")
        rows.append(dict(sample=rel, level=level, label=int(label.item()),
                         image_score=float(score[0]), inference_s=infer_s))
        points_gt.append(mask)
        points_score.append(point)
        print(f"test {i}/{len(test)} {rel} {infer_s:.3f}s", flush=True)
    with (args.out / "per_sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_level = {}
    for level in ("easy", "medium", "hard"):
        subset = [j for j, row in enumerate(rows) if row["level"] in ("good", level)]
        by_level[level] = dict(
            image_auroc=auc([rows[j]["label"] for j in subset],
                            [rows[j]["image_score"] for j in subset]),
            point_auroc=auc(np.concatenate([points_gt[j] for j in subset]),
                            np.concatenate([points_score[j] for j in subset])))
    full = dict(**protocol, fit_s=fit_s,
        image_auroc=auc([r["label"] for r in rows], [r["image_score"] for r in rows]),
        point_auroc=auc(np.concatenate(points_gt), np.concatenate(points_score)),
        mean_inference_ms=1000 * float(np.mean([r["inference_s"] for r in rows])),
        by_level=by_level)
    (args.out / "summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(json.dumps(full, indent=2), flush=True)


if __name__ == "__main__":
    main()
