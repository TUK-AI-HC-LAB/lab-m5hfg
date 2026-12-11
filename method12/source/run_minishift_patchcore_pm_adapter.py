"""MiniShift 8k port of upstream Real3D-AD PatchCore-PointMAE components.

Uses the original PointMAE backbone, coreset and scorer. The 1024-group
setting is an adaptation from the upstream Real3D 16384-group configuration
because MiniShift's published competing-method input is 8k points.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from run_minishift_patchcore_adapter import MiniShift8K


UPSTREAM = Path("/mnt/c/Users/test/Desktop/Codex/Project/Real3D-AD")
sys.path.insert(0, str(UPSTREAM))

import patchcore.common  # noqa: E402
import patchcore.patchcore  # noqa: E402
import patchcore.sampler  # noqa: E402
from M3DM.models import Model1  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/home/test/data/MiniShift"))
    parser.add_argument("--category", default="capsule")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--groups", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-size", type=int, default=10000)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    args = parser.parse_args()
    assert torch.cuda.is_available() and args.groups <= args.points
    assert not args.out.exists(), "Previous output is preserved"
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train = MiniShift8K(args.data, args.category, "train", args.seed, args.points, args.train_limit)
    test = MiniShift8K(args.data, args.category, "test", args.seed, args.points, args.test_limit)
    train_loader = DataLoader(train, batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=1, shuffle=False, num_workers=0)
    model = patchcore.patchcore.PatchCore(torch.device("cuda:0"))
    model.load(backbone=None, layers_to_extract_from=None, device=torch.device("cuda:0"),
        input_shape=None, pretrain_embed_dimension=1024, target_embed_dimension=1024,
        patchsize=16, anomaly_score_num_nn=5,
        featuresampler=patchcore.sampler.ApproximateGreedyCoresetSampler(0.1, torch.device("cuda:0")),
        nn_method=patchcore.common.FaissNN(False, 4), basic_template=train[0][0].numpy())
    model.deep_feature_extractor = Model1(device="cuda", xyz_backbone_name="Point_MAE",
                                          group_size=128, num_group=args.groups).cuda().eval()
    protocol = dict(method="PatchCore-PointMAE Real3D-AD upstream port", category=args.category,
        points=args.points, groups=args.groups, group_size=128, seed=args.seed,
        train_count=len(train), test_count=len(test), memory_size=args.memory_size,
        checkpoint="/home/test/models/pointmae_pretrain.pth",
        checkpoint_sha256="27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20",
        sampling="same MiniShift8K seeded random indices as FPFH port",
        registration="upstream Real3D-AD RANSAC", coreset="upstream approximate-greedy",
        nn="upstream FaissNN CPU, k=5", interpolation="upstream fill_missing_values k=1",
        upstream="https://github.com/M-3LAB/Real3D-AD/tree/9a9cd04d39e32ba83c2d5f89e01c57cba2b663c7",
        caveat="Group count adjusted for 8k input; not a bitwise Simple3D Table 2 reproduction")
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    started = time.perf_counter()
    model.fit_with_limit_size_pmae(train_loader, args.memory_size)
    fit_s = time.perf_counter() - started
    rows = []
    point_gt, point_score = [], []
    for i, (cloud, mask, label, path) in enumerate(test_loader, 1):
        started = time.perf_counter()
        score, point = model.predict_pmae(cloud)
        infer_s = time.perf_counter() - started
        point = np.asarray(point, dtype=np.float32).reshape(-1)
        mask = mask.numpy().reshape(-1)
        assert len(point) == len(mask) == args.points
        rel = str(Path(path[0]).relative_to(args.data))
        level = next((part for part in Path(rel).parts if part in ("easy", "medium", "hard")), "good")
        rows.append(dict(sample=rel, level=level, label=int(label.item()),
                         image_score=float(score[0]), inference_s=infer_s))
        point_gt.append(mask)
        point_score.append(point)
        print(f"test {i}/{len(test)} {rel} {infer_s:.3f}s", flush=True)
    with (args.out / "per_sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_level = {}
    for level in ("easy", "medium", "hard"):
        subset = [j for j, row in enumerate(rows) if row["level"] in ("good", level)]
        by_level[level] = dict(
            image_auroc=float(roc_auc_score([rows[j]["label"] for j in subset],
                                             [rows[j]["image_score"] for j in subset])),
            point_auroc=float(roc_auc_score(np.concatenate([point_gt[j] for j in subset]),
                                             np.concatenate([point_score[j] for j in subset]))))
    result = dict(**protocol, fit_s=fit_s,
        image_auroc=float(roc_auc_score([r["label"] for r in rows], [r["image_score"] for r in rows])),
        point_auroc=float(roc_auc_score(np.concatenate(point_gt), np.concatenate(point_score))),
        mean_inference_ms=1000 * float(np.mean([r["inference_s"] for r in rows])),
        by_level=by_level)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
