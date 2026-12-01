"""Compare two Simple3D score-postprocessing ablations on Anomaly-ShapeNet.

Reuse each category's saved GPU KD-tree normal memory bank. Both conditions
share the same extracted features and first point-score interpolation.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import measure_simple3d_capsule_flashfps as common
from measure_simple3d_minishift_score_postprocess_pair import score_maps, sha256


np, torch = common.np, common.torch
HERE = common.HERE
ROOT = HERE / "results/shapenet_score_postprocess_pair_20261201"
ASSETS = Path("/home/test/simple3d-shapenet-score-postprocess-pair-20261201")
BASE = HERE / "results/official_vs_gpu_kdtree_20261104/gpu_kdtree/shapenet"
ARMS = ("first_interpolation_only", "second_interpolation_without_12nn_average")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gpu_kdtree"], required=True)
    parser.add_argument("--dataset", choices=["shapenet"], required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    output = (ROOT / "preflight" if opts.smoke else ROOT) / opts.mode / opts.dataset / opts.category
    output.mkdir(parents=True, exist_ok=True)
    asset = (ASSETS / "preflight" if opts.smoke else ASSETS) / opts.category
    asset.mkdir(parents=True, exist_ok=True)
    reference = BASE / opts.category
    reference_summary = json.loads((reference / "summary.json").read_text())
    reference_env = json.loads((reference / "environment.json").read_text())
    bank = Path(reference_summary["raw_assets"]) / "memory_bank.pt"
    if not bank.is_file():
        raise FileNotFoundError(bank)
    bank_hash = sha256(bank)

    def progress(phase, index, total):
        common.CONTEXT.update(phase=phase, index=index)
        common.dump(output / "progress.json", dict(
            status="running", dataset="shapenet", category=opts.category,
            phase=phase, index=index, total=total, updated_unix=time.time()))

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args = SimpleNamespace(
        dataset="shapenet", device="cuda:0", num_group=4096, group_size=128,
        max_nn=40, use_LFSA=True, use_MSND=True, num_MSND=2,
        feature="FPFH", level="ALL", vis_save=False,
    )
    model = common.PatchCore(args=args)
    train = model.get_dataloader("shapenet", "train", opts.category, "ALL")
    test = model.get_dataloader("shapenet", "test", opts.category, "ALL")
    manifest = dict(
        train=train.dataset.pcd_paths,
        test=[dict(path=p, label=int(y)) for p, y in zip(test.dataset.pcd_paths, test.dataset.labels)],
    )
    if manifest != json.loads((reference / "manifest.json").read_text()):
        raise AssertionError("Dataset manifest differs from GPU KD-tree reference")
    common.dump(output / "manifest.json", manifest)
    source_hash = {
        str(path.relative_to(common.REPO)): sha256(path)
        for path in common.REPO.rglob("*.py")
    }
    if vars(args) != reference_env["args"] or source_hash != reference_env["source_sha256"]:
        raise AssertionError("Model arguments or official source hash differs")
    common.dump(output / "environment.json", dict(
        args=vars(args), torch=torch.__version__, open3d=common.o3d.__version__,
        gpu=torch.cuda.get_device_name(), official_source=str(common.REPO),
        source_sha256=source_hash, memory_bank=dict(path=str(bank), sha256=bank_hash),
        fresh_fit=False, paired_arms=list(ARMS), smoke=opts.smoke,
        measurement="Both arms share feature extraction and first interpolation; nested timings overlap",
    ))

    common.instrument()
    import simple3d_gpu_kdtree as backend
    common.retain_fps_neighbors = False
    backend.install(common, detail_tracing=True)
    with torch.inference_mode():
        progress("warmup", 0, 1)
        cloud, *_ = next(iter(train))
        model.method.get_features(cloud)
        torch.cuda.synchronize()
        common.flush(output)
        torch.cuda.reset_peak_memory_stats()

        progress("load_bank", 0, 1)
        loaded = torch.load(bank, map_location="cuda:0", weights_only=True)
        if (not isinstance(loaded, torch.Tensor) or loaded.ndim != 2
                or loaded.shape[1] != 132 or loaded.dtype != torch.float32
                or not torch.isfinite(loaded).all()):
            raise RuntimeError("Invalid saved normal memory bank")
        model.method.patch_lib = loaded

        timing_rows = []
        iterator = iter(test)
        ntest = min(2, len(test)) if opts.smoke else len(test)
        for index in range(ntest):
            progress("test", index, ntest)
            cloud, mask, label, path = common.observed(
                "input_loading", lambda: next(iterator), "cpu_wall", "original Anomaly-ShapeNet DataLoader")
            torch.cuda.synchronize()
            started = time.perf_counter()
            feature, raw, dense, centers = model.method.get_features(cloud)
            torch.cuda.synchronize()
            feature_s = time.perf_counter() - started
            first, second, shared_s, extra_s = score_maps(model, feature, raw, dense, centers)
            labels = np.asarray(mask.flatten().numpy(), dtype=np.uint8)
            record = dict(
                index=index, path=path[0], label=int(label.item()), points=cloud.shape[1],
                feature_s=feature_s, shared_score_s=shared_s, second_increment_s=extra_s,
                first_object_score=first[1], second_object_score=second[1],
                first_inference_s=feature_s + shared_s,
                second_inference_s=feature_s + shared_s + extra_s,
            )
            timing_rows.append(record)
            common.append(output / "test_timings.csv", [record])
            progress("save", index, ntest)
            for arm, (score_map, _) in zip(ARMS, (first, second)):
                scores = np.asarray(score_map.cpu().numpy(), dtype=np.float32).reshape(-1)
                if len(scores) != len(labels) or not np.isfinite(scores).all():
                    raise AssertionError("Point score shape or finiteness failed")
                destination = asset / arm
                destination.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(destination / f"{index:05d}.npz", scores=scores, labels=labels)
            common.flush(output)
            print(f"TEST {opts.category} {index+1}/{ntest}", flush=True)
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()

    metrics = []
    if not opts.smoke:
        for arm, prefix in ((ARMS[0], "first"), (ARMS[1], "second")):
            progress(f"metrics_{arm}", 0, 1)
            point_scores, point_labels = [], []
            for row in timing_rows:
                with np.load(asset / arm / f"{row['index']:05d}.npz") as saved:
                    point_scores.append(saved["scores"])
                    point_labels.append(saved["labels"])
            metric = dict(
                category=opts.category, arm=arm, level="ALL",
                object_auroc=float(common.roc_auc_score(
                    [row["label"] for row in timing_rows],
                    [row[f"{prefix}_object_score"] for row in timing_rows])),
                point_auroc=float(common.roc_auc_score(
                    np.concatenate(point_labels), np.concatenate(point_scores))),
                point_ap=float(common.average_precision_score(
                    np.concatenate(point_labels), np.concatenate(point_scores))),
            )
            metrics.append(metric)
            common.append(output / "metrics.csv", [metric])

    summary = dict(
        status="passed_smoke" if opts.smoke else "complete",
        category=opts.category, train_count=len(train), test_count=ntest,
        bank_sha256=bank_hash, raw_assets=str(asset),
        first_inference_mean_ms=float(np.mean([r["first_inference_s"] for r in timing_rows]) * 1000),
        second_inference_mean_ms=float(np.mean([r["second_inference_s"] for r in timing_rows]) * 1000),
        second_increment_mean_ms=float(np.mean([r["second_increment_s"] for r in timing_rows]) * 1000),
        peak_torch_allocated_bytes=peak, peak_torch_reserved_bytes=reserved,
        metrics=metrics,
    )
    with (output / "stage_timings.csv").open(newline="") as stream:
        grouped = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in ("phase", "stage", "device", "detail", "clock"))
            grouped.setdefault(key, []).append(float(row["seconds"]))
    common.append(output / "stage_summary.csv", [
        dict(zip(("phase", "stage", "device", "detail", "clock"), key),
             calls=len(values), mean_ms=float(np.mean(values) * 1000), total_s=sum(values))
        for key, values in grouped.items()
    ])
    common.dump(output / "summary.json", summary)
    progress("complete", ntest, ntest)
    print(f"CATEGORY COMPLETE {opts.category}", flush=True)


if __name__ == "__main__":
    main()
