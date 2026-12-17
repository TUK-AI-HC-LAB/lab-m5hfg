"""Spring-pad pilot: choose test feature centers by normal FPFH distance, not FPS.

The training path is unchanged (S/M/A/C/K, P off). For test feature centers only,
select 2,048 nearest and 2,048 farthest points from the training normal raw-FPFH
reference. The separate 1,024-point smoothing FPS stays identical to baseline.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import run_simple3d_capsule_15way_ablation as ablation
import run_simple3d_capsule_flashfps as bench
import run_simple3d_spring_pad_no_p as baseline


ROOT = bench.HERE / "results/simple3d_spring_pad_feature_guided_test_20261217_v3"
ASSETS = Path("/home/test/simple3d-spring-pad-feature-guided-20261217-v3")
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="spring_pad")
LEAF = Path("gpu_kdtree/minishift/spring_pad")
SOURCES = ("run_simple3d_spring_pad_feature_guided_test.py", *baseline.SOURCES)


def hashes():
    return {name: hashlib.sha256((bench.HERE / name).read_bytes()).hexdigest()
            for name in SOURCES}


def worker():
    import torch
    import measure_simple3d_capsule_flashfps as measure
    import feature_extractors.features as features_module

    ablation.ROOT, ablation.ASSETS = ROOT, ASSETS
    os.environ["SIMPLE3D_ABLATION_ARM"] = "feature_guided_test"
    measure.ROOT, measure.ASSETS = ROOT, ASSETS
    ablation.install_index("aabb", measure)

    captured, train_raw = [], []
    reference = {}
    selection_rows = []
    native_instrument = measure.instrument

    def instrument_with_fpfh_capture():
        native_instrument()
        native_cat = torch.cat

        def capture(tensors, *args, **kwargs):
            result = native_cat(tensors, *args, **kwargs)
            if (measure.CONTEXT["phase"] in ("warmup", "fit", "test") and
                    result.ndim == 2 and result.shape[1] == 132 and result.shape[0] >= 4096):
                captured.append(result)
            return result

        torch.cat = capture

    measure.instrument = instrument_with_fpfh_capture

    native_coreset = features_module.Features.run_coreset

    def coreset_with_raw_reference(self):
        native_coreset(self)
        raw = torch.cat(train_raw, dim=0)
        reference["features"] = raw[self.coreset_idx].to(self.args.device)
        reference["raw_count"] = len(raw)
        reference["coreset_count"] = len(reference["features"])
        train_raw.clear()
        del raw

    features_module.Features.run_coreset = coreset_with_raw_reference

    def installed_fps(native):
        # C stays on in training. During testing the independent native 1,024
        # FPS is used, matching the no-P baseline's identical 1,024 prefix.
        train_sample, train_meta = ablation.install_fps(native, False, True, True)
        test_direct, _ = ablation.install_fps(native, False, False, True)

        def joined_raw_fpfh():
            if len(captured) != 1:
                raise RuntimeError(f"Expected one GPU MSND feature tensor, got {len(captured)}")
            result = captured[0]
            captured.clear()
            return result

        def sample(xyz, count):
            phase = measure.CONTEXT["phase"]
            if count == 1024:
                return train_sample(xyz, count) if phase in ("warmup", "fit") else test_direct(xyz, count)
            if count != 4096:
                raise RuntimeError(f"Unexpected FPS count {count}")
            if phase == "warmup" and not captured:
                # The benchmark probes FPS once before calling get_features.
                return train_sample(xyz, count)
            raw = joined_raw_fpfh()
            if raw.shape != (xyz.shape[1], 132):
                raise RuntimeError(f"FPFH/point mismatch: {raw.shape} versus {xyz.shape}")
            if phase == "warmup":
                return train_sample(xyz, count)
            if phase == "fit":
                ids = train_sample(xyz, count)
                train_raw.append(raw[ids[0].long()].cpu().contiguous())
                return ids
            if phase != "test":
                raise RuntimeError(f"Unexpected 4,096-point selection during {phase}")
            bank = reference.get("features")
            if bank is None:
                raise RuntimeError("Normal raw-FPFH reference missing")
            if raw.shape[1] != bank.shape[1]:
                raise RuntimeError("Raw feature dimensions differ")
            scores = torch.empty(len(raw), device=xyz.device, dtype=torch.float32)
            with torch.no_grad():
                for start in range(0, len(raw), 4096):
                    q = raw[start:start + 4096].to(xyz.device, non_blocking=True)
                    scores[start:start + len(q)] = torch.cdist(q.unsqueeze(0),
                        bank.unsqueeze(0)).squeeze(0).min(dim=1).values
                near = torch.topk(scores, 2048, largest=False).indices
                far = torch.topk(scores, 2048, largest=True).indices
                ids = torch.cat((near, far), dim=0).to(torch.int32).unsqueeze(0).contiguous()
                if ids.unique().numel() != 4096:
                    raise RuntimeError("Selected test centers overlap")
                selection_rows.append(dict(index=measure.CONTEXT["index"],
                    near_max=float(scores[near].max()), far_min=float(scores[far].min()),
                    all_min=float(scores.min()), all_max=float(scores.max()),
                    reference_count=len(bank), input_points=len(raw)))
            return ids

        return sample, dict(train=train_meta, test_variant="normal_raw_fpfh_near2048_far2048",
                            train_reference="raw FPFH at training centers indexed by official 5% coreset",
                            test_smoothing="independent original 1,024-point FPS via skip128",
                            chunk_size=4096, distance="Euclidean in unchanged 132D MSND FPFH")

    measure.main(installed_fps)
    folder = (ROOT / "preflight" if "--smoke" in sys.argv else ROOT) / LEAF
    bench.writecsv(folder / "selection_summary.csv", selection_rows)
    bench.atomic(folder / "selection_meta.json", dict(
        raw_training_count=reference["raw_count"], reference_count=reference["coreset_count"],
        selected_near=2048, selected_far=2048, exact_chunked_search=True,
        changed_stage="test feature-center selection only"))


def controller():
    if ROOT.exists():
        raise RuntimeError(f"Existing results preserved: {ROOT}")
    ROOT.mkdir(parents=True)
    initial = hashes()
    bench.atomic(ROOT / "plan.json", dict(item=ITEM, source_sha256=initial,
        baseline="S/M/A/C/K with P off", selection="test near2048+far2048 raw FPFH"))
    prior_root = bench.ROOT
    bench.ROOT = ROOT
    try:
        bench.run(ITEM, smoke=True, worker=Path(__file__).resolve())
        bench.run(ITEM, worker=Path(__file__).resolve())
    finally:
        bench.ROOT = prior_root
    if hashes() != initial:
        raise RuntimeError("Source changed during experiment")
    new_dir = ROOT / LEAF
    old_dir = bench.HERE / "results/simple3d_spring_pad_no_p_20261216/aabb_cache_skip128_no_prune/gpu_kdtree/minishift/spring_pad"
    old_env, new_env = bench.load(old_dir / "environment.json"), bench.load(new_dir / "environment.json")
    if bench.load(old_dir / "manifest.json") != bench.load(new_dir / "manifest.json"):
        raise RuntimeError("Train/test manifests differ")
    if old_env["source_sha256"] != new_env["source_sha256"] or old_env["args"] != new_env["args"]:
        raise RuntimeError("Official code or options differ")
    old, new = baseline.result(old_dir), baseline.result(new_dir)
    bench.atomic(ROOT / "comparison.json", dict(baseline_fps=old, feature_guided_test=new,
        delta_new_minus_baseline={key: new[key] - old[key] for key in
            ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        same_manifest=True, same_official_source=True, same_options=True,
        source_sha256=initial))
    print(json.dumps(bench.load(ROOT / "comparison.json"), indent=2), flush=True)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        worker()
    else:
        controller()
