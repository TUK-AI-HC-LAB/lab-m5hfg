"""Spring-pad: test centers = P's exact FPS 2,048 + FPFH-farthest 2,048.

Training remains S/M/A/C/K with P off. Test smoothing remains independent
1,024-point original FPS. No index-order fill from P is used.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import run_simple3d_capsule_15way_ablation as ablation
import run_simple3d_capsule_flashfps as bench
import run_simple3d_spring_pad_no_p as baseline


ROOT = bench.HERE / "results/simple3d_spring_pad_p2048_far2048_test_20261217_v2"
ASSETS = Path("/home/test/simple3d-spring-pad-p2048-far2048-20261217-v2")
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="spring_pad")
LEAF = Path("gpu_kdtree/minishift/spring_pad")
SOURCES = ("run_simple3d_spring_pad_p2048_far2048_test.py", *baseline.SOURCES)


def hashes():
    return {name: hashlib.sha256((bench.HERE / name).read_bytes()).hexdigest()
            for name in SOURCES}


def worker():
    import cupy as cp
    import numpy as np
    import torch
    import measure_simple3d_capsule_flashfps as measure
    import feature_extractors.features as features_module

    ablation.ROOT, ablation.ASSETS = ROOT, ASSETS
    os.environ["SIMPLE3D_ABLATION_ARM"] = "p2048_far2048_test"
    measure.ROOT, measure.ASSETS = ROOT, ASSETS
    ablation.install_index("aabb", measure)

    captured, train_raw = [], []
    reference = {}
    selection_rows, chosen_indices, p_indices, far_indices = [], [], [], []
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

    features_module.Features.run_coreset = coreset_with_raw_reference

    def installed_fps(native):
        train_sample, train_meta = ablation.install_fps(native, False, True, True)
        direct, _ = ablation.install_fps(native, False, False, True)

        def exact_skip128_2048(candidate_xyz):
            from pilot_simple3d_fps_skip_updates import choose, prepare
            assert candidate_xyz.ndim == 3 and candidate_xyz.shape[0] == 1
            assert candidate_xyz.is_cuda and candidate_xyz.dtype == torch.float32
            with cp.cuda.ExternalStream(torch.cuda.current_stream(candidate_xyz.device).cuda_stream,
                                        device_id=candidate_xyz.device.index):
                points = cp.from_dlpack(candidate_xyz[0])
                ids, _ = choose(points, prepare(points, 128), 2048)
                result = torch.from_dlpack(ids).unsqueeze(0)
            if "--smoke" in sys.argv:
                assert torch.equal(result, native(candidate_xyz, 2048))
            return result

        def take_raw_fpfh():
            if len(captured) != 1:
                raise RuntimeError(f"Expected one GPU MSND feature tensor, got {len(captured)}")
            result = captured[0]
            captured.clear()
            return result

        def sample(xyz, count):
            phase = measure.CONTEXT["phase"]
            if count == 1024:
                return train_sample(xyz, count) if phase in ("warmup", "fit") else direct(xyz, count)
            if count != 4096:
                raise RuntimeError(f"Unexpected FPS count {count}")
            if phase == "warmup" and not captured:
                return train_sample(xyz, count)
            raw = take_raw_fpfh()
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
            if bank is None or raw.shape[1] != bank.shape[1]:
                raise RuntimeError("Normal raw-FPFH reference missing or mismatched")

            n = len(raw)
            generator = torch.Generator(device=xyz.device).manual_seed(42)
            candidates = torch.randperm(n, generator=generator, device=xyz.device)[:n // 4].sort().values
            # Same 25%-candidate + exact 2,048 FPS part as the earlier P recipe.
            local_ids = exact_skip128_2048(xyz.index_select(1, candidates).contiguous())[0].long()
            p_ids = candidates[local_ids]
            scores = torch.empty(n, device=xyz.device, dtype=torch.float32)
            with torch.no_grad():
                for start in range(0, n, 4096):
                    q = raw[start:start + 4096]
                    scores[start:start + len(q)] = torch.cdist(q.unsqueeze(0),
                        bank.unsqueeze(0)).squeeze(0).min(dim=1).values
                all_min, all_max = float(scores.min()), float(scores.max())
                scores[p_ids] = -torch.inf
                far_ids = torch.topk(scores, 2048, largest=True).indices
                ids = torch.cat((p_ids, far_ids)).to(torch.int32).unsqueeze(0).contiguous()
                if ids.unique().numel() != 4096:
                    raise RuntimeError("Selected test centers overlap")
                chosen_indices.append(ids[0].cpu().numpy().copy())
                p_indices.append(p_ids.cpu().numpy().copy())
                far_indices.append(far_ids.cpu().numpy().copy())
                selection_rows.append(dict(index=measure.CONTEXT["index"],
                    p_count=len(p_ids), far_count=len(far_ids), far_min=float(scores[far_ids].min()),
                    all_min=all_min, all_max=all_max, reference_count=len(bank), input_points=n))
            return ids

        return sample, dict(train=train_meta, test_variant="p_exact2048_plus_fpfh_far2048",
                            p_candidates="random 25% of test points, seed 42, sorted by index",
                            p_selection="exact skip128 FPS 2,048; no index-order fill",
                            far_selection="farthest raw-FPFH 2,048 excluding P-selected points",
                            train_reference="raw FPFH at training centers indexed by official 5% coreset",
                            test_smoothing="independent original 1,024-point FPS via skip128",
                            chunk_size=4096, distance="Euclidean in unchanged 132D MSND FPFH")

    measure.main(installed_fps)
    smoke = "--smoke" in sys.argv
    folder = (ROOT / "preflight" if smoke else ROOT) / LEAF
    asset = (ASSETS / "preflight" if smoke else ASSETS) / LEAF
    asset.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(asset / "selected_test_indices.npz", indices=np.stack(chosen_indices),
                        p_indices=np.stack(p_indices), far_indices=np.stack(far_indices))
    bench.writecsv(folder / "selection_summary.csv", selection_rows)
    bench.atomic(folder / "selection_meta.json", dict(
        raw_training_count=reference["raw_count"], reference_count=reference["coreset_count"],
        selected_p_exact=2048, selected_farthest=2048, exact_chunked_search=True,
        changed_stage="test feature-center selection only",
        selected_indices_asset=str(asset / "selected_test_indices.npz")))


def controller():
    if ROOT.exists():
        raise RuntimeError(f"Existing results preserved: {ROOT}")
    ROOT.mkdir(parents=True)
    initial = hashes()
    bench.atomic(ROOT / "plan.json", dict(item=ITEM, source_sha256=initial,
        baseline="S/M/A/C/K with P off", selection="P exact2048 + test farthest2048"))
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
    other = bench.HERE / "results"
    folders = dict(
        baseline_fps=other / "simple3d_spring_pad_no_p_20261216/aabb_cache_skip128_no_prune/gpu_kdtree/minishift/spring_pad",
        near2048_far2048=other / "simple3d_spring_pad_feature_guided_test_20261217_v3/gpu_kdtree/minishift/spring_pad",
        farthest4096=other / "simple3d_spring_pad_farthest4096_test_20261217/gpu_kdtree/minishift/spring_pad",
        p2048_far2048=new_dir)
    standard = folders["baseline_fps"]
    manifest = bench.load(standard / "manifest.json")
    source = bench.load(standard / "environment.json")["source_sha256"]
    options = bench.load(standard / "environment.json")["args"]
    results = {}
    for name, folder in folders.items():
        env = bench.load(folder / "environment.json")
        if bench.load(folder / "manifest.json") != manifest:
            raise RuntimeError(f"Train/test manifests differ: {name}")
        if env["source_sha256"] != source or env["args"] != options:
            raise RuntimeError(f"Official source or options differ: {name}")
        results[name] = baseline.result(folder)
    bench.atomic(ROOT / "comparison.json", dict(results=results,
        delta_new_minus_baseline={key: results["p2048_far2048"][key] - results["baseline_fps"][key]
            for key in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        delta_new_minus_farthest={key: results["p2048_far2048"][key] - results["farthest4096"][key]
            for key in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")},
        same_manifest=True, same_official_source=True, same_options=True,
        source_sha256=initial))
    print(json.dumps(bench.load(ROOT / "comparison.json"), indent=2), flush=True)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        worker()
    else:
        controller()
