"""Spring-pad: test centers = P 2,048 + FPFH-nearest 1,024 + farthest 1,024.

Training remains S/M/A/C/K with P off. Retain the original score smoothing.
No index-order fill from P is used.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import run_simple3d_capsule_15way_ablation as ablation
import run_simple3d_capsule_flashfps as bench
import run_simple3d_spring_pad_no_p as baseline


ROOT = bench.HERE / "results/simple3d_spring_pad_p2048_near1024_far1024_smoothed_20261217"
ASSETS = Path("/home/test/simple3d-spring-pad-p2048-near1024-far1024-smoothed-20261217")
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="spring_pad")
LEAF = Path("gpu_kdtree/minishift/spring_pad")
SOURCES = ("run_simple3d_spring_pad_p2048_near1024_far1024_smoothed.py", *baseline.SOURCES)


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
    os.environ["SIMPLE3D_ABLATION_ARM"] = "p2048_near1024_far1024_smoothed"
    measure.ROOT, measure.ASSETS = ROOT, ASSETS
    ablation.install_index("aabb", measure)

    captured, train_raw = [], []
    reference = {}
    selection_rows, chosen_indices, p_indices, near_indices, far_indices = [], [], [], [], []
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
                scores[p_ids] = torch.nan
                eligible = torch.where(~torch.isnan(scores))[0]
                eligible_scores = scores[eligible]
                near_ids = eligible[torch.topk(eligible_scores, 1024, largest=False).indices]
                far_pool = torch.ones(n, device=xyz.device, dtype=torch.bool)
                far_pool[p_ids] = False
                far_pool[near_ids] = False
                far_candidates = torch.where(far_pool)[0]
                far_ids = far_candidates[torch.topk(scores[far_candidates], 1024, largest=True).indices]
                ids = torch.cat((p_ids, near_ids, far_ids)).to(torch.int32).unsqueeze(0).contiguous()
                if ids.unique().numel() != 4096:
                    raise RuntimeError("Selected test centers overlap")
                chosen_indices.append(ids[0].cpu().numpy().copy())
                p_indices.append(p_ids.cpu().numpy().copy())
                near_indices.append(near_ids.cpu().numpy().copy())
                far_indices.append(far_ids.cpu().numpy().copy())
                selection_rows.append(dict(index=measure.CONTEXT["index"],
                    p_count=len(p_ids), near_count=len(near_ids), far_count=len(far_ids),
                    near_max=float(scores[near_ids].max()), far_min=float(scores[far_ids].min()),
                    all_min=all_min, all_max=all_max, reference_count=len(bank), input_points=n))
            return ids

        return sample, dict(train=train_meta, test_variant="p_exact2048_plus_fpfh_near1024_far1024",
                            p_candidates="random 25% of test points, seed 42, sorted by index",
                            p_selection="exact skip128 FPS 2,048; no index-order fill",
                            near_selection="nearest raw-FPFH 1,024 excluding P-selected points",
                            far_selection="farthest raw-FPFH 1,024 excluding P and near-selected points",
                            train_reference="raw FPFH at training centers indexed by official 5% coreset",
                            test_smoothing="independent original 1,024-point FPS via skip128",
                            chunk_size=4096, distance="Euclidean in unchanged 132D MSND FPFH")

    measure.main(installed_fps)
    smoke = "--smoke" in sys.argv
    folder = (ROOT / "preflight" if smoke else ROOT) / LEAF
    asset = (ASSETS / "preflight" if smoke else ASSETS) / LEAF
    asset.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(asset / "selected_test_indices.npz", indices=np.stack(chosen_indices),
                        p_indices=np.stack(p_indices), near_indices=np.stack(near_indices),
                        far_indices=np.stack(far_indices))
    bench.writecsv(folder / "selection_summary.csv", selection_rows)
    bench.atomic(folder / "selection_meta.json", dict(
        raw_training_count=reference["raw_count"], reference_count=reference["coreset_count"],
        selected_p_exact=2048, selected_nearest=1024, selected_farthest=1024,
        exact_chunked_search=True,
        changed_stage="test feature-center selection only",
        selected_indices_asset=str(asset / "selected_test_indices.npz")))


def controller():
    finalize_only = "--finalize" in sys.argv
    if finalize_only:
        if not ROOT.exists():
            raise RuntimeError(f"No completed results to finalize: {ROOT}")
        initial = bench.load(ROOT / "plan.json")["source_sha256"]
    else:
        if ROOT.exists():
            raise RuntimeError(f"Existing results preserved: {ROOT}")
        ROOT.mkdir(parents=True)
        initial = hashes()
        bench.atomic(ROOT / "plan.json", dict(item=ITEM, source_sha256=initial,
            baseline="S/M/A/C/K with P off", selection="P exact2048 + near1024 + far1024",
            score_postprocess="original 1,024-point, 12-NN smoothing and second interpolation"))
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
    prior = bench.HERE / "results/simple3d_spring_pad_p2048_far2048_test_20261217_v2" / LEAF
    no_smooth = bench.HERE / "results/simple3d_spring_pad_p2048_near1024_far1024_no_smoothing_20261217_retry" / LEAF
    env_old, env_new = bench.load(prior / "environment.json"), bench.load(new_dir / "environment.json")
    if bench.load(prior / "manifest.json") != bench.load(new_dir / "manifest.json") or \
       bench.load(no_smooth / "manifest.json") != bench.load(new_dir / "manifest.json"):
        raise RuntimeError("Train/test manifests differ")
    if env_old["source_sha256"] != env_new["source_sha256"] or env_old["args"] != env_new["args"]:
        raise RuntimeError("Official source or options differ")
    if "1,024-point FPS" not in env_new["fps"]["test_smoothing"]:
        raise RuntimeError("Smoothing unexpectedly absent")

    def file_sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    prior_assets = Path("/home/test/simple3d-spring-pad-p2048-far2048-20261217-v2") / LEAF
    no_smooth_assets = Path("/home/test/simple3d-spring-pad-p2048-near1024-far1024-no-smoothing-20261217-retry") / LEAF
    digest_old = file_sha256(prior_assets / "memory_bank.pt")
    digest_new = file_sha256(ASSETS / LEAF / "memory_bank.pt")
    digest_no_smooth = file_sha256(no_smooth_assets / "memory_bank.pt")
    if digest_old != digest_new or digest_new != digest_no_smooth:
        raise RuntimeError("Normal memory banks differ")
    import numpy as np
    with np.load(prior_assets / "selected_test_indices.npz") as old_ids, \
         np.load(ASSETS / LEAF / "selected_test_indices.npz") as new_ids, \
         np.load(no_smooth_assets / "selected_test_indices.npz") as no_smooth_ids:
        if not np.array_equal(old_ids["p_indices"], new_ids["p_indices"]):
            raise RuntimeError("P-selected test centers differ")
        for key in ("indices", "p_indices", "near_indices", "far_indices"):
            if not np.array_equal(no_smooth_ids[key], new_ids[key]):
                raise RuntimeError(f"Selected centers differ from unsmoothed run: {key}")
        if new_ids["indices"].shape != (130, 4096) or new_ids["near_indices"].shape != (130, 1024):
            raise RuntimeError("Unexpected selected center dimensions")
    old, fresh, unsmoothed = baseline.result(prior), baseline.result(new_dir), baseline.result(no_smooth)
    keys = ("object_auroc_pct", "point_auroc_pct", "point_ap_pct", "inference_mean_ms")
    bench.atomic(ROOT / "comparison.json", dict(p2048_far2048_smoothed=old,
        p2048_near1024_far1024_smoothed=fresh,
        p2048_near1024_far1024_no_smoothing=unsmoothed,
        delta_new_minus_p2048_far2048={key: fresh[key] - old[key] for key in keys},
        delta_smoothing_effect={key: fresh[key] - unsmoothed[key] for key in keys},
        same_manifest=True, same_official_source=True, same_options=True,
        same_normal_bank_sha256=digest_old, same_p_indices=True,
        same_test_center_indices_as_unsmoothed=True,
        smoothing="original score smoothing enabled in new run", source_sha256=initial))
    print(json.dumps(bench.load(ROOT / "comparison.json"), indent=2), flush=True)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        worker()
    else:
        controller()
